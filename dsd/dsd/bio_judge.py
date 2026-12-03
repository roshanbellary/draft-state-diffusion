"""Small autoregressive judge for DNA / codon samples, trained on the same train split.

    python -m dsd.bio_judge --modality dna   --out-dir checkpoints/judge_dna
    python -m dsd.bio_judge --modality codon --out-dir checkpoints/judge_codon

The model is the text8 judge's ``ARTransformer`` (causal transformer, learned positions, its own
BOS input) with the modality's vocabulary (DNA 5 tokens, codons 67). Trained with next-token
cross-entropy on random train rows; the validation NLL is printed every ``--eval-every`` steps and
selects ``best.pt``; ``report.json`` has valid and test bits per token of the selected checkpoint.

``score(judge, rows)`` returns per-sample bits per token over all positions and over the content
positions (DNA: every position; codons: up to and including EOS, padding excluded), and the
per-sample total bits over content positions (``content_sum``). For codons the per-token numbers
reward short genes (padding is nearly free; a per-token mean hides length), so the codon headline
is ``content_sum`` next to the gene-length metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import PROJECT_ROOT, _paths  # noqa: F401
from . import codon_data, dna_data

from text8_pipeline.evaluator import ARTransformer, EvaluatorConfig  # noqa: E402

LN2 = math.log(2.0)
MODALITIES = {
    "dna": (dna_data.load_dna, dna_data.VOCAB_SIZE, "data/dna"),
    "codon": (codon_data.load_codon, codon_data.VOCAB_SIZE, "data/codon"),
}


def content_mask(rows: torch.Tensor, modality: str) -> torch.Tensor:
    """Positions that count as content: DNA all; codons up to and including the first EOS
    (everything when there is none), i.e. padding after EOS excluded."""
    if modality == "dna":
        return torch.ones_like(rows, dtype=torch.bool)
    is_eos = rows == codon_data.EOS_ID
    after = torch.cumsum(is_eos.long(), dim=1) - is_eos.long()  # EOS itself still counts
    return after == 0


@torch.no_grad()
def score(judge: ARTransformer, rows, modality: str, batch: int = 64, device=None, amp: bool = True) -> dict:
    """Per-sample bits/token: ``all`` (every position) and ``content`` (see content_mask)."""
    device = device or next(judge.parameters()).device
    rows = torch.as_tensor(np.asarray(rows, dtype=np.int64))
    judge.eval()
    out_all, out_content, out_sum = [], [], []
    for i in range(0, len(rows), batch):
        x = rows[i: i + batch].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = judge(x)
        nll = F.cross_entropy(logits.float().transpose(1, 2), x, reduction="none") / LN2
        m = content_mask(x, modality).float()
        out_all.append(nll.mean(1).cpu())
        out_content.append(((nll * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
        out_sum.append((nll * m).sum(1).cpu())
    return {"all": torch.cat(out_all).double().numpy(), "content": torch.cat(out_content).double().numpy(),
            "content_sum": torch.cat(out_sum).double().numpy()}


def load_judge(path, device="cpu") -> ARTransformer:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ARTransformer(EvaluatorConfig(**ck["model_cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval().to(device)


def train(modality: str, out_dir: Path, data_dir: str | None = None, n_layer: int = 6, n_head: int = 8,
          d_model: int = 512, dropout: float = 0.1, batch: int = 64, steps: int = 20000, lr: float = 6e-4,
          warmup: int = 1000, eval_every: int = 1000, val_rows: int = 1024, seed: int = 0, device=None) -> dict:
    loader, vocab, default_dir = MODALITIES[modality]
    data_dir = PROJECT_ROOT / (data_dir or default_dir)
    tr, va = loader("train", data_dir), loader("valid", data_dir)
    L = tr.shape[1]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    cfg = EvaluatorConfig(vocab_size=vocab, seq_len=L, n_layer=n_layer, n_head=n_head, d_model=d_model, dropout=dropout)
    model = ARTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.03)
    g = torch.Generator().manual_seed(seed)
    vsel = np.asarray(va[np.linspace(0, len(va) - 1, min(val_rows, len(va))).astype(int)])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, history, t0 = float("inf"), [], time.time()
    amp = device.type == "cuda"

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        return lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, steps - warmup)))))

    def val_bits(rows):
        r = score(model, rows, modality, device=device)
        model.train()
        return float(r["all"].mean()), float(r["content"].mean())

    model.train()
    for step in range(1, steps + 1):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step - 1)
        idx = np.sort(torch.randint(0, len(tr), (batch,), generator=g).numpy())
        x = torch.from_numpy(np.asarray(tr[idx]).astype(np.int64)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float().transpose(1, 2), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            v_all, v_content = val_bits(vsel)
            history.append({"step": step, "valid_bits_all": v_all, "valid_bits_content": v_content,
                            "train_bits": float(loss) / LN2})
            star = v_all < best
            if star:
                best = v_all
                torch.save({"model": model.state_dict(), "model_cfg": cfg.__dict__, "step": step}, out_dir / "best.pt")
            print(f"judge[{modality}] step {step:>6d}  train {float(loss) / LN2:.4f}  valid {v_all:.4f} bits/token "
                  f"(content {v_content:.4f}){'  *' if star else ''}  {step / (time.time() - t0):.1f} it/s", flush=True)
    model = load_judge(out_dir / "best.pt", device)
    te = loader("test", data_dir)
    rep = {"modality": modality, "params": model.num_params(), "selected_step": torch.load(
        out_dir / "best.pt", map_location="cpu", weights_only=False)["step"], "history": history}
    for name, arr in (("valid", va), ("test", te)):
        r = score(model, np.asarray(arr), modality, device=device)
        rep[f"{name}_bits_all"], rep[f"{name}_bits_content"] = float(r["all"].mean()), float(r["content"].mean())
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"judge[{modality}] selected step {rep['selected_step']}: valid {rep['valid_bits_all']:.4f} "
          f"test {rep['test_bits_all']:.4f} bits/token", flush=True)
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", required=True, choices=sorted(MODALITIES))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-dir", default=None)
    for k, v in (("n-layer", 6), ("n-head", 8), ("d-model", 512), ("batch", 64), ("steps", 20000),
                 ("warmup", 1000), ("eval-every", 1000), ("val-rows", 1024), ("seed", 0)):
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=6e-4)
    a = p.parse_args(argv)
    train(a.modality, PROJECT_ROOT / a.out_dir, a.data_dir, a.n_layer, a.n_head, a.d_model, a.dropout, a.batch,
          a.steps, a.lr, a.warmup, a.eval_every, a.val_rows, a.seed)


if __name__ == "__main__":
    main()
