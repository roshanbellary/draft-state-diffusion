"""Evaluate an upstream-layout MDLM LM1B checkpoint with the protocol of
``scripts/eval_lm1b.py``: test bound / PPL and samples per NFE.

    python scripts/eval_mdlm_lm1b.py --weights checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors \
        --out results/lm1b/mdlm.json --nfe 16 32 64 128 256 --num-samples 1024 --gen-ppl

The checkpoint is a plain DiT ``model=small`` state dict in upstream MDLM's
LM1B layout: V = 30522 input rows and V output logits, BERT's ``[MASK]``
(id 103) is the mask and its logit is forced to -inf (SUBS). It loads
directly into ``dsd.dit.DiT`` (every parameter matched by name). Time conditioning is off.

1. Bound: continuous-time MDLM NELBO, token-weighted over non-pad tokens,
   t stratified on (0, 1] without eps truncation (as the draft-state eval),
   on two versions of the LM1B test split:
     ``padded``   our ``data/lm1b/test.npy``: one sentence per row,
                  ``[CLS] ... [SEP] [PAD]*`` (MDLM ``data=lm1b``; pads are
                  noised and fed, no loss). The published 27.04 uses this.
     ``wrapped``  the same sentences packed into full 128-token blocks the way
                  upstream's ``wrap: True`` does: ``[CLS]`` + 126 tokens of
                  ``sentence [CLS] sentence [CLS] ...`` + ``[CLS]``. The
                  separator is [CLS], not [SEP]: upstream takes
                  ``EOS = tokenizer.encode('[SEP]')[0]``, and BERT's encode
                  prepends [CLS], so EOS == BOS == 101 and [SEP] never occurs
                  in wrapped data.
   A model trained on wrapped data has never seen ``[PAD]``, so only the
   matching split is in-distribution for it.
2. Samples per NFE: MDLM ancestral sampling, uniform grid 1 -> 0, exactly NFE
   network calls, float64 categorical, the last step unmasks everything (the
   same convention as ``dsd.mdlm.ancestral_sample`` and the draft sampler).
   Metrics come from ``eval_lm1b.py`` itself (``unigram_entropy``,
   ``gen_ppl``) and ``dsd.lm1b_data.decode``, so the scoring path is identical.

Run from ``dsd/``. Writes one JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsd.dit import DiT, DiTConfig  # noqa: E402
from dsd.lm1b_data import CLS_ID, PAD_ID, SEP_ID, SEQ_LEN, VOCAB_SIZE, decode, load_lm1b  # noqa: E402
from dsd.mdlm import autocast, make_generator, sample_categorical  # noqa: E402
from eval_lm1b import gen_ppl, unigram_entropy  # noqa: E402

MASK_ID = 103  # BERT [MASK]; never occurs in LM1B text
NOISE_EPS = 1e-3  # log-linear schedule: P(masked at t) = (1 - eps) t
LN2 = math.log(2.0)


class UpstreamMDLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DiT(DiTConfig.small(vocab_size=VOCAB_SIZE))

    @property
    def device(self):
        return self.backbone.vocab_embed.embedding.device

    def log_p(self, xt: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        """log p(x0_i = v | x_t) from the network, (B, L, V), mask logit -inf.
        Only meaningful at masked positions (callers never read the others)."""
        logits = self.backbone(xt, torch.zeros(xt.shape[0], device=xt.device)).to(dtype)
        logits[..., MASK_ID] = -float("inf")
        return torch.log_softmax(logits, dim=-1)


def load_model(path: str, device) -> UpstreamMDLM:
    from safetensors.torch import load_file

    model = UpstreamMDLM()
    missing, unexpected = model.backbone.load_state_dict(load_file(path), strict=False)
    # rotary_emb.inv_freq is a deterministic buffer that some exports omit
    if unexpected or set(missing) - {"rotary_emb.inv_freq"}:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def wrap_test(test: np.ndarray, block: int = SEQ_LEN) -> np.ndarray:
    """Upstream ``_group_texts`` with BERT: every sentence (no leading [CLS])
    followed by EOS, concatenated, cut into ``block - 2`` tokens, each wrapped
    in BOS ... EOS, where EOS == BOS == [CLS] (see the module docstring).
    The incomplete last chunk is dropped. Sentences longer than 126 word
    pieces were truncated when ``test.npy`` was written (upstream's wrapped
    pipeline does not truncate); they are rare."""
    test = np.asarray(test)
    body = test[:, 1:]  # drop the leading [CLS]; the sentence ends with [SEP]
    flat = body[body != PAD_ID].astype(np.int64)
    flat[flat == SEP_ID] = CLS_ID
    n = len(flat) // (block - 2)
    out = np.empty((n, block), dtype=np.int64)
    out[:, 0], out[:, -1] = CLS_ID, CLS_ID
    out[:, 1:-1] = flat[: n * (block - 2)].reshape(n, block - 2)
    return out


@torch.no_grad()
def estimate_nelbo(model: UpstreamMDLM, blocks, batch_size: int, seed: int, n_mc: int, amp: bool) -> dict:
    blocks = np.asarray(blocks)
    device = model.device
    tot_nll, tot_tok = 0.0, 0.0
    for i, start in enumerate(range(0, len(blocks), batch_size)):
        x0 = torch.from_numpy(blocks[start: start + batch_size].astype(np.int64)).to(device)
        B = x0.shape[0]
        g = make_generator(int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0]), device)
        u = torch.rand(B * n_mc, generator=g, device=device)
        u = (u / (B * n_mc) + torch.arange(B * n_mc, device=device) / (B * n_mc)) % 1
        t_all = (1.0 - u)[torch.randperm(B * n_mc, generator=g, device=device)].view(n_mc, B)
        valid = x0 != PAD_ID
        for j in range(n_mc):
            t = t_all[j]
            masked = torch.rand(x0.shape, generator=g, device=device) < ((1 - NOISE_EPS) * t)[:, None]
            xt = torch.where(masked, MASK_ID, x0)
            with autocast(device, amp):
                logp = model.log_p(xt)
            ce = -torch.gather(logp.float(), -1, x0[..., None]).squeeze(-1)
            sel = masked & valid
            tot_nll += float((torch.where(sel, ce, 0.0).double() / t.double()[:, None]).sum()) / n_mc
        tot_tok += float(valid.sum())
    nats = tot_nll / max(tot_tok, 1.0)
    return {"tokens": int(tot_tok), "sequences": int(len(blocks)), "nelbo_nats": nats,
            "nelbo_bits": nats / LN2, "ppl": math.exp(nats)}


@torch.no_grad()
def ancestral_sample(model: UpstreamMDLM, num_samples: int, seq_len: int, nfe: int, generator, amp: bool):
    """In the step t -> s a masked position stays masked with probability s/t,
    otherwise takes a token drawn from p(x0_i | x_t); unmasked positions never
    change; the last step has s = 0."""
    device = model.device
    x = torch.full((num_samples, seq_len), MASK_ID, dtype=torch.int64, device=device)
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64, device=device)
    calls = 0
    for i in range(nfe):
        t, s = ts[i], ts[i + 1]
        with autocast(device, amp):
            logp = model.log_p(x, dtype=torch.float64)
        calls += 1
        tok = sample_categorical(logp.exp(), generator)
        u = torch.rand(x.shape, generator=generator, device=device, dtype=torch.float64)
        unmask = (x == MASK_ID) & (u >= float(s / t))
        x = torch.where(unmask, tok, x)
    if (x == MASK_ID).any():
        raise RuntimeError("mask ids left after the final sampling step")
    return x, calls


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", default="", help="free-text provenance stored in the JSON")
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "lm1b"))
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--no-bound", action="store_true")
    p.add_argument("--bound-mc", type=int, default=1)
    p.add_argument("--bound-blocks", type=int, default=0, help="0 = full test split")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--nfe", type=int, nargs="*", default=[16, 32, 64, 128, 256])
    p.add_argument("--num-samples", type=int, default=1024)
    p.add_argument("--sample-batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gen-ppl", action="store_true")
    p.add_argument("--gen-ppl-model", default="gpt2-large")
    p.add_argument("--keep-samples", type=int, default=8)
    a = p.parse_args(argv)

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if a.device == "auto" else a.device))
    amp = bool(a.amp) and device.type == "cuda"
    model = load_model(a.weights, device)
    res = {"model": "mdlm", "weights_path": str(Path(a.weights).resolve()),
           "weights_sha256": sha256_file(a.weights), "source": a.source, "weights": "ema",
           "num_params": sum(q.numel() for q in model.parameters()), "device": str(device),
           "mask_id": MASK_ID,
           "sampler": "MDLM ancestral, uniform grid 1 -> 0, exactly NFE calls, float64 categorical"}

    if not a.no_bound:
        test = load_lm1b("test", a.data_dir)
        splits = {"padded": test, "wrapped": wrap_test(test)}
        res["bound"] = {}
        for name, blocks in splits.items():
            if a.bound_blocks:
                idx = np.linspace(0, len(blocks) - 1, min(a.bound_blocks, len(blocks))).round().astype(np.int64)
                blocks = np.asarray(blocks)[idx]
            t0 = time.time()
            r = estimate_nelbo(model, blocks, a.batch_size, a.seed, a.bound_mc, amp)
            r["seconds"] = round(time.time() - t0, 1)
            res["bound"][name] = r
            print(f"test bound [{name}]: {r['nelbo_nats']:.4f} nats/token  PPL {r['ppl']:.3f}", flush=True)

    res["samples"] = {}
    for nfe in a.nfe:
        g = make_generator(a.seed, device)
        chunks, t0 = [], time.time()
        for start in range(0, a.num_samples, a.sample_batch):
            n = min(a.sample_batch, a.num_samples - start)
            ids, calls = ancestral_sample(model, n, SEQ_LEN, nfe, g, amp)
            assert calls == nfe
            chunks.append(ids.cpu().numpy())
        ids = np.concatenate(chunks)
        texts = decode(ids)
        special = (ids == CLS_ID) | (ids == SEP_ID) | (ids == PAD_ID)
        entry = {"nfe": nfe, "num_samples": len(ids), "seconds": round(time.time() - t0, 1),
                 "unigram_entropy": unigram_entropy(ids),
                 "special_tokens_per_sample": float(special.sum(1).mean()),
                 "separators_inside_per_sample": float(special[:, 1:-1].sum(1).mean()),
                 "pad_frac": float((ids == PAD_ID).mean()),
                 "examples": texts[: a.keep_samples]}
        if a.gen_ppl:
            entry |= gen_ppl(texts, device, a.gen_ppl_model)
        res["samples"][str(nfe)] = entry
        print(f"nfe {nfe}: entropy {entry['unigram_entropy']:.3f}  special/sample "
              f"{entry['special_tokens_per_sample']:.2f}"
              + (f"  gen_ppl {entry['gen_ppl']:.2f}" if a.gen_ppl else ""), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
