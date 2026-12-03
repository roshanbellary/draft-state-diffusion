"""Diagnostic: how many tokens upstream's bf16 nucleus filter keeps, and whether
that depends on how many rows are filtered in one call.

    python scripts/diag_bf16_nucleus.py --ckpt checkpoints/mdlm_owt_official

Takes real validation blocks, masks a fraction of each, runs the network under
bf16 autocast and applies ``upstream_samplers.nucleus_sorted`` (ReMDM's
pipeline: bf16 normalisation, sort, cumulative sum) to the masked positions in
calls of different sizes and shapes. Reports the nucleus size of the same
rows under each, next to the float64 nucleus and the element-by-element bf16
running sum. Needs a GPU (bf16 kernels differ on CPU).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsd import owt_data  # noqa: E402
from dsd.upstream_ckpt import load_upstream  # noqa: E402
from dsd.upstream_samplers import nucleus_sorted, sequential_cumsum, token_probs  # noqa: E402


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", default="data/owt")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--out", default="results/owt/diag_bf16_nucleus.json")
    a = p.parse_args(argv)
    dev = torch.device("cuda")
    model, _ = load_upstream(a.ckpt, dev)
    valid = owt_data.load_owt("valid", a.data_dir)
    x0 = torch.from_numpy(np.asarray(valid[:4]).astype(np.int64)).to(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "top_p": a.top_p, "mask_fraction": {}}
    for frac in (0.95, 0.5, 0.1):
        masked = torch.rand(x0.shape, generator=g, device=dev) < frac
        lg = model.logits(torch.where(masked, model.mask_id, x0))  # bf16
        rows = lg[masked][:2048]
        ref = rows[:8]

        def kept(pr, **kw):
            sp, _ = nucleus_sorted(pr, a.top_p, **kw)
            return (sp > 0).sum(-1)

        out = {"dtype": str(lg.dtype), "rows_available": int(rows.shape[0])}
        out["float64"] = kept(token_probs(ref, model.mask_id, "exact")).tolist()
        out["bf16_sequential_sum"] = kept(token_probs(ref, model.mask_id, "remdm"), sequential=True).tolist()
        for m in (8, 64, 512, 1024, 2048):
            if m <= rows.shape[0]:
                out[f"bf16_call_of_{m}_rows"] = kept(token_probs(rows[:m], model.mask_id, "remdm"))[:8].tolist()
        out["bf16_8_rows_padded_to_upstream_shape"] = kept(token_probs(ref, model.mask_id, "remdm"),
                                                           upstream_shape=True).tolist()
        # upstream's own call: the whole (1, L, V) tensor of one sequence, masked or not
        full = lg[:1].clone()
        full[:, :, model.mask_id] += -1_000_000.0
        pr = (full - torch.logsumexp(full, dim=-1, keepdim=True)).exp()
        sp, _ = torch.sort(pr, descending=True, dim=-1)
        k3 = (torch.cumsum(sp, dim=-1) <= a.top_p)
        k3[..., 0] = True
        first = masked[0].nonzero(as_tuple=True)[0][:8]
        out["bf16_upstream_shape_1xLxV"] = k3.sum(-1)[0, first].tolist()
        out["float64_same_rows"] = kept(token_probs(lg[0, first], model.mask_id, "exact")).tolist()
        cum = torch.cumsum(sp, dim=-1)[0, first]
        out["bf16_final_cumsum_1xLxV"] = [round(float(v), 4) for v in cum[:, -1].float()]
        out["bf16_final_cumsum_rows"] = [round(float(v), 4) for v in
                                         torch.cumsum(torch.sort(token_probs(ref, model.mask_id, "remdm"),
                                                                 descending=True, dim=-1)[0], -1)[:, -1].float()]
        out["bf16_final_sequential"] = [round(float(v), 4) for v in
                                        sequential_cumsum(torch.sort(token_probs(ref, model.mask_id, "remdm"),
                                                                     descending=True, dim=-1)[0])[:, -1].float()]
        res["mask_fraction"][str(frac)] = out
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
