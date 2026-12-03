"""Sample-quality metrics for length-1024 OpenWebText samples, computed the
way the ReMDM and ProSeCo evaluation code computes them (ReMDM ``main.py`` /
``diffusion.py::compute_generative_perplexity``; ProSeCo ``main.py::_gen_eval``
/ ``eval_utils.py``; both protocols are the same):

text      ``tokenizer.batch_decode(sample)``: special tokens kept, so the
          ``<|endoftext|>`` separators are part of the text (``owt_data.decode``).
gen-PPL   the text is re-tokenized with the evaluator's tokenizer (GPT-2
          Large), truncated to 1024 tokens, and scored in one window. A target
          token counts if it is not EOS, or if it lies in the stretch from the
          first EOS up to the second (upstream's ``first_eos + token_mask``;
          in a wrapped sample that stretch starts at position 0, so in effect
          every non-EOS token after the first position is scored, with the EOS
          tokens as context). PPL = exp(total NLL / counted tokens).
entropy   unigram entropy (nats) of the 1024 model tokens of each sample,
          averaged over samples.
MAUVE     ``mauve.compute_mauve`` with its defaults (GPT-2 Large features of
          the last token, 1024-token truncation, k-means with n/10 clusters,
          scaling factor 5, seed 25) against the same number of validation
          blocks drawn at random and decoded the same way.

Differences from upstream: the evaluator runs in batches (upstream: one
sample at a time). Right-padding does not change a causal model's outputs at
real positions, and padded targets are excluded explicitly.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

_LM: dict = {}


def _evaluator(model_name: str, device):
    import transformers

    if model_name not in _LM:
        tok = transformers.AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
        _LM[model_name] = (tok, transformers.AutoModelForCausalLM.from_pretrained(model_name).to(device).eval())
    return _LM[model_name]


@torch.no_grad()
def gen_ppl(texts: list[str], device, model_name: str = "gpt2-large", batch_size: int = 16,
            max_length: int = 1024) -> dict:
    tok, lm = _evaluator(model_name, device)
    eos = tok.eos_token_id
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i: i + batch_size], return_tensors="pt", return_token_type_ids=False,
                  return_attention_mask=True, truncation=True, padding=True, max_length=max_length)
        ids, att = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        logits = lm(ids, attention_mask=att).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        first_eos = (ids == eos).cumsum(-1) == 1
        counted = (first_eos[:, 1:] | (ids != eos)[:, 1:]) & att[:, 1:].bool()
        total_nll += float((nll.double() * counted).sum())
        total_tok += int(counted.sum())
    return {"gen_ppl": math.exp(total_nll / max(total_tok, 1)), "gen_ppl_tokens": total_tok,
            "gen_ppl_model": model_name}


def sample_entropy(tokens) -> dict:
    """Mean over samples of the unigram entropy of each sample's tokens (nats)."""
    tokens = torch.as_tensor(np.asarray(tokens).astype(np.int64))
    ent = []
    for row in tokens:
        counts = torch.unique(row, return_counts=True)[1].double()
        ent.append(float(torch.special.entr(counts / counts.sum()).sum()))
    return {"entropy": float(np.mean(ent)), "entropy_sd_over_samples": float(np.std(ent))}


def mauve_features(texts: list[str], device_id: int = 0, batch_size: int = 8, max_length: int = 1024,
                   model_name: str = "gpt2-large", name: str = "") -> np.ndarray:
    import mauve  # noqa: F401  (the package's function shadows its module of the same name)

    cm = sys.modules["mauve.compute_mauve"]
    return cm.get_features_from_input(None, None, texts, model_name, max_length, device_id, name=name,
                                      batch_size=batch_size, verbose=False)


def mauve_score(p_features: np.ndarray, q_features: np.ndarray) -> dict:
    import mauve  # noqa: F401

    cm = sys.modules["mauve.compute_mauve"]
    res = cm.compute_mauve(p_features=p_features, q_features=q_features, verbose=False)
    return {"mauve": float(res.mauve), "mauve_frontier_integral": float(res.frontier_integral),
            "mauve_num_buckets": int(res.num_buckets), "mauve_p": int(len(p_features)),
            "mauve_q": int(len(q_features))}
