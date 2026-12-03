# text8 data + evaluation pipeline (M2)

Model-agnostic: every method (MDLM, ReMDM, ProSeCo, draft-state, ...) is scored through the
same sampler interface and the same scripts. Depends only on torch, numpy, pyyaml (pytest for tests).

## Layout

```
text8/
  data_manifest.json        committed record of source checksum, split, preprocessing
  configs/evaluator.yaml    real evaluator config (12L / 768d, ~85M params)
  configs/evaluator_smoke.yaml   tiny CPU smoke config (never for results)
  text8_pipeline/
    data.py                 download, SHA-256, 90M/5M/5M split, vocab, blocks, Dataset/loader
    prepare_data.py         CLI for the above
    evaluator.py            AR transformer, score_bpc(), checkpoint load/save
    train_evaluator.py      evaluator training CLI
    metrics.py              entropy, Dist-4, repetition, bootstrap
    cost.py                 latency / peak memory / tokens-per-sec harness
    samplers.py             the sampler interface + unigram / uniform reference samplers
    evaluate.py             the single eval entry point (CLI + run_eval())
  tests/
  data/ checkpoints/ results/ .venv/     gitignored
```

## Commands (run from `text8/`)

```bash
# environment (once)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 1. data: download, verify SHA-256, split, write data/*.npy and data_manifest.json
.venv/bin/python -m text8_pipeline.prepare_data
#    offline node: copy text8.zip over, then  ... prepare_data --zip /path/to/text8.zip

# 2. frozen evaluator (GPU job; --resume continues from checkpoints/evaluator/last.pt)
.venv/bin/python -m text8_pipeline.train_evaluator --config configs/evaluator.yaml
.venv/bin/python -m text8_pipeline.train_evaluator --config configs/evaluator_smoke.yaml   # CPU smoke run

# 3. evaluation: one JSON per (model, checkpoint, NFE, eval seed)
.venv/bin/python -m text8_pipeline.evaluate --sampler unigram --nfe 16 --seed 0 \
    --evaluator-ckpt checkpoints/evaluator/best.pt --bound
.venv/bin/python -m text8_pipeline.evaluate --sampler my_pkg.adapters:make_mdlm \
    --sampler-arg ckpt=/path/model.ckpt --model mdlm --checkpoint seed0 \
    --nfe 8 16 32 64 --seed 0 --evaluator-ckpt checkpoints/evaluator/best.pt --bound
#    or score samples dumped by any framework as an (N, 256) .npy of ids:
.venv/bin/python -m text8_pipeline.evaluate --samples-file samples.npy --model mdlm \
    --checkpoint seed0 --nfe 16 --seed 0 --evaluator-ckpt checkpoints/evaluator/best.pt

# tests
.venv/bin/python -m pytest tests -q
```

Results land in `results/<model>/<checkpoint>/nfe<NFE>_seed<SEED>.json`.

## Conventions

- Token ids: `0..25 = a..z`, `26 = space`. Samples must contain only these (the eval rejects
  leftover mask ids). Blocks are non-overlapping length-256 windows inside each split.
- Sampler interface: `sample(num_samples, seq_len, nfe, seed) -> ids (num_samples, seq_len)`,
  optional `bound_bpc(tokens, seed)`, `info()`, `last_nfe`, `name`, `device`.
  Full contract in `text8_pipeline/samplers.py`.
- Defaults: 10,000 samples of length 256, 1000 bootstrap replicates over generated sequences,
  cost timed at batch size 256 (1 warmup + 5 timed batches).
- Metric definitions are in the docstring of `text8_pipeline/metrics.py`. Each result file also
  carries the same metrics computed on the same number of real test blocks (`reference`).
- A result made with a smoke evaluator or fewer than 10,000 samples says so under `warnings`.
