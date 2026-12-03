"""Draft-State Diffusion model code.

    dit.py          DiT backbone (ported from MDLM, Apache-2.0)
    ema.py          parameter EMA (ported from MDLM, Apache-2.0)
    noise.py        log-linear noise schedule
    mdlm.py         MDLM: forward process, SUBS, NELBO, ancestral sampler, checkpoints
    train_mdlm.py   training CLI
    adapters.py     sampler factories for ``text8_pipeline.evaluate``
    evaluate.py     thin wrapper around ``text8_pipeline.evaluate``

The data pipeline and the evaluation harness live in the sibling ``text8/``
directory and are imported, not copied (see ``_paths.py``).
"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent  # the top-level ``dsd/`` directory
REPO_ROOT = PROJECT_ROOT.parent

__all__ = ["PACKAGE_ROOT", "PROJECT_ROOT", "REPO_ROOT"]
