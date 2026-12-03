"""Common text8 data + evaluation pipeline (milestone M2).

Model-agnostic: every method plugs in through the sampler interface in
``text8_pipeline.samplers`` and is scored by ``text8_pipeline.evaluate``.
"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent  # the top-level ``text8/`` directory
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MANIFEST = PROJECT_ROOT / "data_manifest.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

__all__ = [
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "DEFAULT_DATA_DIR",
    "DEFAULT_MANIFEST",
    "DEFAULT_RESULTS_DIR",
]
