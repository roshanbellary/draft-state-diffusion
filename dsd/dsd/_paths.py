"""Make the sibling ``text8/`` pipeline importable.

``text8_pipeline`` is not an installed package; it lives in ``<repo>/text8``.
Importing this module puts that directory on ``sys.path`` if needed, so that
``from text8_pipeline import data`` works wherever ``dsd`` is run from.
"""

from __future__ import annotations

import importlib.util
import sys

from . import REPO_ROOT

TEXT8_ROOT = REPO_ROOT / "text8"


def ensure_text8_on_path() -> None:
    if importlib.util.find_spec("text8_pipeline") is None:
        if not (TEXT8_ROOT / "text8_pipeline").is_dir():
            raise ImportError(f"text8_pipeline not found; expected it under {TEXT8_ROOT}")
        sys.path.insert(0, str(TEXT8_ROOT))


ensure_text8_on_path()
