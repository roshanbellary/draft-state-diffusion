"""Regenerate the paper's figures as vector PDFs in paper/figures/.

    cd dsd && python ../paper/make_figures.py

Runs dsd/scripts/paper_figures.py and dsd/scripts/cross_modality.py unchanged (they read the
committed numbers; see their docstrings) and also writes every figure they save as a PDF.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
_save = Figure.savefig


def savefig(self, fname, *a, **k):
    _save(self, fname, *a, **k)
    p = Path(str(fname))
    if p.suffix == ".png":
        k.pop("dpi", None)
        _save(self, OUT / (p.stem + ".pdf"), *a, **k)


Figure.savefig = savefig
sys.path.insert(0, "scripts")
import paper_figures  # noqa: E402
import cross_modality  # noqa: E402

paper_figures.main(["--out", str(OUT / "_png")])
import shutil; shutil.rmtree(OUT / "_png", ignore_errors=True)
cross_modality.main(["--out", "docs/figures"])
