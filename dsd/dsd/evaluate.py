"""Run the common text8 evaluation from the ``dsd/`` directory.

    python -m dsd.evaluate --sampler dsd.adapters:make_mdlm \\
        --sampler-arg ckpt=checkpoints/mdlm_text8/best.pt --model mdlm \\
        --checkpoint seed0 --nfe 8 16 32 64 --seed 0 \\
        --evaluator-ckpt ../text8/checkpoints/evaluator/best.pt --bound

This only puts ``text8/`` on the import path and forwards every argument to
``text8_pipeline.evaluate``; it adds no behaviour. Results go where that
script puts them (``text8/results/`` unless ``--out-dir`` is given).
"""

from __future__ import annotations

from . import _paths  # noqa: F401  (puts text8/ on sys.path)

from text8_pipeline.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
