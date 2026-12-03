"""Download text8, verify the checksum, split, and write the manifest.

    python -m text8_pipeline.prepare_data                       # download + prepare
    python -m text8_pipeline.prepare_data --zip /path/text8.zip # offline node
"""

from __future__ import annotations

import argparse
import json

from . import DEFAULT_DATA_DIR, DEFAULT_MANIFEST
from .data import TEXT8_URL, TEXT8_ZIP_SHA256, prepare_text8


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--zip", default=None, help="use an already-downloaded text8.zip")
    p.add_argument("--url", default=TEXT8_URL)
    p.add_argument("--expected-sha256", default=TEXT8_ZIP_SHA256,
                   help="expected SHA-256 of text8.zip ('none' to record without checking)")
    args = p.parse_args(argv)
    expected = None if str(args.expected_sha256).lower() == "none" else args.expected_sha256
    manifest = prepare_text8(args.data_dir, args.manifest, args.zip, expected, url=args.url)
    summary = {k: manifest[k] for k in ("source_zip_sha256", "raw_sha256", "raw_chars")}
    summary["splits"] = {
        s: {k: v[k] for k in ("chars", "num_blocks", "unigram_entropy_bits")}
        for s, v in manifest["splits"].items()
    }
    print(json.dumps(summary, indent=2))
    print(f"manifest written to {args.manifest}")
    return manifest


if __name__ == "__main__":
    main()
