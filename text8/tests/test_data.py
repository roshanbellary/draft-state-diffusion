import json
import zipfile

import numpy as np
import pytest
import torch

from text8_pipeline import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, data


def make_zip(tmp_path, text, member="text8"):
    zp = tmp_path / "text8.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr(member, text)
    return zp


def test_vocab():
    assert data.VOCAB_SIZE == 27
    assert data.VOCAB[0] == "a" and data.VOCAB[25] == "z" and data.VOCAB[26] == " "


def test_encode_decode_roundtrip():
    s = "the quick brown fox jumps over the lazy dog"
    ids = data.encode(s)
    assert ids.dtype == np.uint8 and ids.max() < 27
    assert ids[0] == 19 and ids[3] == 26  # 't', ' '
    assert data.decode(ids) == s


def test_encode_rejects_out_of_vocab():
    with pytest.raises(ValueError):
        data.encode("Hello")
    with pytest.raises(ValueError):
        data.encode("abc\n")


def test_standard_split_sizes_constants():
    assert data.SPLIT_SIZES == {"train": 90_000_000, "val": 5_000_000, "test": 5_000_000}
    assert sum(data.SPLIT_SIZES.values()) == data.TOTAL_CHARS == 100_000_000
    assert data.SEQ_LEN == 256


def test_split_is_contiguous_and_exact():
    ids = np.arange(100, dtype=np.int64)
    sp = data.split_ids(ids, {"train": 90, "val": 5, "test": 5})
    assert [len(sp[s]) for s in data.SPLITS] == [90, 5, 5]
    assert sp["train"][0] == 0 and sp["train"][-1] == 89
    assert list(sp["val"]) == [90, 91, 92, 93, 94]
    assert list(sp["test"]) == [95, 96, 97, 98, 99]


def test_split_rejects_wrong_total():
    with pytest.raises(ValueError):
        data.split_ids(np.zeros(99, dtype=np.uint8), {"train": 90, "val": 5, "test": 5})
    with pytest.raises(ValueError):  # default sizes need exactly 100M characters
        data.split_ids(np.zeros(1000, dtype=np.uint8))


def test_to_blocks_drops_tail():
    b = data.to_blocks(np.arange(10), 4)
    assert b.shape == (2, 4) and b[1, 0] == 4


def test_sha256_and_verify(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert data.sha256_file(f) == sha
    assert data.verify_sha256(f, sha) == sha
    assert data.verify_sha256(f, sha.upper()) == sha
    assert data.verify_sha256(f, None) == sha
    with pytest.raises(data.ChecksumError):
        data.verify_sha256(f, "0" * 64)


def test_prepare_checksum_mismatch_raises(tmp_path):
    zp = make_zip(tmp_path, "abc " * 25)
    with pytest.raises(data.ChecksumError):
        data.prepare_text8(tmp_path / "d", tmp_path / "m.json", zip_path=zp,
                           expected_zip_sha256="0" * 64,
                           split_sizes={"train": 90, "val": 5, "test": 5})
    assert not (tmp_path / "m.json").exists()
    assert not (tmp_path / "d" / "train.npy").exists()


def test_prepare_default_checksum_rejects_other_archive(tmp_path):
    zp = make_zip(tmp_path, "abc " * 25)
    with pytest.raises(data.ChecksumError):  # pinned upstream SHA-256 is the default
        data.prepare_text8(tmp_path / "d", tmp_path / "m.json", zip_path=zp)


def test_prepare_small_corpus(tmp_path):
    text = ("hello world " * 100)[:1000]
    zp = make_zip(tmp_path, text)
    sizes = {"train": 900, "val": 50, "test": 50}
    m = data.prepare_text8(tmp_path / "d", tmp_path / "m.json", zip_path=zp,
                           expected_zip_sha256=None, split_sizes=sizes, seq_len=16)
    assert m["source_zip_sha256"] == data.sha256_file(zp)
    assert m["raw_chars"] == 1000
    assert {s: m["splits"][s]["chars"] for s in data.SPLITS} == sizes
    assert m["splits"]["train"]["num_blocks"] == 56 and m["splits"]["train"]["dropped_tail_chars"] == 4
    assert m["splits"]["val"]["char_range"] == [900, 950]
    assert json.loads((tmp_path / "m.json").read_text()) == m
    tr = data.load_split("train", tmp_path / "d")
    te = data.load_split("test", tmp_path / "d")
    assert data.decode(tr) + data.decode(data.load_split("val", tmp_path / "d")) + data.decode(te) == text
    assert abs(sum(m["train_unigram_probs"]) - 1) < 1e-12

    ds = data.Text8Blocks("train", tmp_path / "d", seq_len=16)
    assert len(ds) == 56
    x = ds[1]
    assert x.dtype == torch.int64 and x.shape == (16,)
    assert data.decode(x) == text[16:32]
    with pytest.raises(IndexError):
        ds[56]
    ro = data.Text8Blocks("train", tmp_path / "d", seq_len=16, random_offset=True)
    assert ro[0].shape == (16,)

    dl = data.make_loader("val", 2, tmp_path / "d", seq_len=16)
    batches = list(dl)
    assert sum(len(b) for b in batches) == 3 and batches[0].shape == (2, 16)
    assert data.decode(batches[0][0]) == text[900:916]


def test_prepare_rejects_unexpected_archive(tmp_path):
    zp = make_zip(tmp_path, "abc", member="other")
    with pytest.raises(ValueError):
        data.prepare_text8(tmp_path / "d", tmp_path / "m.json", zip_path=zp, expected_zip_sha256=None)


def test_subsample_blocks():
    b = np.arange(20).reshape(10, 2)
    s = data.subsample_blocks(b, 4)
    assert len(s) == 4 and s[0, 0] == 0 and s[-1, 0] == 18
    assert data.subsample_blocks(b, 50) is b


needs_data = pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / "test.npy").exists() or not DEFAULT_MANIFEST.exists(),
    reason="real text8 not prepared (run python -m text8_pipeline.prepare_data)",
)


@needs_data
def test_real_text8_split_and_manifest():
    m = data.load_manifest()
    assert m["source_zip_sha256"] == data.TEXT8_ZIP_SHA256
    assert m["raw_sha256"] == data.TEXT8_RAW_SHA256
    assert m["raw_chars"] == 100_000_000
    expect_blocks = {"train": 351_562, "val": 19_531, "test": 19_531}
    for s in data.SPLITS:
        ids = data.load_split(s, mmap=True)
        assert len(ids) == data.SPLIT_SIZES[s] == m["splits"][s]["chars"]
        assert m["splits"][s]["num_blocks"] == expect_blocks[s]
        assert data.load_blocks(s).shape == (expect_blocks[s], 256)
    assert data.sha256_file(DEFAULT_DATA_DIR / "test.npy") == m["splits"]["test"]["npy_sha256"]
    train = data.load_split("train", mmap=True)
    assert data.decode(train[:30]) == " anarchism originated as a ter"
    assert int(np.max(data.load_split("test"))) == 26
