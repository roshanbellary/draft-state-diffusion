"""DNA / codon modalities (branch bio-modalities): data modules, metrics, configs and the
three-stage pipeline (MDLM -> fine-tuned arms -> evaluation) end to end on tiny synthetic data."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from dsd import bio_metrics as M
from dsd import codon_data as C
from dsd import dna_data as D

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


# --------------------------------------------------------------------------
# DNA
# --------------------------------------------------------------------------
def test_dna_encode_decode():
    ids = D.encode("ACGTacgtNnRY")
    assert ids.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 4, 4, 4]
    assert D.decode(ids[:4]) == "ACGT"


def _tiny_genome(tmp_path, seq_len=8):
    rng = np.random.default_rng(0)
    chr1 = "".join(rng.choice(list("ACGTacgt"), 64))
    chr2 = "N" * 16 + "".join(rng.choice(list("ACGT"), 16))
    fasta = tmp_path / "g.fa.gz"
    with gzip.open(fasta, "wt") as f:
        f.write(">chr1 extra\n" + "\n".join(chr1[i:i + 10] for i in range(0, 64, 10)) + "\n>chr2\n" + chr2 + "\n>chrZ\nACGT\n")
    bed = tmp_path / "s.bed"
    bed.write_text("chr1\t0\t32\ttrain\nchr1\t32\t64\tvalid\nchr2\t0\t32\ttest\nchr1\t56\t72\ttrain\nchr9\t0\t16\ttrain\n")
    return fasta, bed, chr1, chr2


def test_dna_merge_intervals():
    ivs = [("chr1", 0, 32, "train"), ("chr1", 16, 48, "train"), ("chr1", 48, 56, "train"),
           ("chr1", 60, 70, "train"), ("chr1", 10, 20, "valid"), ("chr2", 0, 8, "train")]
    assert D.merge_intervals(ivs) == [("chr1", 0, 56, "train"), ("chr1", 60, 70, "train"),
                                      ("chr1", 10, 20, "valid"), ("chr2", 0, 8, "train")]


def test_dna_missing_chromosome_is_an_error(tmp_path):
    fasta, bed, _, _ = _tiny_genome(tmp_path)
    with pytest.raises(ValueError, match="chr9"):
        D.prepare(tmp_path / "out", fasta=fasta, bed=bed, seq_len=8)


def test_dna_prepare_windows_and_split(tmp_path):
    fasta, bed, chr1, chr2 = _tiny_genome(tmp_path)
    man = D.prepare(tmp_path / "out", fasta=fasta, bed=bed, seq_len=8, strict=False)
    tr, va, te = (D.load_dna(s, tmp_path / "out", mmap=False) for s in D.SPLITS)
    # 0-32: 4 windows; 56-72 on a 64 bp chromosome: 56-64 kept, 64-72 runs past the end
    assert tr.shape == (5, 8) and va.shape == (4, 8)
    assert D.decode(tr[0]) == chr1[:8].upper() and D.decode(tr[-1]) == chr1[56:64].upper()
    assert D.decode(va[-1]) == chr1[56:64].upper()
    assert te.shape == (2, 8) and (te[:, :] != 4).all()          # chr2: the two all-N windows dropped
    s = man["splits"]
    assert s["train"]["dropped_past_chrom_end"] == 1 and s["train"]["intervals_missing_chrom"] == 1
    assert s["test"]["dropped_all_n"] == 2 and s["train"]["unique_bp"] == 64 and s["train"]["merged_intervals"] == 3
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["seq_len"] == 8


# --------------------------------------------------------------------------
# codons
# --------------------------------------------------------------------------
def test_codon_ids_and_stops():
    assert len(C.CODONS) == 64 and C.CODON_ID["AAA"] == 0 and C.CODON_ID["TTT"] == 63
    assert C.STOP_IDS == (48, 50, 56) and C.START_ID == C.CODON_ID["ATG"] == 14


@pytest.mark.parametrize("seq,bad", [("ATGAAATAA", None), ("ATGAANTAA", "non_acgt"), ("ATGAATAA", "length_not_multiple_of_3"),
                                     ("CTGAAATAA", "no_start_codon"), ("ATGAAAAAA", "no_stop_codon"),
                                     ("ATGTAAAAATGA", "internal_stop")])
def test_codon_check_cds(seq, bad):
    assert C.check_cds(seq) == bad


def _header(tid, gene, loc="chromosome:GRCh38:1:1:9:1", gb="protein_coding", tb="protein_coding", sym="G"):
    return {"transcript": tid, "location": loc, "gene": gene, "gene_biotype": gb, "transcript_biotype": tb, "gene_symbol": sym}


def test_codon_select_longest_per_gene_and_filters():
    recs = [(_header("ENST1.1", "ENSG1.3"), "ATGAAATAA"),
            (_header("ENST2.1", "ENSG1.3"), "ATGAAACCCTAA"),                         # longer isoform wins
            (_header("ENST3.1", "ENSG2.1", loc="scaffold:GRCh38:HG1_PATCH:1:9:1"), "ATGAAATAA"),
            (_header("ENST4.1", "ENSG3.1", tb="nonsense_mediated_decay"), "ATGAAATAA"),
            (_header("ENST5.1", "ENSG4.1"), "ATGAAAAAA"),
            (_header("ENST6.1", "ENSG5.1", loc="chromosome:GRCh38:MT:1:9:1"), "ATGAAATAA")]
    genes, counts = C.select_genes(recs)
    assert [g["gene"] for g in genes] == ["ENSG1"] and genes[0]["transcript"] == "ENST2"
    assert counts["dropped_mitochondrial"] == 1
    assert counts["dropped_not_primary_assembly"] == 1 and counts["dropped_not_protein_coding"] == 1
    assert counts["dropped_no_stop_codon"] == 1


def test_codon_rows_and_crop():
    row, cropped = C.to_row("ATGAAATAA", seq_len=8)
    assert not cropped and row.tolist() == [64, 14, 0, 48, 65, 66, 66, 66]
    row, cropped = C.to_row("ATG" + "AAA" * 10 + "TAA", seq_len=8)
    assert cropped and row[0] == 64 and C.EOS_ID not in row and len(row) == 8
    assert C.decode_row([64, 14, 48, 65, 66]) == ["<bos>", "ATG", "TAA", "<eos>", "<pad>"]


def test_codon_split_is_by_gene_and_balanced():
    ids = [f"ENSG{i:011d}" for i in range(20000)]
    splits = [C.gene_split(g) for g in ids]
    assert C.gene_split(ids[5]) == splits[5]                           # deterministic
    frac = {s: splits.count(s) / len(ids) for s in C.SPLITS}
    assert abs(frac["train"] - 0.9) < 0.01 and abs(frac["valid"] - 0.05) < 0.01


def test_codon_identical_cds_share_a_split():
    genes = [{"gene": f"ENSG{i:05d}", "seq": "ATGAAATAA" if i % 2 else f"ATG{'CCC' * (i % 50 + 1)}TAA"} for i in range(400)]
    assign, counts = C.split_groups(genes)
    same = [g["gene"] for g in genes if g["seq"] == "ATGAAATAA"]
    assert len({assign[g] for g in same}) == 1 and counts["identical_cds_groups"] >= 1
    assert assign[same[0]] == C.gene_split(min(same))


def test_codon_prepare_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    lines = []
    for i in range(60):
        body = "".join(rng.choice([c for c in C.CODONS if c not in C.STOP_CODONS], int(rng.integers(2, 9))))
        lines.append(f">ENST{i}.1 cds chromosome:GRCh38:1:1:9:1 gene:ENSG{i}.1 gene_biotype:protein_coding "
                     f"transcript_biotype:protein_coding gene_symbol:G{i}\nATG{body}TAG")
    fasta = tmp_path / "cds.fa"
    fasta.write_text("\n".join(lines) + "\n")
    man = C.prepare(tmp_path / "out", fasta=fasta, seq_len=16)
    total = sum(man["splits"][s]["genes"] for s in C.SPLITS)
    assert total == 60
    genes = {s: {m["gene"] for m in json.loads((tmp_path / "out" / f"{s}_meta.json").read_text())} for s in C.SPLITS}
    assert not (genes["train"] & genes["valid"]) and not (genes["train"] & genes["test"])
    tr = C.load_codon("train", tmp_path / "out", mmap=False)
    assert tr.shape[1] == 16 and (tr[:, 0] == C.BOS_ID).all()
    assert all(M.gene_checks(r)["well_formed"] for r in tr)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def test_js_divergence_bounds():
    assert M.js_divergence([1, 2, 3], [2, 4, 6]) == pytest.approx(0.0)
    assert M.js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)


def test_kmer_counts_and_segments():
    segs = M.dna_segments(np.array([0, 1, 2, 4, 3, 3, 3]))
    assert [s.tolist() for s in segs] == [[0, 1, 2], [3, 3, 3]]
    c = M.kmer_counts([segs], 3)
    assert c.sum() == 2 and c[0 * 16 + 1 * 4 + 2] == 1 and c[63] == 1
    assert M.codons_to_bases(np.array([14])).tolist() == [0, 3, 2]     # ATG


def test_gene_checks():
    good = np.array([64, 14, 0, 48, 65, 66, 66])
    assert M.gene_checks(good) == {"internal_stops": 0, "well_formed": True, "codons": 3, "tail_codons": 0}
    junk = np.array([64, 14, 0, 66, 0, 48, 50, 65])                  # stray PAD, then codons
    assert M.gene_checks(junk)["tail_codons"] == 3 and [r.tolist() for r in M.codon_runs(junk)] == [[14, 0], [0, 48, 50]]
    bad = np.array([64, 14, 48, 0, 50, 65, 66])
    assert M.gene_checks(bad)["internal_stops"] == 1 and not M.gene_checks(bad)["well_formed"]
    assert not M.gene_checks(np.array([64, 14, 0, 48, 65, 66, 0]))["well_formed"]  # codon after EOS


def test_reference_against_itself():
    rng = np.random.default_rng(0)
    rows = np.stack([C.to_row("ATG" + "".join(rng.choice(["AAA", "GCC", "CTG"], 20)) + "TGA", 32)[0] for _ in range(50)])
    ref = M.Reference(rows, "codon")
    m = M.sample_metrics(rows, ref)
    assert m["kmer_js_6"] == pytest.approx(0.0, abs=1e-12) and m["codon_usage_cosine"] == pytest.approx(1.0)
    assert m["no_internal_stop"] == 1.0 and m["well_formed"] == 1.0 and m["gc_w1"] == pytest.approx(0.0, abs=1e-9)
    dna = np.random.default_rng(1).integers(0, 4, (40, 64)).astype(np.uint8)
    md = M.sample_metrics(dna, M.Reference(dna, "dna"))
    assert md["kmer_js_3"] == pytest.approx(0.0, abs=1e-12) and md["n_frac"] == 0.0


def test_codon_metrics_see_junk_and_empty_bodies():
    rng = np.random.default_rng(0)
    ref_rows = np.stack([C.to_row("ATG" + "".join(rng.choice(["AAA", "GCC", "CTG"], 20)) + "TGA", 32)[0] for _ in range(20)])
    ref = M.Reference(ref_rows, "codon")
    empty = np.tile(np.array([64, 65] + [66] * 30), (10, 1))
    m = M.sample_metrics(empty, ref)
    assert np.isnan(m["no_internal_stop"]) and m["short_body_frac"] == 1.0 and m["well_formed"] == 0.0
    junk = ref_rows.copy()
    junk[:, 5] = 66                                                     # a stray PAD inside every gene
    mj = M.sample_metrics(junk, ref)
    assert mj["tail_codon_frac"] == 1.0 and mj["codon_usage_cosine"] > 0.99   # usage still counts the tail


def test_diversity_and_train_overlap():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 4, (50, 64)).astype(np.uint8)
    ref = M.Reference(train[:10], "dna", train_rows=train)
    copied = M.sample_metrics(train[:8], ref)
    fresh = M.sample_metrics(rng.integers(0, 4, (8, 64)).astype(np.uint8), ref)
    assert copied["train_overlap"] == 1.0 and fresh["train_overlap"] < 0.01
    same = np.tile(train[:1], (8, 1))
    d = M.diversity(same, "dna")
    assert d["unique_rows_frac"] == 1 / 8 and d["pairwise_identity"] == 1.0
    assert M.diversity(train[:8], "dna")["pairwise_identity"] < 0.5
    assert np.isnan(M.sample_metrics(train[:4], M.Reference(train[:4], "dna"))["train_overlap"])


def test_judge_content_mask():
    from dsd.bio_judge import content_mask

    x = torch.tensor([[64, 14, 48, 65, 66, 66], [64, 14, 0, 0, 0, 0]])
    assert content_mask(x, "codon").tolist() == [[True, True, True, True, False, False], [True] * 6]
    assert content_mask(x, "dna").all()


# --------------------------------------------------------------------------
# configs
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mod", ["dna", "codon"])
def test_bio_arm_configs_differ_only_in_arm_and_out_dir(mod):
    cfgs = {a: yaml.safe_load((CONFIGS / f"td_{mod}_{a}.yaml").read_text())
            for a in ("mdlm_control", "teacher_visible_rho050", "teacher_hidden_rho050")}
    strip = lambda c: {**{k: v for k, v in c.items() if k != "out_dir"}, "model": {k: v for k, v in c["model"].items() if k != "arm"}}  # noqa: E731
    base = strip(cfgs["mdlm_control"])
    assert all(strip(c) == base for c in cfgs.values())
    assert [c["model"]["arm"] for c in cfgs.values()] == ["mdlm", "visible", "hidden"]
    m = yaml.safe_load((CONFIGS / f"mdlm_{mod}.yaml").read_text())
    assert m["model"]["backbone"] == base["model"]["backbone"] and m["dataset"] == base["dataset"] == mod
    assert base["model"]["rho"] == 0.5 and base["model"]["rho_dist"] == "fixed" and base["init_from"]["path"].endswith(f"mdlm_{mod}/best.pt")


# --------------------------------------------------------------------------
# the three stages end to end on a tiny synthetic genome
# --------------------------------------------------------------------------
def test_pipeline_end_to_end(tmp_path):
    from dsd.train_mdlm import TrainConfig, train as train_mdlm
    from dsd.train_teacher_draft import TeacherDraftTrainConfig, train as train_td

    rng = np.random.default_rng(0)
    data = tmp_path / "dna"
    data.mkdir()
    for split, n in (("train", 64), ("valid", 8), ("test", 8)):
        np.save(data / f"{split}.npy", rng.integers(0, 5, (n, 32)).astype(np.uint8))
    bb = {"vocab_size": 6, "out_dim": 6, "hidden_size": 32, "cond_dim": 16, "n_blocks": 1, "n_heads": 2, "dropout": 0.0}
    common = dict(dataset="dna", data_dir=str(data), seed=0, device="cpu", amp=False, batch_size=8, max_steps=6,
                  warmup_steps=2, log_every=3, eval_every=3, save_every=3, val_blocks=8, eval_batch_size=8,
                  final_eval_blocks=8, smoke=True)
    s1 = TrainConfig.from_dict({**common, "model": {"num_classes": 5, "seq_len": 32, "backbone": bb},
                                "out_dir": str(tmp_path / "mdlm"), "select_best": True, "ema_decay": 0.9})
    rep = train_mdlm(s1)
    assert np.isfinite(rep["valid_nelbo_bpc"]) and np.isfinite(rep["test_nelbo_bpc"]) and len(rep["history"]) == 2
    finals = {}
    for arm in ("mdlm", "visible", "hidden"):
        c = TeacherDraftTrainConfig.from_dict({
            **common, "model": {"arm": arm, "draft_source": "teacher", "rho": 0.5, "rho_dist": "fixed", "mask_id": 5,
                                "seq_len": 32, "pad_id": None, "backbone": bb},
            "init_from": {"path": str(tmp_path / "mdlm" / "best.pt"), "use_ema": True},
            "out_dir": str(tmp_path / arm), "select_best": False, "ema_decay": 0.9})
        r = train_td(c)
        assert np.isfinite(r["valid_nelbo_bpc"]) and np.isfinite(r["test_nelbo_bpc"])
        finals[arm] = tmp_path / arm / "final.pt"
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_bio

    ref = M.Reference(np.load(data / "test.npy"), "dna")
    for path, want in ((finals["visible"], "draft"), (finals["hidden"], "draft"), (finals["mdlm"], "mdlm"),
                       (tmp_path / "mdlm" / "best.pt", "mdlm")):
        model, kind, _ = eval_bio.load_model(str(path), torch.device("cpu"))
        assert kind == want
        for eta in (0.0, 0.1):
            rows, nfe, _ = eval_bio.run_cell(model, kind, 4, eta, 0, 6, 3, 32, torch.device("cpu"), False, 8)
            assert rows.shape == (6, 32) and (rows < 5).all() and nfe <= 5
            assert np.isfinite(M.sample_metrics(rows, ref)["kmer_js_3"])
    # the judge and the full evaluation script (resumable JSON, reference, data baseline)
    from dsd.bio_judge import train as train_judge

    rep = train_judge("dna", tmp_path / "judge", data_dir=str(data), n_layer=1, n_head=2, d_model=32, batch=4,
                      steps=4, warmup=1, eval_every=2, val_rows=8, device="cpu")
    assert np.isfinite(rep["test_bits_all"])
    out = tmp_path / "res" / "visible.json"
    args = ["--modality", "dna", "--ckpt", str(finals["visible"]), "--judge", str(tmp_path / "judge" / "best.pt"),
            "--out", str(out), "--data-dir", str(data), "--T", "4", "--etas", "0", "0.1", "--seeds", "0", "1",
            "--num-samples", "4", "--batch", "2", "--ref-rows", "8", "--train-rows", "16", "--no-amp"]
    eval_bio.main(args)
    res = json.loads(out.read_text())
    assert len(res["cells"]) == 4 and res["data_baseline"]["rows"] == 4 and "judge_seq_bits" in res["cells"][0]
    # random A/C/G/T/N rows of 32 have no N-free 32-mer: the overlap set is empty, the share undefined
    assert res["reference"]["train_set_kgrams"] == 0 and "train_overlap" in res["data_baseline"]
    eval_bio.main(args)                                                 # resume: nothing recomputed
    assert len(json.loads(out.read_text())["cells"]) == 4
