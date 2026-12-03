"""Copy process on the teacher-draft model (draft_source: copy), the path used
to fine-tune from the released MDLM OpenWebText checkpoint."""
import pytest
import torch
import torch.nn.functional as F

from dsd.dit import DiTConfig
from dsd.draft_samplers import DraftSpec, sample_draft
from dsd.draft_state import DRAFT, FINAL, MASK, copy_token_loss
from dsd.teacher_draft import TeacherDraft, TeacherDraftConfig


def tiny(mask_id=11, W=12, g=0.5, chunk=4096, arm="visible"):
    torch.manual_seed(0)
    bb = DiTConfig(vocab_size=W, out_dim=None, hidden_size=32, cond_dim=16, n_blocks=1, n_heads=2, dropout=0.0)
    cfg = TeacherDraftConfig(backbone=bb, mask_id=mask_id, arm=arm, draft_source="copy", renoise_rate=g,
                             seq_len=16, loss_chunk=chunk)
    m = TeacherDraft(cfg)
    with torch.no_grad():  # move the new parameters off their step-0 values
        if hasattr(m, "gate"):
            m.gate.fill_(0.7)
            m.status.normal_(0, 0.1)
        m.copy_logit.fill_(1.3)
    return m


def data(m, B=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    return m.random_tokens((B, m.cfg.seq_len), g)


@pytest.mark.parametrize("mask_id,g", [(11, 0.0), (11, 0.5), (4, 2.0)])
def test_chunked_loss_matches_dense_reference(mask_id, g):
    m = tiny(mask_id=mask_id, g=g, chunk=7)
    x0 = data(m)
    t = torch.tensor([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    out = m.nll(x0, None, torch.Generator().manual_seed(5), t=t)
    # rebuild the same draw and score it densely in float64
    gen = torch.Generator().manual_seed(5)
    stage = m.q_stage(x0.shape, t, gen)
    d = m.copy_values(x0, t, gen)
    logits = m.logits(m.compose(x0, d, stage), stage, t)  # copy logit added at drafts
    sel = stage != FINAL
    lp = F.log_softmax(m.token_logits(logits[sel].double()), -1)
    ref = copy_token_loss(lp, m.token_columns(x0[sel]), m.token_columns(d[sel]), stage[sel] == MASK,
                          t[:, None].expand_as(x0)[sel].double(), g)
    got = (out["mask_term"] + out["draft_term"])[sel].double()
    assert torch.allclose(got, ref, rtol=2e-4, atol=1e-5)
    assert (out["mask_term"][stage != MASK] == 0).all() and (out["draft_term"][stage != DRAFT] == 0).all()


def test_chunk_size_does_not_change_loss_or_grads():
    res = []
    for chunk in (5, 100000):
        m = tiny(chunk=chunk)
        x0 = data(m)
        loss, info = m.loss(x0, None, torch.Generator().manual_seed(3))
        loss.backward()
        res.append((loss.detach(), [p.grad.clone() for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(res[0][0], res[1][0], rtol=1e-6)
    for a, b in zip(res[0][1], res[1][1]):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)


def test_g0_copy_draft_term_small_when_copying():
    """g = 0: a draft shows x, so with a large copy logit the draft term ~ 0."""
    m = tiny(g=0.0)
    with torch.no_grad():
        m.copy_logit.fill_(30.0)
    out = m.nll(data(m), None, torch.Generator().manual_seed(2), t=torch.full((6,), 0.5))
    assert out["draft_term"].abs().max() < 1e-4


@pytest.mark.parametrize("g", [0.0, 1.0])
def test_copy_sampler_finishes(g):
    m = tiny(g=g).eval()
    toks, st = sample_draft(m, DraftSpec(steps=8, nucleus_p=0.9, precision="exact"), 4, 16,
                            torch.Generator().manual_seed(0), amp=False)
    assert toks.shape == (4, 16) and (toks != m.mask_id).all() and (toks < m.cfg.out_width).all()
    assert (st["nfe"] <= 9).all()
    if g == 0:
        assert st["changed"].sum() <= st["final_call_reviews"].sum()  # redraws only at the argmax call


# ---- self re-noise (renoise_source: self) ---------------------------------
def tiny_self(g=1.0, chunk=4096):
    m = tiny(g=g, chunk=chunk)
    m.cfg.renoise_source = "self"
    return m


def test_self_values_rate_and_source():
    """Noisy drafts appear at rate 1 - c(t) and come from the model's proposal."""
    from dsd.draft_state import _one_minus_clean
    m = tiny_self(g=3.0)
    x0 = data(m, B=64)
    t = torch.full((64,), 0.6)
    stage = m.q_stage(x0.shape, t, torch.Generator().manual_seed(0))
    d = m.self_values(x0, stage, t, torch.Generator().manual_seed(1))
    assert (d[stage != DRAFT] == x0[stage != DRAFT]).all()
    assert (d != m.mask_id).all()
    omc = float(_one_minus_clean(torch.tensor([0.6]), 3.0)[0])
    wrong = (d != x0)[stage == DRAFT].float().mean().item()
    assert 0.3 * omc < wrong <= 1.05 * omc  # a model draw can equal x0


def test_self_loss_chunk_invariant_and_grads():
    res = []
    for chunk in (5, 100000):
        m = tiny_self(chunk=chunk)
        loss, _ = m.loss(data(m), None, torch.Generator().manual_seed(3))
        loss.backward()
        res.append((loss.detach(), [p.grad.clone() for p in m.parameters() if p.grad is not None]))
    assert torch.isfinite(res[0][0])
    assert torch.allclose(res[0][0], res[1][0], rtol=1e-6)
    for a, b in zip(res[0][1], res[1][1]):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)


def test_self_sampler_finishes():
    m = tiny_self(g=1.0).eval()
    toks, st = sample_draft(m, DraftSpec(steps=8, nucleus_p=0.9, precision="exact"), 4, 16,
                            torch.Generator().manual_seed(0), amp=False)
    assert (toks != m.mask_id).all() and (st["nfe"] <= 9).all()


def test_text8_self_renoise_trains_and_samples():
    from dsd.draft_state import DraftState, DraftStateConfig, sample
    cfg = DraftStateConfig.from_dict({"num_classes": 27, "process": "copy", "renoise_rate": 1.0,
                                      "renoise_source": "self", "pad_id": None, "seq_len": 32,
                                      "backbone": {"hidden_size": 32, "cond_dim": 8, "n_blocks": 1, "n_heads": 2}})
    m = DraftState(cfg)
    x0 = torch.randint(0, 27, (4, 32))
    loss, _ = m.loss(x0, torch.Generator().manual_seed(0))
    loss.backward()
    assert torch.isfinite(loss)
    out, calls, st = sample(m.eval(), 4, 32, 8, torch.Generator().manual_seed(0))
    assert out.shape == (4, 32) and (out < 27).all() and calls == 8
