import math

import pytest
import torch
import torch.nn.functional as F

from dsd.dit import (DDiTBlock, DiT, DiTConfig, Rotary, TimestepEmbedder, apply_rotary,
                     load_upstream_ema_shadow, map_upstream_state_dict)


def randomize_zero_init(model, seed=0):
    """The adaLN layers and output heads start at zero (blocks are the
    identity, logits are 0). Give them values so tests see a non-trivial map."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "adaLN_modulation" in n or ".linear." in n:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
    return model


def tiny(**kw):
    torch.manual_seed(0)
    return randomize_zero_init(DiT(DiTConfig.tiny(**kw))).eval()


def inputs(B=3, L=16, vocab=28, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (B, L), generator=g), torch.rand(B, generator=g)


# ---- shapes and determinism ------------------------------------------------
def test_output_shapes():
    x, c = inputs()
    assert tiny(out_dim=27)(x, c).shape == (3, 16, 27)
    assert tiny()(x, c).shape == (3, 16, 28)  # out_dim=None -> vocab_size, as upstream
    assert tiny()(x[:, :5], c).shape == (3, 5, 28)  # any length


def test_deterministic_construction_and_forward():
    x, c = inputs()
    a, b = tiny(), tiny()
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb and torch.equal(pa, pb)
    ya = a(x, c)
    assert torch.equal(ya, a(x, c)) and torch.equal(ya, b(x, c))
    assert torch.isfinite(ya).all()


def test_fresh_model_outputs_zero_logits():
    torch.manual_seed(0)
    x, c = inputs()
    assert DiT(DiTConfig.tiny())(x, c).abs().max() == 0  # zero-initialised head


def test_batch_elements_are_independent():
    x, c = inputs(B=4)
    m = tiny()
    assert torch.allclose(m(x, c)[1:3], m(x[1:3], c[1:3]), atol=1e-5)


def test_depends_on_cond_tokens_and_position():
    m = tiny()
    x, c = inputs()
    y = m(x, c)
    assert not torch.allclose(y, m(x, c + 0.5), atol=1e-4)  # scalar conditioning is used
    x2 = x.clone()
    x2[:, 3] = (x2[:, 3] + 1) % 28
    d = (m(x2, c) - y).abs().amax(dim=-1)  # (B, L)
    assert (d[:, [0, 10, 15]] > 1e-6).all()  # bidirectional: every position sees position 3
    # rotary makes the model order-sensitive: reversing the input is not the
    # same as reversing the output
    assert not torch.allclose(m(x.flip(1), c).flip(1), y, atol=1e-4)


def test_dropout_only_in_train_mode():
    torch.manual_seed(0)
    m = randomize_zero_init(DiT(DiTConfig.tiny(dropout=0.5)))
    x, c = inputs()
    m.train()
    assert not torch.equal(m(x, c), m(x, c))
    m.eval()
    assert torch.equal(m(x, c), m(x, c))


def test_config_validation():
    with pytest.raises(ValueError):
        DiTConfig(hidden_size=100, n_heads=12)
    with pytest.raises(ValueError):
        DiTConfig(hidden_size=12, n_heads=4)  # odd head dimension
    with pytest.raises(ValueError):
        DiTConfig.tiny(extra_heads={"main": 3})
    with pytest.raises(ValueError):
        tiny()(torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 1))


# ---- hooks for the later method ---------------------------------------------
def test_extra_embedding_input():
    m = tiny()
    x, c = inputs()
    y = m(x, c)
    assert torch.equal(m(x, c, extra_emb=torch.zeros(3, 16, 64)), y)
    status = torch.nn.Embedding(3, 64)
    s = torch.randint(0, 3, (3, 16))
    assert not torch.allclose(m(x, c, extra_emb=status(s)), y, atol=1e-4)


def test_extra_heads_share_one_trunk():
    m = tiny(out_dim=27, extra_heads={"review": 27, "aux": 5})
    x, c = inputs()
    out = m(x, c, heads=["main", "review", "aux"])
    assert set(out) == {"main", "review", "aux"}
    assert out["review"].shape == (3, 16, 27) and out["aux"].shape == (3, 16, 5)
    assert torch.equal(out["main"], m(x, c))
    assert not torch.allclose(out["main"], out["review"])
    # the extra heads come after every upstream-named parameter
    names = [n for n, _ in m.named_parameters()]
    first_extra = min(i for i, n in enumerate(names) if n.startswith("extra_heads."))
    assert all(n.startswith("extra_heads.") for n in names[first_extra:])


# ---- numerical checks against the upstream formulas, re-derived here ---------
def test_timestep_embedding_formula():
    t = torch.tensor([0.0, 0.3, 2.5])
    emb = TimestepEmbedder.timestep_embedding(t, 256)
    assert emb.shape == (3, 256)
    for i in (0, 1, 77, 127):
        f = 10000 ** (-i / 128)
        assert torch.allclose(emb[:, i], torch.cos(t * f), atol=1e-6)
        assert torch.allclose(emb[:, 128 + i], torch.sin(t * f), atol=1e-6)


def test_rotary_is_a_per_pair_rotation_by_position():
    d, L = 8, 6
    cos, sin = Rotary(d)(L)
    x = torch.randn(L, d, generator=torch.Generator().manual_seed(0))
    y = apply_rotary(x, cos, sin)
    # dimension m is paired with m + d/2 and rotated by angle pos * base^(-2m/d)
    for pos in range(L):
        for m in range(d // 2):
            ang = pos * 10000 ** (-2 * m / d)
            a, b = x[pos, m].item(), x[pos, m + d // 2].item()
            assert y[pos, m].item() == pytest.approx(a * math.cos(ang) - b * math.sin(ang), abs=1e-5)
            assert y[pos, m + d // 2].item() == pytest.approx(b * math.cos(ang) + a * math.sin(ang), abs=1e-5)
    # so q_i . k_j depends only on i - j
    q, k = torch.randn(d), torch.randn(d)
    dots = apply_rotary(q.expand(L, d), cos, sin) @ apply_rotary(k.expand(L, d), cos, sin).T
    assert torch.allclose(dots[:-1, :-1], dots[1:, 1:], atol=1e-5)


def test_block_matches_explicit_attention():
    """Re-derive the upstream DDiTBlock with a hand-written softmax attention."""
    torch.manual_seed(0)
    dim, H, cond, B, L = 16, 2, 8, 2, 5
    blk = randomize_zero_init(DDiTBlock(dim, H, cond, dropout=0.0)).eval()
    x, c = torch.randn(B, L, dim), torch.randn(B, cond)
    cos, sin = Rotary(dim // H)(L)

    def ln(v, w):
        v = (v - v.mean(-1, keepdim=True)) / torch.sqrt(v.var(-1, unbiased=False, keepdim=True) + 1e-5)
        return v * w

    mod = c @ blk.adaLN_modulation.weight.T + blk.adaLN_modulation.bias
    sh1, sc1, g1, sh2, sc2, g2 = mod[:, None].chunk(6, dim=2)
    h = ln(x, blk.norm1.weight) * (1 + sc1) + sh1
    qkv = (h @ blk.attn_qkv.weight.T).reshape(B, L, 3, H, dim // H)
    out = torch.zeros(B, L, H, dim // H)
    for b in range(B):
        for hd in range(H):
            q = apply_rotary(qkv[b, :, 0, hd], cos, sin)
            k = apply_rotary(qkv[b, :, 1, hd], cos, sin)
            v = qkv[b, :, 2, hd]  # v is not rotated
            att = torch.softmax(q @ k.T / math.sqrt(dim // H), dim=-1)
            out[b, :, hd] = att @ v
    y = x + g1 * (out.reshape(B, L, dim) @ blk.attn_out.weight.T)
    h = ln(y, blk.norm2.weight) * (1 + sc2) + sh2
    h = F.gelu(h @ blk.mlp[0].weight.T + blk.mlp[0].bias, approximate="tanh")
    y = y + g2 * (h @ blk.mlp[2].weight.T + blk.mlp[2].bias)
    assert torch.allclose(blk(x, (cos, sin), c), y, atol=1e-5)


def test_cpu_bf16_autocast_runs_and_stays_close():
    m = tiny(out_dim=27)
    x, c = inputs()
    ref = m(x, c)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = m(x, c)
    assert torch.isfinite(y.float()).all()
    assert (y.float() - ref).abs().max() < 0.1 * ref.abs().max()


# ---- parameter count and the upstream state-dict layout ----------------------
def expected_params(V, out, d, cond, n):
    embed = V * d
    sigma_map = (256 * cond + cond) + (cond * cond + cond)
    block = (d + 3 * d * d + d * d + d  # norm1, qkv, attn_out, norm2
             + (4 * d * d + 4 * d) + (4 * d * d + d)  # mlp
             + (cond * 6 * d + 6 * d))  # adaLN
    final = d + (d * out + out) + (cond * 2 * d + 2 * d)
    return embed + sigma_map + n * block + final


def test_parameter_counts():
    small = DiT(DiTConfig.small(vocab_size=28, out_dim=27))
    assert small.num_params() == expected_params(28, 27, 768, 128, 12) == 92_422_939
    # upstream's OpenWebText model (GPT-2 vocabulary + mask), the "~170M" model
    assert expected_params(50258, 50258, 768, 128, 12) == 169_627_218


# Names of the parameters/buffers of upstream's DIT (models/dit.py), written
# out by hand from the upstream class definitions for a one-block model.
UPSTREAM_KEYS_ONE_BLOCK = [
    "vocab_embed.embedding",
    "sigma_map.mlp.0.weight", "sigma_map.mlp.0.bias", "sigma_map.mlp.2.weight", "sigma_map.mlp.2.bias",
    "rotary_emb.inv_freq",
    "blocks.0.norm1.weight", "blocks.0.attn_qkv.weight", "blocks.0.attn_out.weight",
    "blocks.0.norm2.weight",
    "blocks.0.mlp.0.weight", "blocks.0.mlp.0.bias", "blocks.0.mlp.2.weight", "blocks.0.mlp.2.bias",
    "blocks.0.adaLN_modulation.weight", "blocks.0.adaLN_modulation.bias",
    "output_layer.norm_final.weight", "output_layer.linear.weight", "output_layer.linear.bias",
    "output_layer.adaLN_modulation.weight", "output_layer.adaLN_modulation.bias",
]


def test_state_dict_layout_matches_upstream():
    m = DiT(DiTConfig.tiny(n_blocks=1))
    assert list(m.state_dict().keys()) == UPSTREAM_KEYS_ONE_BLOCK
    sd = m.state_dict()
    assert sd["vocab_embed.embedding"].shape == (28, 64)
    assert sd["blocks.0.attn_qkv.weight"].shape == (192, 64)
    assert sd["blocks.0.adaLN_modulation.weight"].shape == (384, 32)
    assert sd["output_layer.linear.weight"].shape == (28, 64)


def test_upstream_state_dict_mapping_round_trip():
    src = tiny(n_blocks=1)
    # a Lightning-style checkpoint: backbone.* plus unrelated entries
    lightning_sd = {f"backbone.{k}": v.clone() for k, v in src.state_dict().items()}
    lightning_sd["noise.something"] = torch.zeros(1)
    dst = DiT(DiTConfig.tiny(n_blocks=1))
    dst.load_state_dict(map_upstream_state_dict(lightning_sd), strict=True)
    x, c = inputs()
    assert torch.equal(dst.eval()(x, c), src(x, c))
    with pytest.raises(KeyError):
        map_upstream_state_dict({"other.w": torch.zeros(1)})

    # upstream's EMA is a positional list in backbone.parameters() order
    shadow = [p.detach().clone() for p in src.parameters()]
    dst2 = DiT(DiTConfig.tiny(n_blocks=1, extra_heads={"review": 27}))
    load_upstream_ema_shadow(dst2, shadow)
    assert torch.equal(dst2.eval()(x, c), src(x, c))
    with pytest.raises(ValueError):
        load_upstream_ema_shadow(dst2, shadow[:-1])


def test_gradients_are_reproducible_across_repeats():
    """Regression: upstream's ``embedding[x]`` lookup accumulates its gradient
    in a thread-dependent order; F.embedding does not."""
    assert torch.get_num_threads() > 1
    m = tiny()
    x, c = inputs(B=32, L=32)

    def grads():
        m.zero_grad()
        m(x, c).square().mean().backward()
        return [p.grad.clone() for p in m.parameters()]

    ref = grads()
    for _ in range(10):
        assert all(torch.equal(a, b) for a, b in zip(grads(), ref))
