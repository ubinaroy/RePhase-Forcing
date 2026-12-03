"""CPU checks of RePhase Forcing (no GPU, no weights):  python -m pytest tests/test_rephase.py

1. Rotating band j of a key by exp(i omega_j delta) changes its band-j logit exactly as encoding the key delta
   frames later would, and leaves every other channel untouched.
2. The band-selection rule reproduces the selected sets of the paper (supplementary table) from the published
   Self Forcing band scores in profiling/paper_band_scores_self_forcing.csv.
3. CausalWanSelfAttention.forward applies shift = W - S + 1 - d only on rolled denoising calls (never on the
   clean pass), never modifies the KV cache, resets cleanly across consecutive videos, and rejects invalid layouts.
"""
import ast
import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_rephase():
    """Load _rope_sink_rephase from wan/modules/causal_model_DS.py without importing the model's dependencies."""
    src = (ROOT / "wan/modules/causal_model_DS.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_rope_sink_rephase")
    ns = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "causal_model_DS.py", "exec"), ns)
    return ns["_rope_sink_rephase"]


def _load_profiling():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("run_profiling", ROOT / "run_profiling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rope_table(max_seq_len=1024, head_dim=128):
    """Same construction as wan.modules.model.rope_params / CausalWanModelDS.freqs."""
    def rope_params(n, dim, theta=10000):
        f = torch.outer(torch.arange(n), 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
        return torch.polar(torch.ones_like(f), f)
    d = head_dim
    return torch.cat([rope_params(max_seq_len, d - 4 * (d // 6)),
                      rope_params(max_seq_len, 2 * (d // 6)),
                      rope_params(max_seq_len, 2 * (d // 6))], dim=1)


def _encode_time(x, freqs, t):
    """Apply the temporal RoPE of frame position t to x [..., 128] (spatial channels left as-is)."""
    t_c = 22
    xc = torch.view_as_complex(x[..., :2 * t_c].double().reshape(*x.shape[:-1], t_c, 2).contiguous())
    xc = xc * freqs[t, :t_c]
    out = x.double().clone()
    out[..., :2 * t_c] = torch.view_as_real(xc).reshape(*x.shape[:-1], 2 * t_c)
    return out


def test_rotation_equals_position_shift():
    torch.manual_seed(0)
    rephase = _load_rephase()
    freqs = _rope_table()
    q = torch.randn(4, 128, dtype=torch.float64)
    k = torch.randn(5, 128, dtype=torch.float64)
    t_q, t_k, delta = 40, 25, 11
    q_enc = _encode_time(q, freqs, t_q)
    k_enc = _encode_time(k, freqs, t_k)
    for band in range(22):
        rotated = rephase(k_enc.float()[None, :, None], freqs, delta, [band])[0, :, 0].double()
        k_closer = _encode_time(k, freqs, t_k + delta)
        # band `band` of the rotated key equals that band encoded delta frames later ...
        sl = slice(2 * band, 2 * band + 2)
        assert torch.allclose(rotated[:, sl], k_closer[:, sl], atol=1e-4)
        # ... and every other channel is unchanged
        mask = torch.ones(128, dtype=torch.bool)
        mask[sl] = False
        assert torch.allclose(rotated[:, mask], k_enc[:, mask], atol=1e-5)
        # so the band-j logit is the one of a key delta frames closer to the query
        assert torch.allclose(q_enc[:, sl] @ rotated[:, sl].T, q_enc[:, sl] @ k_closer[:, sl].T, atol=1e-3)


def test_rotation_does_not_modify_input():
    rephase = _load_rephase()
    freqs = _rope_table()
    k = torch.randn(1, 30, 2, 128).to(torch.bfloat16)
    before = k.clone()
    out = rephase(k, freqs, 11, [3, 4])
    assert torch.equal(k, before) and out.dtype == k.dtype and not torch.equal(out, k)


def test_omega_matches_rope_table():
    prof = _load_profiling()
    freqs = _rope_table()
    assert np.allclose(torch.angle(freqs[1, :22]).numpy(), prof.omega_table())


def test_paper_band_sets():
    prof = _load_profiling()
    rows = list(csv.DictReader(open(ROOT / "profiling/paper_band_scores_self_forcing.csv")))
    layouts = sorted({(int(r["S"]), int(r["W"])) for r in rows})
    expected = {(10, 15): [3], (10, 21): [3, 4], (10, 27): [4], (8, 15): [3], (8, 21): [3, 4], (8, 27): [4, 5],
                (5, 15): [3], (5, 21): [2, 4], (5, 27): [4, 5], (3, 15): [1, 3], (3, 21): [2, 4],
                (3, 27): [1, 2, 3, 4, 5], (2, 15): [1, 3], (2, 21): [2, 4], (2, 27): [1, 3, 4, 5]}
    assert set(layouts) == set(expected)
    for S, W in layouts:
        g = np.zeros(22)
        cand = []
        for r in rows:
            if (int(r["S"]), int(r["W"])) == (S, W):
                g[int(r["band"])] = float(r["g_pp"])
                if r["candidate"] == "1":
                    cand.append(int(r["band"]))
        C, J = prof.select_bands(g, S, W, tau=0.2)
        assert C == sorted(cand), (S, W, C, cand)
        assert J == expected[(S, W)], (S, W, J)
        # the main layout keeps the same set for every tau in [0.10, 0.35]
        if (S, W) == (10, 21):
            assert all(prof.select_bands(g, S, W, tau)[1] == [3, 4] for tau in np.arange(0.10, 0.351, 0.01))


def test_position_weighted_score():
    prof = _load_profiling()
    delta = np.random.default_rng(0).normal(size=(22, 10))
    w = np.arange(10)
    assert np.allclose(prof.band_scores(delta), (delta * w).sum(-1) / w.sum())
    # identical to the mean with weights 2s/(S-1)
    assert np.allclose(prof.band_scores(delta), (delta * (2 * w / 9)).mean(-1))


def _load_self_attention_ns(attention_fn):
    """Extract CausalWanSelfAttention and its RoPE helpers from causal_model_DS.py without GPU/diffusers deps."""
    import math as _math
    import torch.nn as nn

    src = (ROOT / "wan/modules/causal_model_DS.py").read_text()
    tree = ast.parse(src)
    wanted = {"_rope_time_delta_mul_", "_rope_sink_rephase", "causal_rope_apply", "CausalWanSelfAttention"}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    ns = {
        "torch": torch,
        "nn": nn,
        "math": _math,
        "attention": attention_fn,
        "WanRMSNorm": lambda dim, eps=1e-6: nn.Identity(),
        "rope_apply": None,
        "flex_attention": None,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "causal_model_DS.py", "exec"), ns)
    return ns


def test_forward_rephase_schedule_shift_and_cache_integrity():
    torch.manual_seed(0)
    captured = []

    def dummy_attention(q, k, v):
        captured.append(k.clone())
        return torch.zeros_like(q)

    ns = _load_self_attention_ns(dummy_attention)
    orig_rephase = ns["_rope_sink_rephase"]
    rephase_calls = []

    def spy_rephase(k_sink, freqs, shift_frames, pairs):
        rephase_calls.append((shift_frames, tuple(pairs)))
        return orig_rephase(k_sink, freqs, shift_frames, pairs)

    ns["_rope_sink_rephase"] = spy_rephase
    Attn = ns["CausalWanSelfAttention"]

    S, W, d, F, h, w = 10, 21, 1, 3, 2, 2
    frame_seqlen = h * w
    B, num_heads, head_dim = 2, 2, 128
    dim = num_heads * head_dim

    attn_rephase = Attn(dim, num_heads, local_attn_size=W, sink_size=S, qk_norm=False,
                        sink_rephase_pairs=[3, 4], sink_rephase_distance=d, sink_rephase_steps=(0, 1, 2, 3))
    attn_base = Attn(dim, num_heads, local_attn_size=W, sink_size=S, qk_norm=False, sink_rephase_pairs=())
    attn_base.load_state_dict(attn_rephase.state_dict())

    freqs = _rope_table()
    grid_sizes = torch.tensor([[F, h, w]] * B, dtype=torch.long)
    seq_lens = torch.tensor([F * frame_seqlen] * B, dtype=torch.long)

    def make_cache():
        return {
            "k": torch.zeros(B, W * frame_seqlen, num_heads, head_dim),
            "v": torch.zeros(B, W * frame_seqlen, num_heads, head_dim),
            "global_end_index": torch.tensor([0], dtype=torch.long),
            "local_end_index": torch.tensor([0], dtype=torch.long),
        }

    def run_video(cache_r, cache_b):
        rephase_calls.clear()
        expected_shift = W - S + 1 - d
        for chunk in range(10):
            current_start = chunk * F * frame_seqlen
            for call in range(5):  # 0..3 denoising, 4 clean pass
                x = torch.randn(B, F * frame_seqlen, dim)
                n_before = len(rephase_calls)
                captured.clear()
                attn_rephase(x, seq_lens, grid_sizes, freqs, None, kv_cache=cache_r, current_start=current_start)
                k_seen_rephase = captured[-1]
                captured.clear()
                attn_base(x, seq_lens, grid_sizes, freqs, None, kv_cache=cache_b, current_start=current_start)
                k_seen_base = captured[-1]

                # Cache must stay bit-exact identical to Deep Sink across all chunks and calls.
                assert torch.equal(cache_r["k"], cache_b["k"])
                assert torch.equal(cache_r["v"], cache_b["v"])

                rolled = (chunk + 1) * F > W  # chunks 7, 8, 9
                if rolled and call < 4:
                    assert len(rephase_calls) == n_before + 1
                    assert rephase_calls[-1] == (expected_shift, (3, 4))
                    sink_toks = S * frame_seqlen
                    expected_k_sink = orig_rephase(k_seen_base[:, :sink_toks], freqs, expected_shift, (3, 4))
                    assert torch.equal(k_seen_rephase[:, :sink_toks], expected_k_sink)
                    assert torch.equal(k_seen_rephase[:, sink_toks:], k_seen_base[:, sink_toks:])
                else:
                    assert len(rephase_calls) == n_before
                    assert torch.equal(k_seen_rephase, k_seen_base)
        assert len(rephase_calls) == 3 * 4  # 3 rolled chunks * 4 denoising calls

    cache_r, cache_b = make_cache(), make_cache()
    run_video(cache_r, cache_b)

    # Simulate pipeline reset between consecutive videos and verify identical behavior on video 2.
    for cache in (cache_r, cache_b):
        cache["global_end_index"] = torch.tensor([0], dtype=torch.long)
        cache["local_end_index"] = torch.tensor([0], dtype=torch.long)
        for key in ("sink_base_abs_start_frame", "topc_base_abs_start_frame",
                    "rephase_chunk_frame", "rephase_call"):
            cache.pop(key, None)
    run_video(cache_r, cache_b)


def test_forward_validation_guards():
    ns = _load_self_attention_ns(lambda q, k, v: torch.zeros_like(q))
    Attn = ns["CausalWanSelfAttention"]

    with pytest.raises(ValueError, match="sink_size"):
        Attn(256, 2, local_attn_size=10, sink_size=10, qk_norm=False, sink_rephase_pairs=[3, 4])
    with pytest.raises(ValueError, match="sink_rephase_distance"):
        Attn(256, 2, local_attn_size=21, sink_size=10, qk_norm=False,
             sink_rephase_pairs=[3, 4], sink_rephase_distance=0)
    attn_empty = Attn(256, 2, local_attn_size=21, sink_size=10, qk_norm=False,
                      sink_rephase_pairs=[3, 4], sink_rephase_steps=None)
    assert attn_empty.sink_rephase_steps == ()

    # W not divisible by F (= 3) must raise on first roll instead of silently overshooting.
    S, W, F, h, w = 10, 20, 3, 2, 2
    frame_seqlen = h * w
    attn_bad_w = Attn(256, 2, local_attn_size=W, sink_size=S, qk_norm=False, sink_rephase_pairs=[3, 4])
    cache = {
        "k": torch.zeros(1, W * frame_seqlen, 2, 128),
        "v": torch.zeros(1, W * frame_seqlen, 2, 128),
        "global_end_index": torch.tensor([0], dtype=torch.long),
        "local_end_index": torch.tensor([0], dtype=torch.long),
    }
    freqs = _rope_table()
    grid_sizes = torch.tensor([[F, h, w]], dtype=torch.long)
    seq_lens = torch.tensor([F * frame_seqlen], dtype=torch.long)
    x = torch.zeros(1, F * frame_seqlen, 256)
    with pytest.raises(ValueError, match="first window roll"):
        for chunk in range(7):
            attn_bad_w(x, seq_lens, grid_sizes, freqs, None, kv_cache=cache, current_start=chunk * F * frame_seqlen)


def test_profiling_summarize_max_prompts(tmp_path):
    prof = _load_profiling()
    resp_dir = tmp_path / "responses"
    resp_dir.mkdir()
    rng = np.random.default_rng(1)
    for i in range(4):
        np.save(resp_dir / f"prompt_{i:04d}.npy", rng.normal(size=(22, 10)))
    res_all = prof.summarize(tmp_path, tmp_path / "out_all", S=10, W=21, tau=0.2, max_prompts=None)
    assert res_all["num_prompts"] == 4
    res_two = prof.summarize(tmp_path, tmp_path / "out_two", S=10, W=21, tau=0.2, max_prompts=2)
    assert res_two["num_prompts"] == 2
