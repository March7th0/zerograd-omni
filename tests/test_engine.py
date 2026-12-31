"""Unit tests for the immutable pure-NumPy Transformer engine."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from zerograd_omni.engine import (
    BOS,
    MAX_PARAMS,
    VOCAB_SIZE,
    LayerWeights,
    OmniWeights,
    count_parameters,
    engine_sha256,
    forward,
    next_byte_bpb,
)


def test_zero_pytorch_installed() -> None:
    assert importlib.util.find_spec("torch") is None, "PyTorch must never be installed!"
    assert len(engine_sha256()) == 64


def test_bos_inverse_without_pe_or_layernorm() -> None:
    d = 2
    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[BOS, 0] = 1.0
    lyr = LayerWeights(
        W_q=np.zeros((1, d, 1)),
        W_k=np.zeros((1, d, 1)),
        W_v=np.array([[[1.0], [0.0]]]),
        W_o=np.array([[[0.0, 1.0]]]),
        W1=np.zeros((d, 1)),
        b1=np.zeros(1),
        W2=np.zeros((1, d)),
        b2=np.zeros(d),
    )
    W_U = np.zeros((d, VOCAB_SIZE))
    W_U[1, 0] = 1.0
    w = OmniWeights(W_E=W_E, layers=(lyr,), W_U=W_U, b_U=np.zeros(VOCAB_SIZE))
    logits = forward(w, [BOS, 65, 66, 67, 68])
    expected = [1.0, 0.5, 1.0 / 3.0, 0.25, 0.2]
    np.testing.assert_allclose(logits[:, 0], expected, atol=1e-12)
    stats = count_parameters(w)
    assert stats["total_params"] <= MAX_PARAMS
    assert stats["nonzero_params"] == 4


def test_uniform_bpb_equals_8() -> None:
    d = 2
    w = OmniWeights(
        W_E=np.zeros((VOCAB_SIZE, d)),
        layers=(),
        W_U=np.zeros((d, VOCAB_SIZE)),
        b_U=np.zeros(VOCAB_SIZE),
    )
    bpb = next_byte_bpb(w, [BOS, 65, 66, 67])
    assert abs(bpb - 8.0) < 1e-9
    with pytest.raises(ValueError):
        forward(w, [])


def test_sparse_linear_matches_dense_matmul() -> None:
    from zerograd_omni.engine import _sparse_linear

    rng = np.random.default_rng(7)
    x = rng.normal(size=(9, 17))
    w = np.zeros((17, 13), dtype=np.float64)
    w[2, 1] = 1.5
    w[5, 8] = -2.25
    w[16, 12] = 0.75
    np.testing.assert_allclose(_sparse_linear(x, w), x @ w, atol=1e-12)
    np.testing.assert_allclose(_sparse_linear(x, np.zeros((17, 13))), np.zeros((9, 13)), atol=1e-12)


def _naive_dense_forward(w: OmniWeights, token_ids: list[int]) -> np.ndarray:
    x = np.array(w.W_E[token_ids], dtype=np.float64, copy=True)
    t_len = x.shape[0]
    mask = np.triu(np.full((t_len, t_len), -np.inf, dtype=np.float64), k=1)
    for lyr in w.layers:
        acc = np.zeros_like(x)
        for h in lyr.iter_heads():
            q = x @ h.W_q
            k = x @ h.W_k
            v = x @ h.W_v
            s = (q @ k.T) / np.sqrt(h.W_q.shape[1]) + mask
            s = s - np.max(s, axis=-1, keepdims=True)
            p = np.exp(s) / np.sum(np.exp(s), axis=-1, keepdims=True)
            acc += (p @ v) @ h.W_o
        x = x + acc
        hid = np.maximum(0.0, x @ lyr.W1 + lyr.b1)
        x = x + hid @ lyr.W2 + lyr.b2
    return x @ w.W_U + w.b_U


def test_plan_and_kv_cache_match_naive_dense_reference() -> None:
    from zerograd_omni.engine import HeadWeights, generate

    rng = np.random.default_rng(42)
    d = 8
    W_E = rng.normal(scale=0.3, size=(VOCAB_SIZE, d))
    # Layer 0: mixed narrow HeadWeights (1 active QK head + 1 uniform head + 1 dead head)
    # and MLP with both active dynamic neuron (idx 0) and bias-only constant neuron (idx 2).
    h_act = HeadWeights(
        W_q=rng.normal(scale=0.4, size=(d, 2)),
        W_k=rng.normal(scale=0.4, size=(d, 2)),
        W_v=rng.normal(scale=0.4, size=(d, 3)),
        W_o=rng.normal(scale=0.4, size=(3, d)),
    )
    wq_uni = np.zeros((d, 2))
    wk_uni = np.zeros((d, 2))
    h_uni = HeadWeights(
        W_q=wq_uni,
        W_k=wk_uni,
        W_v=rng.normal(scale=0.4, size=(d, 2)),
        W_o=rng.normal(scale=0.4, size=(2, d)),
    )
    h_dead = HeadWeights(
        W_q=np.zeros((d, 1)),
        W_k=np.zeros((d, 1)),
        W_v=np.zeros((d, 1)),
        W_o=np.zeros((1, d)),
    )
    W1 = np.zeros((d, 4))
    W1[[0, 3], 0] = [0.7, -0.5]
    W1[1, 3] = 0.4  # dead in W2
    b1 = np.array([0.2, -0.5, 1.5, 0.9])  # idx 2 is bias-only active constant!
    W2 = np.zeros((4, d))
    W2[0, [1, 4]] = [0.8, -0.3]
    W2[2, [2, 6]] = [0.6, -0.4]
    b2 = rng.normal(scale=0.1, size=d)
    l0 = LayerWeights(
        W_q=np.zeros((0, d, 0)),
        W_k=np.zeros((0, d, 0)),
        W_v=np.zeros((0, d, 0)),
        W_o=np.zeros((0, 0, d)),
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        heads=(h_act, h_uni, h_dead),
    )
    W_U = rng.normal(scale=0.3, size=(d, VOCAB_SIZE))
    b_U = rng.normal(scale=0.1, size=VOCAB_SIZE)
    w = OmniWeights(W_E=W_E, layers=(l0,), W_U=W_U, b_U=b_U)

    ids = [BOS, 10, 20, 30, 40, 50]
    np.testing.assert_allclose(forward(w, ids), _naive_dense_forward(w, ids), atol=1e-11)

    naive_seq: list[int] = []
    cur = list(ids)
    for _ in range(12):
        nxt = int(np.argmax(_naive_dense_forward(w, cur)[-1]))
        naive_seq.append(nxt)
        cur.append(nxt)
    cached_seq = generate(w, ids, max_new_tokens=12, stop_tokens=())
    assert cached_seq == naive_seq


def test_kv_cache_matches_compiler_weights_prompts() -> None:
    from zerograd_omni.compiler import build_compiler_weights
    from zerograd_omni.engine import ANS_END, EOS, IMG_END, IMG_START, TOOL_CALL_END, encode_bytes, generate
    from zerograd_omni.evals import build_eval_suites

    wa, _ = build_compiler_weights()
    suites = build_eval_suites("dev")
    img, _ = suites.vision[0]
    prompts = [
        ([BOS, IMG_START, *[int(v) for v in img.flatten()], IMG_END], (EOS, ANS_END), 16),
        ([BOS, *encode_bytes(suites.arith[0][0])], (EOS, ANS_END), 32),
        ([BOS, *encode_bytes(suites.tools[0]["prompt"])], (EOS, TOOL_CALL_END, ANS_END), 40),
        ([BOS, *encode_bytes(suites.kv_mem[0][0])], (EOS, ANS_END), 12),
    ]
    for prompt, stops, max_new in prompts:
        got = generate(wa, prompt, max_new_tokens=max_new, stop_tokens=stops)
        # Reference greedy loop via forward()
        seq = list(prompt)
        ref: list[int] = []
        stop_set = set(stops)
        for _ in range(max_new):
            nxt = int(np.argmax(forward(wa, seq)[-1]))
            ref.append(nxt)
            seq.append(nxt)
            if nxt in stop_set:
                break
        assert got == ref
