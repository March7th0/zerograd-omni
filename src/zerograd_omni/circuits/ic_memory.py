"""In-context KV retrieval pointer circuit (`MEM:k1=v1;...;Q:qk?` -> `<ANS>v</ANS>`)."""

from __future__ import annotations

import math

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, byte_bits, parabolic_head, pwl_inv_to_t
from zerograd_omni.engine import ANS_END, ANS_START, BOS, VOCAB_SIZE, LayerWeights, OmniWeights


def build_ic_memory_circuit() -> OmniWeights:
    """Exact 3-byte key matching + parabolic value pointer copier for `MEM:k1=v1;...;Q:qk?`."""
    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_eq = al.one()
    c_semi = al.one()
    c_qmark = al.one()
    c_ans_s = al.one()
    c_bits = al.block(8)
    c_oh = al.block(256)

    c_inv = al.one()
    c_t = al.one()
    c_t2 = al.one()
    c_tm1 = al.one()
    c_tm2 = al.one()
    c_tm3 = al.one()
    c_p1 = al.block(8)
    c_p2 = al.block(8)
    c_p3 = al.block(8)

    c_seen_ans = al.one()
    c_pos_q = al.one()
    c_pos_ans = al.one()
    c_qm1 = al.one()
    c_qm2 = al.one()
    c_qm3 = al.one()
    c_qk1 = al.block(8)
    c_qk2 = al.block(8)
    c_qk3 = al.block(8)

    c_pos_match_eq = al.one()
    c_copy_tgt = al.one()
    c_copy_semi = al.one()
    c_out_byte = al.block(256)
    c_out_ans_s = al.one()
    c_out_ans_e = al.one()
    d = al.n

    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    W_E[ord("="), c_eq] = 1.0
    W_E[ord(";"), c_semi] = 1.0
    W_E[ord("?"), c_qmark] = 1.0
    W_E[ANS_START, c_ans_s] = 1.0
    for tok in range(256):
        W_E[tok, c_bits] = byte_bits(tok)
        W_E[tok, c_oh.start + tok] = 1.0

    # Layer 0: BOS-inverse -> t, t^2, t-1, t-2, t-3 + seen_ans
    wq0 = np.zeros((2, d, 1))
    wk0 = np.zeros((2, d, 1))
    wv0 = np.zeros((2, d, 1))
    wo0 = np.zeros((2, 1, d))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    wq0[1, c_one, 0] = 1.0
    wk0[1, c_ans_s, 0] = 60.0
    wk0[1, c_bos, 0] = 20.0
    wv0[1, c_ans_s, 0] = 1.0
    wo0[1, 0, c_seen_ans] = 1.0
    m0 = MLPBuilder.create(d)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=128)
    w1_0, b1_0, w2_0, b2_0 = m0.build()
    for lag, ch_out in ((1, c_tm1), (2, c_tm2), (3, c_tm3)):
        w2_0[:, ch_out] = w2_0[:, c_t]
        b2_0[ch_out] = b2_0[c_t] - float(lag)
    l0 = LayerWeights(wq0, wk0, wv0, wo0, w1_0, b1_0, w2_0, b2_0)

    # Layer 1: parabolic lags p1, p2, p3 (8-bit codes!) + pos_q ('?') + pos_ans (ANS_START)
    wq1 = np.zeros((5, d, 8))
    wk1 = np.zeros((5, d, 8))
    wv1 = np.zeros((5, d, 8))
    wo1 = np.zeros((5, 8, d))
    s_8_2 = math.sqrt(8.0) / math.sqrt(2.0)
    for hi, (tgt, dst) in enumerate(((c_tm1, c_p1), (c_tm2, c_p2), (c_tm3, c_p3))):
        qt = np.zeros((1, d, 2))
        kt = np.zeros((1, d, 2))
        parabolic_head(qt, kt, 0, tgt, c_t, c_t2, c_one, strength=18.0)
        wq1[hi, :, :2] = qt[0] * s_8_2
        wk1[hi, :, :2] = kt[0]
        for b in range(8):
            wv1[hi, c_bits.start + b, b] = 1.0
            wo1[hi, b, dst.start + b] = 1.0
    wq1[3, c_one, 0] = 1.0 * math.sqrt(8.0)
    wk1[3, c_qmark, 0] = 60.0
    wk1[3, c_bos, 0] = 20.0
    wv1[3, c_t, 0] = 1.0
    wo1[3, 0, c_pos_q] = 1.0
    wq1[4, c_one, 0] = 1.0 * math.sqrt(8.0)
    wk1[4, c_ans_s, 0] = 60.0
    wk1[4, c_bos, 0] = 20.0
    wv1[4, c_t, 0] = 1.0
    wo1[4, 0, c_pos_ans] = 1.0
    m1 = MLPBuilder.create(d)
    m1.neuron({c_pos_q: 1.0}, -1.0, {c_qm1: 1.0})
    m1.neuron({c_pos_q: 1.0}, -2.0, {c_qm2: 1.0})
    m1.neuron({c_pos_q: 1.0}, -3.0, {c_qm3: 1.0})
    l1 = LayerWeights(wq1, wk1, wv1, wo1, *m1.build())

    # Layer 2: read query key bytes at pos_q - 1, -2, -3 -> c_qk1, c_qk2, c_qk3!
    wq2 = np.zeros((3, d, 8))
    wk2 = np.zeros((3, d, 8))
    wv2 = np.zeros((3, d, 8))
    wo2 = np.zeros((3, 8, d))
    for hi, (tgt, dst) in enumerate(((c_qm1, c_qk1), (c_qm2, c_qk2), (c_qm3, c_qk3))):
        qt = np.zeros((1, d, 2))
        kt = np.zeros((1, d, 2))
        parabolic_head(qt, kt, 0, tgt, c_t, c_t2, c_one, strength=18.0)
        wq2[hi, :, :2] = qt[0] * s_8_2
        wk2[hi, :, :2] = kt[0]
        for b in range(8):
            wv2[hi, c_bits.start + b, b] = 1.0
            wo2[hi, b, dst.start + b] = 1.0
    l2 = LayerWeights(wq2, wk2, wv2, wo2, np.zeros((d, 1)), np.zeros(1), np.zeros((1, d)), np.zeros(d))

    # Layer 3: match query key [qk3, qk2, qk1] against [p3, p2, p1] on every '=' token!
    # Exact match dot = 24, mismatch <= 22; scale = 6 -> 144 vs <= 132, plus +50*c_eq!
    dh3 = 25
    s25 = math.sqrt(float(dh3))
    wq3 = np.zeros((1, d, dh3))
    wk3 = np.zeros((1, d, dh3))
    wv3 = np.zeros((1, d, dh3))
    wo3 = np.zeros((1, dh3, d))
    for b in range(8):
        wq3[0, c_qk1.start + b, b] = 6.0 * s25
        wk3[0, c_p1.start + b, b] = 1.0
        wq3[0, c_qk2.start + b, 8 + b] = 6.0 * s25
        wk3[0, c_p2.start + b, 8 + b] = 1.0
        wq3[0, c_qk3.start + b, 16 + b] = 6.0 * s25
        wk3[0, c_p3.start + b, 16 + b] = 1.0
    wq3[0, c_one, 24] = 1.0 * s25
    wk3[0, c_eq, 24] = 50.0
    wv3[0, c_t, 0] = 1.0
    wo3[0, 0, c_pos_match_eq] = 1.0
    # Compute copy target = pos_match_eq + 1 + (t - pos_ans) in MLP3!
    m3 = MLPBuilder.create(d)
    m3.neuron({c_pos_match_eq: 1.0, c_t: 1.0, c_pos_ans: -1.0}, 1.0, {c_copy_tgt: 1.0})
    l3 = LayerWeights(wq3, wk3, wv3, wo3, *m3.build())

    # Layer 4: parabolic pointer copy head copies exact value byte + semi end flag!
    dh4 = 257  # 256 byte one-hot + 1 semi flag
    s257 = math.sqrt(float(dh4))
    wq4 = np.zeros((1, d, dh4))
    wk4 = np.zeros((1, d, dh4))
    wv4 = np.zeros((1, d, dh4))
    wo4 = np.zeros((1, dh4, d))
    qt = np.zeros((1, d, 2))
    kt = np.zeros((1, d, 2))
    parabolic_head(qt, kt, 0, c_copy_tgt, c_t, c_t2, c_one, strength=18.0)
    wq4[0, :, :2] = qt[0] * (s257 / math.sqrt(2.0))
    wk4[0, :, :2] = kt[0]
    for tok in range(256):
        wv4[0, c_oh.start + tok, tok] = 1.0
        wo4[0, tok, c_out_byte.start + tok] = 1.0
    wv4[0, c_semi, 256] = 1.0
    wo4[0, 256, c_copy_semi] = 1.0
    # Emit ANS_START at '?', ANS_END when copied byte is ';', else copied byte!
    m4 = MLPBuilder.create(d)
    m4.neuron({c_qmark: 1.0}, 0.0, {c_out_ans_s: 1.0})
    m4.neuron({c_seen_ans: 1.0, c_copy_semi: 1.0}, -1.0, {c_out_ans_e: 1.0})
    l4 = LayerWeights(wq4, wk4, wv4, wo4, *m4.build())

    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    W_U[c_out_ans_s, ANS_START] = 60.0
    W_U[c_out_ans_e, ANS_END] = 60.0
    for tok in range(256):
        W_U[c_out_byte.start + tok, tok] = 30.0
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2, l3, l4), W_U=W_U, b_U=b_U)
