"""Pure structural byte-LM + multi-lag in-context induction heads (zero corpus statistics!)."""

from __future__ import annotations

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, byte_bits, parabolic_head, pwl_inv_to_t
from zerograd_omni.engine import BOS, VOCAB_SIZE, LayerWeights, OmniWeights


def build_byte_lm_circuit(
    *, boost1: float = 3.5, boost2: float = 6.5, printable_bias: float = 0.0
) -> OmniWeights:
    """Zero-training byte-level LM: structural ASCII prior + exact 1-gram & 2-gram induction heads."""
    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_bits = al.block(8)
    c_inv = al.one()
    c_t = al.one()
    c_t2 = al.one()
    c_tm1 = al.one()
    c_tm2 = al.one()
    c_p1 = al.block(8)
    c_p2 = al.block(8)
    # Use compact 256-dim? Note: induction head writes directly to 256-dim vote slice
    c_oh = al.block(256)
    d = al.n

    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    for tok in range(256):
        W_E[tok, c_bits] = byte_bits(tok)
        W_E[tok, c_oh.start + tok] = 1.0

    # Layer 0: BOS-inverse -> t, t^2 -> t-1, t-2
    wq0 = np.zeros((1, d, 1))
    wk0 = np.zeros((1, d, 1))
    wv0 = np.zeros((1, d, 1))
    wo0 = np.zeros((1, 1, d))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    m0 = MLPBuilder.create(d)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=256)
    # Note: c_tm1, c_tm2 computed in L1 MLP? Better: linear pass right here? In L0, c_t is written by MLP0,
    # so c_t-1 is computed as (c_t - 1) inside L1 MLP -> parabolic lag heads live in L2!
    # Write delta_t to c_tm1 and c_tm2 directly in MLP0 with bias -1 and -2.
    # Just write the SAME delta_t to c_tm1 and c_tm2 with bias -1 and -2!
    w1_0, b1_0, w2_0, b2_0 = m0.build()
    w2_0[:, c_tm1] = w2_0[:, c_t]
    b2_0[c_tm1] = b2_0[c_t] - 1.0
    w2_0[:, c_tm2] = w2_0[:, c_t]
    b2_0[c_tm2] = b2_0[c_t] - 2.0
    l0 = LayerWeights(wq0, wk0, wv0, wo0, w1_0, b1_0, w2_0, b2_0)

    # Layer 1: exact parabolic lag-1 and lag-2 heads copying 8-bit previous token codes!
    wq1 = np.zeros((2, d, 2))
    wk1 = np.zeros((2, d, 2))
    wv1 = np.zeros((2, d, 8))
    wo1 = np.zeros((2, 8, d))
    # Pad Q/K to d_head=8
    wq1 = np.zeros((2, d, 8))
    wk1 = np.zeros((2, d, 8))
    q_tmp = np.zeros((2, d, 2))
    k_tmp = np.zeros((2, d, 2))
    parabolic_head(q_tmp, k_tmp, 0, c_tm1, c_t, c_t2, c_one, strength=20.0)
    parabolic_head(q_tmp, k_tmp, 1, c_tm2, c_t, c_t2, c_one, strength=20.0)
    wq1[:, :, :2] = q_tmp * 2.0  # compensate sqrt(8)/sqrt(2) = 2
    wk1[:, :, :2] = k_tmp
    for b in range(8):
        wv1[0, c_bits.start + b, b] = 1.0
        wo1[0, b, c_p1.start + b] = 1.0
        wv1[1, c_bits.start + b, b] = 1.0
        wo1[1, b, c_p2.start + b] = 1.0
    l1 = LayerWeights(wq1, wk1, wv1, wo1, np.zeros((d, 1)), np.zeros(1), np.zeros((1, d)), np.zeros(d))

    # Layer 2: exact 1-gram and 2-gram induction heads with BOS fallback (zero false match!)
    # H0 (1-gram): Q = 10*c_bits, K = 10*c_p1, BOS score = 70 (exact match=800? scaled by 1/sqrt(256)=1/16!)
    # Wait: use exact d_head=256 so V passes c_oh losslessly, compensate scale sqrt(256) = 16!
    wq2 = np.zeros((2, d, 256))
    wk2 = np.zeros((2, d, 256))
    wv2 = np.zeros((2, d, 256))
    wo2 = np.zeros((2, 256, d))
    scale_q = 4.0 * 16.0  # Q*K/16 = 4.0 * dot -> exact 1-gram: 32 vs <=24, BOS=28 -> exp(4)=54x!
    # Head 0: 1-gram induction (cur matches prev1 -> copy cur!)
    for b in range(8):
        wq2[0, c_bits.start + b, b] = scale_q
        wk2[0, c_p1.start + b, b] = 1.0
    wq2[0, c_one, 8] = 7.0 * scale_q
    wk2[0, c_bos, 8] = 1.0
    # Head 1: 2-gram induction (cur==prev1 AND prev1==prev2 -> copy cur!)
    for b in range(8):
        wq2[1, c_bits.start + b, b] = scale_q
        wk2[1, c_p1.start + b, b] = 1.0
        wq2[1, c_p1.start + b, 8 + b] = scale_q
        wk2[1, c_p2.start + b, 8 + b] = 1.0
    wq2[1, c_one, 16] = 15.0 * scale_q
    wk2[1, c_bos, 16] = 1.0
    # Values: exact byte one-hot (BOS maps to 0!)
    for tok in range(256):
        wv2[0, c_oh.start + tok, tok] = boost1
        wo2[0, tok, c_oh.start + tok] = 1.0
        wv2[1, c_oh.start + tok, tok] = boost2
        wo2[1, tok, c_oh.start + tok] = 1.0
    # Note: W_o writes into c_oh (adding boost1/boost2 to induction byte votes while current token
    # already sits in c_oh with value 1.0 — wait! Subtract self-token bias via W_U or clean separate slice?)
    # Easy fix: give b_U pure structural ASCII prior AND subtract self-copy or just read from c_oh with
    # slight self-boost? Better: write W_o to c_bits? No, W_U only reads c_oh so add c_ind_out?
    # Let's keep W_E[tok, c_oh] = 0 for self-copy by adding a separate 256-dim? Wait: checking total params,
    # 550^2 * 3 layers is still < 2M! Better yet: subtract 0 or use `boost` on separate `c_out`.
    # Clean separate c_vote (256 dims) keeps self-token strictly 0.
    # chars — let's use a clean separate `c_vote` (256 dims) so self-token stays strictly 0!
    del c_oh, wq2, wk2, wv2, wo2, l0, l1
    # Clean rebuild with dedicated c_vote (zero self-copy bias!)
    al2 = Alloc()
    c_one = al2.one()
    c_bos = al2.one()
    c_bits = al2.block(8)
    c_inv = al2.one()
    c_t = al2.one()
    c_t2 = al2.one()
    c_tm1 = al2.one()
    c_tm2 = al2.one()
    c_p1 = al2.block(8)
    c_p2 = al2.block(8)
    c_oh = al2.block(256)
    c_vote = al2.block(256)
    d2 = al2.n

    W_E = np.zeros((VOCAB_SIZE, d2), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    for tok in range(256):
        W_E[tok, c_bits] = byte_bits(tok)
        W_E[tok, c_oh.start + tok] = 1.0

    wq0 = np.zeros((1, d2, 1))
    wk0 = np.zeros((1, d2, 1))
    wv0 = np.zeros((1, d2, 1))
    wo0 = np.zeros((1, 1, d2))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    m0 = MLPBuilder.create(d2)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=256)
    w1_0, b1_0, w2_0, b2_0 = m0.build()
    w2_0[:, c_tm1] = w2_0[:, c_t]
    b2_0[c_tm1] = b2_0[c_t] - 1.0
    w2_0[:, c_tm2] = w2_0[:, c_t]
    b2_0[c_tm2] = b2_0[c_t] - 2.0
    l0 = LayerWeights(wq0, wk0, wv0, wo0, w1_0, b1_0, w2_0, b2_0)

    wq1 = np.zeros((2, d2, 8))
    wk1 = np.zeros((2, d2, 8))
    wv1 = np.zeros((2, d2, 8))
    wo1 = np.zeros((2, 8, d2))
    q_tmp = np.zeros((2, d2, 2))
    k_tmp = np.zeros((2, d2, 2))
    parabolic_head(q_tmp, k_tmp, 0, c_tm1, c_t, c_t2, c_one, strength=20.0)
    parabolic_head(q_tmp, k_tmp, 1, c_tm2, c_t, c_t2, c_one, strength=20.0)
    wq1[:, :, :2] = q_tmp * 2.0
    wk1[:, :, :2] = k_tmp
    for b in range(8):
        wv1[0, c_bits.start + b, b] = 1.0
        wo1[0, b, c_p1.start + b] = 1.0
        wv1[1, c_bits.start + b, b] = 1.0
        wo1[1, b, c_p2.start + b] = 1.0
    l1 = LayerWeights(wq1, wk1, wv1, wo1, np.zeros((d2, 1)), np.zeros(1), np.zeros((1, d2)), np.zeros(d2))

    # Layer 2: 1-gram & 2-gram induction heads write ONLY to c_vote (256 dims)!
    wq2 = np.zeros((2, d2, 256))
    wk2 = np.zeros((2, d2, 256))
    wv2 = np.zeros((2, d2, 256))
    wo2 = np.zeros((2, 256, d2))
    sq = 4.0 * 16.0  # sqrt(256)=16
    for b in range(8):
        wq2[0, c_bits.start + b, b] = sq
        wk2[0, c_p1.start + b, b] = 1.0
        wq2[1, c_bits.start + b, b] = sq
        wk2[1, c_p1.start + b, b] = 1.0
        wq2[1, c_p1.start + b, 8 + b] = sq
        wk2[1, c_p2.start + b, 8 + b] = 1.0
    wq2[0, c_one, 8] = 7.0 * sq
    wk2[0, c_bos, 8] = 1.0
    wq2[1, c_one, 16] = 15.0 * sq
    wk2[1, c_bos, 16] = 1.0
    for tok in range(256):
        wv2[0, c_oh.start + tok, tok] = boost1
        wo2[0, tok, c_vote.start + tok] = 1.0
        wv2[1, c_oh.start + tok, tok] = boost2
        wo2[1, tok, c_vote.start + tok] = 1.0
    l2 = LayerWeights(wq2, wk2, wv2, wo2, np.zeros((d2, 1)), np.zeros(1), np.zeros((1, d2)), np.zeros(d2))

    W_U = np.zeros((d2, VOCAB_SIZE), dtype=np.float64)
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    for tok in range(256):
        W_U[c_vote.start + tok, tok] = 1.0
        # Pure structural ASCII prior (NO corpus word/letter frequencies!)
        b_U[tok] = printable_bias if (0x20 <= tok <= 0x7E or tok == 0x0A) else -6.0
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2), W_U=W_U, b_U=b_U)
