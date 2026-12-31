"""32-digit Kogge-Stone parallel-prefix carry/borrow lookahead adder & subtractor."""

from __future__ import annotations

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, add_inv_tent, parabolic_head, pwl_inv_to_t
from zerograd_omni.engine import ANS_END, ANS_START, BOS, VOCAB_SIZE, LayerWeights, OmniWeights

_MAX_D = 32


def _pad_layer(lyr: LayerWeights, new_d: int) -> LayerWeights:
    old_d = lyr.W_q.shape[1]
    nh, _, dh = lyr.W_q.shape
    dm = lyr.W1.shape[1]
    wq = np.zeros((nh, new_d, dh))
    wk = np.zeros((nh, new_d, dh))
    wv = np.zeros((nh, new_d, dh))
    wo = np.zeros((nh, dh, new_d))
    wq[:, :old_d, :] = lyr.W_q
    wk[:, :old_d, :] = lyr.W_k
    wv[:, :old_d, :] = lyr.W_v
    wo[:, :, :old_d] = lyr.W_o
    w1 = np.zeros((new_d, dm))
    w1[:old_d, :] = lyr.W1
    w2 = np.zeros((dm, new_d))
    w2[:, :old_d] = lyr.W2
    b2 = np.zeros(new_d)
    b2[:old_d] = lyr.b2
    return LayerWeights(wq, wk, wv, wo, w1, lyr.b1, w2, b2)


def build_arith_circuit() -> OmniWeights:
    """Exact 1..32-digit `ADD:<a>+<b>=` and `SUB:<a>-<b>=` (`a >= b`) via 5-step Kogge-Stone!

    Outputs: `<ANS><exact digits></ANS>` (MSB-first, automatic leading-zero skip!).
    """
    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_eq = al.one()
    c_plus = al.one()
    c_minus = al.one()
    c_is_dig = al.one()
    c_dig = al.one()
    c_ans_s = al.one()
    c_is_S = al.one()

    c_inv = al.one()
    c_t = al.one()
    c_t2 = al.one()
    c_t1 = al.one()
    c_seen_ans = al.one()
    c_is_sub = al.one()
    c_pos_op = al.one()
    c_pos_eq = al.one()
    c_pos_ans = al.one()
    c_off = al.one()

    c_tgt_a = al.block(_MAX_D)
    c_tgt_b = al.block(_MAX_D)
    c_a = al.block(_MAX_D)
    c_b = al.block(_MAX_D)
    c_g = al.block(_MAX_D)
    c_p = al.block(_MAX_D)
    c_res = al.block(_MAX_D + 1)
    c_nz = al.block(_MAX_D + 1)  # 1 iff c_res[i] >= 1
    c_has_above = al.block(_MAX_D + 1)  # 1 iff some j > i has nz[j] == 1
    c_msb = al.one()
    c_sel_i = al.one()  # msb - off
    c_out_dig = al.block(10)
    c_out_ans_s = al.one()
    c_out_ans_e = al.one()
    d = al.n

    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    W_E[ord("="), c_eq] = 1.0
    W_E[ord("+"), c_plus] = 1.0
    W_E[ord("-"), c_minus] = 1.0
    W_E[ANS_START, c_ans_s] = 1.0
    W_E[ord("S"), c_is_S] = 1.0
    for dv in range(10):
        W_E[ord("0") + dv, c_is_dig] = 1.0
        W_E[ord("0") + dv, c_dig] = float(dv)

    # Layer 0: BOS-inverse -> exact t, t^2, t==1 + seen_ans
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
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=120)
    add_inv_tent(m0, c_inv, 1, c_t1)
    l0 = LayerWeights(wq0, wk0, wv0, wo0, *m0.build())

    # Layer 1: broadcast is_sub (tok[1]=='S'), pos_op ('+' or '-'), pos_eq ('='), pos_ans (ANS_START)
    wq1 = np.zeros((4, d, 1))
    wk1 = np.zeros((4, d, 1))
    wv1 = np.zeros((4, d, 1))
    wo1 = np.zeros((4, 1, d))
    wq1[0, c_one, 0] = 1.0
    wk1[0, c_t1, 0] = 60.0
    wk1[0, c_bos, 0] = 20.0
    wv1[0, c_is_S, 0] = 1.0
    wo1[0, 0, c_is_sub] = 1.0
    wq1[1, c_one, 0] = 1.0
    wk1[1, c_plus, 0] = 60.0
    wk1[1, c_minus, 0] = 60.0
    wk1[1, c_bos, 0] = 20.0
    wv1[1, c_t, 0] = 1.0
    wo1[1, 0, c_pos_op] = 1.0
    wq1[2, c_one, 0] = 1.0
    wk1[2, c_eq, 0] = 60.0
    wk1[2, c_bos, 0] = 20.0
    wv1[2, c_t, 0] = 1.0
    wo1[2, 0, c_pos_eq] = 1.0
    wq1[3, c_one, 0] = 1.0
    wk1[3, c_ans_s, 0] = 60.0
    wk1[3, c_bos, 0] = 20.0
    wv1[3, c_t, 0] = 1.0
    wo1[3, 0, c_pos_ans] = 1.0
    m1 = MLPBuilder.create(d)
    for i in range(_MAX_D):
        m1.neuron({c_pos_op: 1.0}, -float(i + 1), {c_tgt_a.start + i: 1.0})
        m1.neuron({c_pos_eq: 1.0}, -float(i + 1), {c_tgt_b.start + i: 1.0})
    m1.neuron({c_t: 1.0, c_pos_ans: -1.0}, 0.0, {c_off: 1.0})
    l1 = LayerWeights(wq1, wk1, wv1, wo1, *m1.build())

    # Layer 2: 64 parabolic heads reading a[0..31] and b[0..31] (non-digits auto-read as 0!)
    # Note: for b_i, if j <= pos_op (e.g. b is shorter than a!), we must mask to 0!
    # We fix that cleanly by masking in `V`? No, check `target_b >= pos_op + 1` in MLP2!
    # Since `pos_op` is known in L1, we clamp `c_b[i]` to 0 if `tgt_b[i] <= pos_op` via MLP2?
    # Even simpler: when `target_b[i] == pos_op` it hits '+'/'-' (c_dig=0), and if `target_b[i] < pos_op`
    # `b_i` would read `a` digits unless we zero `c_b[i]` whenever `pos_eq - 1 - i <= pos_op`!
    nh2 = 2 * _MAX_D
    wq2 = np.zeros((nh2, d, 2))
    wk2 = np.zeros((nh2, d, 2))
    wv2 = np.zeros((nh2, d, 2))
    wo2 = np.zeros((nh2, 2, d))
    for i in range(_MAX_D):
        parabolic_head(wq2, wk2, i, c_tgt_a.start + i, c_t, c_t2, c_one, strength=18.0)
        wv2[i, c_dig, 0] = 1.0
        wo2[i, 0, c_a.start + i] = 1.0
        parabolic_head(wq2, wk2, _MAX_D + i, c_tgt_b.start + i, c_t, c_t2, c_one, strength=18.0)
        wv2[_MAX_D + i, c_dig, 0] = 1.0
        wo2[_MAX_D + i, 0, c_b.start + i] = 1.0

    # Zero out-of-range b[i] (where pos_eq - 1 - i <= pos_op) and a[i] (where pos_op - 1 - i <= 4)
    # Wait: Layer 2 MLP runs RIGHT AFTER Layer 2 Attention -> reads c_a, c_b cleanly!
    # Use a tiny dedicated Layer 2b (pure MLP) to zero out-of-bounds digits AND compute initial (g, p)!
    l2 = LayerWeights(wq2, wk2, wv2, wo2, np.zeros((d, 1)), np.zeros(1), np.zeros((1, d)), np.zeros(d))

    m2b = MLPBuilder.create(d)
    for _i in range(_MAX_D):
        # L2b/L2c zero out-of-range a[i] (pos_op <= 4+i) and b[i] (pos_eq-1-i <= pos_op).
        pass
    del m2b
    c_oob_a = slice(d, d + _MAX_D)
    c_oob_b = slice(d + _MAX_D, d + 2 * _MAX_D)
    d_old = d
    d += 2 * _MAX_D
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, :d_old] = W_E
    W_E = W_E_pad
    l0, l1, l2 = _pad_layer(l0, d), _pad_layer(l1, d), _pad_layer(l2, d)

    m2_oob = MLPBuilder.create(d)
    for i in range(_MAX_D):
        # oob_a[i] = 1 iff pos_op - 1 - i <= 4  <=>  5 + i - pos_op >= 1  <=>  5 + i - pos_op > 0
        m2_oob.neuron({c_pos_op: -1.0}, float(5 + i), {c_oob_a.start + i: 1.0})
        m2_oob.neuron({c_pos_op: -1.0}, float(4 + i), {c_oob_a.start + i: -1.0})
        # oob_b[i] = 1 iff pos_eq - 1 - i <= pos_op  <=>  pos_op + 1 + i - pos_eq >= 1
        m2_oob.neuron({c_pos_op: 1.0, c_pos_eq: -1.0}, float(1 + i), {c_oob_b.start + i: 1.0})
        m2_oob.neuron({c_pos_op: 1.0, c_pos_eq: -1.0}, float(i), {c_oob_b.start + i: -1.0})
    l2_oob = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m2_oob.build(),
    )

    m2_mask = MLPBuilder.create(d)
    for i in range(_MAX_D):
        ai, bi = c_a.start + i, c_b.start + i
        oa, ob = c_oob_a.start + i, c_oob_b.start + i
        # Subtract ai when oob==1 (ReLU(ai + 10*oob - 10) == ai for ai in 0..9).
        m2_mask.neuron({ai: 1.0, oa: 10.0}, -10.0, {ai: -1.0})
        m2_mask.neuron({bi: 1.0, ob: 10.0}, -10.0, {bi: -1.0})
    l2_mask = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m2_mask.build(),
    )

    # Layer 3: Initialize exact Kogge-Stone (g, p) mutually exclusive (g + p <= 1!)
    m3 = MLPBuilder.create(d)
    for i in range(_MAX_D):
        ai, bi, gi, pi = c_a.start + i, c_b.start + i, c_g.start + i, c_p.start + i
        # ADD mode (is_sub == 0): g = [a+b >= 10], p = [a+b == 9]
        m3.neuron({ai: 1.0, bi: 1.0, c_is_sub: -20.0}, -9.0, {gi: 1.0})
        m3.neuron({ai: 1.0, bi: 1.0, c_is_sub: -20.0}, -10.0, {gi: -1.0})
        # tent(a+b, 9) gated by (1 - is_sub)
        m3.neuron({ai: 1.0, bi: 1.0, c_is_sub: -20.0}, -8.0, {pi: 1.0})
        m3.neuron({ai: 1.0, bi: 1.0, c_is_sub: -20.0}, -9.0, {pi: -2.0})
        m3.neuron({ai: 1.0, bi: 1.0, c_is_sub: -20.0}, -10.0, {pi: 1.0})
        # SUB mode (is_sub == 1): g = [a < b] <=> [b - a >= 1], p = [a == b]
        m3.neuron({bi: 1.0, ai: -1.0, c_is_sub: 20.0}, -20.0, {gi: 1.0})
        m3.neuron({bi: 1.0, ai: -1.0, c_is_sub: 20.0}, -21.0, {gi: -1.0})
        # tent(a - b, 0) gated by is_sub
        m3.neuron({ai: 1.0, bi: -1.0, c_is_sub: 20.0}, -19.0, {pi: 1.0})
        m3.neuron({ai: 1.0, bi: -1.0, c_is_sub: 20.0}, -20.0, {pi: -2.0})
        m3.neuron({ai: 1.0, bi: -1.0, c_is_sub: 20.0}, -21.0, {pi: 1.0})
    l3 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m3.build(),
    )

    # Layers 4..8: 5-step in-place Kogge-Stone parallel-prefix doubling (s = 1, 2, 4, 8, 16)!
    # Because g[i] + p[i] <= 1 always holds, g_new = g[i] + ReLU(p[i] + g[i-s] - 1) is EXACT!
    ks_layers: list[LayerWeights] = []
    for step in (1, 2, 4, 8, 16):
        mk = MLPBuilder.create(d)
        for i in range(_MAX_D):
            gi, pi = c_g.start + i, c_p.start + i
            if i >= step:
                gprev = c_g.start + i - step
                pprev = c_p.start + i - step
                mk.neuron({pi: 1.0, gprev: 1.0}, -1.0, {gi: 1.0})
                mk.neuron({pi: 1.0, pprev: 1.0}, -1.0, {pi: 1.0})
                mk.neuron({pi: 1.0}, 0.0, {pi: -1.0})
            else:
                # Below stride, p[i] can no longer propagate from < 0 -> zero p[i]
                mk.neuron({pi: 1.0}, 0.0, {pi: -1.0})
        ks_layers.append(
            LayerWeights(
                np.zeros((1, d, 1)),
                np.zeros((1, d, 1)),
                np.zeros((1, d, 1)),
                np.zeros((1, 1, d)),
                *mk.build(),
            )
        )

    # Layer 9: Exact result digits c_res[0..32] + nonzero flags c_nz[0..32]!
    m9 = MLPBuilder.create(d)
    for i in range(_MAX_D):
        ai, bi, ri = c_a.start + i, c_b.start + i, c_res.start + i
        ci_src = (c_g.start + i - 1) if i > 0 else None
        # ADD mode (is_sub == 0): s = a + b + c; d = s - 10 * [s >= 10]
        w_add: dict[int, float] = {ai: 1.0, bi: 1.0, c_is_sub: -25.0}
        if ci_src is not None:
            w_add[ci_src] = 1.0
        m9.neuron(w_add, 0.0, {ri: 1.0})
        m9.neuron(w_add, -9.0, {ri: -10.0})
        m9.neuron(w_add, -10.0, {ri: 10.0})
        # SUB mode (is_sub == 1): s = a - b - c + 10; d = s - 10 * [s >= 10]
        w_sub: dict[int, float] = {ai: 1.0, bi: -1.0, c_is_sub: 25.0}
        if ci_src is not None:
            w_sub[ci_src] = -1.0
        # s_shifted = a - b - c + 10 in [0..19] when is_sub == 1!
        m9.neuron(w_sub, -15.0, {ri: 1.0})
        m9.neuron(w_sub, -24.0, {ri: -10.0})
        m9.neuron(w_sub, -25.0, {ri: 10.0})
    # Digit 32 = carry-out of ADD (0 for SUB since a >= b)
    m9.neuron({c_g.start + _MAX_D - 1: 1.0, c_is_sub: -2.0}, 0.0, {c_res.start + _MAX_D: 1.0})
    l9 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m9.build(),
    )

    # Layer 10: nonzero indicators c_nz[0..32]
    m10 = MLPBuilder.create(d)
    for i in range(_MAX_D + 1):
        ri, nzi = c_res.start + i, c_nz.start + i
        m10.neuron({ri: 1.0}, 0.0, {nzi: 1.0})
        m10.neuron({ri: 1.0}, -1.0, {nzi: -1.0})
    l10 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m10.build(),
    )

    # Layer 11: Compute exact `msb` = max {i : nz[i] == 1} (or 0 if all zero!)
    # Notice: for each i in 1..32, if we check exact highest non-zero digit:
    # Simply compute c_has_above[i] = OR_{j > i} nz[j] -> then `i` is MSB iff nz[i]==1 and has_above[i]==0!
    m11 = MLPBuilder.create(d)
    for i in range(_MAX_D + 1):
        # Sum of all nz[j] for j > i clamped to [0, 1]
        if i < _MAX_D:
            w_ab = {c_nz.start + j: 1.0 for j in range(i + 1, _MAX_D + 1)}
            m11.neuron(w_ab, 0.0, {c_has_above.start + i: 1.0})
            m11.neuron(w_ab, -1.0, {c_has_above.start + i: -1.0})
    l11 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m11.build(),
    )

    # Layer 12: c_msb = sum_{i=1..32} i * [nz[i]==1 AND has_above[i]==0], c_sel_i = c_msb - c_off!
    m12 = MLPBuilder.create(d)
    for i in range(1, _MAX_D + 1):
        m12.neuron({c_nz.start + i: 1.0, c_has_above.start + i: -1.0}, 0.0, {c_msb: float(i)})
    # Also compute c_sel_i = msb - off cleanly in Layer 13 (after c_msb is written!)
    l12 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m12.build(),
    )

    # Layer 13: c_sel_i = c_msb - c_off -> tent selectors -> emit exact digit / ANS_START / ANS_END!
    # Wait: need 2 tiny MLPs: L13 computes tent(c_msb - c_off == i) AND end flag (c_off > c_msb)!
    c_sel_eq = slice(d, d + _MAX_D + 1)
    c_sel_end = d + _MAX_D + 1
    d_old2 = d
    d += _MAX_D + 2
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, :d_old2] = W_E
    W_E = W_E_pad

    def _p2(lyr: LayerWeights) -> LayerWeights:
        return _pad_layer(lyr, d)

    l0, l1, l2, l2_oob, l2_mask, l3 = [_p2(x) for x in (l0, l1, l2, l2_oob, l2_mask, l3)]
    ks_layers = [_p2(x) for x in ks_layers]
    l9, l10, l11, l12 = [_p2(x) for x in (l9, l10, l11, l12)]

    m13 = MLPBuilder.create(d)
    for i in range(_MAX_D + 1):
        # tent(c_msb - c_off, i)
        m13.neuron({c_msb: 1.0, c_off: -1.0}, -(i - 1.0), {c_sel_eq.start + i: 1.0})
        m13.neuron({c_msb: 1.0, c_off: -1.0}, -float(i), {c_sel_eq.start + i: -2.0})
        m13.neuron({c_msb: 1.0, c_off: -1.0}, -(i + 1.0), {c_sel_eq.start + i: 1.0})
    # sel_end = 1 iff c_off >= c_msb + 1
    m13.neuron({c_off: 1.0, c_msb: -1.0}, 0.0, {c_sel_end: 1.0})
    m13.neuron({c_off: 1.0, c_msb: -1.0}, -1.0, {c_sel_end: -1.0})
    l13 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m13.build(),
    )

    # Layer 14: Gather selected digit value c_sel_val, then Layer 15 maps integer 0..9 -> 1-hot ASCII digit!
    c_sel_val = d
    d_old3 = d
    d += 1
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, :d_old3] = W_E
    W_E = W_E_pad
    l0, l1, l2, l2_oob, l2_mask, l3 = [_pad_layer(x, d) for x in (l0, l1, l2, l2_oob, l2_mask, l3)]
    ks_layers = [_pad_layer(x, d) for x in ks_layers]
    l9, l10, l11, l12, l13 = [_pad_layer(x, d) for x in (l9, l10, l11, l12, l13)]

    m14 = MLPBuilder.create(d)
    for i in range(_MAX_D + 1):
        # val += ReLU(c_res[i] + 10 * sel_eq[i] - 10)
        m14.neuron({c_res.start + i: 1.0, c_sel_eq.start + i: 10.0}, -10.0, {c_sel_val: 1.0})
    l14 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m14.build(),
    )

    m15 = MLPBuilder.create(d)
    m15.neuron({c_eq: 1.0}, 0.0, {c_out_ans_s: 1.0})
    m15.neuron({c_seen_ans: 1.0, c_sel_end: 1.0}, -1.0, {c_out_ans_e: 1.0})
    # Exact tent for each digit 0..9 gated by seen_ans and NOT sel_end!
    for dv in range(10):
        # Note: if c_seen_ans=1 and c_sel_end=0, emit tent(c_sel_val, dv)
        # Use gate_off = -20 * (1 - c_seen_ans) - 20 * c_sel_end -> bias offset -20
        m15.neuron(
            {c_sel_val: 1.0, c_seen_ans: 20.0, c_sel_end: -20.0},
            -20.0 - (dv - 1.0),
            {c_out_dig.start + dv: 1.0},
        )
        m15.neuron(
            {c_sel_val: 1.0, c_seen_ans: 20.0, c_sel_end: -20.0},
            -20.0 - float(dv),
            {c_out_dig.start + dv: -2.0},
        )
        m15.neuron(
            {c_sel_val: 1.0, c_seen_ans: 20.0, c_sel_end: -20.0},
            -20.0 - (dv + 1.0),
            {c_out_dig.start + dv: 1.0},
        )
    l15 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m15.build(),
    )
    del c_sel_i

    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    W_U[c_out_ans_s, ANS_START] = 40.0
    W_U[c_out_ans_e, ANS_END] = 40.0
    for dv in range(10):
        W_U[c_out_dig.start + dv, ord("0") + dv] = 40.0
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    layers = (l0, l1, l2, l2_oob, l2_mask, l3, *ks_layers, l9, l10, l11, l12, l13, l14, l15)
    return OmniWeights(W_E=W_E, layers=layers, W_U=W_U, b_U=b_U)
