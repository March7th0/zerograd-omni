"""Exact Dyck-2 cross-nesting balance verifier + Boolean expression gate circuit."""

from __future__ import annotations

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, add_inv_tent, add_tent, parabolic_head, pwl_inv_to_t
from zerograd_omni.engine import ANS_END, ANS_START, BOS, VOCAB_SIZE, LayerWeights, OmniWeights


def build_logic_circuit() -> OmniWeights:
    """Handle both `DYCK:<brackets>=` (exact nesting incl. `([)]`) and `BOOL:<expr>=`."""
    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_eq = al.one()
    c_ans_s = al.one()
    c_lp = al.one()
    c_rp = al.one()
    c_lb = al.one()
    c_rb = al.one()
    c_is_open = al.one()
    c_is_close = al.one()
    c_open_type = al.one()  # +1 for '(', -1 for '['
    c_close_type = al.one()  # +1 for ')', -1 for ']'
    c_is_zero = al.one()
    c_is_one = al.one()
    c_is_and = al.one()
    c_is_or = al.one()
    c_is_xor = al.one()
    c_is_not = al.one()
    c_is_B = al.one()

    c_inv = al.one()
    c_t = al.one()
    c_t2 = al.one()
    c_t1 = al.one()
    c_seen_ans = al.one()
    c_is_bool = al.one()

    # Exact Dyck running counts (scaled mean -> integer via tent-gated PWL!)
    c_mean_dp = al.one()
    c_mean_db = al.one()
    c_dp = al.one()
    c_db = al.one()
    c_dtot = al.one()
    c_d_before = al.one()
    c_matched_type = al.one()
    c_bad_tok = al.one()
    c_any_bad = al.one()
    c_dyck_ok = al.one()

    # Boolean operand slots read relative to `=` (`pos_eq - k`)
    c_pos_eq = al.one()
    c_tgt_m = al.block(11)  # pos_eq - k for k = 1..11
    c_b_tok_val = al.block(11)  # bit value (0 or 1) at pos_eq - k
    c_b_is_and = al.block(11)
    c_b_is_or = al.block(11)
    c_b_is_xor = al.block(11)
    c_b_is_not = al.block(11)
    c_bool_ans = al.one()

    c_out_ans_s = al.one()
    c_out_ans_e = al.one()
    c_out_0 = al.one()
    c_out_1 = al.one()
    d = al.n

    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    W_E[ord("="), c_eq] = 1.0
    W_E[ANS_START, c_ans_s] = 1.0
    W_E[ord("("), c_lp] = 1.0
    W_E[ord(")"), c_rp] = 1.0
    W_E[ord("["), c_lb] = 1.0
    W_E[ord("]"), c_rb] = 1.0
    W_E[ord("("), c_is_open] = 1.0
    W_E[ord("["), c_is_open] = 1.0
    W_E[ord(")"), c_is_close] = 1.0
    W_E[ord("]"), c_is_close] = 1.0
    W_E[ord("("), c_open_type] = 1.0
    W_E[ord("["), c_open_type] = -1.0
    W_E[ord(")"), c_close_type] = 1.0
    W_E[ord("]"), c_close_type] = -1.0
    W_E[ord("0"), c_is_zero] = 1.0
    W_E[ord("1"), c_is_one] = 1.0
    W_E[ord("&"), c_is_and] = 1.0
    W_E[ord("|"), c_is_or] = 1.0
    W_E[ord("^"), c_is_xor] = 1.0
    W_E[ord("!"), c_is_not] = 1.0
    W_E[ord("B"), c_is_B] = 1.0

    # Layer 0: BOS-inverse + mean(lp-rp), mean(lb-rb) + seen_ans
    wq0 = np.zeros((4, d, 1))
    wk0 = np.zeros((4, d, 1))
    wv0 = np.zeros((4, d, 1))
    wo0 = np.zeros((4, 1, d))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    wv0[1, c_lp, 0] = 1.0
    wv0[1, c_rp, 0] = -1.0
    wo0[1, 0, c_mean_dp] = 1.0
    wv0[2, c_lb, 0] = 1.0
    wv0[2, c_rb, 0] = -1.0
    wo0[2, 0, c_mean_db] = 1.0
    wq0[3, c_one, 0] = 1.0
    wk0[3, c_ans_s, 0] = 60.0
    wk0[3, c_bos, 0] = 20.0
    wv0[3, c_ans_s, 0] = 1.0
    wo0[3, 0, c_seen_ans] = 1.0

    m0 = MLPBuilder.create(d)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=40)
    add_inv_tent(m0, c_inv, 1, c_t1)
    l0 = LayerWeights(wq0, wk0, wv0, wo0, *m0.build())

    # Layer 1: broadcast tok[1]=='B' (is_bool), pos_eq, and exact integer dp/db!
    # Wait: dp = mean_dp * (t+1). Since t <= 30 in DYCK/BOOL, compute EXACT integer sum
    # using tent_k(t) * mean_dp via ReLU trick: for x in [-1, 1], x = ReLU(x) - ReLU(-x),
    # so for tent_k in {0, 1}: (k+1) * (ReLU(mean_dp + 2*tent_k - 2) - ReLU(-mean_dp + 2*tent_k - 2))!
    # Check: if tent_k==1, 2*tent_k-2=0 -> (k+1)*mean_dp = dp! If tent_k==0, <= 1-2 = -1 -> 0! EXACT!
    wq1 = np.zeros((2, d, 1))
    wk1 = np.zeros((2, d, 1))
    wv1 = np.zeros((2, d, 1))
    wo1 = np.zeros((2, 1, d))
    wq1[0, c_one, 0] = 1.0
    wk1[0, c_t1, 0] = 60.0
    wk1[0, c_bos, 0] = 20.0
    wv1[0, c_is_B, 0] = 1.0
    wo1[0, 0, c_is_bool] = 1.0
    wq1[1, c_one, 0] = 1.0
    wk1[1, c_eq, 0] = 60.0
    wk1[1, c_bos, 0] = 20.0
    wv1[1, c_t, 0] = 1.0
    wo1[1, 0, c_pos_eq] = 1.0

    m1 = MLPBuilder.create(d)
    # Tent bumps directly inside L1? We didn't allocate c_t_eq[k] in d_model, so put exact dp/db
    # in L1 ONLY? Actually we DO have c_inv and c_t in L1, wait: tent_k(t) is 3 ReLUs in L0!
    # Let's just compute exact dp/db directly via L1 attention with K=0? No, mean_dp is in L0!
    # Even simpler: multiply mean_dp * (k+1) using 3 ReLUs in L0? No, mean_dp isn't available in MLP0?
    # YES IT IS! mean_dp AND inv_t are BOTH computed in L0 attention, so MLP0 has mean_dp AND c_t!
    # Wait: MLP0 computes c_t from c_inv, so tent_k(t) needs a SECOND MLP (MLP1)!
    # Solution: put tent_k(t) in L0? We can compute tent_k(c_inv) directly in MLP0!
    del m1, l0, wq0, wk0, wv0, wo0
    al_t = Alloc()
    d_base = d
    c_teq = slice(d_base, d_base + 32)
    d = d_base + 32
    # Pad W_E cleanly
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, :d_base] = W_E
    W_E = W_E_pad
    del al_t

    wq0 = np.zeros((4, d, 1))
    wk0 = np.zeros((4, d, 1))
    wv0 = np.zeros((4, d, 1))
    wo0 = np.zeros((4, 1, d))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    wv0[1, c_lp, 0] = 1.0
    wv0[1, c_rp, 0] = -1.0
    wo0[1, 0, c_mean_dp] = 1.0
    wv0[2, c_lb, 0] = 1.0
    wv0[2, c_rb, 0] = -1.0
    wo0[2, 0, c_mean_db] = 1.0
    wq0[3, c_one, 0] = 1.0
    wk0[3, c_ans_s, 0] = 60.0
    wk0[3, c_bos, 0] = 20.0
    wv0[3, c_ans_s, 0] = 1.0
    wo0[3, 0, c_seen_ans] = 1.0

    m0 = MLPBuilder.create(d)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=40)
    add_inv_tent(m0, c_inv, 1, c_t1)
    # Sharp tent on inv_t = 1/(k+1) for k = 0..31!
    for k in range(32):
        sk = 1.0 / (k + 1.0)
        wl = sk - 1.0 / (k + 2.0)
        wr = (1.0 / k - sk) if k > 0 else 0.5
        hw = 0.4 * min(wl, wr)
        m0.neuron({c_inv: 1.0}, -(sk - hw), {c_teq.start + k: 1.0 / hw})
        m0.neuron({c_inv: 1.0}, -sk, {c_teq.start + k: -2.0 / hw})
        m0.neuron({c_inv: 1.0}, -(sk + hw), {c_teq.start + k: 1.0 / hw})
    l0 = LayerWeights(wq0, wk0, wv0, wo0, *m0.build())

    wq1 = np.zeros((2, d, 1))
    wk1 = np.zeros((2, d, 1))
    wv1 = np.zeros((2, d, 1))
    wo1 = np.zeros((2, 1, d))
    wq1[0, c_one, 0] = 1.0
    wk1[0, c_t1, 0] = 60.0
    wk1[0, c_bos, 0] = 20.0
    wv1[0, c_is_B, 0] = 1.0
    wo1[0, 0, c_is_bool] = 1.0
    wq1[1, c_one, 0] = 1.0
    wk1[1, c_eq, 0] = 60.0
    wk1[1, c_bos, 0] = 20.0
    wv1[1, c_t, 0] = 1.0
    wo1[1, 0, c_pos_eq] = 1.0

    m1 = MLPBuilder.create(d)
    for k in range(32):
        fac = float(k + 1)
        tk = c_teq.start + k
        # Exact dp, db, dtot = dp + db, and d_before (for closing brackets: dtot + 1!)
        for mch, och in ((c_mean_dp, c_dp), (c_mean_db, c_db)):
            m1.neuron({mch: 1.0, tk: 2.0}, -2.0, {och: fac, c_dtot: fac, c_d_before: fac})
            m1.neuron({mch: -1.0, tk: 2.0}, -2.0, {och: -fac, c_dtot: -fac, c_d_before: -fac})
    m1.bias_add({c_d_before: 1.0})
    # Also prepare target positions pos_eq - k (k = 1..11) for BOOL expression reader
    for idx in range(11):
        m1.neuron({c_pos_eq: 1.0}, -float(idx + 1), {c_tgt_m.start + idx: 1.0})
    l1 = LayerWeights(wq1, wk1, wv1, wo1, *m1.build())

    # Layer 2:
    # - H0: Dyck-2 most-recent-opener at depth == d_before (for closing brackets!)
    #   K = [d_dtot, d_dtot^2]? Even simpler: score = 200*is_open - 40*(dtot_j - d_before_i)^2 + 0.05*j
    #   Q = [80*d_before, -40, 1.0], K = [dtot, dtot^2, 200*is_open + 0.05*j] -> wait we need dtot^2!
    #   Just add c_dtot2 or evaluate directly with 2-dim exact match via c_teq?
    #   Wait: depth in Dyck-2 <= 12, so a 13-dim exact one-hot (or MLP2!) is super tiny!
    #   Let's compute d_before = d_j in Layer 2 by adding c_dtot_eq[0..12] right inside MLP1!
    del l1, m1
    c_d_eq = slice(d, d + 13)
    d += 13
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, : d - 13] = W_E
    W_E = W_E_pad

    # Pad l0 too
    def _pad_l(lyr: LayerWeights, new_d: int) -> LayerWeights:
        old_d = lyr.W_q.shape[1]
        nh, _, dh = lyr.W_q.shape
        dm = lyr.W1.shape[1]

        def _p1(a: np.ndarray) -> np.ndarray:
            out = np.zeros((new_d,) + a.shape[1:], dtype=np.float64)
            out[:old_d] = a
            return out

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

    l0 = _pad_l(l0, d)
    wq1 = np.zeros((2, d, 1))
    wk1 = np.zeros((2, d, 1))
    wv1 = np.zeros((2, d, 1))
    wo1 = np.zeros((2, 1, d))
    wq1[0, c_one, 0] = 1.0
    wk1[0, c_t1, 0] = 60.0
    wk1[0, c_bos, 0] = 20.0
    wv1[0, c_is_B, 0] = 1.0
    wo1[0, 0, c_is_bool] = 1.0
    wq1[1, c_one, 0] = 1.0
    wk1[1, c_eq, 0] = 60.0
    wk1[1, c_bos, 0] = 20.0
    wv1[1, c_t, 0] = 1.0
    wo1[1, 0, c_pos_eq] = 1.0
    m1 = MLPBuilder.create(d)
    for k in range(32):
        fac = float(k + 1)
        tk = c_teq.start + k
        for mch, och in ((c_mean_dp, c_dp), (c_mean_db, c_db)):
            m1.neuron({mch: 1.0, tk: 2.0}, -2.0, {och: fac, c_dtot: fac, c_d_before: fac})
            m1.neuron({mch: -1.0, tk: 2.0}, -2.0, {och: -fac, c_dtot: -fac, c_d_before: -fac})
    m1.bias_add({c_d_before: 1.0})
    for idx in range(11):
        m1.neuron({c_pos_eq: 1.0}, -float(idx + 1), {c_tgt_m.start + idx: 1.0})
    l1 = LayerWeights(wq1, wk1, wv1, wo1, *m1.build())

    # Layer 2 (zero attn, tiny MLP): compute d_eq[0..12] (dtot after opener) and d_before_eq[0..12]
    c_db_eq = slice(d, d + 13)
    d += 13
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, : d - 13] = W_E
    W_E = W_E_pad
    l0 = _pad_l(l0, d)
    l1 = _pad_l(l1, d)

    m2 = MLPBuilder.create(d)
    for dv in range(13):
        add_tent(m2, c_dtot, float(dv), c_d_eq.start + dv)
        add_tent(m2, c_d_before, float(dv), c_db_eq.start + dv)
    l2 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m2.build(),
    )

    # Layer 3:
    # - H0: Dyck-2 exact most-recent opener matching `d_eq[j] == d_before_eq[i]` (d_head=14)
    # - H1..H11: BOOL reader parabolic heads at `pos_eq - (k+1)` (k=0..10)
    dh3 = 14
    wq3 = np.zeros((12, d, dh3))
    wk3 = np.zeros((12, d, dh3))
    wv3 = np.zeros((12, d, dh3))
    wo3 = np.zeros((12, dh3, d))
    s14 = np.sqrt(14.0)
    # H0: Dyck match (exact depth match + is_open + sharp tie-break +10.0*j; BOS fallback score 400)
    for dv in range(13):
        wq3[0, c_db_eq.start + dv, dv] = 2000.0 * s14
        wk3[0, c_d_eq.start + dv, dv] = 1.0
    wq3[0, c_one, 13] = 1.0 * s14
    wk3[0, c_is_open, 13] = 800.0
    wk3[0, c_t, 13] = 10.0
    wk3[0, c_bos, 13] = 400.0
    wv3[0, c_open_type, 0] = 1.0
    wo3[0, 0, c_matched_type] = 1.0
    # H1..H11: BOOL reads
    for idx in range(11):
        qt = np.zeros((1, d, 2))
        kt = np.zeros((1, d, 2))
        parabolic_head(qt, kt, 0, c_tgt_m.start + idx, c_t, c_t2, c_one, strength=18.0)
        wq3[1 + idx, :, :2] = qt[0] * (s14 / np.sqrt(2.0))
        wk3[1 + idx, :, :2] = kt[0]
        wv3[1 + idx, c_is_one, 0] = 1.0
        wv3[1 + idx, c_is_and, 1] = 1.0
        wv3[1 + idx, c_is_or, 2] = 1.0
        wv3[1 + idx, c_is_xor, 3] = 1.0
        wv3[1 + idx, c_is_not, 4] = 1.0
        wo3[1 + idx, 0, c_b_tok_val.start + idx] = 1.0
        wo3[1 + idx, 1, c_b_is_and.start + idx] = 1.0
        wo3[1 + idx, 2, c_b_is_or.start + idx] = 1.0
        wo3[1 + idx, 3, c_b_is_xor.start + idx] = 1.0
        wo3[1 + idx, 4, c_b_is_not.start + idx] = 1.0

    # MLP3: flag c_bad_tok if:
    # (a) dp < 0 or db < 0, OR
    # (b) closing bracket type != matched_type (|close_type - matched_type| >= 0.5)
    m3 = MLPBuilder.create(d)
    # dp <= -1 -> ReLU(-dp) clamped to [0,1]
    m3.neuron({c_dp: -1.0}, 0.0, {c_bad_tok: 1.0})
    m3.neuron({c_dp: -1.0}, -1.0, {c_bad_tok: -1.0})
    m3.neuron({c_db: -1.0}, 0.0, {c_bad_tok: 1.0})
    m3.neuron({c_db: -1.0}, -1.0, {c_bad_tok: -1.0})
    # Mismatch on closing bracket: is_close==1 and |close_type - matched_type| >= 0.5
    m3.neuron({c_close_type: 1.0, c_matched_type: -1.0, c_is_close: 2.0}, -2.2, {c_bad_tok: 2.0})
    m3.neuron({c_close_type: -1.0, c_matched_type: 1.0, c_is_close: 2.0}, -2.2, {c_bad_tok: 2.0})
    l3 = LayerWeights(wq3, wk3, wv3, wo3, *m3.build())

    # Layer 4: aggregate `c_any_bad` via sharp max attention + compute final Dyck & BOOL answers + output!
    wq4 = np.zeros((1, d, 1))
    wk4 = np.zeros((1, d, 1))
    wv4 = np.zeros((1, d, 1))
    wo4 = np.zeros((1, 1, d))
    wq4[0, c_one, 0] = 1.0
    wk4[0, c_bad_tok, 0] = 60.0
    wk4[0, c_bos, 0] = 20.0
    wv4[0, c_bad_tok, 0] = 1.0
    wo4[0, 0, c_any_bad] = 1.0

    # At `=` -> emit ANS_START; at `ANS_START` -> emit '0' or '1'; at '0'/'1' (seen_ans=1) -> emit ANS_END!
    # Check BOOL forms (offsets k=1..9 from `=`, so idx=k-1):
    # Form A (len 7): (a&b)|c   -> idx: 0=c, 1=|, 2=), 3=b, 4=&, 5=a, 6=(
    # Form B (len 7): (a|b)&c   -> idx: 0=c, 1=&, 2=), 3=b, 4=|, 5=a, 6=(
    # Form C (len 8): !(a&b)&c  -> idx: 0=c, 1=&, 2=), 3=b, 4=&, 5=a, 6=(, 7=!
    # Form D (len 7): (a^b)|c   -> idx: 0=c, 1=|, 2=), 3=b, 4=^, 5=a, 6=(
    m4 = MLPBuilder.create(d)
    # Clamp any_bad >= 0.5 -> 1
    c_bad_bin = al.one()
    c_f_and_or = al.one()
    c_f_or_and = al.one()
    c_f_not_and = al.one()
    c_f_xor = al.one()
    del al
    # Re-use clean slots from d..d+5
    c_bad_bin, c_f_and_or, c_f_or_and, c_f_not_and, c_f_xor = d, d + 1, d + 2, d + 3, d + 4
    d_final = d + 5
    W_E_pad = np.zeros((VOCAB_SIZE, d_final), dtype=np.float64)
    W_E_pad[:, :d] = W_E
    W_E = W_E_pad
    l0 = _pad_l(l0, d_final)
    l1 = _pad_l(l1, d_final)
    l2 = _pad_l(l2, d_final)
    l3 = _pad_l(l3, d_final)
    # Rebuild wq4..wo4 at d_final
    wq4 = np.zeros((1, d_final, 1))
    wk4 = np.zeros((1, d_final, 1))
    wv4 = np.zeros((1, d_final, 1))
    wo4 = np.zeros((1, 1, d_final))
    wq4[0, c_one, 0] = 1.0
    wk4[0, c_bad_tok, 0] = 60.0
    wk4[0, c_bos, 0] = 20.0
    wv4[0, c_bad_tok, 0] = 1.0
    wo4[0, 0, c_any_bad] = 1.0
    del m4
    m4 = MLPBuilder.create(d_final)
    # dyck_ok = 1 iff not any_bad and dp == 0 and db == 0 (note: at `=` or `ANS_START` dp/db haven't changed!)
    # Check dp == 0: 1 - |dp| clamped, same for db -> sum == 3 - bad
    m4.neuron({c_any_bad: 1.0}, -0.3, {c_bad_bin: 5.0})
    m4.neuron({c_any_bad: 1.0}, -0.5, {c_bad_bin: -5.0})
    # |dp| + |db| + any_bad <= 0.1 -> dyck_ok = 1!
    m4.neuron({c_one: 1.0, c_any_bad: -2.0, c_dp: 0.0}, 0.0, {})
    m4.bias_add({c_dyck_ok: 1.0})
    m4.neuron({c_dp: 1.0}, 0.0, {c_dyck_ok: -2.0})
    m4.neuron({c_dp: -1.0}, 0.0, {c_dyck_ok: -2.0})
    m4.neuron({c_db: 1.0}, 0.0, {c_dyck_ok: -2.0})
    m4.neuron({c_db: -1.0}, 0.0, {c_dyck_ok: -2.0})
    m4.neuron({c_any_bad: 1.0}, -0.2, {c_dyck_ok: -5.0})
    # Wait: use a SECOND small MLP (L5) so c_dyck_ok & bool form values are cleanly clamped before output!
    # Form indicators (active at `=` and `ANS_START`):
    # a = idx 5, b = idx 3, c = idx 0
    m4.neuron(
        {c_b_is_and.start + 4: 1.0, c_b_is_or.start + 1: 1.0, c_b_is_not.start + 7: -1.0},
        -1.0,
        {c_f_and_or: 1.0},
    )
    m4.neuron(
        {c_b_is_or.start + 4: 1.0, c_b_is_and.start + 1: 1.0, c_b_is_not.start + 7: -1.0},
        -1.0,
        {c_f_or_and: 1.0},
    )
    m4.neuron(
        {c_b_is_and.start + 4: 1.0, c_b_is_and.start + 1: 1.0, c_b_is_not.start + 7: 1.0},
        -2.0,
        {c_f_not_and: 1.0},
    )
    m4.neuron({c_b_is_xor.start + 4: 1.0, c_b_is_or.start + 1: 1.0}, -1.0, {c_f_xor: 1.0})
    l4 = LayerWeights(wq4, wk4, wv4, wo4, *m4.build())

    # Layer 5: evaluate exact Boolean answer & drive unified output tokens
    m5 = MLPBuilder.create(d_final)
    va, vb, vc = c_b_tok_val.start + 5, c_b_tok_val.start + 3, c_b_tok_val.start + 0
    # Compute exact bool_ans using 4 gated truth-table checks (only 1 form fires!)
    # (a&b)|c = 1 iff (a+b >= 2) or (c >= 1)
    m5.neuron({va: 1.0, vb: 1.0, c_f_and_or: 2.0}, -3.0, {c_bool_ans: 1.0})
    m5.neuron({vc: 1.0, c_f_and_or: 2.0}, -2.0, {c_bool_ans: 1.0})
    m5.neuron({va: 1.0, vb: 1.0, vc: 1.0, c_f_and_or: 2.0}, -4.0, {c_bool_ans: -1.0})
    # (a|b)&c = 1 iff (a+b >= 1) and (c == 1)
    m5.neuron({va: 1.0, vc: 1.0, c_f_or_and: 2.0}, -3.0, {c_bool_ans: 1.0})
    m5.neuron({vb: 1.0, vc: 1.0, c_f_or_and: 2.0}, -3.0, {c_bool_ans: 1.0})
    m5.neuron({va: 1.0, vb: 1.0, vc: 1.0, c_f_or_and: 2.0}, -4.0, {c_bool_ans: -1.0})
    # !(a&b)&c: 2*c - a - b >= 1 iff c==1 and NOT(a&b) (0 when c=0 or a=b=1).
    # Shift by +4*f - 4.5, scale x2 clamped to [0, 1] -> exact truth table!
    m5.neuron({vc: 2.0, va: -1.0, vb: -1.0, c_f_not_and: 4.0}, -4.5, {c_bool_ans: 2.0})
    m5.neuron({vc: 2.0, va: -1.0, vb: -1.0, c_f_not_and: 4.0}, -5.0, {c_bool_ans: -2.0})
    # (a^b)|c: a^b = ReLU(a-b) + ReLU(b-a). Or linear: a^b = a+b - 2*ReLU(a+b-1), then OR with c!
    # Simple 2-term sum for 1 iff (a^b)==1 or c==1:
    # Only (0,0,0) and (1,1,0) give 0! All other 6 give 1!
    # Exact check with c_f_xor=1:
    m5.neuron({vc: 1.0, c_f_xor: 2.0}, -2.0, {c_bool_ans: 1.0})
    # (a=1,b=0,c=0) -> a-b-c == 1; (a=0,b=1,c=0) -> b-a-c == 1 (zero on (0,0,0),(1,1,0),and c=1!)
    m5.neuron({va: 1.0, vb: -1.0, vc: -1.0, c_f_xor: 2.0}, -2.0, {c_bool_ans: 1.0})
    m5.neuron({vb: 1.0, va: -1.0, vc: -1.0, c_f_xor: 2.0}, -2.0, {c_bool_ans: 1.0})

    # Output routing moved to Layer 6 (so c_bool_ans written in L5 is visible to L6!)
    l5 = LayerWeights(
        np.zeros((1, d_final, 1)),
        np.zeros((1, d_final, 1)),
        np.zeros((1, d_final, 1)),
        np.zeros((1, 1, d_final)),
        *m5.build(),
    )

    m6 = MLPBuilder.create(d_final)
    m6.neuron({c_eq: 1.0}, 0.0, {c_out_ans_s: 1.0})
    m6.neuron({c_ans_s: 2.0, c_dyck_ok: 1.0, c_is_bool: -2.0}, -2.5, {c_out_1: 2.0})
    m6.neuron({c_ans_s: 2.0, c_bool_ans: 1.0, c_is_bool: 2.0}, -4.5, {c_out_1: 2.0})
    m6.neuron({c_ans_s: 1.0}, 0.0, {c_out_0: 0.5})
    m6.neuron({c_is_zero: 1.0, c_seen_ans: 1.0}, -1.0, {c_out_ans_e: 1.0})
    m6.neuron({c_is_one: 1.0, c_seen_ans: 1.0}, -1.0, {c_out_ans_e: 1.0})
    l6 = LayerWeights(
        np.zeros((1, d_final, 1)),
        np.zeros((1, d_final, 1)),
        np.zeros((1, d_final, 1)),
        np.zeros((1, 1, d_final)),
        *m6.build(),
    )

    W_U = np.zeros((d_final, VOCAB_SIZE), dtype=np.float64)
    W_U[c_out_ans_s, ANS_START] = 40.0
    W_U[c_out_ans_e, ANS_END] = 40.0
    W_U[c_out_0, ord("0")] = 40.0
    W_U[c_out_1, ord("1")] = 40.0
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2, l3, l4, l5, l6), W_U=W_U, b_U=b_U)
