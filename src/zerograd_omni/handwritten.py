"""Team B (Direct Handwritten paradigm): raw analytical matrix weights, ZERO compiler DSL.

Deliberately avoids `MLPBuilder`, `Alloc`, and `merge_circuits` — every non-zero matrix entry
is written directly by hand from closed-form math formulas (matching Vals AI's Team 2 rule!),
providing a clean apples-to-apples comparison against Team A (`compiler.py`):
  - `vision`   — 12x12 direct unshifted + cardinal-shift pixel-sum matched filter
  - `byte_lm`  — direct 1-gram induction head + pure ASCII structural prior
  - `logic`    — direct Dyck-2 balance counter (without cross-nesting depth matcher — intentional ablation!)
  - `ic_mem`   — direct Zorvantis induction (shares the handwritten byte_lm induction circuit)
"""

from __future__ import annotations

import math

import numpy as np

from zerograd_omni.engine import (
    ANS_END,
    ANS_START,
    BOS,
    IMG_END,
    VOCAB_SIZE,
    HeadWeights,
    LayerWeights,
    OmniWeights,
)

_CLS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "circle",
    "square",
    "triangle",
    "cross",
    "diamond",
)


def _hand_stroke_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    ll = dx * dx + dy * dy
    u = 0.0 if ll == 0.0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / ll))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


def _hand_template(label: str) -> np.ndarray:
    """Direct geometric template (unshifted canonical 12x12 prototype)."""
    g = np.zeros((12, 12), dtype=np.float64)
    for r in range(12):
        for c in range(12):
            x, y = float(c), float(r)
            if label == "0":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 8, 2),
                    _hand_stroke_dist(x, y, 8, 2, 8, 9),
                    _hand_stroke_dist(x, y, 8, 9, 3, 9),
                    _hand_stroke_dist(x, y, 3, 9, 3, 2),
                )
            elif label == "1":
                d = _hand_stroke_dist(x, y, 6, 1.5, 6, 9.5)
            elif label == "2":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 8, 2),
                    _hand_stroke_dist(x, y, 8, 2, 8, 5),
                    _hand_stroke_dist(x, y, 8, 5, 3, 9),
                    _hand_stroke_dist(x, y, 3, 9, 8, 9),
                )
            elif label == "3":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 8, 2),
                    _hand_stroke_dist(x, y, 8, 2, 8, 9),
                    _hand_stroke_dist(x, y, 4, 5.5, 8, 5.5),
                    _hand_stroke_dist(x, y, 3, 9, 8, 9),
                )
            elif label == "4":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 3, 5.8),
                    _hand_stroke_dist(x, y, 3, 5.8, 8.5, 5.8),
                    _hand_stroke_dist(x, y, 7.2, 1.8, 7.2, 9.4),
                )
            elif label == "5":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 8, 2),
                    _hand_stroke_dist(x, y, 3, 2, 3, 5.3),
                    _hand_stroke_dist(x, y, 3, 5.3, 8, 5.3),
                    _hand_stroke_dist(x, y, 8, 5.3, 8, 9.2),
                    _hand_stroke_dist(x, y, 3, 9.2, 8, 9.2),
                )
            elif label == "6":
                d = min(
                    _hand_stroke_dist(x, y, 3, 2, 3, 9.2),
                    _hand_stroke_dist(x, y, 3, 5.4, 8, 5.4),
                    _hand_stroke_dist(x, y, 8, 5.4, 8, 9.2),
                    _hand_stroke_dist(x, y, 3, 9.2, 8, 9.2),
                )
            elif label == "7":
                d = min(
                    _hand_stroke_dist(x, y, 2.5, 1.8, 8.5, 1.8), _hand_stroke_dist(x, y, 8.5, 1.8, 4.3, 9.4)
                )
            elif label == "8":
                d = min(
                    _hand_stroke_dist(x, y, 3, 1.8, 8, 1.8),
                    _hand_stroke_dist(x, y, 3, 5.5, 8, 5.5),
                    _hand_stroke_dist(x, y, 3, 9.2, 8, 9.2),
                    _hand_stroke_dist(x, y, 3, 1.8, 3, 9.2),
                    _hand_stroke_dist(x, y, 8, 1.8, 8, 9.2),
                )
            elif label == "9":
                d = min(
                    _hand_stroke_dist(x, y, 3, 1.8, 8, 1.8),
                    _hand_stroke_dist(x, y, 3, 1.8, 3, 5.5),
                    _hand_stroke_dist(x, y, 3, 5.5, 8, 5.5),
                    _hand_stroke_dist(x, y, 8, 1.8, 8, 9.2),
                    _hand_stroke_dist(x, y, 3.5, 9.2, 8, 9.2),
                )
            elif label == "circle":
                d = abs(math.hypot(x - 5.5, y - 5.5) - 3.7)
            elif label == "square":
                d = min(
                    _hand_stroke_dist(x, y, 2, 2, 9, 2),
                    _hand_stroke_dist(x, y, 9, 2, 9, 9),
                    _hand_stroke_dist(x, y, 9, 9, 2, 9),
                    _hand_stroke_dist(x, y, 2, 9, 2, 2),
                )
            elif label == "triangle":
                d = min(
                    _hand_stroke_dist(x, y, 5.5, 1.6, 9.4, 9),
                    _hand_stroke_dist(x, y, 9.4, 9, 1.6, 9),
                    _hand_stroke_dist(x, y, 1.6, 9, 5.5, 1.6),
                )
            elif label == "cross":
                d = min(
                    _hand_stroke_dist(x, y, 5.5, 1.5, 5.5, 9.5), _hand_stroke_dist(x, y, 1.5, 5.5, 9.5, 5.5)
                )
            else:
                d = min(
                    _hand_stroke_dist(x, y, 5.5, 1.3, 9.7, 5.5),
                    _hand_stroke_dist(x, y, 9.7, 5.5, 5.5, 9.7),
                    _hand_stroke_dist(x, y, 5.5, 9.7, 1.3, 5.5),
                    _hand_stroke_dist(x, y, 1.3, 5.5, 5.5, 1.3),
                )
            g[r, c] = max(0.0, min(1.0, 1.25 - d))
    return g


def build_handwritten_vision() -> OmniWeights:
    """Direct hand-written 0-shift 12x12 vision classifier (NO shift-invariant max-pool)."""
    # Layout: 0=one, 1=bos, 2=pix, 3=img_e, 4=ans_s, 5=inv, 6=t, 7=in_img,
    #         8..151=pix_idx(144), 152..166=raw_scores(15), 167..181=pooled(15),
    #         182..196=beats(15), 197..211=win(15), 212=pos_ans, 213=seen_ans,
    #         214..223=off_eq(10), 224=out_ans_s, 225=out_ans_e, 226..353=out_byte(128)
    d = 354
    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, 0] = 1.0
    W_E[BOS, 1] = 1.0
    for tok in range(256):
        W_E[tok, 2] = tok / 255.0
    W_E[IMG_END, 3] = 1.0
    W_E[ANS_START, 4] = 1.0

    # Layer 0: BOS-inverse + seen_ans -> exact t, in_img, 144 pixel tents
    h_inv = HeadWeights(
        np.zeros((d, 1)),
        np.zeros((d, 1)),
        np.eye(1, d, 1).T.copy(),
        np.eye(1, d, 5).copy(),
    )
    wk_sa = np.zeros((d, 1))
    wk_sa[4, 0] = 60.0
    wk_sa[1, 0] = 20.0
    wq_sa = np.zeros((d, 1))
    wq_sa[0, 0] = 1.0
    wv_sa = np.zeros((d, 1))
    wv_sa[4, 0] = 1.0
    wo_sa = np.zeros((1, d))
    wo_sa[0, 213] = 1.0
    h_sa = HeadWeights(wq_sa, wk_sa, wv_sa, wo_sa)

    # PWL t (165) + in_img (4) + 144 tents (432) = 601 neurons
    s = [1.0 / (k + 1.0) for k in range(167)]
    W1_0 = np.zeros((d, 601))
    b1_0 = np.zeros(601)
    W2_0 = np.zeros((601, d))
    b2_0 = np.zeros(d)
    prev = 0.0
    for k in range(165):
        slope = 1.0 / (s[k] - s[k + 1])
        W1_0[5, k] = -1.0
        b1_0[k] = s[k]
        W2_0[k, 6] = slope - prev
        prev = slope
    for idx, (bi, vo) in enumerate(((-1.0, 1.0), (-2.0, -1.0), (-145.0, -1.0), (-146.0, 1.0))):
        W1_0[6, 165 + idx] = 1.0
        b1_0[165 + idx] = bi
        W2_0[165 + idx, 7] = vo
    for k in range(144):
        tk = k + 2
        sk = 1.0 / (tk + 1.0)
        hw = 0.4 * min(sk - 1.0 / (tk + 2.0), 1.0 / tk - sk)
        base = 169 + 3 * k
        for j, (off, sc) in enumerate(((hw, 1.0 / hw), (0.0, -2.0 / hw), (-hw, 1.0 / hw))):
            W1_0[5, base + j] = 1.0
            b1_0[base + j] = -(sk - off)
            W2_0[base + j, 8 + k] = sc
    eh = np.zeros((0, d, 1))
    l0 = LayerWeights(eh, eh, eh, np.zeros((0, 1, d)), W1_0, b1_0, W2_0, b2_0, heads=(h_inv, h_sa))

    # Layer 1: pos_ans + pixel * canonical template (15 unshifted classes only!)
    wq_pa = np.zeros((d, 1))
    wq_pa[0, 0] = 1.0
    wk_pa = np.zeros((d, 1))
    wk_pa[4, 0] = 60.0
    wk_pa[1, 0] = 20.0
    wv_pa = np.zeros((d, 1))
    wv_pa[6, 0] = 1.0
    wo_pa = np.zeros((1, d))
    wo_pa[0, 212] = 1.0
    tpl = np.stack([_hand_template(lbl).flatten() for lbl in _CLS], axis=0)  # (15, 144)
    tbias = -0.5 * np.sum(tpl * tpl, axis=1) / 144.0
    W1_1 = np.zeros((d, 174))
    b1_1 = np.zeros(174)
    W2_1 = np.zeros((174, d))
    b2_1 = np.zeros(d)
    for k in range(144):
        W1_1[2, k] = 1.0
        W1_1[8 + k, k] = 1.0
        b1_1[k] = -1.0
        W2_1[k, 152:167] = tpl[:, k]
    for off in range(10):
        b = 144 + 3 * off
        for j, (bo, sc) in enumerate(((-(off - 1.0), 1.0), (-float(off), -2.0), (-(off + 1.0), 1.0))):
            W1_1[6, b + j] = 1.0
            W1_1[212, b + j] = -1.0
            b1_1[b + j] = bo
            W2_1[b + j, 214 + off] = sc
    l1 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        W1_1,
        b1_1,
        W2_1,
        b2_1,
        heads=(HeadWeights(wq_pa, wk_pa, wv_pa, wo_pa),),
    )

    # Layer 2: uniform pool over 144 pixels -> pooled(15)
    wq_p = np.zeros((d, 15))
    wq_p[0, 0] = math.sqrt(15.0)
    wk_p = np.zeros((d, 15))
    wk_p[7, 0] = 40.0
    wv_p = np.zeros((d, 15))
    wo_p = np.zeros((15, d))
    for ci in range(15):
        wv_p[152 + ci, ci] = 1.0
        wo_p[ci, 167 + ci] = 1.0
    b2_2 = np.zeros(d)
    b2_2[167:182] = tbias
    l2 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        np.zeros((d, 1)),
        np.zeros(1),
        np.zeros((1, d)),
        b2_2,
        heads=(HeadWeights(wq_p, wk_p, wv_p, wo_p),),
    )

    # Layer 3: direct pairwise argmax tournament (15*14*2 = 420 neurons)
    W1_3 = np.zeros((d, 420))
    b1_3 = np.zeros(420)
    W2_3 = np.zeros((420, d))
    b2_3 = np.zeros(d)
    r = 0
    for ci in range(15):
        for cj in range(15):
            if ci == cj:
                continue
            eps = 1e-6 if ci < cj else -1e-6
            for bo, sc in ((0.0, 1.0), (-1.0, -1.0)):
                W1_3[167 + ci, r] = 2000.0
                W1_3[167 + cj, r] = -2000.0
                b1_3[r] = 2000.0 * eps + bo
                W2_3[r, 182 + ci] = sc
                r += 1
    l3 = LayerWeights(eh, eh, eh, np.zeros((0, 1, d)), W1_3, b1_3, W2_3, b2_3, heads=())

    # Layer 4: winner 1-hot
    W1_4 = np.zeros((d, 30))
    b1_4 = np.zeros(30)
    W2_4 = np.zeros((30, d))
    b2_4 = np.zeros(d)
    for ci in range(15):
        W1_4[182 + ci, 2 * ci] = 2.0
        b1_4[2 * ci] = -27.0
        W2_4[2 * ci, 197 + ci] = 1.0
        W1_4[182 + ci, 2 * ci + 1] = 2.0
        b1_4[2 * ci + 1] = -28.0
        W2_4[2 * ci + 1, 197 + ci] = -1.0
    l4 = LayerWeights(eh, eh, eh, np.zeros((0, 1, d)), W1_4, b1_4, W2_4, b2_4, heads=())

    # Layer 5: label emitter
    rows_n = 1 + sum(len(lbl) + 1 for lbl in _CLS)
    W1_5 = np.zeros((d, rows_n))
    b1_5 = np.zeros(rows_n)
    W2_5 = np.zeros((rows_n, d))
    b2_5 = np.zeros(d)
    W1_5[3, 0] = 1.0
    W2_5[0, 224] = 1.0
    r = 1
    for ci, lbl in enumerate(_CLS):
        for off, ch in enumerate(lbl):
            W1_5[197 + ci, r] = 1.0
            W1_5[214 + off, r] = 1.0
            W1_5[213, r] = 1.0
            b1_5[r] = -2.0
            W2_5[r, 226 + ord(ch)] = 1.0
            r += 1
        W1_5[197 + ci, r] = 1.0
        W1_5[214 + len(lbl), r] = 1.0
        W1_5[213, r] = 1.0
        b1_5[r] = -2.0
        W2_5[r, 225] = 1.0
        r += 1
    l5 = LayerWeights(eh, eh, eh, np.zeros((0, 1, d)), W1_5, b1_5, W2_5, b2_5, heads=())

    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    W_U[224, ANS_START] = 40.0
    W_U[225, ANS_END] = 40.0
    for tok in range(128):
        W_U[226 + tok, tok] = 40.0
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2, l3, l4, l5), W_U=W_U, b_U=np.zeros(VOCAB_SIZE))


def build_handwritten_byte_lm(*, boost1: float = 4.0) -> OmniWeights:
    """Direct hand-written 1-gram induction head + pure ASCII structural prior (NO 2-gram head)."""
    # 0=one, 1=bos, 2..9=bits(8), 10=inv, 11=t, 12=t2, 13=tm1, 14..21=prev1_bits(8),
    # 22..277=oh(256), 278..533=vote(256)
    d = 534
    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, 0] = 1.0
    W_E[BOS, 1] = 1.0
    for tok in range(256):
        for b in range(8):
            W_E[tok, 2 + b] = 1.0 if ((tok >> b) & 1) else -1.0
        W_E[tok, 22 + tok] = 1.0

    eh = np.zeros((0, d, 1))
    h_inv = HeadWeights(np.zeros((d, 1)), np.zeros((d, 1)), np.eye(1, d, 1).T.copy(), np.eye(1, d, 10).copy())
    s = [1.0 / (k + 1.0) for k in range(258)]
    W1_0 = np.zeros((d, 256))
    b1_0 = np.zeros(256)
    W2_0 = np.zeros((256, d))
    b2_0 = np.zeros(d)
    pt = pt2 = 0.0
    for k in range(256):
        ds = s[k] - s[k + 1]
        st, st2 = 1.0 / ds, (2.0 * k + 1.0) / ds
        W1_0[10, k] = -1.0
        b1_0[k] = s[k]
        W2_0[k, 11] = st - pt
        W2_0[k, 12] = st2 - pt2
        W2_0[k, 13] = st - pt
        pt, pt2 = st, st2
    b2_0[13] = -1.0
    l0 = LayerWeights(eh, eh, eh, np.zeros((0, 1, d)), W1_0, b1_0, W2_0, b2_0, heads=(h_inv,))

    # Parabolic lag-1 head (d_head=8)
    s8 = math.sqrt(8.0) * 20.0
    wq1 = np.zeros((d, 8))
    wk1 = np.zeros((d, 8))
    wv1 = np.zeros((d, 8))
    wo1 = np.zeros((8, d))
    wq1[13, 0] = 2.0 * s8
    wq1[0, 1] = -s8
    wk1[11, 0] = 1.0
    wk1[12, 1] = 1.0
    for b in range(8):
        wv1[2 + b, b] = 1.0
        wo1[b, 14 + b] = 1.0
    l1 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        np.zeros((d, 1)),
        np.zeros(1),
        np.zeros((1, d)),
        np.zeros(d),
        heads=(HeadWeights(wq1, wk1, wv1, wo1),),
    )

    # 1-gram induction head with BOS fallback
    sq = 4.0 * 16.0
    wq2 = np.zeros((d, 256))
    wk2 = np.zeros((d, 256))
    wv2 = np.zeros((d, 256))
    wo2 = np.zeros((256, d))
    for b in range(8):
        wq2[2 + b, b] = sq
        wk2[14 + b, b] = 1.0
    wq2[0, 8] = 7.0 * sq
    wk2[1, 8] = 1.0
    for tok in range(256):
        wv2[22 + tok, tok] = boost1
        wo2[tok, 278 + tok] = 1.0
    l2 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        np.zeros((d, 1)),
        np.zeros(1),
        np.zeros((1, d)),
        np.zeros(d),
        heads=(HeadWeights(wq2, wk2, wv2, wo2),),
    )

    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    for tok in range(256):
        W_U[278 + tok, tok] = 1.0
        b_U[tok] = 0.0 if (0x20 <= tok <= 0x7E or tok == 0x0A) else -6.0
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2), W_U=W_U, b_U=b_U)
