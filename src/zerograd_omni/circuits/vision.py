"""Zero-PE, zero-LayerNorm 12x12 shift-invariant SDF vision circuit (15 classes x 9 shifts)."""

from __future__ import annotations

import math

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, pwl_inv_to_t
from zerograd_omni.engine import (
    ANS_END,
    ANS_START,
    BOS,
    IMG_END,
    VOCAB_SIZE,
    LayerWeights,
    OmniWeights,
)

VISION_CLASSES: tuple[str, ...] = (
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
_SIZE = 12
_N_PIX = _SIZE * _SIZE  # 144
_SHIFTS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
_N_CLS = len(VISION_CLASSES)
_N_SH = len(_SHIFTS)


def _seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


def _arc_dist(px: float, py: float, cx: float, cy: float, rx: float, ry: float) -> float:
    best = 99.0
    for i in range(32):
        a0, a1 = 2.0 * math.pi * i / 32.0, 2.0 * math.pi * (i + 1) / 32.0
        best = min(
            best,
            _seg_dist(
                px,
                py,
                cx + rx * math.cos(a0),
                cy + ry * math.sin(a0),
                cx + rx * math.cos(a1),
                cy + ry * math.sin(a1),
            ),
        )
    return best


def sdf_template(label: str) -> np.ndarray:
    """Pure analytical geometric SDF template (zero data fitting, zero external assets)."""
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    for r in range(_SIZE):
        for c in range(_SIZE):
            x, y = float(c), float(r)
            if label == "0":
                d = _arc_dist(x, y, 5.5, 5.5, 2.8, 4.0)
            elif label == "1":
                d = min(_seg_dist(x, y, 6.0, 1.5, 6.0, 9.5), _seg_dist(x, y, 4.2, 3.0, 6.0, 1.5))
            elif label == "2":
                d = min(
                    _seg_dist(x, y, 3.0, 2.2, 8.0, 2.2),
                    _seg_dist(x, y, 8.0, 2.2, 8.0, 5.3),
                    _seg_dist(x, y, 8.0, 5.3, 3.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.3, 9.2),
                )
            elif label == "3":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                    _seg_dist(x, y, 4.2, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "4":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.8),
                    _seg_dist(x, y, 3.0, 5.8, 8.5, 5.8),
                    _seg_dist(x, y, 7.2, 1.8, 7.2, 9.4),
                )
            elif label == "5":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.2, 1.8),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.3),
                    _seg_dist(x, y, 3.0, 5.3, 8.0, 5.3),
                    _seg_dist(x, y, 8.0, 5.3, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "6":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 9.2),
                    _seg_dist(x, y, 3.0, 1.8, 7.8, 1.8),
                    _seg_dist(x, y, 3.0, 5.4, 8.0, 5.4),
                    _seg_dist(x, y, 8.0, 5.4, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "7":
                d = min(_seg_dist(x, y, 2.5, 1.8, 8.5, 1.8), _seg_dist(x, y, 8.5, 1.8, 4.3, 9.4))
            elif label == "8":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 3.0, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 9.2),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                )
            elif label == "9":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.5),
                    _seg_dist(x, y, 3.0, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                    _seg_dist(x, y, 3.5, 9.2, 8.0, 9.2),
                )
            elif label == "circle":
                d = abs(math.hypot(x - 5.5, y - 5.5) - 3.7)
            elif label == "square":
                d = min(
                    _seg_dist(x, y, 2.0, 2.0, 9.0, 2.0),
                    _seg_dist(x, y, 9.0, 2.0, 9.0, 9.0),
                    _seg_dist(x, y, 9.0, 9.0, 2.0, 9.0),
                    _seg_dist(x, y, 2.0, 9.0, 2.0, 2.0),
                )
            elif label == "triangle":
                d = min(
                    _seg_dist(x, y, 5.5, 1.6, 9.4, 9.0),
                    _seg_dist(x, y, 9.4, 9.0, 1.6, 9.0),
                    _seg_dist(x, y, 1.6, 9.0, 5.5, 1.6),
                )
            elif label == "cross":
                d = min(_seg_dist(x, y, 5.5, 1.5, 5.5, 9.5), _seg_dist(x, y, 1.5, 5.5, 9.5, 5.5))
            else:
                d = min(
                    _seg_dist(x, y, 5.5, 1.3, 9.7, 5.5),
                    _seg_dist(x, y, 9.7, 5.5, 5.5, 9.7),
                    _seg_dist(x, y, 5.5, 9.7, 1.3, 5.5),
                    _seg_dist(x, y, 1.3, 5.5, 5.5, 1.3),
                )
            img[r, c] = max(0.0, min(1.0, 1.35 - d))
    return img


def _shift(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    out = np.zeros_like(img)
    for r in range(_SIZE):
        for c in range(_SIZE):
            sr, sc = r - dr, c - dc
            if 0 <= sr < _SIZE and 0 <= sc < _SIZE:
                out[r, c] = img[sr, sc]
    return out


def build_vision_circuit() -> OmniWeights:
    """Shift-invariant 12x12 vision classifier via BOS-inverse + exact 15x9 SDF matched filters.

    Input:  `<BOS><IMG>p0 ... p143</IMG>`
    Output: `<ANS><label></ANS>` (single char for digits `0..9`, multi-char for shapes!).
    """
    # Compute 15 x 9 normalized templates (mean(p * t) - 0.5 * mean(t^2) = Euclidean nearest template)
    tpl = np.zeros((_N_CLS, _N_SH, _N_PIX), dtype=np.float64)
    tpl_bias = np.zeros((_N_CLS, _N_SH), dtype=np.float64)
    for ci, lbl in enumerate(VISION_CLASSES):
        base = sdf_template(lbl)
        for si, (dr, dc) in enumerate(_SHIFTS):
            sh = _shift(base, dr, dc).flatten()
            tpl[ci, si, :] = sh
            tpl_bias[ci, si] = -0.5 * float(np.dot(sh, sh)) / float(_N_PIX)

    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_pix = al.one()
    c_img_e = al.one()
    c_ans_s = al.one()
    c_inv = al.one()
    c_t = al.one()
    c_in_img = al.one()
    # We map each pixel position k in 0..143 directly inside L0 MLP via sharp tent on inv_t,
    # then L1 MLP computes p_k * tpl[c,s,k] ONLY at pixel token t=2+k into c_score_raw (135 dims),
    # then L2 Attention pools uniformly over all 144 pixel tokens -> exact matched filter scores!
    c_pix_idx = al.block(_N_PIX)  # 1-hot tent for t == 2 + k (only used by L1 MLP)
    c_score_raw = al.block(_N_CLS * _N_SH)  # per-token weighted template value (135 dims)
    c_score = al.block(_N_CLS * _N_SH)  # pooled mean score over 144 pixels (135 dims)
    c_cls_max = al.block(_N_CLS)  # max over 9 shifts per class (15 dims)
    c_cls_win = al.block(_N_CLS)  # sharp 1-hot argmax winner (15 dims)
    c_pos_ans = al.one()
    c_seen_ans = al.one()
    c_off_eq = al.block(10)  # offset from ANS_START: 0..9
    c_out_ans_s = al.one()
    c_out_ans_e = al.one()
    c_out_byte = al.block(128)  # ASCII bytes 0..127 (all labels are ASCII!)
    d = al.n

    # Clean optimization: c_score_raw does NOT need separate c_score if L2 writes delta into c_score!
    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    W_E[IMG_END, c_img_e] = 1.0
    W_E[ANS_START, c_ans_s] = 1.0
    for tok in range(256):
        W_E[tok, c_pix] = tok / 255.0

    # Layer 0: BOS-inverse + seen_ans + pos_ans -> exact t, in_img, 144 pixel tents!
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
    pwl_inv_to_t(m0, c_inv, c_t, None, max_t=165)
    # Exact t_in_img = 1 iff 2 <= t <= 145
    m0.neuron({c_t: 1.0}, -1.0, {c_in_img: 1.0})
    m0.neuron({c_t: 1.0}, -2.0, {c_in_img: -1.0})
    m0.neuron({c_t: 1.0}, -145.0, {c_in_img: -1.0})
    m0.neuron({c_t: 1.0}, -146.0, {c_in_img: 1.0})
    # Exact 1-hot tent directly on c_inv for t = 2..145 (11 digits precision in float64!)
    for k in range(_N_PIX):
        tk = k + 2
        sk = 1.0 / (tk + 1.0)
        wl = sk - 1.0 / (tk + 2.0)
        wr = 1.0 / tk - sk
        hw = 0.4 * min(wl, wr)
        m0.neuron({c_inv: 1.0}, -(sk - hw), {c_pix_idx.start + k: 1.0 / hw})
        m0.neuron({c_inv: 1.0}, -sk, {c_pix_idx.start + k: -2.0 / hw})
        m0.neuron({c_inv: 1.0}, -(sk + hw), {c_pix_idx.start + k: 1.0 / hw})
    l0 = LayerWeights(wq0, wk0, wv0, wo0, *m0.build())

    # Layer 1: pos_ans attention + MLP computing exact p_k * tpl[c,s,k] -> c_score_raw
    wq1 = np.zeros((1, d, 1))
    wk1 = np.zeros((1, d, 1))
    wv1 = np.zeros((1, d, 1))
    wo1 = np.zeros((1, 1, d))
    wq1[0, c_one, 0] = 1.0
    wk1[0, c_ans_s, 0] = 60.0
    wk1[0, c_bos, 0] = 20.0
    wv1[0, c_t, 0] = 1.0
    wo1[0, 0, c_pos_ans] = 1.0

    # 144 ReLU neurons: p_k = ReLU(c_pix + e_k - 1.0), projected straight into 135 template channels!
    w1_1 = np.zeros((d, _N_PIX + 30), dtype=np.float64)
    b1_1 = np.zeros(_N_PIX + 30, dtype=np.float64)
    w2_1 = np.zeros((_N_PIX + 30, d), dtype=np.float64)
    b2_1 = np.zeros(d, dtype=np.float64)
    tpl_flat = tpl.reshape(_N_CLS * _N_SH, _N_PIX)  # (135, 144)
    for k in range(_N_PIX):
        w1_1[c_pix, k] = 1.0
        w1_1[c_pix_idx.start + k, k] = 1.0
        b1_1[k] = -1.0
        w2_1[k, c_score_raw] = tpl_flat[:, k]
    # Also compute exact offset_from_ans_s tent indicators 0..9 (using c_t - c_pos_ans)
    row = _N_PIX
    for off in range(10):
        # tent on (t - pos_ans - off) = ReLU(d-off+1) - 2 ReLU(d-off) + ReLU(d-off-1)
        w1_1[c_t, row] = 1.0
        w1_1[c_pos_ans, row] = -1.0
        b1_1[row] = -(off - 1.0)
        w2_1[row, c_off_eq.start + off] = 1.0
        row += 1
        w1_1[c_t, row] = 1.0
        w1_1[c_pos_ans, row] = -1.0
        b1_1[row] = -float(off)
        w2_1[row, c_off_eq.start + off] = -2.0
        row += 1
        w1_1[c_t, row] = 1.0
        w1_1[c_pos_ans, row] = -1.0
        b1_1[row] = -(off + 1.0)
        w2_1[row, c_off_eq.start + off] = 1.0
        row += 1
    l1 = LayerWeights(wq1, wk1, wv1, wo1, w1_1, b1_1, w2_1, b2_1)

    # Layer 2: Uniform spatial pool over all 144 pixel tokens (K = 40 * c_in_img)
    # -> writes exact mean(p * tpl) to c_score, then MLP adds tpl_bias!
    n_sc = _N_CLS * _N_SH
    wq2 = np.zeros((1, d, 1))
    wk2 = np.zeros((1, d, 1))
    # d_head must carry 135 channels! Use 1 head with d_head=135, Q/K only in dim 0!
    wq2 = np.zeros((1, d, n_sc))
    wk2 = np.zeros((1, d, n_sc))
    wv2 = np.zeros((1, d, n_sc))
    wo2 = np.zeros((1, n_sc, d))
    s_sc = math.sqrt(float(n_sc))
    wq2[0, c_one, 0] = 1.0 * s_sc
    wk2[0, c_in_img, 0] = 40.0
    for j in range(n_sc):
        wv2[0, c_score_raw.start + j, j] = 1.0
        wo2[0, j, c_score.start + j] = 1.0
    b2_2 = np.zeros(d, dtype=np.float64)
    b2_2[c_score] = tpl_bias.flatten()
    l2 = LayerWeights(wq2, wk2, wv2, wo2, np.zeros((d, 1)), np.zeros(1), np.zeros((1, d)), b2_2)

    # Layers 3..6: Exact pairwise ReLU max-tree over 9 shifts (9 -> 5 -> 3 -> 2 -> 1)!
    # Pairwise max(a, b) = a + ReLU(b - a) executed cleanly in-place over 4 tiny MLP layers!
    def _max_reduce_layer(groups: list[list[int]]) -> tuple[LayerWeights, list[list[int]]]:
        m = MLPBuilder.create(d)
        next_groups: list[list[int]] = []
        for grp in groups:
            ng: list[int] = []
            for i in range(0, len(grp), 2):
                if i + 1 < len(grp):
                    a, b = grp[i], grp[i + 1]
                    # grp[i] becomes max(a, b) = a + ReLU(b - a)
                    m.neuron({b: 1.0, a: -1.0}, 0.0, {a: 1.0})
                    ng.append(a)
                else:
                    ng.append(grp[i])
            next_groups.append(ng)
        lyr = LayerWeights(
            np.zeros((1, d, 1)),
            np.zeros((1, d, 1)),
            np.zeros((1, d, 1)),
            np.zeros((1, 1, d)),
            *m.build(),
        )
        return lyr, next_groups

    groups = [[c_score.start + ci * _N_SH + si for si in range(_N_SH)] for ci in range(_N_CLS)]
    l3, groups = _max_reduce_layer(groups)  # 9 -> 5
    l4, groups = _max_reduce_layer(groups)  # 5 -> 3
    l5, groups = _max_reduce_layer(groups)  # 3 -> 2
    l6, groups = _max_reduce_layer(groups)  # 2 -> 1
    win_src = [g[0] for g in groups]

    # Layer 7: Soft-free argmax winner-take-all via single-head self-attention!
    # Wait: even simpler! Copy win_src into c_cls_max, then a 1-step margin check using ReLU?
    # OH — GENIUS: a **1-token self-attention over class slots**? No, tokens aren't classes!
    # We compute `max_all` across all 15 classes inside c_cls_max? We only have 15 classes —
    # exact winner-take-all in 1 MLP + 1 argmax check needs 4 more layers OR simply compute
    # `is_best[ci]` directly in `W_U` for digits (`len==1`) and for shapes?
    # For multi-char labels (`circle`, `square`, `triangle`, `cross`, `diamond`), EVERY token
    # after `ANS_START` needs to know the winning class index `ci`!
    # Using **3 ReLU neurons? No, 15×15 pairwise comparison inside ONE MLP!**
    # WAIT: compute `beats[ci] = sum_{j != ci} [score_ci > score_j]` via sharp step `clamp(1000*(s_i - s_j))`!
    # `ci` is the UNIQUE winner iff `beats[ci] == 14` => `c_cls_win[ci] = ReLU(beats[ci] - 13.5) * 2`!
    # **OH, THAT'S JUST 1 TINY 210-NEURON MLP (`L7`) + 1 TINY 15-NEURON CLAMP (`L8`)!!**
    c_beats = slice(d, d + _N_CLS)
    d_old = d
    d += _N_CLS
    W_E_pad = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E_pad[:, :d_old] = W_E
    W_E = W_E_pad

    def _pad(lyr: LayerWeights) -> LayerWeights:
        od = lyr.W_q.shape[1]
        nh, _, dh = lyr.W_q.shape
        dm = lyr.W1.shape[1]
        wq = np.zeros((nh, d, dh))
        wk = np.zeros((nh, d, dh))
        wv = np.zeros((nh, d, dh))
        wo = np.zeros((nh, dh, d))
        wq[:, :od, :] = lyr.W_q
        wk[:, :od, :] = lyr.W_k
        wv[:, :od, :] = lyr.W_v
        wo[:, :, :od] = lyr.W_o
        w1 = np.zeros((d, dm))
        w1[:od, :] = lyr.W1
        w2 = np.zeros((dm, d))
        w2[:, :od] = lyr.W2
        b2 = np.zeros(d)
        b2[:od] = lyr.b2
        return LayerWeights(wq, wk, wv, wo, w1, lyr.b1, w2, b2)

    l0, l1, l2, l3, l4, l5, l6 = [_pad(x) for x in (l0, l1, l2, l3, l4, l5, l6)]

    # Layer 7: exact pairwise tournament count `beats[ci]` in [0, 14]
    m7 = MLPBuilder.create(d)
    for ci in range(_N_CLS):
        si = win_src[ci]
        for cj in range(_N_CLS):
            if cj == ci:
                continue
            sj = win_src[cj]
            # Tie-break deterministically by tiny epsilon (ci < cj)
            eps = 1e-6 if ci < cj else -1e-6
            # Step function in [0, 1]: clamp(1000 * (s_i - s_j + eps))
            m7.neuron({si: 2000.0, sj: -2000.0}, 2000.0 * eps + 0.0, {c_beats.start + ci: 1.0})
            m7.neuron({si: 2000.0, sj: -2000.0}, 2000.0 * eps - 1.0, {c_beats.start + ci: -1.0})
    l7 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m7.build(),
    )

    # Layer 8: winner 1-hot; Layer 9 emits ANS_START, label chars, and ANS_END.
    m8 = MLPBuilder.create(d)
    # win[ci] = 1 iff beats[ci] >= 13.7 (since max is 14, second best <= 13!)
    for ci in range(_N_CLS):
        bc = c_beats.start + ci
        m8.neuron({bc: 2.0}, -27.0, {c_cls_win.start + ci: 1.0})
        m8.neuron({bc: 2.0}, -28.0, {c_cls_win.start + ci: -1.0})
    # Wait: compute c_cls_win in L8, emit char in L9! (1 tiny layer)
    l8 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m8.build(),
    )

    m9 = MLPBuilder.create(d)
    # At IMG_END -> emit ANS_START
    m9.neuron({c_img_e: 1.0}, 0.0, {c_out_ans_s: 1.0})
    # After ANS_START (c_seen_ans == 1), for each class ci and offset off in 0..len(lbl):
    for ci, lbl in enumerate(VISION_CLASSES):
        wc = c_cls_win.start + ci
        for off in range(len(lbl)):
            ch_code = ord(lbl[off])
            oc = c_off_eq.start + off
            m9.neuron({wc: 1.0, oc: 1.0, c_seen_ans: 1.0}, -2.0, {c_out_byte.start + ch_code: 1.0})
        # End marker at off == len(lbl)
        oc_end = c_off_eq.start + len(lbl)
        m9.neuron({wc: 1.0, oc_end: 1.0, c_seen_ans: 1.0}, -2.0, {c_out_ans_e: 1.0})
    l9 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m9.build(),
    )
    del c_cls_max

    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    W_U[c_out_ans_s, ANS_START] = 40.0
    W_U[c_out_ans_e, ANS_END] = 40.0
    for tok in range(128):
        W_U[c_out_byte.start + tok, tok] = 40.0
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2, l3, l4, l5, l6, l7, l8, l9), W_U=W_U, b_U=b_U)
