import numpy as np
from zerograd_omni.engine import BOS, VOCAB_SIZE, HeadWeights, LayerWeights, OmniWeights

PROTO = np.array(
    [
        [0.414981, 1.023929, 1.703262, 2.431845, 3.200335, 4.003480],
        [0.408677, 0.998922, 1.671282, 2.391966, 3.151067, 3.945865],
        [0.417449, 1.025085, 1.696227, 2.417225, 3.179149, 3.978855],
        [0.422172, 1.032243, 1.701306, 2.430202, 3.198788, 4.000737],
        [0.407751, 0.993674, 1.668654, 2.400331, 3.178914, 3.987314],
        [0.426399, 1.043168, 1.722435, 2.457408, 3.223976, 4.021003],
        [0.414981, 1.021756, 1.696419, 2.429697, 3.206689, 4.015427],
        [0.427147, 1.046000, 1.712250, 2.431616, 3.191109, 3.982209],
        [0.414193, 1.018695, 1.698266, 2.433229, 3.208593, 4.015730],
        [0.417499, 1.025736, 1.701178, 2.436039, 3.210545, 4.018517],
        [0.412104, 1.018205, 1.701959, 2.431925, 3.200931, 4.004992],
        [0.427597, 1.059408, 1.734706, 2.463208, 3.231700, 4.039346],
        [0.409325, 1.000320, 1.675791, 2.404401, 3.172980, 3.979254],
        [0.410488, 1.004518, 1.684947, 2.444878, 3.248620, 4.076153],
        [0.409325, 1.000373, 1.675916, 2.404558, 3.173080, 3.973191],
    ],
    dtype=np.float64,
)

CLASS_TOKENS = (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 111, 113, 116, 120, 100)

# Small class-logit offsets calibrated around the closest prototype pairs:
# 0/circle, 2/3, 6/9, 8/{6,9}, and triangle/diamond.
CLASS_BIAS = np.array(
    [
        0.08, 0.00, 0.10, -0.03, 0.00,
        0.00, 0.08, 0.00, 0.16, -0.04,
        -0.04, 0.00, 0.08, 0.00, -0.04,
    ],
    dtype=np.float64,
)

N_POS = 147
ALPHA = 19.0
SHIFT_SCALE = 147.0
ROUND_BONUS = 0.5
VERT_BONUS = 0.5

N_CLASS = len(CLASS_TOKENS)
N_BAND = 6
N_KNOTS = 16
DELTA = 0.25
N_SHP = N_BAND - 1

ENS2 = 0.5

POS_LO = 2
POS_HI = 145
N_CODE = POS_HI - POS_LO + 1


def _robust_scale(mat):
    med = np.median(mat, axis=0)
    mad = np.mean(np.abs(mat - med), axis=0)
    spread = 0.5 * (np.std(mat, axis=0) + 1.4826 * mad)
    return np.maximum(spread, 3.0e-3)


def build_circuit() -> OmniWeights:
    d_model = 350

    d_pix, d_bos, d_inv = 0, 1, 2
    d_cum = 3
    d_nb = 9
    d_band = 20
    d_score = 30
    d_edge = 45
    d_cnt = 50
    d_abs = 54
    d_rnd = 55
    d_vrt = 56
    d_oh = 60
    d_absz = 210
    d_shp = 320
    d_score2 = 330

    W_E = np.zeros((VOCAB_SIZE, d_model))
    for tok in range(128, 256):
        W_E[tok, d_pix] = 1.0
    W_E[BOS, d_bos] = 1.0

    # Layer 0: prefix-band features and one-hot position code.
    h0_v = np.zeros((d_model, 1))
    h0_v[d_bos, 0] = 1.0
    h0_o = np.zeros((1, d_model))
    h0_o[0, d_inv] = 1.0

    n0 = N_BAND + 3 * N_CODE
    W1_0 = np.zeros((d_model, n0))
    b1_0 = np.zeros((n0,))
    W2_0 = np.zeros((n0, d_model))

    for f in range(N_BAND):
        W1_0[d_pix, f] = 1.0
        W1_0[d_inv, f] = float(27 + 24 * f)
        b1_0[f] = -2.0
        W2_0[f, d_cum + f] = 1.0

    h = N_BAND
    for p in range(POS_LO, POS_HI + 1):
        a = 1.0 / (p + 2.0)
        b = 1.0 / (p + 1.0)
        c = 1.0 / p
        col = d_oh + (p - POS_LO)

        W1_0[d_inv, h] = 1.0
        b1_0[h] = -a
        W2_0[h, col] = 1.0 / (b - a)
        h += 1

        W1_0[d_inv, h] = 1.0
        b1_0[h] = -b
        W2_0[h, col] = -(c - a) / ((c - b) * (b - a))
        h += 1

        W1_0[d_inv, h] = 1.0
        b1_0[h] = -c
        W2_0[h, col] = 1.0 / (c - b)
        h += 1

    layer0 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_0,
        b1=b1_0,
        W2=W2_0,
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=h0_v,
                W_o=h0_o,
            ),
        ),
    )

    # Layer 1: band scores, profile-shape scores, neighbour features and gates.
    band_proto = np.concatenate((PROTO[:, :1], np.diff(PROTO, axis=1)), axis=1)
    band_scale = _robust_scale(band_proto)

    shp_proto = band_proto[:, 1:] - band_proto[:, :-1]
    shp_scale = _robust_scale(shp_proto)

    knots = (np.arange(N_KNOTS, dtype=np.float64) + 0.5) * DELTA
    l1_weight = 0.35
    square_weight = 1.0

    n_pairs = N_CLASS * N_BAND
    n_shp_pairs = N_CLASS * N_SHP
    per_shp = 2 + 2 * N_KNOTS
    h2_base = 2 * n_pairs + 4
    n_hidden = h2_base + n_shp_pairs * per_shp
    W1_1 = np.zeros((d_model, n_hidden))
    b1_1 = np.zeros((n_hidden,))
    W2_1 = np.zeros((n_hidden, d_model))

    for c in range(N_CLASS):
        for j in range(N_BAND):
            q = band_proto[c, j]
            s = band_scale[j]
            pair = c * N_BAND + j
            u = 2 * pair

            W1_1[d_band + j, u] = 1.0 / s
            b1_1[u] = -q / s
            W2_1[u, d_absz + pair] = 1.0
            W2_1[u, d_score + c] = -l1_weight

            W1_1[d_band + j, u + 1] = -1.0 / s
            b1_1[u + 1] = q / s
            W2_1[u + 1, d_absz + pair] = 1.0
            W2_1[u + 1, d_score + c] = -l1_weight

    for c in range(N_CLASS):
        for j in range(N_SHP):
            q = shp_proto[c, j]
            s = shp_scale[j]
            pair = c * N_SHP + j
            u = h2_base + pair * per_shp

            W1_1[d_shp + j, u] = 1.0 / s
            b1_1[u] = -q / s
            W2_1[u, d_score2 + c] = -l1_weight

            W1_1[d_shp + j, u + 1] = -1.0 / s
            b1_1[u + 1] = q / s
            W2_1[u + 1, d_score2 + c] = -l1_weight

            for kn, knot in enumerate(knots):
                a = u + 2 + 2 * kn
                W1_1[d_shp + j, a] = 1.0 / s
                b1_1[a] = -q / s - knot
                W2_1[a, d_score2 + c] = -2.0 * DELTA * square_weight

                W1_1[d_shp + j, a + 1] = -1.0 / s
                b1_1[a + 1] = q / s - knot
                W2_1[a + 1, d_score2 + c] = -2.0 * DELTA * square_weight

    heads1 = []
    for j in range(N_BAND):
        h_v = np.zeros((d_model, 1))
        h_v[d_cum + j, 0] = 1.0
        if j > 0:
            h_v[d_cum + j - 1, 0] = -1.0
        h_o = np.zeros((1, d_model))
        h_o[0, d_band + j] = 1.0
        heads1.append(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=h_v,
                W_o=h_o,
            )
        )

    for j in range(N_SHP):
        h_v = np.zeros((d_model, 1))
        h_v[d_cum + j + 1, 0] = 1.0
        h_v[d_cum + j, 0] = -2.0
        if j > 0:
            h_v[d_cum + j - 1, 0] = 1.0
        h_o = np.zeros((1, d_model))
        h_o[0, d_shp + j] = 1.0
        heads1.append(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=h_v,
                W_o=h_o,
            )
        )

    offsets = (1, 12, 11, 13)
    col0 = [2 + 12 * r for r in range(12)]
    col11 = [13 + 12 * r for r in range(12)]
    invalid = (
        col0,
        list(range(2, 14)),
        list(range(2, 14)) + col11,
        list(range(2, 15)) + col0,
    )

    for k, off in enumerate(offsets):
        wq = np.zeros((d_model, N_POS))
        wk = np.zeros((d_model, N_POS))
        for t in range(POS_LO, POS_HI + 1):
            wq[d_oh + (t - POS_LO), t] = ALPHA
        for p in range(POS_LO, POS_HI + 1):
            t = p + off
            if t <= POS_HI:
                wk[d_oh + (p - POS_LO), t] = ALPHA

        wv = np.zeros((d_model, 1))
        wv[d_pix, 0] = 1.0
        wo = np.zeros((1, d_model))
        wo[0, d_nb + k] = 1.0
        heads1.append(HeadWeights(W_q=wq, W_k=wk, W_v=wv, W_o=wo))

        u = 2 * n_pairs + k
        W1_1[d_pix, u] = 1.0
        W1_1[d_nb + k, u] = 1.0
        b1_1[u] = -1.0
        for j in invalid[k]:
            W1_1[d_oh + (j - POS_LO), u] = -1.0
        W2_1[u, d_edge + k] = 1.0

    layer1 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_1,
        b1=b1_1,
        W2=W2_1,
        b2=np.zeros((d_model,)),
        heads=tuple(heads1),
    )

    # Layer 2: square terms and stroke-pair aggregation.
    n2 = n_pairs * N_KNOTS + 2
    W1_2 = np.zeros((d_model, n2))
    b1_2 = np.zeros((n2,))
    W2_2 = np.zeros((n2, d_model))

    h = 0
    for c in range(N_CLASS):
        for j in range(N_BAND):
            pair = c * N_BAND + j
            for knot in knots:
                W1_2[d_absz + pair, h] = 1.0
                b1_2[h] = -knot
                W2_2[h, d_score + c] = -2.0 * DELTA * square_weight
                h += 1

    v2 = np.zeros((d_model, 4))
    o2 = np.zeros((4, d_model))
    for k in range(4):
        v2[d_edge + k, k] = 1.0
        o2[k, d_cnt + k] = SHIFT_SCALE

    W1_2[d_cnt + 2, h] = 1.0
    W1_2[d_cnt + 3, h] = -1.0
    W2_2[h, d_abs] = 1.0
    h += 1
    W1_2[d_cnt + 3, h] = 1.0
    W1_2[d_cnt + 2, h] = -1.0
    W2_2[h, d_abs] = 1.0
    h += 1

    layer2 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_2,
        b1=b1_2,
        W2=W2_2,
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 4)),
                W_k=np.zeros((d_model, 4)),
                W_v=v2,
                W_o=o2,
            ),
        ),
    )

    # Layer 3: orientation read-outs.
    W1_3 = np.zeros((d_model, 4))
    W2_3 = np.zeros((4, d_model))

    W1_3[d_cnt + 2, 0] = 1.0
    W1_3[d_cnt + 3, 0] = 1.0
    W1_3[d_abs, 0] = -1.0
    W1_3[d_cnt + 0, 0] = -0.4
    W1_3[d_cnt + 1, 0] = -0.4
    W2_3[0, d_rnd] = 1.0

    W1_3[d_cnt + 2, 1] = 1.0
    W1_3[d_cnt + 3, 1] = 1.0
    W1_3[d_abs, 1] = -1.0
    W1_3[d_cnt + 0, 1] = -1.0
    W1_3[d_cnt + 1, 1] = -1.0
    W2_3[1, d_rnd] = -2.0

    W1_3[d_cnt + 1, 2] = 1.0
    W1_3[d_cnt + 0, 2] = -1.0
    W2_3[2, d_vrt] = 1.0

    W1_3[d_cnt + 1, 3] = 1.0
    W1_3[d_cnt + 0, 3] = -1.5
    W2_3[3, d_vrt] = -2.0

    layer3 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_3,
        b1=np.zeros((4,)),
        W2=W2_3,
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=np.zeros((d_model, 1)),
                W_o=np.zeros((1, d_model)),
            ),
        ),
    )

    # Read-out with calibrated per-class offsets.
    W_U = np.zeros((d_model, VOCAB_SIZE))
    b_U = np.zeros((VOCAB_SIZE,))
    for c, token in enumerate(CLASS_TOKENS):
        W_U[d_score + c, token] = 1.0
        W_U[d_score2 + c, token] = ENS2
        b_U[token] = CLASS_BIAS[c]
    W_U[d_rnd, 111] = ROUND_BONUS
    W_U[d_vrt, 48] = VERT_BONUS

    return OmniWeights(
        W_E=W_E,
        layers=(layer0, layer1, layer2, layer3),
        W_U=W_U,
        b_U=b_U,
    )