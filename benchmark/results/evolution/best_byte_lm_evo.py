"""byte_lm_evo gen-8 worker-0: position-shifted 2-gram and 3-gram induction.

The calibrated domain prior, reciprocal-position PWL, decaying cache, gated
induction ensemble, and PWL-log readout are retained.  The structural change is
a compact byte-code context bus built by three position-recency shift stages:

* layer 1 shifts the current byte code to the previous position;
* layer 2 shifts that code once more to obtain the previous-previous byte;
* layer 3 shifts it again to obtain the previous-third byte.

The final layer keeps the cache and 1-gram head, and adds independent 2-gram
and 3-gram copy heads.  The shifted codes are only used for matching; copied
values remain exact byte one-hot vectors, so the readout still sees a proper
probability mixture.
"""

import math
import numpy as np
from zerograd_omni.engine import BOS, VOCAB_SIZE, HeadWeights, LayerWeights, OmniWeights


def build_circuit() -> OmniWeights:
    d_model = 580
    R = 20

    C_IN = 0          # 0..255    input byte one-hot and logit channels
    C_M = 256         # 256..511  copied-byte mixture
    C_C1 = 512        # 512..531  previous-byte code
    C_C2 = 532        # 532..551  previous-previous-byte code
    C_C3 = 552        # 552..571  previous-third-byte code
    C_BOS = 572
    C_INV = 573       # u = 1 / (t + 1)
    C_ONE = 574       # constant one
    C_POS = 575       # p ~ t + 1
    C_G3 = 576        # ReLU(3 - p)
    C_G4 = 577        # ReLU(4 - p)
    C_G5 = 578        # ReLU(5 - p)

    W_E = np.zeros((VOCAB_SIZE, d_model))
    W_E[:256, C_IN:C_IN + 256] = np.eye(256)
    W_E[BOS, C_BOS] = 1.0

    EN = {
        32: 160.0, 10: 10.0, 13: 0.5, 9: 0.2,
        101: 101.6, 116: 72.8, 97: 65.6, 111: 60.0, 105: 56.0, 110: 53.6,
        115: 50.4, 104: 48.8, 114: 48.0, 100: 34.4, 108: 32.0, 99: 22.4,
        117: 22.4, 109: 19.2, 119: 19.2, 102: 17.6, 103: 16.0, 121: 16.0,
        112: 15.2, 98: 12.0, 118: 8.0, 107: 6.4, 106: 1.2, 120: 1.2,
        113: 0.8, 122: 0.56,
        44: 8.0, 46: 8.0, 39: 3.0, 45: 2.0, 34: 2.0, 59: 1.0, 58: 1.0,
        63: 1.0, 33: 0.5, 40: 0.3, 41: 0.3, 95: 0.3, 61: 0.2, 47: 0.2,
        43: 0.2, 42: 0.2,
        48: 0.3, 49: 0.3, 50: 0.3, 51: 0.3, 52: 0.3,
        53: 0.3, 54: 0.3, 55: 0.3, 56: 0.3, 57: 0.3,
    }
    PY = {
        32: 200.0, 10: 75.0, 9: 4.0, 13: 0.5,
        101: 60.0, 116: 45.0, 97: 42.0, 115: 42.0, 114: 40.0, 105: 40.0,
        110: 38.0, 111: 35.0, 108: 30.0, 102: 22.0, 100: 22.0, 99: 20.0,
        112: 18.0, 117: 16.0, 109: 15.0, 120: 12.0, 103: 10.0, 104: 10.0,
        98: 8.0, 121: 8.0, 119: 6.0, 118: 5.0, 107: 4.0, 106: 1.0,
        113: 1.0, 122: 1.0,
        95: 25.0, 40: 14.0, 41: 14.0, 46: 18.0, 44: 12.0, 58: 14.0,
        61: 20.0, 39: 10.0, 34: 8.0, 35: 5.0, 91: 5.0, 93: 5.0,
        123: 2.0, 125: 2.0, 62: 5.0, 60: 4.0, 43: 4.0, 45: 4.0,
        42: 3.0, 47: 3.0, 33: 2.0, 64: 1.0, 37: 2.0, 38: 1.0, 124: 1.0,
        92: 1.0, 96: 0.5, 126: 0.3, 59: 0.5, 63: 0.3, 36: 0.2,
        48: 10.0, 49: 8.0, 50: 5.0, 51: 4.0, 52: 3.0,
        53: 3.0, 54: 2.0, 55: 2.0, 56: 2.0, 57: 2.0,
    }
    LOG = {
        32: 190.0, 10: 15.0, 9: 2.0, 13: 1.0,
        48: 22.0, 49: 22.0, 50: 22.0, 51: 22.0, 52: 22.0,
        53: 22.0, 54: 22.0, 55: 22.0, 56: 22.0, 57: 22.0,
        58: 40.0, 45: 25.0, 46: 30.0, 44: 10.0, 91: 12.0, 93: 12.0,
        61: 15.0, 47: 10.0, 95: 8.0, 40: 5.0, 41: 5.0,
        101: 35.0, 116: 25.0, 97: 25.0, 111: 25.0, 105: 22.0, 110: 22.0,
        115: 22.0, 114: 20.0, 108: 15.0, 99: 15.0, 100: 15.0, 109: 12.0,
        117: 10.0, 112: 10.0, 102: 8.0, 103: 8.0, 98: 6.0, 104: 6.0,
        121: 5.0, 118: 5.0, 119: 5.0, 107: 4.0, 120: 3.0, 106: 2.0,
        113: 1.0, 122: 1.0,
        73: 10.0, 78: 8.0, 70: 5.0, 79: 5.0, 69: 5.0, 82: 4.0, 87: 4.0,
        65: 4.0, 83: 4.0, 68: 3.0, 67: 3.0, 84: 3.0, 76: 3.0, 77: 2.0,
        80: 2.0, 85: 2.0, 66: 2.0, 71: 2.0, 72: 1.0, 88: 1.0, 89: 1.0,
        75: 1.0, 86: 1.0, 74: 1.0, 81: 0.5, 90: 0.5,
        43: 5.0, 37: 3.0, 35: 2.0, 34: 2.0, 39: 2.0, 42: 2.0, 64: 1.0,
        38: 1.0, 124: 1.0, 60: 1.0, 62: 1.0, 92: 1.0, 59: 1.0, 123: 1.0,
        125: 1.0, 94: 1.0, 63: 0.5, 33: 0.5, 36: 0.5, 126: 0.3, 96: 0.3,
    }

    def norm(tab):
        v = np.zeros((256,), dtype=np.float64)
        for code, freq in tab.items():
            v[code] = freq
        v = v / np.sum(v)
        floor = np.full((256,), 3e-5, dtype=np.float64)
        for code in list(range(32, 127)) + [9, 10, 13]:
            floor[code] = 4e-4
        v = np.maximum(v, floor)
        return v / np.sum(v)

    domain_priors = np.stack((norm(EN), norm(PY), norm(LOG)))
    domain_priors = domain_priors ** 1.06
    domain_priors = domain_priors / np.sum(domain_priors, axis=1, keepdims=True)
    p_prior = np.mean(domain_priors, axis=0)

    ratio = np.log((domain_priors + 1e-4) / (p_prior[None, :] + 1e-4))
    ratio = np.clip(ratio, -1.5, 1.5)
    prior_context_scale = 0.025
    prior_context_offset = 2.5
    prior_context_slope = 1.5
    prior_context = prior_context_scale * (
        domain_priors.T @ (prior_context_slope * ratio)
    )
    prior_base = 0.04 * p_prior + prior_context_scale * prior_context_offset * np.sum(
        domain_priors, axis=0
    )
    prior_position = 0.35 * p_prior

    TIER_EXPONENT = 1.30
    PRIOR_TILT = 0.40
    tier_prior = p_prior ** TIER_EXPONENT
    tier_prior = tier_prior / np.sum(tier_prior)
    prior_log_tilt = PRIOR_TILT * np.log(tier_prior / p_prior)

    # ------------------------------------------------------------------
    # Deterministic compact byte code.  The first eight coordinates are the
    # byte bits; the remaining coordinates are parity checks.
    # ------------------------------------------------------------------
    code_masks = (
        1, 2, 4, 8, 16, 32, 64, 128,
        255, 254, 253, 251, 247, 239, 223, 191, 127, 85, 170, 51,
    )
    code = np.empty((256, R), dtype=np.float64)
    for i in range(256):
        for j, mask in enumerate(code_masks):
            z = i & mask
            bit = 0
            while z:
                bit ^= z & 1
                z >>= 1
            code[i, j] = 1.0 if bit else -1.0

    # ---------------- layer 0: reciprocal-position PWL ----------------------
    K = 160
    ratio_grid = 1.06
    b = np.array([ratio_grid ** (-i) for i in range(K + 2)], dtype=np.float64)
    slope = -1.0 / (b[:-1] * b[1:])
    hinge = slope[:-1] - slope[1:]
    lin = slope[K]
    off = 1.0 - lin - float(np.sum(hinge * (1.0 - b[1:K + 1])))

    d_mlp0 = K + 2
    W1 = np.zeros((d_model, d_mlp0))
    b1 = np.zeros(d_mlp0)
    W2 = np.zeros((d_mlp0, d_model))
    for j in range(K):
        W1[C_INV, j] = 1.0
        b1[j] = -b[j + 1]
        W2[j, C_POS] = hinge[j]
    W1[C_INV, K] = 1.0
    W2[K, C_POS] = lin
    b1[K + 1] = 1.0
    W2[K + 1, C_POS] = off
    b2 = np.zeros(d_model)
    b2[C_ONE] = 1.0

    hu_v = np.zeros((d_model, 1))
    hu_v[C_BOS, 0] = 1.0
    hu_o = np.zeros((1, d_model))
    hu_o[0, C_INV] = 1.0
    layer0 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=hu_v,
                W_o=hu_o,
            ),
        ),
    )

    # ---------------- layers 1..3: position-recency code shifts -------------
    beta = 0.01
    shift_scale = 1.0 / beta
    shift_cancel = (1.0 - beta) / beta

    def shift_layer(source, target, with_gates):
        d_head = R + 1
        sc = math.sqrt(float(d_head))

        qq = np.zeros((d_model, d_head))
        kk = np.zeros((d_model, d_head))
        vv = np.zeros((d_model, d_head))
        oo = np.zeros((d_head, d_model))

        qq[C_ONE, 0] = -math.log(beta) * sc
        kk[C_POS, 0] = 1.0

        if source == C_IN:
            vv[C_IN:C_IN + 256, 1:1 + R] = code
        else:
            vv[source:source + R, 1:1 + R] = np.eye(R)
        oo[1:1 + R, target:target + R] = shift_scale * np.eye(R)

        d_mlp = 2 * R + (3 if with_gates else 0)
        W1s = np.zeros((d_model, d_mlp))
        b1s = np.zeros(d_mlp)
        W2s = np.zeros((d_mlp, d_model))

        for j in range(R):
            u = 2 * j
            if source == C_IN:
                W1s[C_IN:C_IN + 256, u] = code[:, j]
                W1s[C_IN:C_IN + 256, u + 1] = -code[:, j]
            else:
                W1s[source + j, u] = 1.0
                W1s[source + j, u + 1] = -1.0
            W2s[u, target + j] = -shift_cancel
            W2s[u + 1, target + j] = shift_cancel

        if with_gates:
            gate_specs = ((C_G3, 3.0), (C_G4, 4.0), (C_G5, 5.0))
            for u, (channel, threshold) in enumerate(gate_specs, start=2 * R):
                W1s[C_POS, u] = -1.0
                b1s[u] = threshold
                W2s[u, channel] = 1.0

        return LayerWeights(
            W_q=np.zeros((0, 0, 0)),
            W_k=np.zeros((0, 0, 0)),
            W_v=np.zeros((0, 0, 0)),
            W_o=np.zeros((0, 0, 0)),
            W1=W1s,
            b1=b1s,
            W2=W2s,
            b2=np.zeros(d_model),
            heads=(
                HeadWeights(W_q=qq, W_k=kk, W_v=vv, W_o=oo),
            ),
        )

    layer1 = shift_layer(C_IN, C_C1, True)
    layer2 = shift_layer(C_C1, C_C2, False)
    layer3 = shift_layer(C_C2, C_C3, False)

    # ---------------- layer 4: cache and 1/2/3-gram copy heads --------------
    null_gate = 30.0
    source_gate = 8.0

    def cache_head(a, w):
        d_head = 257
        sc = math.sqrt(float(d_head))
        qq = np.zeros((d_model, d_head))
        kk = np.zeros((d_model, d_head))
        vv = np.zeros((d_model, d_head))
        oo = np.zeros((d_head, d_model))
        qq[C_ONE, 256] = a * sc
        kk[C_POS, 256] = 1.0
        vv[C_IN:C_IN + 256, :256] = np.eye(256)
        oo[:256, C_M:C_M + 256] = w * np.eye(256)
        return HeadWeights(W_q=qq, W_k=kk, W_v=vv, W_o=oo)

    def ngram_head(n_ctx, lam, a, w, start_channel, gate_channel, threshold):
        d_head = 256 + n_ctx * R + 3
        sc = math.sqrt(float(d_head))
        qq = np.zeros((d_model, d_head))
        kk = np.zeros((d_model, d_head))
        vv = np.zeros((d_model, d_head))
        oo = np.zeros((d_head, d_model))

        vv[C_IN:C_IN + 256, :256] = np.eye(256)
        oo[:256, C_M:C_M + 256] = w * np.eye(256)

        # Current byte code is projected from the input one-hot.
        qq[C_IN:C_IN + 256, 256:256 + R] = lam * sc * code
        kk[C_C1:C_C1 + R, 256:256 + R] = np.eye(R)

        if n_ctx >= 2:
            qq[C_C1:C_C1 + R, 256 + R:256 + 2 * R] = lam * sc * np.eye(R)
            kk[C_C2:C_C2 + R, 256 + R:256 + 2 * R] = np.eye(R)
        if n_ctx >= 3:
            qq[C_C2:C_C2 + R, 256 + 2 * R:256 + 3 * R] = lam * sc * np.eye(R)
            kk[C_C3:C_C3 + R, 256 + 2 * R:256 + 3 * R] = np.eye(R)

        recency_dim = 256 + n_ctx * R
        gate_dim = recency_dim + 1
        source_dim = recency_dim + 2

        qq[C_ONE, recency_dim] = a * sc
        kk[C_POS, recency_dim] = 1.0

        # Early positions route to the zero-valued BOS sink.
        qq[start_channel, gate_dim] = -null_gate * sc
        kk[C_ONE, gate_dim] = 1.0
        kk[C_BOS, gate_dim] = -1.0

        # Reject malformed early source keys while compensating BOS.
        qq[C_ONE, source_dim] = sc
        kk[gate_channel, source_dim] = -source_gate
        kk[C_BOS, source_dim] = source_gate * (threshold - 1.0)

        return HeadWeights(W_q=qq, W_k=kk, W_v=vv, W_o=oo)

    head_cache = cache_head(0.0025, 0.20)
    head_1gram = ngram_head(1, 10.0, 0.004, 0.25, C_G3, C_G3, 3.0)
    head_2gram = ngram_head(2, 10.0, 0.020, 0.30, C_G4, C_G4, 4.0)
    head_3gram = ngram_head(3, 10.0, 0.050, 0.25, C_G5, C_G5, 5.0)

    # ---------------- final MLP: PWL log(p + prior) and one-hot cancel ------
    eps = 1.0 / 1024.0
    grid = np.array([0.0, 0.004, 0.02, 0.1, 1.0])
    f = np.log(grid + eps)
    seg = (f[1:] - f[:-1]) / (grid[1:] - grid[:-1])
    NS = 4
    coef = np.empty(NS)
    coef[0] = seg[0]
    coef[1:] = seg[1:] - seg[:-1]

    d_mlp2 = 256 * NS + 256
    W1c = np.zeros((d_model, d_mlp2))
    b1c = np.zeros(d_mlp2)
    W2c = np.zeros((d_mlp2, d_model))
    for j in range(256):
        for kk in range(NS):
            u = j * NS + kk
            W1c[C_M + j, u] = 1.0
            W1c[C_M:C_M + 256, u] += prior_context[j]
            W1c[C_INV, u] = prior_position[j]
            b1c[u] = -grid[kk] + prior_base[j]
            W2c[u, C_IN + j] = coef[kk]
        u = 256 * NS + j
        W1c[C_IN + j, u] = 1.0
        b1c[u] = -0.5
        W2c[u, C_IN + j] = -2.0
    b2c = np.zeros(d_model)
    b2c[C_IN:C_IN + 256] = math.log(eps)

    layer4 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1c,
        b1=b1c,
        W2=W2c,
        b2=b2c,
        heads=(head_cache, head_1gram, head_2gram, head_3gram),
    )

    # ---------------- readout ------------------------------------------------
    W_U = np.zeros((d_model, VOCAB_SIZE))
    W_U[C_IN:C_IN + 256, :256] = 1.25 * np.eye(256)
    b_U = np.zeros(VOCAB_SIZE)
    b_U[:256] = prior_log_tilt
    b_U[256:] = -15.0

    return OmniWeights(
        W_E=W_E,
        layers=(layer0, layer1, layer2, layer3, layer4),
        W_U=W_U,
        b_U=b_U,
    )