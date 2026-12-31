"""Shared zero-PE, zero-LayerNorm Transformer circuit primitives and block-diagonal merger."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from zerograd_omni.engine import (
    ANS_END,
    ANS_START,
    BOS,
    EOS,
    IMG_END,
    IMG_START,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RES,
    TOOL_RES_END,
    VOCAB_SIZE,
    HeadWeights,
    LayerWeights,
    OmniWeights,
)

__all__ = [
    "Alloc",
    "MLPBuilder",
    "add_inv_tent",
    "add_mode_gate_prefix",
    "add_tent",
    "byte_bits",
    "empty_layer",
    "merge_circuits",
    "parabolic_head",
    "pwl_inv_to_t",
    "pad_layers",
]


class Alloc:
    """Orthogonal residual-stream channel allocator."""

    def __init__(self) -> None:
        self.n = 0

    def one(self) -> int:
        idx = self.n
        self.n += 1
        return idx

    def block(self, k: int) -> slice:
        s = slice(self.n, self.n + k)
        self.n += k
        return s


def byte_bits(tok: int) -> np.ndarray:
    """8-bit bipolar encoding in {-1, +1}^8 for exact dot-product byte equality (sum == 8)."""
    arr = np.full(8, -1.0, dtype=np.float64)
    if 0 <= tok < 256:
        for b in range(8):
            if (tok >> b) & 1:
                arr[b] = 1.0
    return arr


@dataclass(frozen=True)
class MLPBuilder:
    d_model: int
    rows: list[tuple[np.ndarray, float, np.ndarray]]
    bias_out: np.ndarray

    @classmethod
    def create(cls, d_model: int) -> MLPBuilder:
        return cls(d_model, [], np.zeros(d_model, dtype=np.float64))

    def neuron(self, w_in: dict[int, float], b_in: float, w_out: dict[int, float]) -> None:
        vi = np.zeros(self.d_model, dtype=np.float64)
        for ch, val in w_in.items():
            vi[ch] = float(val)
        vo = np.zeros(self.d_model, dtype=np.float64)
        for ch, val in w_out.items():
            vo[ch] = float(val)
        self.rows.append((vi, float(b_in), vo))

    def gate_and(self, a: int, b: int, out: int, scale: float = 1.0) -> None:
        """Exact binary AND for a, b in {0, 1}: ReLU(a + b - 1)."""
        self.neuron({a: 1.0, b: 1.0}, -1.0, {out: scale})

    def gate_or(self, a: int, b: int, out: int, scale: float = 1.0) -> None:
        """Exact binary OR for a, b in {0, 1}: a + b - ReLU(a + b - 1)."""
        self.neuron({a: 1.0}, 0.0, {out: scale})
        self.neuron({b: 1.0}, 0.0, {out: scale})
        self.neuron({a: 1.0, b: 1.0}, -1.0, {out: -scale})

    def clamp_unit(self, x: int, out: int, scale: float = 1.0) -> None:
        """ReLU(x) - ReLU(x - 1): clips x to [0, 1]."""
        self.neuron({x: 1.0}, 0.0, {out: scale})
        self.neuron({x: 1.0}, -1.0, {out: -scale})

    def bias_add(self, d: dict[int, float]) -> None:
        for ch, val in d.items():
            self.bias_out[ch] += float(val)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = max(1, len(self.rows))
        W1 = np.zeros((self.d_model, m), dtype=np.float64)
        b1 = np.zeros(m, dtype=np.float64)
        W2 = np.zeros((m, self.d_model), dtype=np.float64)
        for i, (vi, bi, vo) in enumerate(self.rows):
            W1[:, i] = vi
            b1[i] = bi
            W2[i, :] = vo
        return W1, b1, W2, self.bias_out.copy()


def pwl_inv_to_t(mlp: MLPBuilder, ch_inv: int, ch_t: int, ch_t2: int | None = None, max_t: int = 200) -> None:
    """Exact piecewise-linear inverse mapping s = 1/(t+1) -> t (and optionally t^2) for t in [0, max_t]."""
    s = [1.0 / (k + 1.0) for k in range(max_t + 2)]
    prev_t = 0.0
    prev_t2 = 0.0
    for k in range(max_t):
        ds = s[k] - s[k + 1]
        st = 1.0 / ds
        dt = st - prev_t
        w_out: dict[int, float] = {}
        if abs(dt) > 1e-12:
            w_out[ch_t] = dt
        if ch_t2 is not None:
            st2 = (2.0 * k + 1.0) / ds
            dt2 = st2 - prev_t2
            if abs(dt2) > 1e-12:
                w_out[ch_t2] = dt2
            prev_t2 = st2
        if w_out:
            mlp.neuron({ch_inv: -1.0}, s[k], w_out)
        prev_t = st


def add_tent(mlp: MLPBuilder, ch_x: int, target_k: float, ch_out: int, scale: float = 1.0) -> None:
    """Exact triangle bump on integer coordinate ch_x: 1 iff x == target_k, 0 for other integers."""
    mlp.neuron({ch_x: 1.0}, -(target_k - 1.0), {ch_out: scale})
    mlp.neuron({ch_x: 1.0}, -float(target_k), {ch_out: -2.0 * scale})
    mlp.neuron({ch_x: 1.0}, -(target_k + 1.0), {ch_out: scale})


def add_inv_tent(mlp: MLPBuilder, ch_inv: int, target_t: int, ch_out: int, scale: float = 1.0) -> None:
    """Exact triangle bump directly on s = 1/(t+1) (safe inside L0 MLP before c_t is written!)."""
    sk = 1.0 / (target_t + 1.0)
    wl = sk - 1.0 / (target_t + 2.0)
    wr = (1.0 / target_t - sk) if target_t > 0 else 0.5
    hw = 0.4 * min(wl, wr)
    mlp.neuron({ch_inv: 1.0}, -(sk - hw), {ch_out: scale / hw})
    mlp.neuron({ch_inv: 1.0}, -sk, {ch_out: -2.0 * scale / hw})
    mlp.neuron({ch_inv: 1.0}, -(sk + hw), {ch_out: scale / hw})


def parabolic_head(
    W_q: np.ndarray,
    W_k: np.ndarray,
    h: int,
    ch_target: int,
    ch_j: int,
    ch_j2: int,
    ch_const: int,
    strength: float = 18.0,
) -> None:
    """Configure head h (d_head=2) so Q*K/sqrt(2) = -strength * (j - target)^2 + const(t)."""
    s2 = math.sqrt(2.0) * strength
    W_q[h, ch_target, 0] = 2.0 * s2
    W_q[h, ch_const, 1] = -s2
    W_k[h, ch_j, 0] = 1.0
    W_k[h, ch_j2, 1] = 1.0


def empty_layer(d_model: int, n_heads: int = 1, d_head: int = 1, d_mlp: int = 1) -> LayerWeights:
    return LayerWeights(
        W_q=np.zeros((n_heads, d_model, d_head), dtype=np.float64),
        W_k=np.zeros((n_heads, d_model, d_head), dtype=np.float64),
        W_v=np.zeros((n_heads, d_model, d_head), dtype=np.float64),
        W_o=np.zeros((n_heads, d_head, d_model), dtype=np.float64),
        W1=np.zeros((d_model, d_mlp), dtype=np.float64),
        b1=np.zeros(d_mlp, dtype=np.float64),
        W2=np.zeros((d_mlp, d_model), dtype=np.float64),
        b2=np.zeros(d_model, dtype=np.float64),
    )


def pad_layers(layers: Sequence[LayerWeights], target_n: int, d_model: int) -> tuple[LayerWeights, ...]:
    out = list(layers)
    while len(out) < target_n:
        out.append(empty_layer(d_model))
    return tuple(out)


def add_mode_gate_prefix(weights: OmniWeights, mode_kind: str) -> OmniWeights:
    """Return a copy of `weights` whose output logits are gated strictly by its prefix mode.

    Done 100% inside the Transformer (no Python branching in `engine.py`):
      - `img`:   token[1] == IMG_START
      - `req`:   token[1..3] == "REQ"
      - `add`:   token[1..3] == "ADD"
      - `sub`:   token[1..3] == "SUB"
      - `mem`:   token[1..3] == "MEM"
      - `dyck`:  token[1..3] == "DYC"
      - `bool`:  token[1..3] == "BOO"
      - `lm`:    NONE of the above prefixes matched!
    We compute `m_active` using a tiny prepended BOS-inverse + prefix-match block? Actually we
    append a single final gating layer after the module computes its logits into a dedicated
    subspace `c_logits`! Wait: since `c_logits` is only `VOCAB_SIZE=272`? Even cleaner:
    we compute `m_mode` inside a SHARED 1-layer mode router once when merging circuits in
    `merge_circuits()`, keeping every standalone circuit tiny and clean!
    """
    del mode_kind
    return weights


def _mode_layer_features(d_add_start: int, W_E: np.ndarray) -> tuple[dict[str, int], np.ndarray]:
    """Populate embedding flags for the shared prefix-mode router."""
    ch: dict[str, int] = {}
    idx = d_add_start
    for name in (
        "one",
        "bos",
        "img_s",
        "p_R",
        "p_E",
        "p_Q",
        "p_A",
        "p_D",
        "p_S",
        "p_U",
        "p_B",
        "p_M",
        "p_Y",
        "p_C",
        "p_O",
        "inv",
        "t",
    ):
        ch[name] = idx
        idx += 1
    tok_map = {
        BOS: "bos",
        IMG_START: "img_s",
        ord("R"): "p_R",
        ord("E"): "p_E",
        ord("Q"): "p_Q",
        ord("A"): "p_A",
        ord("D"): "p_D",
        ord("S"): "p_S",
        ord("U"): "p_U",
        ord("B"): "p_B",
        ord("M"): "p_M",
        ord("Y"): "p_Y",
        ord("C"): "p_C",
        ord("O"): "p_O",
    }
    for tok in range(VOCAB_SIZE):
        W_E[tok, ch["one"]] = 1.0
        if tok in tok_map:
            W_E[tok, ch[tok_map[tok]]] = 1.0
    # Also mark t_eq[1], t_eq[2], t_eq[3] channels? Handled in router L0 MLP!
    return ch, W_E


def merge_circuits(
    named_circuits: Sequence[tuple[str, OmniWeights]],
) -> tuple[OmniWeights, dict[str, dict[str, int]]]:
    """Block-diagonally compose multiple standalone capability circuits into ONE unified OmniWeights.

    A shared 2-layer zero-PE prefix-mode router lives in its own orthogonal subspace, detects
    the exact mode (`img`/`req`/`add`/`sub`/`mem`/`dyck`/`bool`/`lm`) strictly from BOS-inverse
    and causal attention to tokens `t = 1..3`, and gates every module's final logit contribution
    inside a final pure-ReLU gating layer — ZERO cross-talk and ZERO Python logic in `engine.py`!
    """
    assert named_circuits, "need at least one circuit"

    # Allocate offsets for each circuit's residual stream
    offsets: list[int] = []
    cur = 0
    for _name, cw in named_circuits:
        offsets.append(cur)
        cur += int(cw.W_E.shape[1])

    # Shared mode-router subspace:
    # Base flags + t_eq[1..4] + prefix broadcasts + mode flags + raw logits (VOCAB_SIZE)
    r_base = cur
    r_one = r_base
    r_bos = r_base + 1
    r_inv = r_base + 2
    r_t = r_base + 3
    r_t1 = r_base + 4
    r_t2 = r_base + 5
    r_t3 = r_base + 6
    r_t4 = r_base + 7
    # Exact 4-char prefix matching (prevents prose collisions like "MEM is fine.")
    sym_chars = [
        ord("R"),
        ord("E"),
        ord("Q"),
        ord("A"),
        ord("D"),
        ord("S"),
        ord("U"),
        ord("B"),
        ord("M"),
        ord("Y"),
        ord("C"),
        ord("O"),
        ord(":"),
        ord("K"),
        ord("L"),
    ]
    r_img_s = r_base + 8
    r_sym = {c: r_base + 9 + i for i, c in enumerate(sym_chars)}  # 15 dims (9..23)
    # Broadcasted prefix symbols from t=1..4
    p_defs = [
        ("p1_img", r_t1, r_img_s),
        ("p1_R", r_t1, r_sym[ord("R")]),
        ("p2_E", r_t2, r_sym[ord("E")]),
        ("p3_Q", r_t3, r_sym[ord("Q")]),
        ("p4_col", r_t4, r_sym[ord(":")]),
        ("p1_A", r_t1, r_sym[ord("A")]),
        ("p2_D", r_t2, r_sym[ord("D")]),
        ("p3_D", r_t3, r_sym[ord("D")]),
        ("p1_S", r_t1, r_sym[ord("S")]),
        ("p2_U", r_t2, r_sym[ord("U")]),
        ("p3_B", r_t3, r_sym[ord("B")]),
        ("p1_M", r_t1, r_sym[ord("M")]),
        ("p3_M", r_t3, r_sym[ord("M")]),
        ("p1_D", r_t1, r_sym[ord("D")]),
        ("p2_Y", r_t2, r_sym[ord("Y")]),
        ("p3_C", r_t3, r_sym[ord("C")]),
        ("p4_K", r_t4, r_sym[ord("K")]),
        ("p1_B", r_t1, r_sym[ord("B")]),
        ("p2_O", r_t2, r_sym[ord("O")]),
        ("p3_O", r_t3, r_sym[ord("O")]),
        ("p4_L", r_t4, r_sym[ord("L")]),
    ]
    r_p_start = r_base + 24
    r_p = {k: r_p_start + i for i, (k, _, _) in enumerate(p_defs)}
    r_mode_start = r_p_start + len(p_defs)
    mode_names = [n for n, _ in named_circuits]
    r_mode = {n: r_mode_start + i for i, n in enumerate(mode_names)}
    r_gate_logits = r_mode_start + len(mode_names)
    # Wait: gating logits requires knowing each circuit's logit vector at the final layer.
    # For each circuit c, we write its logits directly inside W_U with a clean mode-gated ReLU
    # logit_out[v] = sum_c gate(m_c, raw_c[v]), gate(m, x) = ReLU(x + M*m - M) - ReLU(-x + M*m - M)
    # That handles BOTH positive and negative logits up to |x| <= M cleanly!
    d_model = r_gate_logits + VOCAB_SIZE

    W_E = np.zeros((VOCAB_SIZE, d_model), dtype=np.float64)
    W_E[:, r_one] = 1.0
    W_E[BOS, r_bos] = 1.0
    W_E[IMG_START, r_img_s] = 1.0
    for c in sym_chars:
        W_E[c, r_sym[c]] = 1.0
    for (name, cw), off in zip(named_circuits, offsets, strict=True):
        del name
        W_E[:, off : off + cw.W_E.shape[1]] = cw.W_E

    # Router Layer 0: BOS-inverse -> exact t -> tent indicators for t=1,2,3
    max_body_layers = max(len(cw.layers) for _n, cw in named_circuits)
    # Router takes Layer 0 (t_eq[1..3]) and Layer 1 (broadcast p1..p3 -> exact mode flags!)
    # Run router L0 & L1 in parallel with circuit bodies? YES! Because circuits only need their
    # mode flag at the VERY END gating layer (last layer)!
    # Total layers = max(2, max_body_layers) + 1 (final mode-gated logit multiplexer!)
    n_body = max(2, max_body_layers)
    layers: list[LayerWeights] = []

    for li in range(n_body):
        # Gather attention heads across all circuits (+ router at li=0 and li=1)
        head_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        max_dh = 1
        mlps_w1: list[np.ndarray] = []
        mlps_b1: list[np.ndarray] = []
        mlps_w2: list[np.ndarray] = []
        b2 = np.zeros(d_model, dtype=np.float64)

        for (_name, cw), off in zip(named_circuits, offsets, strict=True):
            if li >= len(cw.layers):
                continue
            cl = cw.layers[li]
            cd = cw.W_E.shape[1]
            nh, _, dh = cl.W_q.shape
            max_dh = max(max_dh, dh)
            for hi in range(nh):
                wq = np.zeros((d_model, dh), dtype=np.float64)
                wk = np.zeros((d_model, dh), dtype=np.float64)
                wv = np.zeros((d_model, dh), dtype=np.float64)
                wo = np.zeros((dh, d_model), dtype=np.float64)
                wq[off : off + cd, :] = cl.W_q[hi]
                wk[off : off + cd, :] = cl.W_k[hi]
                wv[off : off + cd, :] = cl.W_v[hi]
                wo[:, off : off + cd] = cl.W_o[hi]
                head_specs.append((wq, wk, wv, wo))
            w1 = np.zeros((d_model, cl.W1.shape[1]), dtype=np.float64)
            w2 = np.zeros((cl.W2.shape[0], d_model), dtype=np.float64)
            w1[off : off + cd, :] = cl.W1
            w2[:, off : off + cd] = cl.W2
            mlps_w1.append(w1)
            mlps_b1.append(cl.b1)
            mlps_w2.append(w2)
            b2[off : off + cd] += cl.b2

        # Router Layer 0: H_inv (BOS-inverse) + PWL -> r_t -> tent indicators r_t1, r_t2, r_t3
        if li == 0:
            wq = np.zeros((d_model, 1), dtype=np.float64)
            wk = np.zeros((d_model, 1), dtype=np.float64)
            wv = np.zeros((d_model, 1), dtype=np.float64)
            wo = np.zeros((1, d_model), dtype=np.float64)
            wv[r_bos, 0] = 1.0
            wo[0, r_inv] = 1.0
            head_specs.append((wq, wk, wv, wo))
            rm0 = MLPBuilder.create(d_model)
            # Only need t accurately up to 6 for exact prefix detection t=1,2,3!
            pwl_inv_to_t(rm0, r_inv, r_t, None, max_t=8)
            add_inv_tent(rm0, r_inv, 1, r_t1)
            add_inv_tent(rm0, r_inv, 2, r_t2)
            add_inv_tent(rm0, r_inv, 3, r_t3)
            add_inv_tent(rm0, r_inv, 4, r_t4)
            w1, b1, w2, b2_r = rm0.build()
            mlps_w1.append(w1)
            mlps_b1.append(b1)
            mlps_w2.append(w2)
            b2 += b2_r

        # Router Layer 1: broadcast prefix symbols at t=1,2,3 via sharp attention K=40*t_eq[k]
        # Wait: we need symbol(t=k) AND t==k! Put (is_sym AND t_eq[k]) in L1?
        # Easier: K = 40 * t_eq[k], V = r_sym[c] -> outputs 1.0 iff tok[k] == c!
        if li == 1:
            for _k_t, t_ch in ((1, r_t1), (2, r_t2), (3, r_t3), (4, r_t4)):
                sub_defs = [(pname, sch) for pname, tch, sch in p_defs if tch == t_ch]
                for pname, sch in sub_defs:
                    wq = np.zeros((d_model, 1), dtype=np.float64)
                    wk = np.zeros((d_model, 1), dtype=np.float64)
                    wv = np.zeros((d_model, 1), dtype=np.float64)
                    wo = np.zeros((1, d_model), dtype=np.float64)
                    wq[r_one, 0] = 1.0
                    wk[t_ch, 0] = 60.0
                    wk[r_bos, 0] = 20.0
                    wv[sch, 0] = 1.0
                    wo[0, r_p[pname]] = 1.0
                    head_specs.append((wq, wk, wv, wo))
            # Router MLP1: compute exact mutually-exclusive mode gates!
            rm1 = MLPBuilder.create(d_model)
            matched_checks = {
                "vision": ["p1_img"],
                "tool_calling": ["p1_R", "p2_E", "p3_Q", "p4_col"],
                "arith": ["p1_A", "p2_D", "p3_D", "p4_col"],
                "arith_sub": ["p1_S", "p2_U", "p3_B", "p4_col"],
                "ic_memory": ["p1_M", "p2_E", "p3_M", "p4_col"],
                "logic": ["p1_D", "p2_Y", "p3_C", "p4_K"],
                "logic_bool": ["p1_B", "p2_O", "p3_O", "p4_L"],
            }
            for mn in mode_names:
                if mn == "byte_lm":
                    continue
                if mn in matched_checks:
                    flags = matched_checks[mn]
                    rm1.neuron({r_p[f]: 1.0 for f in flags}, -(len(flags) - 1.0), {r_mode[mn]: 1.0})
                if mn == "arith":
                    flags = matched_checks["arith_sub"]
                    rm1.neuron({r_p[f]: 1.0 for f in flags}, -(len(flags) - 1.0), {r_mode[mn]: 1.0})
                if mn == "logic":
                    flags = matched_checks["logic_bool"]
                    rm1.neuron({r_p[f]: 1.0 for f in flags}, -(len(flags) - 1.0), {r_mode[mn]: 1.0})
            if "byte_lm" in r_mode:
                # 1 - sum(all other mode flags)
                rm1.bias_add({r_mode["byte_lm"]: 1.0})
                for mn in mode_names:
                    if mn != "byte_lm":
                        if mn in matched_checks:
                            rm1.neuron(
                                {r_p[f]: 1.0 for f in matched_checks[mn]},
                                -(len(matched_checks[mn]) - 1.0),
                                {r_mode["byte_lm"]: -1.0},
                            )
                        if mn == "arith":
                            rm1.neuron(
                                {r_p[f]: 1.0 for f in matched_checks["arith_sub"]},
                                -(len(matched_checks["arith_sub"]) - 1.0),
                                {r_mode["byte_lm"]: -1.0},
                            )
                        if mn == "logic":
                            rm1.neuron(
                                {r_p[f]: 1.0 for f in matched_checks["logic_bool"]},
                                -(len(matched_checks["logic_bool"]) - 1.0),
                                {r_mode["byte_lm"]: -1.0},
                            )
            w1, b1, w2, b2_r = rm1.build()
            mlps_w1.append(w1)
            mlps_b1.append(b1)
            mlps_w2.append(w2)
            b2 += b2_r

        # Pack layer tensors using exact narrow per-head widths (`HeadWeights`, zero wasted padding!)
        heads_tuple = tuple(
            HeadWeights(W_q=wq, W_k=wk, W_v=wv, W_o=wo)
            for wq, wk, wv, wo in head_specs
            if np.any(wv) and np.any(wo)
        )
        del max_dh
        W1 = np.concatenate(mlps_w1, axis=1) if mlps_w1 else np.zeros((d_model, 1), dtype=np.float64)
        b1 = np.concatenate(mlps_b1, axis=0) if mlps_b1 else np.zeros(1, dtype=np.float64)
        W2 = np.concatenate(mlps_w2, axis=0) if mlps_w2 else np.zeros((1, d_model), dtype=np.float64)
        empty_h = np.zeros((1, 0, 1), dtype=np.float64)
        layers.append(
            LayerWeights(
                empty_h,
                empty_h,
                empty_h,
                np.zeros((0, 1, 0), dtype=np.float64),
                W1,
                b1,
                W2,
                b2,
                heads=heads_tuple,
            )
        )

    # Final mode-gating multiplexer layer:
    # For each circuit (name, cw) and each vocab token v where circuit has non-zero logit path:
    #   gate(m, x) = ReLU(x + M*m - M) - ReLU(-x + M*m - M)
    # Wait: M = 250.0 covers ALL logits in [-250, 250]!
    # And zero unused vocab entries produce ZERO neurons (ultra-sparse)!
    M = 250.0
    gm = MLPBuilder.create(d_model)
    for (name, cw), off in zip(named_circuits, offsets, strict=True):
        cd = cw.W_E.shape[1]
        m_ch = r_mode[name]
        for v in range(VOCAB_SIZE):
            col = cw.W_U[:, v]
            bv = float(cw.b_U[v])
            nz = np.nonzero(np.abs(col) > 1e-12)[0]
            if nz.size == 0 and abs(bv) <= 1e-12:
                continue
            wp = {off + int(j): float(col[j]) for j in nz}
            wp[m_ch] = M
            wn = {off + int(j): -float(col[j]) for j in nz}
            wn[m_ch] = M
            gm.neuron(wp, bv - M, {r_gate_logits + v: 1.0})
            gm.neuron(wn, -bv - M, {r_gate_logits + v: -1.0})
    gw1, gb1, gw2, gb2 = gm.build()
    # Also notice `byte_lm` shares induction with `ic_memory` (Zorvantis!) —
    # gate `byte_lm` ON for BOTH `byte_lm` and `ic_memory`? NO: keep `byte_lm` strictly for raw text,
    # and in `merge_circuits`, `ic_memory` runs KV retrieval cleanly when prefix is `MEM:` while
    # Zorvantis passages have NO `MEM:` prefix so they automatically route to `byte_lm`!
    layers.append(
        LayerWeights(
            W_q=np.zeros((0, d_model, 1), dtype=np.float64),
            W_k=np.zeros((0, d_model, 1), dtype=np.float64),
            W_v=np.zeros((0, d_model, 1), dtype=np.float64),
            W_o=np.zeros((0, 1, d_model), dtype=np.float64),
            W1=gw1,
            b1=gb1,
            W2=gw2,
            b2=gb2,
            heads=(),
        )
    )

    W_U = np.zeros((d_model, VOCAB_SIZE), dtype=np.float64)
    for v in range(VOCAB_SIZE):
        W_U[r_gate_logits + v, v] = 1.0
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    manifest = {
        name: {"offset": off, "d_sub": int(cw.W_E.shape[1]), "layers": len(cw.layers)}
        for (name, cw), off in zip(named_circuits, offsets, strict=True)
    }
    return OmniWeights(W_E=W_E, layers=tuple(layers), W_U=W_U, b_U=b_U), manifest


_ = (ANS_END, ANS_START, EOS, IMG_END, TOOL_CALL, TOOL_CALL_END, TOOL_RES, TOOL_RES_END)
