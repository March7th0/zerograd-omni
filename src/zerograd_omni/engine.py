"""Immutable pure-NumPy Decoder-Only Transformer engine (NO PE, NO LayerNorm, ZERO PyTorch).

Supports narrow per-head widths (`d_head = 1, 2, 8, ...`, matching Loch Ericht's narrow-head design)
with zero business logic and zero positional encoding or normalization layers.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

VOCAB_SIZE = 272
BOS, EOS = 256, 257
IMG_START, IMG_END = 258, 259
TOOL_CALL, TOOL_CALL_END = 260, 261
TOOL_RES, TOOL_RES_END = 262, 263
ANS_START, ANS_END = 264, 265
SIL0 = 266
MAX_PARAMS = 100_000_000  # Same parameter ceiling as Vals AI's Loch Ericht (incl. zeros)
MAX_SEQ_LEN = 512


@dataclass(frozen=True)
class HeadWeights:
    """One causal self-attention head with its own exact width `d_head`."""

    W_q: np.ndarray  # (d_model, d_head)
    W_k: np.ndarray  # (d_model, d_head)
    W_v: np.ndarray  # (d_model, d_head)
    W_o: np.ndarray  # (d_head, d_model)


@dataclass(frozen=True)
class LayerWeights:
    """One causal multi-head attention + 2-layer ReLU MLP block (no LayerNorm)."""

    W_q: np.ndarray  # (n_heads, d_model, d_head) when `heads` is None
    W_k: np.ndarray
    W_v: np.ndarray
    W_o: np.ndarray
    W1: np.ndarray  # (d_model, d_mlp)
    b1: np.ndarray  # (d_mlp,)
    W2: np.ndarray  # (d_mlp, d_model)
    b2: np.ndarray  # (d_model,)
    heads: tuple[HeadWeights, ...] | None = None

    def iter_heads(self) -> list[HeadWeights]:
        if self.heads is not None:
            if self.W_q.size or self.W_k.size or self.W_v.size or self.W_o.size:
                raise ValueError("W_q/W_k/W_v/W_o must be empty when `heads` is provided")
            return list(self.heads)
        return [
            HeadWeights(self.W_q[i], self.W_k[i], self.W_v[i], self.W_o[i])
            for i in range(int(self.W_q.shape[0]))
        ]


@dataclass(frozen=True)
class OmniWeights:
    """Complete parameter bundle for the unified byte-level Decoder-Only Transformer."""

    W_E: np.ndarray  # (VOCAB_SIZE, d_model)
    layers: tuple[LayerWeights, ...]
    W_U: np.ndarray  # (d_model, VOCAB_SIZE)
    b_U: np.ndarray  # (VOCAB_SIZE,)


def engine_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def encode_bytes(text: str | bytes) -> list[int]:
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return list(data)


def decode_tokens(tokens: list[int] | np.ndarray) -> str:
    bs = bytes(int(t) for t in tokens if 0 <= int(t) < 256)
    return bs.decode("utf-8", errors="replace")


def count_parameters(weights: OmniWeights) -> dict[str, Any]:
    arrays: list[np.ndarray] = [weights.W_E, weights.W_U, weights.b_U]
    per_layer: list[dict[str, Any]] = []
    for lyr in weights.layers:
        hlist = lyr.iter_heads()
        la: list[np.ndarray] = [lyr.W1, lyr.b1, lyr.W2, lyr.b2]
        for h in hlist:
            la.extend([h.W_q, h.W_k, h.W_v, h.W_o])
        arrays.extend(la)
        per_layer.append(
            {
                "total": int(sum(a.size for a in la)),
                "nonzero": int(sum(np.count_nonzero(a) for a in la)),
                "n_heads": len(hlist),
                "head_widths": [int(h.W_q.shape[1]) for h in hlist],
                "d_mlp": int(lyr.W1.shape[1]),
            }
        )
    total = int(sum(a.size for a in arrays))
    nonzero = int(sum(np.count_nonzero(a) for a in arrays))
    return {
        "total_params": total,
        "nonzero_params": nonzero,
        "sparsity_pct": round(100.0 * (1.0 - nonzero / total), 4) if total else 0.0,
        "d_model": int(weights.W_E.shape[1]),
        "n_layers": len(weights.layers),
        "vocab_size": int(weights.W_E.shape[0]),
        "within_budget": total <= MAX_PARAMS,
        "per_layer": per_layer,
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _freeze(arr: np.ndarray) -> np.ndarray:
    if arr.flags.writeable:
        arr.setflags(write=False)
    return arr


def _sparse_linear(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mathematically exact `x @ w`, skipping structurally all-zero rows/cols for CPU speed."""
    cols = np.flatnonzero(np.any(w, axis=0))
    if cols.size == 0:
        return np.zeros((x.shape[0], w.shape[1]), dtype=np.float64)
    rows = np.flatnonzero(np.any(w[:, cols], axis=1))
    out = np.zeros((x.shape[0], w.shape[1]), dtype=np.float64)
    out[:, cols] = x[:, rows] @ w[np.ix_(rows, cols)]
    return out


_PACKED_CACHE: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_MAX_CACHE_ENTRIES = 1024
_MODEL_PLAN_CACHE: OrderedDict[int, _ModelPlan] = OrderedDict()
_MAX_PLAN_ENTRIES = 64


@dataclass(frozen=True)
class _HeadPlan:
    v_rows: np.ndarray
    v_sub: np.ndarray
    o_cols: np.ndarray
    o_sub: np.ndarray
    vo_dim: int
    uniform_attn: bool
    q_rows: np.ndarray
    q_sub: np.ndarray
    k_rows: np.ndarray
    k_sub: np.ndarray
    qk_dim: int
    scale: float


@dataclass(frozen=True)
class _LayerPlan:
    heads: tuple[_HeadPlan, ...]
    has_mlp: bool
    w1_rows: np.ndarray
    w1_sub: np.ndarray
    b1_sub: np.ndarray
    w2_cols: np.ndarray
    w2_sub: np.ndarray
    has_b2: bool
    b2_eff: np.ndarray


@dataclass(frozen=True)
class _ModelPlan:
    weights: OmniWeights
    d_model: int
    vocab_size: int
    layers: tuple[_LayerPlan, ...]
    wu_rows: np.ndarray
    wu_cols: np.ndarray
    wu_sub: np.ndarray
    b_U: np.ndarray


def clear_packed_cache() -> None:
    """Release cached sparse submatrix views and compiled model execution plans."""
    _PACKED_CACHE.clear()
    _MODEL_PLAN_CACHE.clear()


def _pack_mat(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache exact non-zero row/col submatrix views (freezes `w` read-only for soundness)."""
    key = id(w)
    cached = _PACKED_CACHE.get(key)
    if cached is not None and cached[3] is w:
        _PACKED_CACHE.move_to_end(key)
        return cached[0], cached[1], cached[2]
    _freeze(w)
    cols = np.flatnonzero(np.any(w, axis=0))
    if cols.size == 0:
        empty = np.zeros((0,), dtype=np.int64)
        res = (empty, empty, np.zeros((0, 0), dtype=np.float64), w)
    else:
        rows = np.flatnonzero(np.any(w[:, cols], axis=1))
        res = (rows, cols, np.ascontiguousarray(w[np.ix_(rows, cols)], dtype=np.float64), w)
    _PACKED_CACHE[key] = res
    if len(_PACKED_CACHE) > _MAX_CACHE_ENTRIES:
        _PACKED_CACHE.popitem(last=False)
    return res[0], res[1], res[2]


def _compile_plan(weights: OmniWeights) -> _ModelPlan:
    """Precompute exact sparse head/MLP index intersections once per `OmniWeights` object."""
    key = id(weights)
    cached = _MODEL_PLAN_CACHE.get(key)
    if cached is not None and cached.weights is weights:
        _MODEL_PLAN_CACHE.move_to_end(key)
        return cached

    _freeze(weights.W_E)
    _freeze(weights.W_U)
    _freeze(weights.b_U)
    empty_i = np.zeros((0,), dtype=np.int64)
    empty_m = np.zeros((0, 0), dtype=np.float64)

    layer_plans: list[_LayerPlan] = []
    for lyr in weights.layers:
        head_plans: list[_HeadPlan] = []
        for h in lyr.iter_heads():
            vr, vc, vsub = _pack_mat(h.W_v)
            orr, oc, osub = _pack_mat(h.W_o)
            _freeze(h.W_q)
            _freeze(h.W_k)
            if vc.size == 0 or oc.size == 0 or vr.size == 0 or orr.size == 0:
                continue
            common_vo, iv, io = np.intersect1d(vc, orr, assume_unique=True, return_indices=True)
            if common_vo.size == 0:
                continue
            v_sub_c = np.ascontiguousarray(vsub[:, iv], dtype=np.float64)
            o_sub_c = np.ascontiguousarray(osub[io, :], dtype=np.float64)

            scale = 1.0 / math.sqrt(float(h.W_q.shape[1]))
            qr, qc, qsub = _pack_mat(h.W_q)
            kr, kc, ksub = _pack_mat(h.W_k)
            if qc.size == 0 or kc.size == 0:
                uniform = True
                q_rows_c, q_sub_c, k_rows_c, k_sub_c, qk_dim = empty_i, empty_m, empty_i, empty_m, 0
            else:
                common_qk, iq, ik = np.intersect1d(qc, kc, assume_unique=True, return_indices=True)
                if common_qk.size == 0:
                    uniform = True
                    q_rows_c, q_sub_c, k_rows_c, k_sub_c, qk_dim = empty_i, empty_m, empty_i, empty_m, 0
                else:
                    uniform = False
                    q_rows_c = np.ascontiguousarray(qr, dtype=np.int64)
                    q_sub_c = np.ascontiguousarray(qsub[:, iq], dtype=np.float64)
                    k_rows_c = np.ascontiguousarray(kr, dtype=np.int64)
                    k_sub_c = np.ascontiguousarray(ksub[:, ik], dtype=np.float64)
                    qk_dim = int(common_qk.size)
            head_plans.append(
                _HeadPlan(
                    v_rows=np.ascontiguousarray(vr, dtype=np.int64),
                    v_sub=v_sub_c,
                    o_cols=np.ascontiguousarray(oc, dtype=np.int64),
                    o_sub=o_sub_c,
                    vo_dim=int(common_vo.size),
                    uniform_attn=uniform,
                    q_rows=q_rows_c,
                    q_sub=q_sub_c,
                    k_rows=k_rows_c,
                    k_sub=k_sub_c,
                    qk_dim=qk_dim,
                    scale=scale,
                )
            )

        _freeze(lyr.W1)
        _freeze(lyr.b1)
        _freeze(lyr.W2)
        _freeze(lyr.b2)
        w1r, w1c, w1s = _pack_mat(lyr.W1)
        w2r, w2c, w2s = _pack_mat(lyr.W2)

        # Fold any neuron with all-zero W1 column and b1 > 0 into b2_eff (exact constant contribution).
        b2_eff = np.array(lyr.b2, dtype=np.float64, copy=True)
        if w2c.size:
            const_mask = np.ones(w2r.shape[0], dtype=bool)
            if w1c.size:
                common_m, im1, im2 = np.intersect1d(w1c, w2r, assume_unique=True, return_indices=True)
                const_mask[im2] = False
            else:
                common_m = empty_i
                im1 = empty_i
                im2 = empty_i
            if np.any(const_mask):
                c_idx = w2r[const_mask]
                c_act = np.maximum(0.0, lyr.b1[c_idx])
                if np.any(c_act > 0.0):
                    b2_eff[w2c] += c_act @ w2s[const_mask, :]
            if common_m.size:
                has_mlp = True
                w1_rows_c = np.ascontiguousarray(w1r, dtype=np.int64)
                w1_sub_c = np.ascontiguousarray(w1s[:, im1], dtype=np.float64)
                b1_sub_c = np.ascontiguousarray(lyr.b1[common_m], dtype=np.float64)
                w2_cols_c = np.ascontiguousarray(w2c, dtype=np.int64)
                w2_sub_c = np.ascontiguousarray(w2s[im2, :], dtype=np.float64)
            else:
                has_mlp = False
                w1_rows_c, w1_sub_c, b1_sub_c, w2_cols_c, w2_sub_c = (
                    empty_i,
                    empty_m,
                    np.zeros((0,), dtype=np.float64),
                    empty_i,
                    empty_m,
                )
        else:
            has_mlp = False
            w1_rows_c, w1_sub_c, b1_sub_c, w2_cols_c, w2_sub_c = (
                empty_i,
                empty_m,
                np.zeros((0,), dtype=np.float64),
                empty_i,
                empty_m,
            )

        b2_eff.setflags(write=False)
        layer_plans.append(
            _LayerPlan(
                heads=tuple(head_plans),
                has_mlp=has_mlp,
                w1_rows=w1_rows_c,
                w1_sub=w1_sub_c,
                b1_sub=b1_sub_c,
                w2_cols=w2_cols_c,
                w2_sub=w2_sub_c,
                has_b2=bool(np.any(b2_eff)),
                b2_eff=b2_eff,
            )
        )

    wur, wuc, wus = _pack_mat(weights.W_U)
    plan = _ModelPlan(
        weights=weights,
        d_model=int(weights.W_E.shape[1]),
        vocab_size=int(weights.W_E.shape[0]),
        layers=tuple(layer_plans),
        wu_rows=np.ascontiguousarray(wur, dtype=np.int64),
        wu_cols=np.ascontiguousarray(wuc, dtype=np.int64),
        wu_sub=np.ascontiguousarray(wus, dtype=np.float64),
        b_U=np.asarray(weights.b_U, dtype=np.float64),
    )
    _MODEL_PLAN_CACHE[key] = plan
    if len(_MODEL_PLAN_CACHE) > _MAX_PLAN_ENTRIES:
        _MODEL_PLAN_CACHE.popitem(last=False)
    return plan


def _apply_unembed(x: np.ndarray, plan: _ModelPlan) -> np.ndarray:
    out = np.zeros((x.shape[0], plan.vocab_size), dtype=np.float64)
    if plan.wu_cols.size:
        out[:, plan.wu_cols] = x[:, plan.wu_rows] @ plan.wu_sub
    return out + plan.b_U


def _run_layers_prefill(
    x: np.ndarray,
    plan: _ModelPlan,
    kv_cache: list[list[tuple[np.ndarray | None, np.ndarray]]] | None = None,
    max_t: int = 0,
) -> np.ndarray:
    seq_len = int(x.shape[0])
    causal_mask: np.ndarray | None = None
    for li, lp in enumerate(plan.layers):
        attn_acc = np.zeros_like(x)
        layer_kv: list[tuple[np.ndarray | None, np.ndarray]] | None = None
        if kv_cache is not None:
            layer_kv = []
            kv_cache.append(layer_kv)
        for hp in lp.heads:
            v_all = x[:, hp.v_rows] @ hp.v_sub
            if hp.uniform_attn:
                if layer_kv is not None:
                    v_buf = np.empty((max_t, hp.vo_dim), dtype=np.float64)
                    v_buf[:seq_len] = v_all
                    layer_kv.append((None, v_buf))
                denom = np.arange(1, seq_len + 1, dtype=np.float64)[:, None]
                v_ctx = np.cumsum(v_all, axis=0) / denom
            else:
                if causal_mask is None:
                    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float64), k=1)
                q_mat = x[:, hp.q_rows] @ hp.q_sub
                k_mat = x[:, hp.k_rows] @ hp.k_sub
                if layer_kv is not None:
                    k_buf = np.empty((max_t, hp.qk_dim), dtype=np.float64)
                    v_buf = np.empty((max_t, hp.vo_dim), dtype=np.float64)
                    k_buf[:seq_len] = k_mat
                    v_buf[:seq_len] = v_all
                    layer_kv.append((k_buf, v_buf))
                scores = (q_mat @ k_mat.T) * hp.scale + causal_mask
                probs = _softmax(scores)
                v_ctx = probs @ v_all
            attn_acc[:, hp.o_cols] += v_ctx @ hp.o_sub
        x = x + attn_acc
        if lp.has_mlp:
            hid = np.maximum(0.0, x[:, lp.w1_rows] @ lp.w1_sub + lp.b1_sub)
            x[:, lp.w2_cols] += hid @ lp.w2_sub
        if lp.has_b2:
            x = x + lp.b2_eff
        if li == len(plan.layers) - 1:
            break
    return x


def _run_layers_step(
    x_row: np.ndarray,
    plan: _ModelPlan,
    kv_cache: list[list[tuple[np.ndarray | None, np.ndarray]]],
    pos: int,
) -> np.ndarray:
    """Exact single-token causal forward step updating preallocated KV cache at index `pos`."""
    cur_len = pos + 1
    inv_len = 1.0 / float(cur_len)
    for li, lp in enumerate(plan.layers):
        attn_acc = np.zeros_like(x_row)
        layer_kv = kv_cache[li]
        for hi, hp in enumerate(lp.heads):
            k_buf, v_buf = layer_kv[hi]
            v_new = x_row[:, hp.v_rows] @ hp.v_sub
            v_buf[pos] = v_new[0]
            if hp.uniform_attn or k_buf is None:
                v_ctx = np.sum(v_buf[:cur_len], axis=0, keepdims=True) * inv_len
            else:
                q_new = x_row[:, hp.q_rows] @ hp.q_sub
                k_new = x_row[:, hp.k_rows] @ hp.k_sub
                k_buf[pos] = k_new[0]
                scores = (q_new @ k_buf[:cur_len].T) * hp.scale
                probs = _softmax(scores)
                v_ctx = probs @ v_buf[:cur_len]
            attn_acc[:, hp.o_cols] += v_ctx @ hp.o_sub
        x_row = x_row + attn_acc
        if lp.has_mlp:
            hid = np.maximum(0.0, x_row[:, lp.w1_rows] @ lp.w1_sub + lp.b1_sub)
            x_row[:, lp.w2_cols] += hid @ lp.w2_sub
        if lp.has_b2:
            x_row = x_row + lp.b2_eff
    return x_row


def forward(weights: OmniWeights, token_ids: list[int] | np.ndarray) -> np.ndarray:
    """Pure Decoder-Only Transformer forward pass: no positional encoding, no LayerNorm."""
    plan = _compile_plan(weights)
    ids = np.asarray(token_ids, dtype=np.int64)
    seq_len = int(ids.shape[0])
    if seq_len == 0 or seq_len > MAX_SEQ_LEN:
        raise ValueError(f"sequence length {seq_len} outside [1, {MAX_SEQ_LEN}]")
    if int(np.min(ids)) < 0 or int(np.max(ids)) >= plan.vocab_size:
        raise ValueError("token id out of vocabulary range")

    x = np.array(weights.W_E[ids], dtype=np.float64, copy=True)
    x = _run_layers_prefill(x, plan)
    return _apply_unembed(x, plan)


def generate(
    weights: OmniWeights,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 64,
    stop_tokens: tuple[int, ...] = (EOS, TOOL_CALL_END, ANS_END),
) -> list[int]:
    """Pure greedy autoregressive decoding loop with exact incremental KV caching."""
    if max_new_tokens <= 0 or len(prompt_ids) >= MAX_SEQ_LEN:
        return []
    plan = _compile_plan(weights)
    ids = np.asarray(prompt_ids, dtype=np.int64)
    seq_len = int(ids.shape[0])
    if seq_len == 0 or seq_len > MAX_SEQ_LEN:
        raise ValueError(f"sequence length {seq_len} outside [1, {MAX_SEQ_LEN}]")
    if int(np.min(ids)) < 0 or int(np.max(ids)) >= plan.vocab_size:
        raise ValueError("token id out of vocabulary range")

    max_t = min(MAX_SEQ_LEN, seq_len + max_new_tokens)
    kv_cache: list[list[tuple[np.ndarray | None, np.ndarray]]] = []
    stops = set(stop_tokens)
    out: list[int] = []

    x = np.array(weights.W_E[ids], dtype=np.float64, copy=True)
    x = _run_layers_prefill(x, plan, kv_cache=kv_cache, max_t=max_t)
    nxt = int(np.argmax(_apply_unembed(x[-1:], plan)[0]))
    out.append(nxt)
    if nxt in stops:
        return out

    pos = seq_len
    for _ in range(1, max_new_tokens):
        if pos >= MAX_SEQ_LEN:
            break
        if nxt < 0 or nxt >= plan.vocab_size:
            raise ValueError("token id out of vocabulary range")
        x_row = np.array(weights.W_E[nxt : nxt + 1], dtype=np.float64, copy=True)
        x_row = _run_layers_step(x_row, plan, kv_cache, pos)
        nxt = int(np.argmax(_apply_unembed(x_row, plan)[0]))
        out.append(nxt)
        pos += 1
        if nxt in stops:
            break
    return out


def next_byte_bpb(weights: OmniWeights, byte_ids: list[int], *, start_idx: int = 1) -> float:
    """Exact causal cross-entropy in bits/byte over raw byte tokens 0..255."""
    logits = forward(weights, byte_ids)[:, :256]
    total_bits = 0.0
    count = 0
    for pos in range(max(1, start_idx), len(byte_ids)):
        target = int(byte_ids[pos])
        if 0 <= target < 256:
            row = logits[pos - 1]
            m = float(np.max(row))
            lse = m + math.log(float(np.sum(np.exp(row - m))))
            total_bits += (lse - float(row[target])) / math.log(2.0)
            count += 1
    return total_bits / count if count else 8.0
