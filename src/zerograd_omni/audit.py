"""Zero-training strict-allowlist AST audit gate, determinism check, and weight provenance."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zerograd_omni.engine import MAX_PARAMS, VOCAB_SIZE, OmniWeights, count_parameters, engine_sha256

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "dataclasses",
        "math",
        "numpy",
        "typing",
        "collections.abc",
        "zerograd_omni.engine",
        "zerograd_omni.circuits",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "lstsq",
        "pinv",
        "polyfit",
        "solve",
        "tensorsolve",
        "tensorinv",
        "svd",
        "inv",
        "eig",
        "eigh",
        "qr",
        "cholesky",
        "minimize",
        "curve_fit",
        "least_squares",
        "linregress",
        "backward",
        "autograd",
        "grad",
        "gradient",
        "SGD",
        "Adam",
        "AdamW",
        "LBFGS",
        "fit",
        "fit_transform",
        "partial_fit",
        "random",
        "default_rng",
        "RandomState",
        "load",
        "loads",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "frombuffer",
        "fromfunction",
        "memmap",
        "save",
        "savez",
        "savez_compressed",
        "tofile",
        "ctypeslib",
        "cov",
        "corrcoef",
        "npyio",
        "load_weights",
        "from_pretrained",
        "system",
        "popen",
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "open",
        "_apply_unembed",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "Path",
        "input",
        "breakpoint",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "builtins",
        "importlib",
        "lstsq",
        "pinv",
        "polyfit",
        "minimize",
        "backward",
        "autograd",
        "solve",
        "tensorsolve",
        "tensorinv",
        "svd",
        "inv",
        "TEST_SEED",
        "DEV_SEED",
    }
)

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "heldout",
    "held_out",
    "test_seed",
    "eval_data",
    "gradient_descent",
)

FORBIDDEN_SEED_INTS: frozenset[int] = frozenset({20260101, 20269999})


@dataclass(frozen=True)
class AuditResult:
    ok: bool
    reasons: tuple[str, ...]
    scanned_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "scanned_files": list(self.scanned_files),
        }


def _import_allowed(mod: str, *, allow_internal_circuits: bool) -> bool:
    if mod in ALLOWED_IMPORTS:
        return allow_internal_circuits or not mod.startswith("zerograd_omni.circuits")
    return bool(allow_internal_circuits and mod.startswith("zerograd_omni.circuits."))


def audit_source_code(
    code: str, *, label: str = "<candidate>", allow_internal_circuits: bool = False
) -> AuditResult:
    """Strict allowlist AST scan banning ML frameworks, optimization, I/O, reflection & leakage."""
    reasons: list[str] = []
    try:
        tree = ast.parse(code, filename=label)
    except SyntaxError as exc:
        return AuditResult(False, (f"{label}: SyntaxError: {exc}",), (label,))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _import_allowed(alias.name, allow_internal_circuits=allow_internal_circuits):
                    reasons.append(f"{label}:{node.lineno}: disallowed import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not _import_allowed(mod, allow_internal_circuits=allow_internal_circuits):
                reasons.append(f"{label}:{node.lineno}: disallowed import from '{mod}'")
            for alias in node.names:
                if alias.name in FORBIDDEN_ATTRS or alias.name in FORBIDDEN_NAMES:
                    reasons.append(f"{label}:{node.lineno}: forbidden imported symbol '{alias.name}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                reasons.append(f"{label}:{node.lineno}: forbidden dunder attribute '.{node.attr}'")
            elif node.attr in FORBIDDEN_ATTRS:
                reasons.append(f"{label}:{node.lineno}: forbidden attribute '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                reasons.append(f"{label}:{node.lineno}: forbidden symbol '{node.id}'")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                low = node.value.lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in low:
                        reasons.append(f"{label}:{node.lineno}: forbidden eval-leak token '{bad}'")
            elif (
                isinstance(node.value, int)
                and not isinstance(node.value, bool)
                and node.value in FORBIDDEN_SEED_INTS
            ):
                reasons.append(f"{label}:{node.lineno}: forbidden eval-seed literal {node.value}")

    return AuditResult(ok=(len(reasons) == 0), reasons=tuple(sorted(set(reasons))), scanned_files=(label,))


def audit_weight_builder_files(paths: list[Path]) -> AuditResult:
    all_reasons: list[str] = []
    labels: list[str] = []
    for p in paths:
        res = audit_source_code(p.read_text(encoding="utf-8"), label=p.name, allow_internal_circuits=True)
        all_reasons.extend(res.reasons)
        labels.append(p.name)
    return AuditResult(ok=(len(all_reasons) == 0), reasons=tuple(all_reasons), scanned_files=tuple(labels))


def weights_digest(weights: OmniWeights) -> str:
    """SHA-256 over ALL active weight tensors including per-head `lyr.heads`."""
    h = hashlib.sha256()
    arrays: list[np.ndarray] = [weights.W_E]
    for lyr in weights.layers:
        for head in lyr.iter_heads():
            arrays.extend([head.W_q, head.W_k, head.W_v, head.W_o])
        arrays.extend([lyr.W1, lyr.b1, lyr.W2, lyr.b2])
    arrays.extend([weights.W_U, weights.b_U])
    for arr in arrays:
        h.update(str(arr.shape).encode("ascii"))
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def verify_weight_bundle(weights: OmniWeights, *, max_params: int = MAX_PARAMS) -> dict[str, Any]:
    if weights.W_E.ndim != 2 or weights.W_E.shape[0] != VOCAB_SIZE:
        raise ValueError(f"W_E shape must be ({VOCAB_SIZE}, d_model), got {weights.W_E.shape}")
    d_model = int(weights.W_E.shape[1])
    if weights.W_U.shape != (d_model, VOCAB_SIZE) or weights.b_U.shape != (VOCAB_SIZE,):
        raise ValueError(f"W_U/b_U shape mismatch for d_model={d_model}")

    stats = count_parameters(weights)
    if stats["total_params"] > max_params:
        raise ValueError(f"parameter budget exceeded: {stats['total_params']} > {max_params}")
    for arr in [weights.W_E, weights.W_U, weights.b_U]:
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite weight detected in embedding/unembedding")
    for idx, lyr in enumerate(weights.layers):
        if lyr.W1.shape[0] != d_model or lyr.W2.shape[1] != d_model:
            raise ValueError(f"layer {idx} MLP shape mismatch for d_model={d_model}")
        if lyr.b1.shape != (lyr.W1.shape[1],) or lyr.W2.shape[0] != lyr.W1.shape[1]:
            raise ValueError(f"layer {idx} MLP inner shape mismatch")
        if lyr.b2.shape != (d_model,):
            raise ValueError(f"layer {idx} b2 shape mismatch")
        check_list: list[tuple[str, np.ndarray]] = [
            ("W1", lyr.W1),
            ("b1", lyr.b1),
            ("W2", lyr.W2),
            ("b2", lyr.b2),
        ]
        for hi, head in enumerate(lyr.iter_heads()):
            dh = int(head.W_q.shape[1])
            if (
                head.W_q.shape != (d_model, dh)
                or head.W_k.shape != (d_model, dh)
                or head.W_v.shape != (d_model, dh)
                or head.W_o.shape != (dh, d_model)
            ):
                raise ValueError(f"layer {idx}.h{hi} head shape mismatch")
            check_list.extend(
                [
                    (f"h{hi}.W_q", head.W_q),
                    (f"h{hi}.W_k", head.W_k),
                    (f"h{hi}.W_v", head.W_v),
                    (f"h{hi}.W_o", head.W_o),
                ]
            )
        for name, arr in check_list:
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite weight detected in layer {idx}.{name}")
    return {
        "engine_sha256": engine_sha256(),
        "weights_sha256": weights_digest(weights),
        **stats,
    }
