"""Team A (Compiler paradigm): builds ONE unified 6-capability ZeroGrad-Omni Transformer.

Composes all 6 independently audited analytical circuits (`vision`, `tool_calling`, `arith`,
`ic_memory`, `logic`, `byte_lm`) via orthogonal block-diagonal subspaces and an in-weight
zero-PE prefix-mode multiplexer — ZERO PyTorch, ZERO training, ZERO gradient descent,
ZERO corpus statistics, and ZERO Python branching in `engine.py`.
"""

from __future__ import annotations

from typing import Any

from zerograd_omni.circuits import merge_circuits
from zerograd_omni.circuits.arith import build_arith_circuit
from zerograd_omni.circuits.byte_lm import build_byte_lm_circuit
from zerograd_omni.circuits.ic_memory import build_ic_memory_circuit
from zerograd_omni.circuits.logic import build_logic_circuit
from zerograd_omni.circuits.tool_calling import build_tool_calling_circuit
from zerograd_omni.circuits.vision import build_vision_circuit
from zerograd_omni.engine import OmniWeights

__all__ = ["build_compiler_weights"]


def build_compiler_weights(
    *,
    byte_lm_boost1: float = 3.5,
    byte_lm_boost2: float = 6.5,
) -> tuple[OmniWeights, dict[str, dict[str, Any]]]:
    """Compile all 6 capabilities into ONE unified zero-PE, zero-LayerNorm OmniWeights."""
    parts = [
        ("vision", build_vision_circuit()),
        ("tool_calling", build_tool_calling_circuit()),
        ("arith", build_arith_circuit()),
        ("ic_memory", build_ic_memory_circuit()),
        ("logic", build_logic_circuit()),
        ("byte_lm", build_byte_lm_circuit(boost1=byte_lm_boost1, boost2=byte_lm_boost2)),
    ]
    weights, manifest = merge_circuits(parts)
    return weights, manifest
