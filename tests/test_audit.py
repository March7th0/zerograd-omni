"""Unit tests for ZeroGrad-Omni zero-training AST audit gate."""

from __future__ import annotations

from zerograd_omni.audit import audit_source_code


def test_audit_blocks_ml_and_optimization() -> None:
    assert not audit_source_code("import torch\nx = 1").ok
    assert not audit_source_code("import numpy as np\nnp.linalg.lstsq(a, b)").ok
    assert not audit_source_code("import numpy as np\nnp.linalg.solve(a, b)").ok
    assert not audit_source_code("from scipy.optimize import minimize").ok
    assert not audit_source_code("import importlib\nimportlib.import_module('torch')").ok
    assert not audit_source_code("from numpy.random import normal").ok
    assert not audit_source_code("x = getattr(np, 'load')").ok
    assert not audit_source_code("s = 20269999").ok
    assert not audit_source_code("x = 'use held_out seeds'").ok
    assert not audit_source_code("f = open('corpus.txt')").ok


def test_weights_digest_includes_per_head_weights() -> None:
    import numpy as np

    from zerograd_omni.audit import weights_digest
    from zerograd_omni.engine import VOCAB_SIZE, HeadWeights, LayerWeights, OmniWeights

    d = 2
    eh = np.zeros((0, d, 1))
    h1 = HeadWeights(np.ones((d, 1)), np.zeros((d, 1)), np.zeros((d, 1)), np.zeros((1, d)))
    h2 = HeadWeights(np.full((d, 1), 9.0), np.zeros((d, 1)), np.zeros((d, 1)), np.zeros((1, d)))
    l1 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        np.zeros((d, 1)),
        np.zeros(1),
        np.zeros((1, d)),
        np.zeros(d),
        heads=(h1,),
    )
    l2 = LayerWeights(
        eh,
        eh,
        eh,
        np.zeros((0, 1, d)),
        np.zeros((d, 1)),
        np.zeros(1),
        np.zeros((1, d)),
        np.zeros(d),
        heads=(h2,),
    )
    w1 = OmniWeights(np.zeros((VOCAB_SIZE, d)), (l1,), np.zeros((d, VOCAB_SIZE)), np.zeros(VOCAB_SIZE))
    w2 = OmniWeights(np.zeros((VOCAB_SIZE, d)), (l2,), np.zeros((d, VOCAB_SIZE)), np.zeros(VOCAB_SIZE))
    assert weights_digest(w1) != weights_digest(w2)


def test_audit_allows_pure_analytical_numpy() -> None:
    code = """
import math
import numpy as np

def build():
    return np.zeros((4, 4), dtype=np.float64) + math.sqrt(2.0)
"""
    assert audit_source_code(code).ok
