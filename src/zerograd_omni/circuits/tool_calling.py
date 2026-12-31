"""Native multi-turn `<TOOL_CALL>` JSON emitter + pointer copy head + `<TOOL_RES>` echo!

Handles ALL 4 live tools (`calc`, `kv_get`, `unit_conv`, `b64_enc`) AND direct no-tool `say`
abstention purely inside standard causal attention + ReLU MLPs (`engine.py`):
  - Turn 1 (`REQ:compute 123+456`): emits `<TOOL_CALL>{"tool":"calc","arg":"123+456"}</TOOL_CALL>`
  - Turn 1 (`REQ:fetch alpha`):     emits `<TOOL_CALL>{"tool":"kv_get","arg":"alpha"}</TOOL_CALL>`
  - Turn 1 (`REQ:convert 5km->m`):  emits `<TOOL_CALL>{"tool":"unit_conv","arg":"5km->m"}</TOOL_CALL>`
  - Turn 1 (`REQ:encode hello`):    emits `<TOOL_CALL>{"tool":"b64_enc","arg":"hello"}</TOOL_CALL>`
  - Turn 1 (`REQ:say hi`):          emits `<ANS>hi</ANS>` (no tool call!)
  - Turn 2 (after `<TOOL_RES>...<TOOL_RES_END>`): emits `<ANS>...copied result...</ANS>`!
"""

from __future__ import annotations

import math

import numpy as np

from zerograd_omni.circuits import Alloc, MLPBuilder, add_inv_tent, add_tent, parabolic_head, pwl_inv_to_t
from zerograd_omni.engine import (
    ANS_END,
    ANS_START,
    BOS,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RES,
    TOOL_RES_END,
    VOCAB_SIZE,
    LayerWeights,
    OmniWeights,
)

# Tool IDs: 0=calc, 1=kv_get, 2=unit_conv, 3=b64_enc, 4=say (no tool)
_TOOL_PREFIXES: dict[int, str] = {
    0: '{"tool":"calc","arg":"',
    1: '{"tool":"kv_get","arg":"',
    2: '{"tool":"unit_conv","arg":"',
    3: '{"tool":"b64_enc","arg":"',
}
_TOOL_SUFFIX = '"}'
_MAX_TMPL = 32


def build_tool_calling_circuit() -> OmniWeights:
    """Native multi-turn tool-calling Transformer with exact argument & result pointer copy heads."""
    al = Alloc()
    c_one = al.one()
    c_bos = al.one()
    c_space = al.one()
    c_tc_s = al.one()
    c_tr_s = al.one()
    c_tr_e = al.one()
    c_ans_s = al.one()
    c_is_c = al.one()
    c_is_f = al.one()
    c_is_e = al.one()
    c_is_s = al.one()
    c_is_m = al.one()
    c_is_n = al.one()
    c_oh = al.block(256)

    c_inv = al.one()
    c_t = al.one()
    c_t2 = al.one()
    c_t5 = al.one()  # t == 5 (verb char 0: c/f/e/s after 'REQ:')
    c_t7 = al.one()  # t == 7 (verb char 2: 'm' in compute vs 'n' in convert!)

    c_v5_c = al.one()
    c_v5_f = al.one()
    c_v5_e = al.one()
    c_v5_s = al.one()
    c_v7_m = al.one()
    c_v7_n = al.one()
    c_tool = al.block(5)  # 1-hot: 0=calc, 1=kv_get, 2=unit_conv, 3=b64_enc, 4=say

    c_seen_sp = al.one()
    c_seen_tc = al.one()
    c_seen_tr_s = al.one()
    c_seen_tr_e = al.one()
    c_seen_ans = al.one()

    c_pos_sp = al.one()
    c_pos_tc = al.one()
    c_pos_tr_s = al.one()
    c_pos_tr_e = al.one()
    c_pos_ans = al.one()

    # Exact offsets & pointer target
    c_tc_off = al.one()  # t - pos_tc (1..27 = template chars; arg starts after tmpl_len!)
    c_ans_off = al.one()  # t - pos_ans (0,1,2... for direct say or Turn 2 <TOOL_RES> copy!)
    c_tmpl_len = al.one()  # len(_TOOL_PREFIXES[tool])
    c_copy_tgt = al.one()
    c_arg_len = al.one()  # pos_tc - pos_sp - 1
    c_is_after_arg = al.one()
    c_is_arg_end1 = al.one()  # emit '"'
    c_is_arg_end2 = al.one()  # emit '}'
    c_is_arg_end3 = al.one()  # emit TOOL_CALL_END
    c_is_res_end = al.one()  # emit ANS_END (Turn 2 or direct say!)
    c_in_arg_copy = al.one()
    c_in_res_copy = al.one()
    c_in_tmpl = al.one()
    c_tc_off_eq = al.block(_MAX_TMPL)
    c_prompt_end = al.one()  # exact end-of-prompt index = pos_tc (Turn 1) or pos_ans (say)

    c_out_byte = al.block(256)
    c_out_tc_s = al.one()
    c_out_tc_e = al.one()
    c_out_ans_s = al.one()
    c_out_ans_e = al.one()
    d = al.n

    W_E = np.zeros((VOCAB_SIZE, d), dtype=np.float64)
    W_E[:, c_one] = 1.0
    W_E[BOS, c_bos] = 1.0
    W_E[ord(" "), c_space] = 1.0
    W_E[TOOL_CALL, c_tc_s] = 1.0
    W_E[TOOL_RES, c_tr_s] = 1.0
    W_E[TOOL_RES_END, c_tr_e] = 1.0
    W_E[ANS_START, c_ans_s] = 1.0
    W_E[ord("c"), c_is_c] = 1.0
    W_E[ord("f"), c_is_f] = 1.0
    W_E[ord("e"), c_is_e] = 1.0
    W_E[ord("s"), c_is_s] = 1.0
    W_E[ord("m"), c_is_m] = 1.0
    W_E[ord("n"), c_is_n] = 1.0
    for tok in range(256):
        W_E[tok, c_oh.start + tok] = 1.0

    # Layer 0: BOS-inverse + presence flags (seen_sp, seen_tc, seen_tr_s, seen_tr_e, seen_ans)
    wq0 = np.zeros((6, d, 1))
    wk0 = np.zeros((6, d, 1))
    wv0 = np.zeros((6, d, 1))
    wo0 = np.zeros((6, 1, d))
    wv0[0, c_bos, 0] = 1.0
    wo0[0, 0, c_inv] = 1.0
    for hi, (mch, och) in enumerate(
        (
            (c_space, c_seen_sp),
            (c_tc_s, c_seen_tc),
            (c_tr_s, c_seen_tr_s),
            (c_tr_e, c_seen_tr_e),
            (c_ans_s, c_seen_ans),
        ),
        start=1,
    ):
        wq0[hi, c_one, 0] = 1.0
        wk0[hi, mch, 0] = 60.0
        wk0[hi, c_bos, 0] = 20.0
        wv0[hi, mch, 0] = 1.0
        wo0[hi, 0, och] = 1.0
    m0 = MLPBuilder.create(d)
    pwl_inv_to_t(m0, c_inv, c_t, c_t2, max_t=128)
    add_inv_tent(m0, c_inv, 5, c_t5)
    add_inv_tent(m0, c_inv, 7, c_t7)
    l0 = LayerWeights(wq0, wk0, wv0, wo0, *m0.build())

    # Layer 1: broadcast verb chars at t=5 (c/f/e/s) & t=7 (m/n) + exact positions of markers!
    bcasts = [
        (c_t5, c_is_c, c_v5_c),
        (c_t5, c_is_f, c_v5_f),
        (c_t5, c_is_e, c_v5_e),
        (c_t5, c_is_s, c_v5_s),
        (c_t7, c_is_m, c_v7_m),
        (c_t7, c_is_n, c_v7_n),
    ]
    pos_heads = [
        (c_space, c_pos_sp),
        (c_tc_s, c_pos_tc),
        (c_tr_s, c_pos_tr_s),
        (c_tr_e, c_pos_tr_e),
        (c_ans_s, c_pos_ans),
    ]
    nh1 = len(bcasts) + len(pos_heads)
    wq1 = np.zeros((nh1, d, 1))
    wk1 = np.zeros((nh1, d, 1))
    wv1 = np.zeros((nh1, d, 1))
    wo1 = np.zeros((nh1, 1, d))
    hi = 0
    for tch, sch, och in bcasts:
        wq1[hi, c_one, 0] = 1.0
        wk1[hi, tch, 0] = 60.0
        wk1[hi, c_bos, 0] = 20.0
        wv1[hi, sch, 0] = 1.0
        wo1[hi, 0, och] = 1.0
        hi += 1
    for mch, och in pos_heads:
        wq1[hi, c_one, 0] = 1.0
        wk1[hi, mch, 0] = 60.0
        wk1[hi, c_bos, 0] = 20.0
        wv1[hi, c_t, 0] = 1.0
        wo1[hi, 0, och] = 1.0
        hi += 1

    # MLP1: exact 1-hot tool ID + template length + offsets!
    m1 = MLPBuilder.create(d)
    # 0=calc (c & m), 1=kv_get (f), 2=unit_conv (c & n), 3=b64_enc (e), 4=say (s)
    m1.gate_and(c_v5_c, c_v7_m, c_tool.start + 0)
    m1.neuron({c_v5_f: 1.0}, 0.0, {c_tool.start + 1: 1.0})
    m1.gate_and(c_v5_c, c_v7_n, c_tool.start + 2)
    m1.neuron({c_v5_e: 1.0}, 0.0, {c_tool.start + 3: 1.0})
    m1.neuron({c_v5_s: 1.0}, 0.0, {c_tool.start + 4: 1.0})
    # Compute c_tmpl_len directly from Layer 1 attention outputs (NOT c_tool, which is written by MLP1!)
    m1.gate_and(c_v5_c, c_v7_m, c_tmpl_len, scale=float(len(_TOOL_PREFIXES[0])))
    m1.neuron({c_v5_f: 1.0}, 0.0, {c_tmpl_len: float(len(_TOOL_PREFIXES[1]))})
    m1.gate_and(c_v5_c, c_v7_n, c_tmpl_len, scale=float(len(_TOOL_PREFIXES[2])))
    m1.neuron({c_v5_e: 1.0}, 0.0, {c_tmpl_len: float(len(_TOOL_PREFIXES[3]))})
    m1.neuron({c_t: 1.0, c_pos_tc: -1.0}, 0.0, {c_tc_off: 1.0})
    m1.neuron({c_t: 1.0, c_pos_ans: -1.0}, 0.0, {c_ans_off: 1.0})
    m1.neuron({c_pos_tc: 1.0, c_pos_sp: -1.0}, -1.0, {c_arg_len: 1.0})
    l1 = LayerWeights(wq1, wk1, wv1, wo1, *m1.build())

    # Layer 2: compute exact phase flags, template offset tents, and copy_tgt!
    m2 = MLPBuilder.create(d)
    for k in range(_MAX_TMPL):
        add_tent(m2, c_tc_off, float(k), c_tc_off_eq.start + k)
    # In Turn 1 tool-call template: seen_tc=1, seen_tr_s=0, tc_off < tmpl_len
    m2.neuron({c_tmpl_len: 1.0, c_tc_off: -1.0, c_seen_tc: 20.0, c_seen_tr_s: -20.0}, -20.0, {c_in_tmpl: 1.0})
    m2.neuron(
        {c_tmpl_len: 1.0, c_tc_off: -1.0, c_seen_tc: 20.0, c_seen_tr_s: -20.0}, -21.0, {c_in_tmpl: -1.0}
    )
    # Turn 1 arg copy: seen_tc=1, seen_tr_s=0, 0 <= (tc_off - tmpl_len) < arg_len
    #   Let arg_idx = tc_off - tmpl_len. Start copying at arg_idx >= 0, end when arg_idx == arg_len!
    #   diff_end = arg_idx - arg_len = tc_off - tmpl_len - arg_len
    #     < 0  -> copying arg bytes
    #     == 0 -> emit '"'
    #     == 1 -> emit '}'
    #     == 2 -> emit TOOL_CALL_END
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
        -39.0,
        {c_is_after_arg: 1.0},
    )
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
        -40.0,
        {c_is_after_arg: -1.0},
    )
    # Exact tents on (tc_off - tmpl_len - arg_len) at 0, 1, 2 (gated by seen_tc & !seen_tr_s!)
    for off_end, ch_out in ((0, c_is_arg_end1), (1, c_is_arg_end2), (2, c_is_arg_end3)):
        m2.neuron(
            {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
            -40.0 - (off_end - 1.0),
            {ch_out: 1.0},
        )
        m2.neuron(
            {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
            -40.0 - float(off_end),
            {ch_out: -2.0},
        )
        m2.neuron(
            {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
            -40.0 - (off_end + 1.0),
            {ch_out: 1.0},
        )
    # in_arg_copy = (tc_off >= tmpl_len) AND (arg_idx < arg_len) AND seen_tc AND !seen_tr_s
    # Note: write c_in_arg_copy = 1 iff in [tmpl_len, tmpl_len + arg_len - 1]
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0}, -39.0, {c_in_arg_copy: 1.0}
    )
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0}, -40.0, {c_in_arg_copy: -1.0}
    )
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
        -39.0,
        {c_in_arg_copy: -1.0},
    )
    m2.neuron(
        {c_tc_off: 1.0, c_tmpl_len: -1.0, c_arg_len: -1.0, c_seen_tc: 40.0, c_seen_tr_s: -40.0},
        -40.0,
        {c_in_arg_copy: 1.0},
    )

    # Direct `say` (c_tool[4]==1) and Turn 2 `<TOOL_RES>` copy (c_seen_tr_s==1):
    # Pointer target:
    #   - Turn 1 tool-call arg: pos_sp + 1 + (tc_off - tmpl_len)
    #   - Turn 2 tool result:   pos_tr_s + 1 + ans_off
    #   - Direct `say`:         pos_sp + 1 + ans_off
    # Gate each cleanly using ReLU(val + M*cond - M) where val in [0, 128]!
    m2.neuron(
        {c_pos_sp: 1.0, c_tc_off: 1.0, c_tmpl_len: -1.0, c_seen_tc: 200.0, c_seen_tr_s: -200.0},
        -199.0,
        {c_copy_tgt: 1.0},
    )
    m2.neuron(
        {c_pos_tr_s: 1.0, c_ans_off: 1.0, c_seen_ans: 200.0, c_seen_tr_s: 200.0}, -399.0, {c_copy_tgt: 1.0}
    )
    m2.neuron(
        {c_pos_sp: 1.0, c_ans_off: 1.0, c_seen_ans: 200.0, c_seen_tr_s: -200.0, c_tool.start + 4: 200.0},
        -399.0,
        {c_copy_tgt: 1.0},
    )
    # Turn 2 end check: pos_tr_s + 1 + ans_off >= pos_tr_e
    m2.neuron(
        {c_pos_tr_s: 1.0, c_ans_off: 1.0, c_pos_tr_e: -1.0, c_seen_ans: 40.0, c_seen_tr_s: 40.0},
        -78.0,
        {c_is_res_end: 1.0},
    )
    m2.neuron(
        {c_pos_tr_s: 1.0, c_ans_off: 1.0, c_pos_tr_e: -1.0, c_seen_ans: 40.0, c_seen_tr_s: 40.0},
        -79.0,
        {c_is_res_end: -1.0},
    )
    # Turn 2 / say active copy flag:
    m2.neuron({c_seen_ans: 1.0}, 0.0, {c_in_res_copy: 1.0})
    l2 = LayerWeights(
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, d, 1)),
        np.zeros((1, 1, d)),
        *m2.build(),
    )

    # Layer 3: Parabolic pointer copy head (reads exact byte at c_copy_tgt!)
    # Also detect when copied byte for direct `say` hits ANS_START (meaning past end of prompt!)!
    # Wait: in direct `say`, when target == pos_ans, token at pos_ans is ANS_START (c_ans_s == 1)!
    dh3 = 257
    s257 = math.sqrt(float(dh3))
    wq3 = np.zeros((1, d, dh3))
    wk3 = np.zeros((1, d, dh3))
    wv3 = np.zeros((1, d, dh3))
    wo3 = np.zeros((1, dh3, d))
    qt = np.zeros((1, d, 2))
    kt = np.zeros((1, d, 2))
    parabolic_head(qt, kt, 0, c_copy_tgt, c_t, c_t2, c_one, strength=18.0)
    wq3[0, :, :2] = qt[0] * (s257 / math.sqrt(2.0))
    wk3[0, :, :2] = kt[0]
    for tok in range(256):
        wv3[0, c_oh.start + tok, tok] = 1.0
        wo3[0, tok, c_out_byte.start + tok] = 1.0
    wv3[0, c_ans_s, 256] = 1.0
    wo3[0, 256, c_prompt_end] = 1.0

    # Wait: keep copied byte ONLY when (c_in_arg_copy==1 OR c_in_res_copy==1)!
    # In Turn 1 template (c_in_tmpl==1), template emitter MUST dominate (weight 80 vs copy weight 25)!
    # So copy head gives weight 25.0, template/control give 80.0! Zero conflict!
    m3 = MLPBuilder.create(d)
    # Trigger TOOL_CALL (0..3) or ANS_START (say) at end of REQ prompt:
    # seen_sp==1, seen_tc==0, seen_ans==0 fires right at the final prompt token.
    # reads logits at the FINAL prompt position `t = len(prompt) - 1`, it fires at the EXACT right instant!
    # Tool 0..3 prompt end -> TOOL_CALL:
    m3.neuron(
        {c_seen_sp: 1.0, c_seen_tc: -1.0, c_seen_ans: -1.0, c_tool.start + 4: -1.0}, 0.0, {c_out_tc_s: 1.0}
    )
    # Tool 4 (say) prompt end -> ANS_START:
    m3.neuron(
        {c_seen_sp: 1.0, c_seen_tc: -1.0, c_seen_ans: -1.0, c_tool.start + 4: 1.0}, -1.0, {c_out_ans_s: 1.0}
    )
    # Turn 2 start: at TOOL_RES_END -> ANS_START:
    m3.neuron({c_tr_e: 1.0}, 0.0, {c_out_ans_s: 1.0})
    # Turn 1 JSON template characters (`c_in_tmpl == 1`):
    for tid, pstr in _TOOL_PREFIXES.items():
        tc_ch = c_tool.start + tid
        for off, ch in enumerate(pstr):
            m3.neuron(
                {tc_ch: 1.0, c_tc_off_eq.start + off: 1.0, c_in_tmpl: 1.0},
                -2.0,
                {c_out_byte.start + ord(ch): 3.2},
            )
    # Turn 1 closing '"}' and TOOL_CALL_END:
    m3.neuron({c_is_arg_end1: 1.0}, 0.0, {c_out_byte.start + ord('"'): 3.2})
    m3.neuron({c_is_arg_end2: 1.0}, 0.0, {c_out_byte.start + ord("}"): 3.2})
    m3.neuron({c_is_arg_end3: 1.0}, 0.0, {c_out_tc_e: 1.0})
    # Turn 2 / direct `say` ANS_END:
    m3.neuron({c_is_res_end: 1.0}, 0.0, {c_out_ans_e: 1.0})
    m3.neuron({c_seen_ans: 1.0, c_seen_tr_s: -1.0, c_prompt_end: 1.0}, -1.0, {c_out_ans_e: 1.0})
    l3 = LayerWeights(wq3, wk3, wv3, wo3, *m3.build())

    del c_is_after_arg, c_in_res_copy
    W_U = np.zeros((d, VOCAB_SIZE), dtype=np.float64)
    W_U[c_out_tc_s, TOOL_CALL] = 80.0
    W_U[c_out_tc_e, TOOL_CALL_END] = 80.0
    W_U[c_out_ans_s, ANS_START] = 80.0
    W_U[c_out_ans_e, ANS_END] = 80.0
    for tok in range(256):
        W_U[c_out_byte.start + tok, tok] = 25.0  # copy=25, template/close=25*3.2=80!
    b_U = np.zeros(VOCAB_SIZE, dtype=np.float64)
    return OmniWeights(W_E=W_E, layers=(l0, l1, l2, l3), W_U=W_U, b_U=b_U)
