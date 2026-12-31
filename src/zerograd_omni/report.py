"""Bilingual offline HTML report generator for ZeroGrad-Omni (zero CDN, XSS-safe)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")


def _vision_svg_grid(traces: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    for tr in traces[:10]:
        pix = tr.get("pixels") or []
        rects: list[str] = []
        for idx, v in enumerate(pix[:144]):
            r, c = divmod(idx, 12)
            gv = max(0, min(255, int(v)))
            rects.append(f'<rect x="{c * 7}" y="{r * 7}" width="7" height="7" fill="rgb({gv},{gv},{gv})"/>')
        ok = bool(tr.get("ok"))
        badge = "✅" if ok else "❌"
        cards.append(
            f'<div class="vcard"><svg width="84" height="84" viewBox="0 0 84 84">{"".join(rects)}</svg>'
            f"<div><b>{_esc(tr.get('label'))}</b> → {_esc(tr.get('pred'))} {badge}</div></div>"
        )
    return f'<div class="vgrid">{"".join(cards)}</div>'


def _zorv_svg(first_b: float, second_b: float) -> str:
    mx = max(first_b, second_b, 1.0)
    w1 = round(280.0 * first_b / mx, 1)
    w2 = round(280.0 * second_b / mx, 1)
    return (
        '<svg viewBox="0 0 460 92" width="100%" style="max-width:520px">'
        f'<text x="4" y="28" fill="#cbd5e1" font-size="12">1st mention</text>'
        f'<rect x="110" y="14" width="{w1}" height="20" rx="4" fill="#ef4444"/>'
        f'<text x="{118 + w1}" y="29" fill="#f8fafc" font-size="12">{first_b:.2f} bits</text>'
        f'<text x="4" y="68" fill="#cbd5e1" font-size="12">2nd mention</text>'
        f'<rect x="110" y="54" width="{max(w2, 2.0)}" height="20" rx="4" fill="#10b981"/>'
        f'<text x="{118 + max(w2, 2.0)}" y="69" fill="#f8fafc" font-size="12">{second_b:.2f} bits</text>'
        "</svg>"
    )


def render_html_report(bundle: dict[str, Any]) -> str:
    omni = bundle.get("omni_team_a", {})
    info = omni.get("weights_info", {})
    ev = omni.get("heldout_eval", {})
    tb = bundle.get("omni_team_b", {})
    llm = bundle.get("llm_benchmark", {})
    s_llm = llm.get("summary", {})

    vis = ev.get("vision_native", {})
    tool = ev.get("tool_calling", {})
    arith = ev.get("exact_arith", {})
    icm = ev.get("ic_memory", {})
    logic = ev.get("logic_dyck", {})
    blm = ev.get("byte_lm", {})
    ood = omni.get("vision_ood", {})

    tool_rows = "".join(
        f"<tr><td><code>{_esc(t.get('prompt'))}</code></td><td><code>{_esc(t.get('turn1'))}</code></td>"
        f"<td><code>{_esc(t.get('tool_res'))}</code></td><td><code>{_esc(t.get('final'))}</code></td>"
        f"<td>{'PASS' if t.get('ok') else 'FAIL'}</td></tr>"
        for t in (tool.get("traces") or [])[:10]
    )
    llm_rows = "".join(
        f"<tr><td><code>{_esc(cfg)}</code></td><td>{int(st['passed'])}/{int(st['n'])} ({st['pass_rate'] * 100:.1f}%)</td>"
        f"<td>{st['mean_score'] * 100:.1f}%</td><td>{int(st['audit_rejections'])}</td>"
        f"<td>{st['avg_tokens']:,.0f}</td><td>{st['mean_nonzero_passed']:,.0f}</td></tr>"
        for cfg, st in sorted((s_llm.get("by_config") or {}).items())
    )
    par_rows = "".join(
        f"<tr><td><code>{_esc(p)}</code></td><td>{int(st['passed'])}/{int(st['n'])} ({st['pass_rate'] * 100:.1f}%)</td>"
        f"<td>{st['mean_score'] * 100:.1f}%</td><td>{int(st['audit_rejections'])}</td>"
        f"<td>{st['mean_nonzero_passed']:,.0f}</td></tr>"
        for p, st in sorted((s_llm.get("by_paradigm") or {}).items())
    )
    lm_rows = "".join(
        f"<tr><td><code>{_esc(r['name'])}</code></td><td>{int(r['bytes'])}</td>"
        f"<td><b>{r['model_bpb']:.3f}</b></td><td>{r['uniform_bpb']:.1f}</td>"
        f"<td>{r['zlib_bpb']:.3f}</td><td>{r['bz2_bpb']:.3f}</td></tr>"
        for r in (blm.get("streams") or [])
    )
    _ = _safe_json

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZeroGrad-Omni Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0b1120;color:#e2e8f0;max-width:1120px;margin:0 auto;padding:24px;line-height:1.55}}
h1,h2{{color:#f8fafc}} .sub{{color:#94a3b8;margin-top:-8px}}
.bar{{display:flex;justify-content:space-between;align-items:center;gap:12px}}
button{{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:6px 12px;cursor:pointer}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}
.kpi{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px}}
.kpi .v{{font-size:22px;font-weight:700;color:#38bdf8}} .kpi .k{{font-size:12px;color:#94a3b8}}
.card{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;margin:16px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:7px 8px;border-bottom:1px solid #1f2937;text-align:left}}
th{{color:#94a3b8}} code{{background:#1e293b;padding:1px 5px;border-radius:4px;font-size:12px}}
.vgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:10px}}
.vcard{{background:#0f172a;border:1px solid #1f2937;border-radius:8px;padding:8px;text-align:center;font-size:12px}}
</style></head><body>
<div class="bar">
  <div>
    <h1 data-zh="ZeroGrad-Omni · 零训练手写权重统一 Transformer" data-en="ZeroGrad-Omni · Zero-Training Hand-Crafted Transformer">ZeroGrad-Omni · 零训练手写权重统一 Transformer</h1>
    <p class="sub" data-zh="纯 NumPy · 零 PyTorch · 零梯度下降 · 零位置编码 · 零 LayerNorm · 6 大原生能力" data-en="Pure NumPy · Zero PyTorch · Zero Gradient Descent · No PE · No LayerNorm · 6 Native Capabilities">纯 NumPy · 零 PyTorch · 零梯度下降 · 零位置编码 · 零 LayerNorm · 6 大原生能力</p>
  </div>
  <button id="langBtn" onclick="toggleLang()">English</button>
</div>
<div class="kpis">
  <div class="kpi"><div class="k" data-zh="总参数 (含零)" data-en="Total Params (incl. zeros)">总参数 (含零)</div><div class="v">{int(info.get("total_params", 0)):,}</div></div>
  <div class="kpi"><div class="k" data-zh="非零权重" data-en="Non-Zero Weights">非零权重</div><div class="v">{int(info.get("nonzero_params", 0)):,}</div></div>
  <div class="kpi"><div class="k" data-zh="稀疏度" data-en="Sparsity">稀疏度</div><div class="v">{float(info.get("sparsity_pct", 0)):.2f}%</div></div>
  <div class="kpi"><div class="k" data-zh="原生视觉 (12×12)" data-en="Native Vision (12×12)">原生视觉 (12×12)</div><div class="v">{float(vis.get("accuracy", 0)) * 100:.1f}%</div></div>
  <div class="kpi"><div class="k" data-zh="多轮工具调用 (E2E)" data-en="Tool Calling (E2E)">多轮工具调用 (E2E)</div><div class="v">{float(tool.get("e2e_accuracy", 0)) * 100:.1f}%</div></div>
  <div class="kpi"><div class="k" data-zh="32位精确算术" data-en="32-Digit Arith">32位精确算术</div><div class="v">{float(arith.get("accuracy", 0)) * 100:.1f}%</div></div>
</div>
<div class="card">
  <h2 data-zh="1. 原生视觉识别（12×12 SDF 偏移+噪点 & OOD 手绘位图）" data-en="1. Native Vision Recognition (12×12 Shifted/Noisy SDF & OOD Bitmaps)">1. 原生视觉识别（12×12 SDF 偏移+噪点 &amp; OOD 手绘位图）</h2>
  <p>SDF held-out: <b>{int(vis.get("correct", 0))}/{int(vis.get("n", 0))}</b> ({float(vis.get("accuracy", 0)) * 100:.1f}%) · OOD ASCII bitmaps: <b>{int(ood.get("correct", 0))}/{int(ood.get("n", 0))}</b> ({float(ood.get("accuracy", 0)) * 100:.1f}%)</p>
  {_vision_svg_grid(vis.get("traces") or [])}
</div>
<div class="card">
  <h2 data-zh="2. 原生多轮工具调用（4 个真实工具 + 无需调用拒答）" data-en="2. Native Multi-Turn Tool Calling (4 Live Tools + Abstention)">2. 原生多轮工具调用（4 个真实工具 + 无需调用拒答）</h2>
  <p>Turn-1: <b>{int(tool.get("turn1_correct", 0))}/{int(tool.get("n", 0))}</b> · End-to-End: <b>{int(tool.get("e2e_correct", 0))}/{int(tool.get("n", 0))}</b></p>
  <table><thead><tr><th>Prompt</th><th>Turn 1</th><th>Tool Result</th><th>Turn 2 Final</th><th>Status</th></tr></thead><tbody>{tool_rows}</tbody></table>
</div>
<div class="card">
  <h2 data-zh="3. 上下文记忆（Zorvantis 生造词感应头）与 Byte-LM" data-en="3. In-Context Memory (Zorvantis Induction) & Byte-LM">3. 上下文记忆（Zorvantis 生造词感应头）与 Byte-LM</h2>
  {_zorv_svg(float(icm.get("first_mention_bits", 0)), float(icm.get("second_mention_bits", 0)))}
  <p>KV retrieval: <b>{int(icm.get("kv_correct", 0))}/{int(icm.get("kv_n", 0))}</b> · Logic/Dyck-2: <b>{int(logic.get("correct", 0))}/{int(logic.get("n", 0))}</b></p>
  <table><thead><tr><th>Stream</th><th>Bytes</th><th>Model bpb</th><th>Uniform</th><th>zlib</th><th>bz2</th></tr></thead><tbody>{lm_rows}</tbody></table>
</div>
<div class="card">
  <h2 data-zh="4. Team A（编译器范式）vs Team B（纯手写矩阵）" data-en="4. Team A (Compiler DSL) vs Team B (Direct Handwritten)">4. Team A（编译器范式）vs Team B（纯手写矩阵）</h2>
  <table><thead><tr><th>Team</th><th>Vision (SDF)</th><th>Vision (OOD)</th><th>Byte-LM bpb</th><th>Zorvantis Drop</th><th>Vision NZ</th></tr></thead><tbody>
    <tr><td><b>Team A (compiler.py)</b></td><td>{float(vis.get("accuracy", 0)) * 100:.1f}%</td><td>{float(ood.get("accuracy", 0)) * 100:.1f}%</td><td>{float(blm.get("mean_bpb", 0)):.3f}</td><td>{float(icm.get("bits_drop", 0)):.2f} b</td><td>{int(omni.get("vision_nonzero_params", 0)):,}</td></tr>
    <tr><td>Team B (handwritten.py)</td><td>{float((tb.get("vision_sdf") or {}).get("accuracy", 0)) * 100:.1f}%</td><td>{float((tb.get("vision_ood") or {}).get("accuracy", 0)) * 100:.1f}%</td><td>{float((tb.get("byte_lm") or {}).get("mean_bpb", 0)):.3f}</td><td>{float((tb.get("zorvantis") or {}).get("bits_drop", 0)):.2f} b</td><td>{int((tb.get("vision_info") or {}).get("nonzero_params", 0)):,}</td></tr>
  </tbody></table>
</div>
<div class="card">
  <h2 data-zh="5. LLM 零训练电路合成基准（M4-max vs M4-high vs M4-low vs M3.1-Flash）" data-en="5. LLM Zero-Training Circuit Synthesis Benchmark">5. LLM 零训练电路合成基准（M4-max vs M4-high vs M4-low vs M3.1-Flash）</h2>
  <p>Total trials: <b>{int(s_llm.get("total_trials", 0))}</b> · Total tokens: <b>{int(s_llm.get("total_tokens", 0)):,}</b></p>
  <table><thead><tr><th>Config</th><th>Passed</th><th>Mean Score</th><th>Audit Reject</th><th>Avg Tok</th><th>Mean NZ (Passed)</th></tr></thead><tbody>{llm_rows}</tbody></table>
  <h3 style="margin-top:14px">By Paradigm</h3>
  <table><thead><tr><th>Paradigm</th><th>Passed</th><th>Mean Score</th><th>Audit Reject</th><th>Mean NZ (Passed)</th></tr></thead><tbody>{par_rows}</tbody></table>
</div>
<script>
let lang='zh';
function toggleLang(){{
  lang=lang==='zh'?'en':'zh';
  document.getElementById('langBtn').textContent=lang==='zh'?'English':'中文';
  document.querySelectorAll('[data-zh]').forEach(el=>el.textContent=el.dataset[lang]);
}}
</script></body></html>"""


def write_html_report(bundle: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(bundle), encoding="utf-8")
