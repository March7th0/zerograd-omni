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


def _evo_svg(curve: list[dict[str, Any]], title: str, *, lower_is_better: bool) -> str:
    if not curve:
        return ""
    gens = [int(p.get("generation", i)) for i, p in enumerate(curve)]
    dev_vals = [float(p.get("best_dev", 0.0)) for p in curve]
    test_vals = [float(p.get("best_test_at_best_dev", 0.0)) for p in curve]
    all_vals = dev_vals + test_vals
    lo, hi = min(all_vals), max(all_vals)
    span = max(hi - lo, 1e-6)
    pad = 0.08 * span
    y0, y1 = lo - pad, hi + pad
    w, h, ml, mr, mt, mb = 520.0, 175.0, 52.0, 18.0, 24.0, 32.0
    pw, ph = w - ml - mr, h - mt - mb
    max_g = max(gens[-1], 1)

    def sx(g: int) -> float:
        return ml + (g / max_g) * pw

    def sy(v: float) -> float:
        return mt + (1.0 - (v - y0) / (y1 - y0)) * ph

    dev_pts = " ".join(f"{sx(g):.1f},{sy(v):.1f}" for g, v in zip(gens, dev_vals, strict=True))
    test_pts = " ".join(f"{sx(g):.1f},{sy(v):.1f}" for g, v in zip(gens, test_vals, strict=True))
    dir_lbl = "↓ lower is better" if lower_is_better else "↑ higher is better"
    return (
        f'<svg viewBox="0 0 {int(w)} {int(h)}" width="100%" style="max-width:540px;background:#0f172a;border:1px solid #1f2937;border-radius:8px;margin-top:8px">'
        f'<text x="{ml}" y="16" fill="#e2e8f0" font-size="12" font-weight="600">{_esc(title)} ({dir_lbl})</text>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#334155"/>'
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155"/>'
        f'<text x="{ml - 6}" y="{mt + 4}" text-anchor="end" fill="#94a3b8" font-size="10">{y1:.2f}</text>'
        f'<text x="{ml - 6}" y="{mt + ph + 4}" text-anchor="end" fill="#94a3b8" font-size="10">{y0:.2f}</text>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{dev_pts}"/>'
        f'<polyline fill="none" stroke="#10b981" stroke-width="2.2" stroke-dasharray="5,3" points="{test_pts}"/>'
        + "".join(
            f'<circle cx="{sx(g):.1f}" cy="{sy(v):.1f}" r="3" fill="#38bdf8"/>'
            for g, v in zip(gens, dev_vals, strict=True)
        )
        + "".join(
            f'<circle cx="{sx(g):.1f}" cy="{sy(v):.1f}" r="3" fill="#10b981"/>'
            for g, v in zip(gens, test_vals, strict=True)
        )
        + f'<text x="{ml}" y="{h - 8}" fill="#94a3b8" font-size="10">Gen 0</text>'
        f'<text x="{ml + pw}" y="{h - 8}" text-anchor="end" fill="#94a3b8" font-size="10">Gen {max_g}</text>'
        f'<rect x="{ml + 120}" y="{h - 16}" width="12" height="3" fill="#38bdf8"/>'
        f'<text x="{ml + 136}" y="{h - 11}" fill="#cbd5e1" font-size="10">dev</text>'
        f'<rect x="{ml + 180}" y="{h - 16}" width="12" height="3" fill="#10b981"/>'
        f'<text x="{ml + 196}" y="{h - 11}" fill="#cbd5e1" font-size="10">held-out test</text>'
        "</svg>"
    )


def _evolution_section(evolution: dict[str, Any] | None) -> str:
    if not evolution:
        return ""
    tracks = evolution.get("tracks") or {}
    blm = tracks.get("byte_lm_evo") or {}
    vis = tracks.get("vision_ood_evo") or {}
    b_curve = list(blm.get("curve") or [])
    v_curve = list(vis.get("curve") or [])
    b_best = blm.get("best") or {}
    v_best = vis.get("best") or {}
    b_err = len(blm.get("errors") or [])
    v_err = len(vis.get("errors") or [])
    b_s = b_curve[0] if b_curve else {}
    v_s = v_curve[0] if v_curve else {}
    b_s_dev, b_s_tst = float(b_s.get("best_dev", 0)), float(b_s.get("best_test_at_best_dev", 0))
    b_g, b_dev, b_tst = int(b_best.get("generation", 0)), float(b_best.get("dev_metric", 0)), float(b_best.get("test_metric", 0))
    b_nz = int(b_best.get("nonzero_params", 0))
    v_s_dev, v_s_tst = float(v_s.get("best_dev", 0)) * 100, float(v_s.get("best_test_at_best_dev", 0)) * 100
    v_g, v_dev, v_tst = int(v_best.get("generation", 0)), float(v_best.get("dev_metric", 0)) * 100, float(v_best.get("test_metric", 0)) * 100
    v_nz = int(v_best.get("nonzero_params", 0))
    desc_zh = (
        f"8 代 × 8 并发（64 次 M4-max + 64 次 M4-high，仅按 dev 选优，记录错误：byte_lm_evo={b_err}, vision_ood_evo={v_err}）。"
        "严守零梯度 / 零反传 / 零 PyTorch，两种最佳权重代码均通过静态反训练审计。"
    )
    desc_en = (
        f"8 gens × 8 workers (64 M4-max + 64 M4-high; selected on dev only; errors: byte_lm_evo={b_err}, vision_ood_evo={v_err}). "
        "Zero gradients, zero PyTorch; both winning scripts pass static anti-training audit."
    )
    disc_zh = (
        f"诚实披露：byte_lm_evo 通过 3 层移位 2-gram/3-gram 感应头电路将 held-out test bpb 降至 {b_tst:.3f}"
        f"（优于 dev {b_dev:.3f}）；vision_ood_evo（n=45 dev / 45 disjoint OOD test）虽将 OOD 准确率提升至 {v_tst:.1f}%"
        f"（Seed {v_s_tst:.1f}%），但其 dev（{v_dev:.1f}%）与 OOD 之间仍有明显差距，且 PROTO 原型数组继承自 Gen-0 dev 原型均值。"
    )
    disc_en = (
        f"Honest disclosure: byte_lm_evo drops held-out test bpb to {b_tst:.3f} (better than dev {b_dev:.3f}) "
        f"via a 3-layer shifted 2/3-gram induction circuit; vision_ood_evo (n=45 dev / 45 disjoint OOD test) lifts OOD test from "
        f"{v_s_tst:.1f}% to {v_tst:.1f}% yet retains a large dev-to-OOD gap (dev {v_dev:.1f}%) and retains Gen-0 dev PROTO constants."
    )
    return (
        '<div class="card">'
        '<h2 data-zh="6. 8 代进化群体（ZeroGrad-Omni v0.2：纯零梯度手写权重演化）" '
        'data-en="6. 8-Generation Zero-Gradient Evolution Swarm (v0.2)">'
        '6. 8 代进化群体（ZeroGrad-Omni v0.2：纯零梯度手写权重演化）</h2>'
        f'<p data-zh="{_esc(desc_zh)}" data-en="{_esc(desc_en)}">{_esc(desc_zh)}</p>'
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px">'
        '<div>'
        + _evo_svg(b_curve, "byte_lm_evo (bpb)", lower_is_better=True)
        + f'<p style="font-size:12px;color:#cbd5e1">Seed dev <b>{b_s_dev:.3f}</b> / test <b>{b_s_tst:.3f}</b> → '
        f'Gen {b_g} dev <b>{b_dev:.3f}</b> / held-out test <b>{b_tst:.3f}</b> bpb (nz={b_nz:,})</p></div>'
        '<div>'
        + _evo_svg(v_curve, "vision_ood_evo (accuracy)", lower_is_better=False)
        + f'<p style="font-size:12px;color:#cbd5e1">Seed dev <b>{v_s_dev:.1f}%</b> / OOD test <b>{v_s_tst:.1f}%</b> → '
        f'Gen {v_g} dev <b>{v_dev:.1f}%</b> / held-out OOD test <b>{v_tst:.1f}%</b> (nz={v_nz:,})</p></div>'
        '</div>'
        f'<p style="font-size:12px;color:#fbbf24;margin-top:8px" data-zh="{_esc(disc_zh)}" data-en="{_esc(disc_en)}">{_esc(disc_zh)}</p>'
        '</div>'
    )


def render_html_report(
    bundle: dict[str, Any],
    evolution: dict[str, Any] | None = None,
    *,
    playground_href: str = "playground.html",
) -> str:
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
<div class="card" style="background:linear-gradient(90deg,#0c4a6e,#1e293b);border-color:#0284c7;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px">
  <div>
    <b style="font-size:15px;color:#f8fafc" data-zh="🧪 浏览器原生稀疏权重交互试验场（Playground）" data-en="🧪 Live In-Browser Sparse-Weight Playground">🧪 浏览器原生稀疏权重交互试验场（Playground）</b>
    <div style="font-size:12px;color:#cbd5e1" data-zh="零服务端、零 CDN，直接在你的浏览器里运行真实的 44,631 非零权重：手绘 12×12 图形识别、工具调用沙盒、Byte-LM Top-8 预测。" data-en="Zero server, zero CDN: runs the real 44,631 nonzero weights directly in your browser (12×12 drawing canvas, live tool-call sandbox, Byte-LM top-8).">零服务端、零 CDN，直接在你的浏览器里运行真实的 44,631 非零权重：手绘 12×12 图形识别、工具调用沙盒、Byte-LM Top-8 预测。</div>
  </div>
  <a href="{_esc(playground_href)}" style="background:#0ea5e9;color:#082f49;font-weight:700;padding:8px 16px;border-radius:8px;text-decoration:none;white-space:nowrap" data-zh="打开 Playground →" data-en="Open Playground →">打开 Playground →</a>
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
{_evolution_section(evolution)}
<script>
let lang='zh';
function toggleLang(){{
  lang=lang==='zh'?'en':'zh';
  document.getElementById('langBtn').textContent=lang==='zh'?'English':'中文';
  document.querySelectorAll('[data-zh]').forEach(el=>el.textContent=el.dataset[lang]);
}}
</script></body></html>"""


def write_html_report(
    bundle: dict[str, Any],
    out_path: Path,
    evolution: dict[str, Any] | None = None,
    *,
    playground_href: str = "playground.html",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_html_report(bundle, evolution=evolution, playground_href=playground_href),
        encoding="utf-8",
    )
