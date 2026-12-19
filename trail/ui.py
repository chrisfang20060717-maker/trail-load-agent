"""Gradio 介面：左邊填路線、體重、裝備；右邊顯示 Agent 呼叫了哪些工具、每日表格、背包重量變化、解說與警示。"""
from __future__ import annotations

import pandas as pd

from .agent import log_as_text, run_agent
from .planner import YUSHAN_GEAR, YUSHAN_SEGMENTS, Trip, parse_segments, run_plan, validate_trip

PRESETS = {
    "玉山主峰線 2 天 1 夜（塔塔加→排雲→主峰→下山）": YUSHAN_SEGMENTS,
    "自訂（清空行程表）": "日,路段,里程km,爬升m,下降m,輕裝,出發前可補水\n",
}
LEVEL_COLOR = {"輕鬆": "#2e7d32", "合理": "#2e7d32", "超重": "#e65100", "危險": "#c62828"}
DISCLAIMER = "⚠️ 這些估算只是行前參考，不能取代山區天候、入園規定與自身狀況判斷。"

CSS = """
.status-box {border-radius: 12px; padding: 14px 16px; border: 2px solid var(--border-color-primary);}
footer {display: none !important;}
"""


def gr_update(**kw):
    import gradio as gr
    return gr.update(**kw)


def _chart_df(trip: Trip, result: dict) -> pd.DataFrame:
    rows = []
    for i, (s, p) in enumerate(zip(trip.segments, result["packs"]), 1):
        label = f"{i:02d} D{s.day} {s.name}" + ("（輕裝）" if s.light else "")
        rows.append({"順序": i, "路段": label, "公斤": p["total"], "項目": "出發時背包重量"})
        rows.append({"順序": i, "路段": label, "公斤": round(trip.limit * trip.body_kg, 1), "項目": f"{trip.limit:.0%} 體重門檻"})
    return pd.DataFrame(rows)


def _status_md(out: dict, trip: Trip) -> str:
    r = out["result"]
    w = r["worst"]
    color = LEVEL_COLOR.get(w["level"], "#333") if w else "#333"
    lines = [f"**執行方式：** {out['mode']}" + (f"（{out.get('provider', '')} `{out['model']}`）" if out.get("model") else "")]
    if w:
        lines.append(f"<span style='color:{color};font-size:1.25em;font-weight:700'>"
                     f"最重時刻：{w['label']}｜{w['total_kg']} kg｜占體重 {w['ratio_pct']}｜{w['level']}</span>")
        if w["suggestion"]:
            lines.append(f"**減重建議：** {w['suggestion']}")
    base = r["base"]
    lines.append(f"**基礎重量：** {base['base_kg']} kg（最重：" + "、".join(f"{d['item']} {d['kg']} kg" for d in base["top3"]) + "）")
    if base["excluded"]:
        lines.append("**已從基礎重量排除的消耗品：** " + "、".join(d["item"] for d in base["excluded"]))
    if base["errors"]:
        lines.append("**看不懂的裝備行（已略過）：** " + "；".join(base["errors"]))
    foods = "、".join(f"第 {d} 天 {f['food_kg']} kg（{f['day_kcal']:.0f} kcal）" for d, f in r["foods"].items())
    lines.append(f"**食物：** {foods}")
    lines.append(DISCLAIMER)
    return "\n\n".join(lines)


def _checks_md(out: dict) -> str:
    if not out["checks"]:
        return "（計算模式：固定順序呼叫工具，不需要檢核 LLM）"
    lines = [("- ✅ " if ok else "- ❌ ") + m for ok, m in out["checks"]]
    if out.get("notes"):
        lines += ["", "**過程紀錄：**"] + [f"- {n}" for n in out["notes"]]
    return "\n".join(lines)


def plan(api_key, mode, body_kg, seg_text, gear_text, note, k, terrain, water_rate, kcal_per_g, limit_pct,
         fuel_kg, light_pack_kg, _client=None, progress=None, provider="Gemini"):
    segs, errs = parse_segments(seg_text)
    trip = Trip(body_kg=float(body_kg or 0), gear_text=gear_text or "", segments=segs, fuel_kg=float(fuel_kg),
                light_pack_kg=float(light_pack_kg), k=float(k), terrain=float(terrain), water_rate=float(water_rate),
                kcal_per_g=float(kcal_per_g), limit=float(limit_pct) / 100)
    errs += validate_trip(trip)
    if errs:
        msg = "### 請先修正輸入\n" + "\n".join(f"- {e}" for e in errs)
        empty = pd.DataFrame(columns=["日", "路段", "里程 km", "爬升 m", "時間 h", "熱量 kcal", "需水 L", "背包 kg"])
        return msg, empty, gr_update(value=None), "", "", ""
    if mode.startswith("Agent") and (api_key or _client):
        def step(n, name):                           # 讓畫面顯示 LLM 正在呼叫第幾個工具，而不是只有轉圈圈
            if progress is not None:
                progress(min(n / 18, 0.95), desc=f"{provider} 規劃中：第 {n} 次工具呼叫（{name}）")
        if progress is not None:
            progress(0.02, desc=f"正在連線 {provider}…")
        out = run_agent(trip, api_key=(api_key or "").strip(), note=note or "", client=_client, on_step=step,
                        provider=provider.lower())
    else:
        log = []
        def call(name, f, **kw):
            res = f(**kw)
            log.append({"tool": name, "args": kw, "result": res})
            return res
        res = run_plan(trip, call)
        why = "計算模式（不用 LLM）" if not mode.startswith("Agent") else "計算模式（沒有填 API 金鑰）"
        out = {"mode": why, "model": None, "result": res, "log": log, "explanation": "", "checks": [], "notes": []}
    table = pd.DataFrame(out["result"]["rows"])
    cdf = _chart_df(trip, out["result"])
    ymax = float(cdf["公斤"].max()) * 1.15
    chart = gr_update(value=cdf, y_lim=[0, round(ymax + 0.5)])
    expl = out["explanation"] or "（計算模式沒有 LLM 解說。切換到 Agent 模式並填入 Groq 或 Gemini 的 API 金鑰，就會由 LLM 自己選工具並用白話解說。）"
    return (_status_md(out, trip), table, chart, expl,
            log_as_text(out["log"]), _checks_md(out))


def build_ui(default_key: str = "", _client=None, default_keys=None):
    """default_keys：{"groq": 金鑰, "gemini": 金鑰}；有 Groq 金鑰就預設用 Groq。"""
    import gradio as gr

    with gr.Blocks(title="山行配重官") as demo:
        gr.Markdown("# ⛰️ 山行配重官\n百岳健行配重與補給規劃 Agent：輸入路線和裝備，算出每天要帶多少水、多少食物，背包太重會發出警示。")
        with gr.Row():
            with gr.Column(scale=4):
                keys = {"groq": "", "gemini": default_key or "", **(default_keys or {})}
                first = "Groq" if keys.get("groq") else "Gemini"
                mode = gr.Radio(["Agent 模式（LLM 自己選工具）", "計算模式（不用 LLM）"],
                                value="Agent 模式（LLM 自己選工具）", label="執行方式")
                provider = gr.Radio(["Groq", "Gemini"], value=first, label="模型供應商")
                api_key = gr.Textbox(value=keys.get(first.lower(), ""), type="password", label="API 金鑰",
                                     placeholder="在 Colab 的「密鑰」設定 GROQ_API_KEY 或 GEMINI_API_KEY 會自動帶入")
                preset = gr.Dropdown(list(PRESETS), value=list(PRESETS)[0], label="路線範本")
                body = gr.Number(value=65, label="體重（kg）")
                segs = gr.Textbox(value=YUSHAN_SEGMENTS, lines=6, label="行程表（日,路段,里程km,爬升m,下降m,輕裝,出發前可補水）")
                gear = gr.Textbox(value=YUSHAN_GEAR, lines=8, label="裝備清單（品項:重量，可寫 kg 或 g）")
                note = gr.Textbox(lines=2, label="補充需求（Agent 模式會一起考慮）", placeholder="例如：我怕冷、第二天想輕裝攻頂")
                with gr.Accordion("進階參數（預設值都有查證來源）", open=False):
                    k = gr.Slider(1.0, 2.5, value=1.4, step=0.05, label="時間修正係數 k（玉山官方步程校準 ≈ 1.4）")
                    terrain = gr.Slider(1.0, 1.5, value=1.2, step=0.1, label="Pandolf 地形係數（山徑 1.2）")
                    water = gr.Slider(0.3, 1.0, value=0.5, step=0.05, label="每小時需水量 L（REI：約 0.5）")
                    density = gr.Slider(3.0, 6.0, value=4.0, step=0.1, label="食物熱量密度 kcal/g（乾糧 3.5–4.4）")
                    limit = gr.Slider(10, 30, value=20, step=1, label="背包門檻（占體重 %）")
                    fuel = gr.Number(value=0.3, label="燃料（kg）")
                    light = gr.Number(value=2.0, label="輕裝包重量（kg）")
                btn = gr.Button("開始規劃", variant="primary")
            with gr.Column(scale=6):
                status = gr.Markdown(elem_classes="status-box")
                table = gr.Dataframe(label="每日表格", wrap=True)
                chart = gr.LinePlot(x="路段", y="公斤", color="項目", tooltip=["路段", "公斤", "項目"],
                                    title="背包重量變化：藍線＝出發時背包重量，橘線＝體重門檻", label="背包重量變化",
                                    x_label_angle=-20, height=360)
                expl = gr.Markdown(label="LLM 白話解說")
                with gr.Accordion("Agent 呼叫了哪些工具", open=True):
                    log = gr.Textbox(lines=12, show_label=False)
                with gr.Accordion("程式檢核結果", open=True):
                    checks = gr.Markdown()

        preset.change(lambda p: PRESETS[p], preset, segs)
        def on_click(api_key, mode, body_kg, seg_text, gear_text, note, k, terrain, water_rate, kcal_per_g,
                     limit_pct, fuel_kg, light_pack_kg, prov, progress=gr.Progress()):
            return plan(api_key, mode, body_kg, seg_text, gear_text, note, k, terrain, water_rate, kcal_per_g,
                        limit_pct, fuel_kg, light_pack_kg, _client=_client, progress=progress, provider=prov)

        provider.change(lambda p: keys.get(p.lower(), ""), provider, api_key)
        btn.click(on_click,
                  [api_key, mode, body, segs, gear, note, k, terrain, water, density, limit, fuel, light, provider],
                  [status, table, chart, expl, log, checks])
    return demo, CSS
