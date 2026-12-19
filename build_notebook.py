"""把 trail/*.py 組成 Colab notebook（每個模組一格 %%writefile），確保 notebook 的程式碼和測試過的版本一模一樣。"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
REPO = "chrisfang20060717-maker/trail-load-agent"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def module_cell(path):
    return code(f"%%writefile {path}\n" + (ROOT / path).read_text(encoding="utf-8"))


cells = [
    md(f"""
# ⛰️ 山行配重官：百岳健行配重與補給規劃 Agent

輸入路線里程、爬升、天數、體重和裝備清單，Agent 會算出每天要帶多少水、多少食物，並在背包太重時發出警示。

- **模型**：可選 Groq（`openai/gpt-oss-120b` 等開源模型）或 Google Gemini（Flash 系列），都透過 function calling 使用工具
- **分工**：LLM 負責理解需求、決定呼叫哪個工具、用白話解說；精確的數字一律交給 6 個 Python 工具計算
- **防呆**：程式會檢核 LLM 有沒有漏呼叫工具、數字有沒有在工具之間接對；沒通過就請它修正，再不行就改用固定流程的結果
- **原始碼與測試**：https://github.com/{REPO}

**使用方式**：依序執行每一格。Agent 模式需要 API 金鑰：左側 🔑「密鑰」新增 `GROQ_API_KEY` 或 `GEMINI_API_KEY`（有一個就可以），並開啟筆記本存取權。沒有金鑰也能用「計算模式」。
"""),
    md("## 1. 安裝套件"),
    code("!pip install -q google-genai==3.9.0 groq gradio==6.33.0\n!mkdir -p trail"),
    md("## 2. 讀取 API 金鑰\n"
       "- Groq：到 [GroqCloud](https://console.groq.com/keys) 建立金鑰，存在 Colab「密鑰」，名稱 `GROQ_API_KEY`\n"
       "- Gemini：到 [Google AI Studio](https://aistudio.google.com/apikey) 建立金鑰，名稱 `GEMINI_API_KEY`\n\n"
       "兩個都有時預設用 Groq；想改用 Gemini，把下面的 `PROVIDER` 改成 `\"gemini\"`。"),
    code("""
KEYS = {}
for provider, name in [("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY")]:
    try:
        from google.colab import userdata
        KEYS[provider] = (userdata.get(name) or "").strip()
    except Exception:
        KEYS[provider] = ""
PROVIDER = "groq" if KEYS["groq"] else "gemini"
for p, k in KEYS.items():
    print(f"{p}：", "已讀到金鑰" if k else "沒有金鑰")
print("Agent 模式預設使用：", PROVIDER if KEYS[PROVIDER] else "（沒有金鑰，只能用計算模式）")
"""),
    md("""
## 3. 六個計算工具（`trail/tools.py`）

| 工具 | 輸入 | 輸出 | 計算依據 |
|---|---|---|---|
| `calc_base_weight` | 裝備清單 | 基礎重量、最重前三項 | 加總、排序（自動排除水／食物／燃料） |
| `estimate_time` | 里程、爬升、k | 行走時間 | Naismith：每 5 km 1 h＋每爬升 600 m 1 h，× k |
| `estimate_energy` | 體重、背重、時間、里程、爬升 | 熱量 kcal | Pandolf (1977) |
| `plan_water` | 行走時間 | 需水量 L | 約 0.5 L/h（REI） |
| `plan_food` | 行走熱量、休息時數 | 食物重量 kg | (行走＋休息 1 kcal/kg/h) ÷ 4 kcal/g |
| `check_load_safety` | 背包各部分重量、體重 | 比例、等級、建議 | 過夜背包約 ≤ 20% 體重（經驗法則，可調） |
"""),
    module_cell("trail/tools.py"),
    md("## 4. 行程、固定流程（計算模式）與檢核（`trail/planner.py`）"),
    module_cell("trail/planner.py"),
    md("## 5. LLM Agent（`trail/agent.py`）\n系統提示詞規定「數字一律用工具」；LLM 選的工具由程式執行，每次呼叫都會被記錄下來給程式檢核。"
       "Gemini 用 SDK 的自動工具呼叫，Groq 用 OpenAI 相容格式的工具呼叫迴圈（`GroqChat`）。"),
    module_cell("trail/agent.py"),
    md("## 6. Gradio 介面（`trail/ui.py`）"),
    module_cell("trail/ui.py"),
    code("open('trail/__init__.py', 'w').close()"),
    md("### 先測試金鑰（幾秒內完成）\n只送一個很小的請求。不能用時會說明原因：金鑰錯誤、免費額度用完，或模型忙碌。"),
    code("""
from trail.agent import check_key
for p, k in KEYS.items():
    if k:
        r = check_key(k, provider=p)
        print(("✅ " if r["ok"] else "❌ ") + r["message"], f"（{r['seconds']} 秒）")
if not any(KEYS.values()):
    print("沒有金鑰：只能用計算模式")
"""),
    md("## 7. 驗證：重現提案的手算（玉山第 1 天）\n提案條件：8.5 km、爬升 800 m、體重 65 kg、背 10.7 kg、k = 1.5、η = 1.2 → 手算 4.5 h、1,149 kcal。"),
    code("""
from trail.tools import estimate_time, estimate_energy
t = estimate_time(1, "塔塔加→排雲", 8.5, 800, k=1.5)
e = estimate_energy(1, "塔塔加→排雲", 65, 10.7, t["hours"], 8.5, 800, 1.2)
print(t["basis"]); print("熱量：", e["kcal"], "kcal（提案手算 1,149）")
t1 = estimate_time(1, "塔塔加→排雲", 8.5, 800, k=1.0)
print("k = 1.0：", t1["hours"], "h、", estimate_energy(1, "x", 65, 10.7, t1["hours"], 8.5, 800, 1.2)["kcal"], "kcal（提案：約 1,089）")
"""),
    md("## 8. 計算模式：玉山主峰線 2 天 1 夜"),
    code("""
import pandas as pd
from trail.planner import YUSHAN_GEAR, YUSHAN_SEGMENTS, Trip, parse_segments, run_plan
segs, errs = parse_segments(YUSHAN_SEGMENTS)
trip = Trip(body_kg=65, gear_text=YUSHAN_GEAR, segments=segs)
ref = run_plan(trip)
display(pd.DataFrame(ref["rows"]))
w = ref["worst"]; print(f"最重時刻：{w['label']}｜{w['total_kg']} kg｜{w['ratio_pct']}｜{w['level']}")
"""),
    md("## 9. 不同情境測試"),
    code("""
cases = {
    "基礎重量 13 kg（提案說會超重）": dict(body_kg=65, gear_text="全部裝備:13"),
    "體重 45 kg 的人背同樣裝備": dict(body_kg=45, gear_text=YUSHAN_GEAR),
    "體重 90 kg 的人背同樣裝備": dict(body_kg=90, gear_text=YUSHAN_GEAR),
}
for name, kw in cases.items():
    r = run_plan(Trip(segments=segs, **kw))["worst"]
    print(f"{name:<22} → {r['total_kg']} kg，{r['ratio_pct']}，{r['level']}  {r['suggestion']}")

three, _ = parse_segments("1,登山口→山屋A,10,900,100\\n2,山屋A→山屋B,12,600,600\\n3,山屋B→登山口,9,100,1200")
r3 = run_plan(Trip(body_kg=70, gear_text="裝備:8", segments=three))
print("\\n三天行程每段出發背包：", [p["total"] for p in r3["packs"]], "kg（逐日變輕）")

bad, errs = parse_segments("1,A,abc,100\\n1,B,5\\n3,C,5,100")
print("\\n錯誤輸入會被指出：", *errs, sep="\\n  ")
"""),
    md("## 10. Agent 模式：讓 LLM 自己選工具\n下面會印出 LLM 呼叫了哪些工具、程式檢核結果，以及它的白話解說。"),
    code("""
from trail.agent import run_agent, log_as_text
if not KEYS[PROVIDER]:
    print("沒有金鑰：跳過 Agent 模式（在「密鑰」設定 GROQ_API_KEY 或 GEMINI_API_KEY 後重新執行第 2 格和這一格）")
else:
    out = run_agent(trip, api_key=KEYS[PROVIDER], provider=PROVIDER, note="第二天想輕裝攻頂，再回排雲拿大背包下山",
                    on_step=lambda n, name: print(f"  第 {n} 次工具呼叫：{name}", flush=True))
    print("執行方式：", out["mode"], "｜模型：", out["provider"], out["model"])
    print("\\n【Agent 呼叫的工具】\\n" + log_as_text(out["log"]))
    print("\\n【程式檢核】"); [print(("✅ " if ok else "❌ ") + m) for ok, m in out["checks"]]
    for n in out["notes"]: print("・", n)
    print("\\n【LLM 解說】\\n" + out["explanation"])
"""),
    md("## 11. 開啟網頁介面\n執行後會出現一個 `gradio.live` 公開網址（72 小時有效），也可以直接在下方操作。"),
    code("""
from trail.ui import build_ui
demo, css = build_ui(default_keys=KEYS)
demo.launch(share=True, css=css, debug=False)
"""),
]

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "name": "trail_load_agent.ipynb"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(ROOT / "trail_load_agent.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", len(cells), "cells")
