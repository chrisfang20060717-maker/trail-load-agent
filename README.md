# ⛰️ 山行配重官：百岳健行配重與補給規劃 Agent

生成式 AI 期末專案。輸入路線里程、爬升、天數、體重和裝備清單，Agent 會算出每天要帶多少水、多少食物，並在背包太重時發出警示。示範路線：玉山主峰線 2 天 1 夜。

**▶ 在 Colab 開啟：** https://colab.research.google.com/github/chrisfang20060717-maker/trail-load-agent/blob/main/trail_load_agent.ipynb

## 架構
```
使用者（Gradio 表單）──► LLM Agent ──► 6 個 Python 工具 ──► 程式檢核 ──► 每日表格／重量變化圖／警示／白話解說
                          │ 自己決定呼叫哪個工具        ▲            │ 沒通過：請 LLM 修正一次
                          └──────── 工具結果回傳 ───────┘            └ 再不過：改用固定流程（計算模式）
```
- **模型**：可選 Groq（OpenAI 相容的工具呼叫，依序嘗試 openai/gpt-oss-120b、llama-3.3-70b-versatile、openai/gpt-oss-20b）或 Google Gemini Flash（`google-genai` SDK 的 function calling，依序嘗試 gemini-3.8 / 3.6 / 3.5 / 2.5 Flash）
- **分工**：LLM 理解需求、選工具、填參數、解說；數字一律由 Python 工具計算
- **工具**：calc_base_weight、estimate_time（Naismith）、estimate_energy（Pandolf）、plan_water、plan_food、check_load_safety

## 檔案
| 路徑 | 內容 |
|---|---|
| `trail_load_agent.ipynb` | Colab 筆記本（由 `build_notebook.py` 從下列模組產生） |
| `trail/tools.py` | 6 個計算工具 |
| `trail/planner.py` | 行程解析、計算模式、背包重量變化、Agent 檢核 |
| `trail/agent.py` | LLM Agent：Gemini 與 Groq（系統提示詞、工具紀錄、檢核、修正、備援） |
| `trail/ui.py` | Gradio 介面 |
| `tests/` | 39 個自動測試，含「假 Gemini／Groq 伺服器」 |
| `docs/sources.md` | 每個參數的來源 |
| `docs/dev-log.md` | 開發與調整紀錄 |

## 在自己電腦上測試
```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

> ⚠️ 這些估算只是行前參考，不能取代山區天候、入園規定與自身狀況判斷。
