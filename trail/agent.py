"""LLM Agent（Gemini 或 Groq）：讓 LLM 自己決定呼叫哪些工具，程式負責記錄、檢核與備援。"""
from __future__ import annotations

import functools
import inspect
import json
import re
import time

from .planner import Trip, assemble, carried_water, pack_at, run_plan, verify_log
from .tools import TOOLS

MODEL_CANDIDATES = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
GROQ_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"]
PROVIDERS = {
    "gemini": {"label": "Gemini", "models": MODEL_CANDIDATES, "key_name": "GEMINI_API_KEY",
               "key_site": "Google AI Studio"},
    "groq": {"label": "Groq", "models": GROQ_MODELS, "key_name": "GROQ_API_KEY", "key_site": "GroqCloud（console.groq.com）"},
}
REQUEST_TIMEOUT_MS = 45_000   # 單次請求最多等 45 秒，避免畫面一直轉圈圈
RETRY_CODES = [429, 503]      # 暫時性錯誤：SDK 會在同一個請求上自動等待後重試，不必整段重來
BUSY_WORDS = ("503", "UNAVAILABLE", "overloaded", "high demand")
QUOTA_WORDS = ("429", "RESOURCE_EXHAUSTED", "quota", "rate limit")
KEY_WORDS = ("API_KEY_INVALID", "API key not valid", "Invalid API Key", "PERMISSION_DENIED", "401", "403",
             "UNAUTHENTICATED", "AuthenticationError")
TIMEOUT_WORDS = ("timed out", "Timeout", "ReadTimeout", "ConnectTimeout")


def _has(e, words) -> bool:
    s = f"{type(e).__name__} {e}"
    return any(w in s for w in words)


def _is_missing(e) -> bool:
    s = str(e)
    return ("404" in s or "NOT_FOUND" in s or "not found" in s.lower() or "model_not_found" in s
            or "decommissioned" in s)


def _is_busy(e) -> bool:
    return _has(e, BUSY_WORDS)


def _is_quota(e) -> bool:
    return _has(e, QUOTA_WORDS)


def _fail_message(e, provider: str = "gemini") -> str:
    p = PROVIDERS[provider]
    name = p["label"]
    if _has(e, KEY_WORDS):
        return (f"{name} 金鑰無效或沒有權限：請到 {p['key_site']} 重新建立金鑰，確認 Colab「密鑰」名稱是 "
                f"{p['key_name']}、有開啟「筆記本存取權」，改完後重新執行第 2 格。")
    if _is_quota(e):
        reset = "如果是每日次數用完，要等太平洋時間午夜（台灣時間約下午 4 點）重置。" if provider == "gemini" else \
                "如果是每日次數用完，要等隔天額度重置，或改用另一個供應商。"
        return f"超過 {name} 免費額度（429）：每分鐘次數用完就等 1 分鐘再試；{reset}已改用計算模式。"
    if _is_busy(e):
        return f"{name} 模型暫時忙碌（503），已改用計算模式。請過幾分鐘再按一次「開始規劃」。"
    if _has(e, TIMEOUT_WORDS):
        return f"{name} 超過 45 秒沒有回應，已改用計算模式。請確認網路後再試一次。"
    if _is_missing(e):
        return f"找不到可用的 {name} 模型名稱，已改用計算模式。"
    return f"呼叫 {name} 失敗：{str(e)[:300]}"


def make_client(api_key: str):
    """建立 Gemini client：每個請求有逾時，遇到 429／503 由 SDK 自動等待重試（最多 3 次）。"""
    from google import genai
    from google.genai import types
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=3, initial_delay=2.0, max_delay=15.0,
                                             http_status_codes=RETRY_CODES)))


def make_groq_client(api_key: str):
    """建立 Groq client：每個請求最多等 45 秒，429／5xx 由 SDK 自動等待重試（最多 3 次）。"""
    from groq import Groq
    return Groq(api_key=api_key, timeout=REQUEST_TIMEOUT_MS / 1000, max_retries=3)


def check_key(api_key: str = "", client=None, provider: str = "gemini") -> dict:
    """用一個很小的請求測試金鑰：回傳 {ok, model, seconds, message}。"""
    t0, last = time.time(), None
    name = PROVIDERS[provider]["label"]
    if provider == "groq":
        client = client or make_groq_client(api_key)
        ask = lambda m: client.chat.completions.create(
            model=m, messages=[{"role": "user", "content": "只回覆 OK 兩個字"}], max_tokens=200).choices[0].message.content
    else:
        client = client or make_client(api_key)
        ask = lambda m: client.models.generate_content(model=m, contents="只回覆 OK 兩個字").text
    for m in PROVIDERS[provider]["models"]:
        try:
            text = ask(m) or ""
            return {"ok": True, "model": m, "seconds": round(time.time() - t0, 1),
                    "message": f"{name} 金鑰可以使用：{m} 回覆「{text.strip()[:20]}」"}
        except Exception as e:
            last = e
            if _is_missing(e) or _is_busy(e) or _is_quota(e):
                continue                             # 換下一個模型試試
            break
    return {"ok": False, "model": None, "seconds": round(time.time() - t0, 1),
            "message": _fail_message(last, provider)}


SYSTEM_PROMPT = """你是「山行配重官」，幫健行者規劃每天的時間、熱量、水、食物與背包重量。

規則（一定要遵守）：
1. 所有數字都必須由工具計算。不可以自己心算、估計或猜數字；需要加總時，把工具結果直接相加並寫出算式。
2. 依照這個順序呼叫工具。同一步裡彼此不需要對方結果的呼叫，請在同一回合一次送出（可以減少等待）：
   (1) 同一回合：calc_base_weight，以及「每一段路」的 estimate_time。
   (2) 同一回合：每一段路的 plan_water 與 estimate_energy。
       - plan_water 與 estimate_energy 的 hours，必須用同一段 estimate_time 回傳的 hours。
       - estimate_energy 的 load_kg：一般路段 = 基礎重量 + 燃料 + 出發時背的水 + 還沒吃的食物（食物先用每天 0.7 kg 估）；
         輕裝路段 = 輕裝包重量 + 這段的水。
       - 下坡路段 ascent_m 填 0。
   (3) 同一回合：每一天各呼叫一次 plan_food：walk_kcal = 當天各段 estimate_energy 的 kcal 加總；
       rest_hours：在山上過夜的日子 = 24 − 當天行走時數，最後一天 = 0。
   (4) check_load_safety：至少檢查第 1 天出發（通常最重）。heavy_items 填 calc_base_weight 的 top3。
3. 每個工具的 day、segment 必須和使用者給的行程表完全一樣，不可以自己改名或新增路段。
4. 工具都呼叫完後，用繁體中文寫 5–8 句白話解說：每天大概走多久、要帶多少水和食物、背包最重在什麼時候、
   是否超重與具體減重建議。只能引用工具結果裡出現過的數字。最後加一句：這是行前參考，請以天候、
   入園規定與自身狀況為準。"""


def describe_trip(trip: Trip, note: str = "") -> str:
    lines = [f"體重：{trip.body_kg} kg；燃料：{trip.fuel_kg} kg；輕裝包：{trip.light_pack_kg} kg",
             f"參數：k={trip.k}、地形係數={trip.terrain}、每小時需水={trip.water_rate} L、"
             f"食物熱量密度={trip.kcal_per_g} kcal/g、背包門檻={trip.limit:.0%}",
             "裝備清單：", trip.gear_text.strip(), "行程表（日 | 路段 | 里程 km | 爬升 m | 下降 m | 輕裝 | 出發前可補水）："]
    for s in trip.segments:
        lines.append(f"{s.day} | {s.name} | {s.distance_km} | {s.ascent_m} | {s.descent_m} | "
                     f"{'是' if s.light else '否'} | {'是' if s.refill else '否'}")
    if note.strip():
        lines += ["使用者補充：", note.strip()]
    lines.append("請依規則規劃，最後給我白話解說。")
    return "\n".join(lines)


def logged_tools(log: list, on_step=None):
    """包一層，記錄 LLM 每次呼叫的工具、參數與結果（保留原函式簽名與說明，SDK 才能產生工具說明）。"""
    wrapped = []
    for f in TOOLS:
        @functools.wraps(f)
        def w(*args, __f=f, **kwargs):
            try:
                res = __f(*args, **kwargs)
            except Exception as e:                       # 工具出錯也要回給 LLM，而不是整個當掉
                res = {"error": f"{type(e).__name__}: {e}"}
            log.append({"tool": __f.__name__, "args": dict(kwargs), "result": res})
            if on_step:
                try:
                    on_step(len(log), __f.__name__)
                except Exception:
                    pass
            return res
        wrapped.append(w)
    return wrapped


TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool_schemas(funcs) -> list:
    """把 Python 函式（型別提示＋docstring 的 Args）轉成 OpenAI／Groq 的工具規格。"""
    out = []
    for f in funcs:
        doc = inspect.getdoc(f) or ""
        summary = doc.split("\n\n")[0].strip()
        arg_doc = dict(re.findall(r"^\s{0,4}(\w+):\s*(.+)$", doc.split("Args:")[1].split("Returns:")[0], re.M)) \
            if "Args:" in doc else {}
        props, required = {}, []
        for name, prm in inspect.signature(f).parameters.items():
            props[name] = {"type": TYPE_MAP.get(prm.annotation, "string"), "description": arg_doc.get(name, "")}
            if prm.default is inspect.Parameter.empty:
                required.append(name)
        out.append({"type": "function", "function": {"name": f.__name__, "description": summary,
                    "parameters": {"type": "object", "properties": props, "required": required}}})
    return out


class GroqChat:
    """用 Groq（OpenAI 相容格式）跑工具呼叫迴圈：模型要工具 → 程式執行 → 結果傳回，直到模型寫出解說。"""

    def __init__(self, client, model: str, funcs, system: str, max_rounds: int = 20):
        self.client, self.model, self.max_rounds = client, model, max_rounds
        self.funcs = {f.__name__: f for f in funcs}
        self.schemas = tool_schemas(funcs)
        self.messages = [{"role": "system", "content": system}]

    def send_message(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(self.max_rounds):
            r = self.client.chat.completions.create(model=self.model, messages=self.messages, tools=self.schemas,
                                                    tool_choice="auto", temperature=0)
            msg = r.choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                self.messages.append({"role": "assistant", "content": msg.content or ""})
                return msg.content or ""
            self.messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls]})
            for c in calls:                                  # 同一回合可能一次要好幾個工具
                try:
                    args = json.loads(c.function.arguments or "{}")
                    f = self.funcs[c.function.name]
                    res = f(**args)
                except Exception as e:                       # 參數格式錯或工具名稱錯：回報給模型，讓它修正
                    res = {"error": f"{type(e).__name__}: {e}"}
                self.messages.append({"role": "tool", "tool_call_id": c.id,
                                      "content": json.dumps(res, ensure_ascii=False)})
        return "（工具呼叫回合數超過上限，未完成解說）"


def agent_result_from_log(trip: Trip, log: list, reference: dict) -> dict:
    """用 LLM 實際呼叫工具得到的數字組成結果表（背包重量由程式彙整）。"""
    pick = lambda tool, seg: next((e["result"] for e in reversed(log)
                                   if e["tool"] == tool and e["args"].get("segment") == seg), None)
    times = [pick("estimate_time", s.name) for s in trip.segments]
    energies = [pick("estimate_energy", s.name) for s in trip.segments]
    waters = [pick("plan_water", s.name) for s in trip.segments]
    foods = {}
    for d in trip.days:
        f = next((e["result"] for e in reversed(log) if e["tool"] == "plan_food" and int(e["args"].get("day", -1)) == d), None)
        foods[d] = f
    base = next((e["result"] for e in reversed(log) if e["tool"] == "calc_base_weight"), None)
    w_carry = carried_water(trip, [w["liters"] for w in waters])
    food_by_day = {d: f["food_kg"] for d, f in foods.items()}
    packs = [pack_at(trip, i, base["base_kg"], food_by_day, w_carry) for i in range(len(trip.segments))]
    safety = [e["result"] for e in log if e["tool"] == "check_load_safety"]
    return assemble(trip, base, times, energies, waters, w_carry, foods, packs, safety)


def run_agent(trip: Trip, api_key: str = "", note: str = "", model: str = "", client=None, max_fix_rounds: int = 1,
              on_step=None, provider: str = "gemini") -> dict:
    """執行 Agent。provider = "gemini" 或 "groq"。回傳 {mode, model, provider, result, log, explanation, checks, notes}。"""
    t0 = time.time()
    reference = run_plan(trip)                       # 檢核用的對照值（計算模式）
    notes = []
    log: list = []
    if provider == "groq":
        client = client or make_groq_client(api_key)
        funcs = logged_tools(log, on_step)
        open_chat = lambda m: GroqChat(client, m, funcs, SYSTEM_PROMPT)
        ask = lambda chat, text: chat.send_message(text)
    else:
        from google.genai import types
        client = client or make_client(api_key)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=logged_tools(log, on_step),
            temperature=0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=60),
        )
        open_chat = lambda m: client.chats.create(model=m, config=config)
        ask = lambda chat, text: chat.send_message(text).text
    candidates = [model] if model else PROVIDERS[provider]["models"]
    chat, resp, used, last_err = None, None, None, None
    for m in candidates:
        try:
            chat = open_chat(m)
            resp = ask(chat, describe_trip(trip, note))
            used = m
            break
        except Exception as e:
            last_err = e
            started = bool(log)                      # 已經呼叫過工具才失敗：換模型等於整段重來，不划算
            log.clear()
            if not started and (_is_missing(e) or _is_busy(e) or _is_quota(e)):
                why = "不可用" if _is_missing(e) else ("額度用完" if _is_quota(e) else "忙碌")
                notes.append(f"模型 {m} {why}，改試下一個")
                continue
            break
    if resp is None:
        return {"mode": "計算模式（Agent 失敗）", "model": None, "provider": PROVIDERS[provider]["label"],
                "result": reference, "log": [],
                "explanation": "", "checks": [(False, _fail_message(last_err, provider))], "notes": notes}

    explanation = resp or ""
    checks = verify_log(trip, log, reference, explanation)
    for r in range(max_fix_rounds):
        problems = [m for ok, m in checks if not ok]
        if not problems:
            break
        notes.append(f"第 {r + 1} 次檢核沒過，請 Agent 修正：" + "；".join(problems))
        try:
            resp = ask(chat, "程式檢核發現以下問題，請補呼叫或重新呼叫工具修正，然後重寫完整解說：\n- "
                       + "\n- ".join(problems))
        except Exception as e:                       # 修正途中 Gemini 失敗：保留原本的檢核結果
            notes.append(f"請 Agent 修正時呼叫失敗：{str(e)[:120]}")
            break
        explanation = resp or ""
        checks = verify_log(trip, log, reference, explanation)

    passed = all(ok for ok, _ in checks)
    if passed:
        result, mode = agent_result_from_log(trip, log, reference), "Agent 模式（檢核通過）"
    else:
        result, mode = reference, "計算模式（Agent 檢核未通過，改用固定流程的結果）"
    notes.append(f"總共花了 {time.time() - t0:.0f} 秒，呼叫工具 {len(log)} 次")
    return {"mode": mode, "model": used, "provider": PROVIDERS[provider]["label"], "result": result, "log": log, "explanation": explanation,
            "checks": checks, "notes": notes}


def log_as_text(log: list) -> str:
    out = []
    for i, e in enumerate(log, 1):
        args = ", ".join(f"{k}={v!r}" for k, v in e["args"].items() if k not in ("gear_list",))
        if "gear_list" in e["args"]:
            n = len([x for x in str(e["args"]["gear_list"]).splitlines() if x.strip()])
            args = f"gear_list=<裝備清單 {n} 行>"
        res = e["result"]
        key = next((k for k in ("hours", "kcal", "liters", "food_kg", "base_kg", "total_kg") if k in res), None)
        brief = f"{key}={res[key]}" if key else json.dumps(res, ensure_ascii=False)[:80]
        if e["tool"] == "check_load_safety":
            brief += f"（{res.get('ratio_pct')}，{res.get('level')}）"
        out.append(f"{i:>2}. {e['tool']}({args}) → {brief}")
    return "\n".join(out)
