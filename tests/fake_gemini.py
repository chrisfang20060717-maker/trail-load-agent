"""假的 Gemini 伺服器：讓真正的 google-genai SDK 在沒有金鑰、沒有網路的情況下跑完整的自動工具呼叫流程。

它讀取 SDK 送來的對話紀錄（含工具結果），像一個照規則走的模型一樣，一次決定呼叫一個工具。
behavior="good"：照規則；behavior="sloppy"：第一輪故意漏掉一個工具、把時間抄錯，收到檢核訊息後才修正。
"""
import json
import re

import httpx

from trail.planner import parse_segments


def _text_of(content):
    return "".join(p.get("text", "") for p in content.get("parts", []))


class FakeGemini:
    def __init__(self, behavior="good", missing_model=None, busy=None, fail_after=None, fail_code=503):
        self.behavior = behavior
        self.missing_model = missing_model      # 模擬「這個模型名稱不存在」
        self.busy = dict(busy or {})            # 模擬「模型忙碌」：{模型名稱: 前幾次回 503}
        self.fail_after = fail_after            # 模擬「規劃到一半開始一直失敗」：第幾個請求之後都失敗
        self.fail_code = fail_code
        self.requests = 0

    # ---- 解析 SDK 送來的對話 ----
    @staticmethod
    def _trip_from(first):
        body_kg = float(re.search(r"體重：([\d.]+)", first).group(1))
        fuel = float(re.search(r"燃料：([\d.]+)", first).group(1))
        light_pack = float(re.search(r"輕裝包：([\d.]+)", first).group(1))
        gear = first.split("裝備清單：\n")[1].split("\n行程表")[0]
        rows = first.split("輕裝 | 出發前可補水）：\n")[1].split("\n請依規則")[0].split("\n使用者補充")[0]
        seg_text = "\n".join(",".join(c.strip() for c in r.split("|")) for r in rows.splitlines())
        segs, _ = parse_segments(seg_text)
        return dict(body_kg=body_kg, fuel=fuel, light=light_pack, gear=gear, segs=segs)

    def _state(self, body):
        contents = body["contents"]
        st = self._trip_from(_text_of(contents[0]))
        results = []                                           # (name, args, result) 依時間排序
        pending = {}
        for c in contents:
            for p in c.get("parts", []):
                if "functionCall" in p:
                    pending.setdefault(p["functionCall"]["name"], []).append(p["functionCall"].get("args", {}))
                if "functionResponse" in p:
                    fr = p["functionResponse"]
                    r = fr.get("response", {})
                    r = r.get("result", r) if isinstance(r, dict) else r
                    args = pending.get(fr["name"], [{}]).pop(0)
                    results.append((fr["name"], args, r))
        fix_round = any("程式檢核發現" in _text_of(c) for c in contents if c.get("role") == "user")
        return dict(st, results=results, fix=fix_round)

    def _next(self, st):
        R = st["results"]
        done = lambda tool, seg=None, day=None: [r for n, a, r in R if n == tool and
                                                 (seg is None or a.get("segment") == seg) and
                                                 (day is None or int(a.get("day", -1)) == day)]
        sloppy_now = self.behavior == "sloppy" and not st["fix"]
        if not done("calc_base_weight"):
            return "calc_base_weight", {"gear_list": st["gear"]}
        base = done("calc_base_weight")[-1]
        days = sorted({s.day for s in st["segs"]})
        for i, s in enumerate(st["segs"]):
            t = done("estimate_time", s.name)
            if not t:
                return "estimate_time", {"day": s.day, "segment": s.name, "distance_km": s.distance_km, "ascent_m": s.ascent_m}
            hours = t[-1]["hours"]
            skip_water = sloppy_now and i == len(st["segs"]) - 1
            if not done("plan_water", s.name) and not skip_water:
                return "plan_water", {"day": s.day, "segment": s.name, "hours": hours}
            if not done("estimate_energy", s.name):
                water = done("plan_water", s.name)[-1]["liters"] if done("plan_water", s.name) else 0
                left = sum(0.7 for d in days if d >= s.day)
                load = (st["light"] + water) if s.light else (base["base_kg"] + st["fuel"] + water + left)
                h = 3.0 if (sloppy_now and i == 0) else hours            # 故意把時間抄錯
                return "estimate_energy", {"day": s.day, "segment": s.name, "body_kg": st["body_kg"], "load_kg": round(load, 2),
                                           "hours": h, "distance_km": s.distance_km, "ascent_m": s.ascent_m}
        if st["fix"]:                                                    # 修正輪：重算被抄錯的那段
            s = st["segs"][0]
            e = done("estimate_energy", s.name)[-1]
            t = done("estimate_time", s.name)[-1]
            if abs(float([a for n, a, r in R if n == "estimate_energy" and a.get("segment") == s.name][-1]["hours"]) - t["hours"]) > 0.05:
                left = sum(0.7 for d in days)
                water = done("plan_water", s.name)[-1]["liters"]
                return "estimate_energy", {"day": s.day, "segment": s.name, "body_kg": st["body_kg"],
                                           "load_kg": round(base["base_kg"] + st["fuel"] + water + left, 2),
                                           "hours": t["hours"], "distance_km": s.distance_km, "ascent_m": s.ascent_m}
        last = days[-1]
        for d in days:
            day_segs = [s for s in st["segs"] if s.day == d]
            walk = sum(done("estimate_energy", s.name)[-1]["kcal"] for s in day_segs)
            hrs = sum(done("estimate_time", s.name)[-1]["hours"] for s in day_segs)
            f = done("plan_food", day=d)
            need = not f or abs(f[-1]["walk_kcal"] - walk) > 1
            if need:
                return "plan_food", {"day": d, "walk_kcal": walk, "body_kg": st["body_kg"],
                                     "rest_hours": round(24 - hrs, 2) if d < last else 0}
        if not done("check_load_safety"):
            s0 = st["segs"][0]
            w0 = done("plan_water", s0.name)[-1]["liters"]
            food = sum(done("plan_food", day=d)[-1]["food_kg"] for d in days)
            heavy = "、".join(f"{x['item']} {x['kg']} kg" for x in base["top3"])
            return "check_load_safety", {"label": f"第 1 天 {s0.name} 出發", "body_kg": st["body_kg"], "base_kg": base["base_kg"],
                                         "water_kg": w0, "food_kg": round(food, 2), "fuel_kg": st["fuel"], "heavy_items": heavy}
        sf = done("check_load_safety")[-1]
        d1 = done("estimate_time", st["segs"][0].name)[-1]["hours"]
        return None, (f"第 1 天大約要走 {d1} 小時。出發時背包 {sf['total_kg']} kg，約占體重 {sf['ratio_pct']}，"
                      f"屬於「{sf['level']}」。這是行前參考，請以天候、入園規定與自身狀況為準。")

    # ---- HTTP ----
    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if self.missing_model and self.missing_model in request.url.path:
            return httpx.Response(404, json={"error": {"code": 404, "message": f"models/{self.missing_model} is not found", "status": "NOT_FOUND"}})
        if self.fail_after is not None and self.requests > self.fail_after:
            status = {429: "RESOURCE_EXHAUSTED", 503: "UNAVAILABLE", 400: "INVALID_ARGUMENT"}[self.fail_code]
            msg = "API key not valid. Please pass a valid API key." if self.fail_code == 400 else "busy"
            return httpx.Response(self.fail_code, json={"error": {"code": self.fail_code, "message": msg, "status": status}})
        for name, left in self.busy.items():
            if name in request.url.path and left > 0:
                self.busy[name] = left - 1
                return httpx.Response(503, json={"error": {"code": 503, "message": "This model is currently experiencing high demand.", "status": "UNAVAILABLE"}})
        body = json.loads(request.content)
        if "體重：" not in _text_of(body["contents"][0]):       # 測試金鑰用的小請求
            name, payload = None, "OK"
        else:
            name, payload = self._next(self._state(body))
        part = {"text": payload} if name is None else {"functionCall": {"name": name, "args": payload}}
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                                         "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})

    def client(self, retry=False):
        """retry=True：和正式版一樣讓 SDK 自動重試 429／503（等待時間縮短，測試才不會慢）。"""
        from google import genai
        from google.genai import types
        opts = types.HttpRetryOptions(attempts=3, initial_delay=0.01, max_delay=0.02, jitter=0,
                                      http_status_codes=[429, 503]) if retry else None
        return genai.Client(api_key="fake-key", http_options=types.HttpOptions(
            retry_options=opts, httpx_client=httpx.Client(transport=httpx.MockTransport(self.handler))))


class FakeGroq(FakeGemini):
    """假的 Groq 伺服器（OpenAI 相容格式），用同一套「照規則走」的邏輯回應，測試真正的 groq SDK 流程。"""

    def _state_openai(self, body):
        msgs = body["messages"]
        first = next(m["content"] for m in msgs if m["role"] == "user")
        st = self._trip_from(first)
        calls, results = {}, []
        for m in msgs:
            for c in m.get("tool_calls") or []:
                calls[c["id"]] = (c["function"]["name"], json.loads(c["function"]["arguments"]))
            if m["role"] == "tool":
                name, args = calls[m["tool_call_id"]]
                results.append((name, args, json.loads(m["content"])))
        fix = any(m["role"] == "user" and "程式檢核發現" in m["content"] for m in msgs)
        return dict(st, results=results, fix=fix)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        body = json.loads(request.content)
        model = body.get("model", "")
        if self.fail_after is not None and self.requests > self.fail_after:
            code = 401 if self.fail_code == 400 else self.fail_code
            msg = "Invalid API Key" if code == 401 else "busy"
            return httpx.Response(code, json={"error": {"message": msg, "type": "invalid_request_error"}})
        if self.missing_model and self.missing_model == model:
            return httpx.Response(404, json={"error": {"message": f"The model `{model}` does not exist",
                                                       "type": "invalid_request_error", "code": "model_not_found"}})
        for name, left in self.busy.items():
            if name == model and left > 0:
                self.busy[name] = left - 1
                return httpx.Response(503, json={"error": {"message": "Service Unavailable", "type": "internal_server_error"}})
        if not body.get("tools"):                                   # 測試金鑰用的小請求
            msg = {"role": "assistant", "content": "OK"}
        else:
            name, payload = self._next(self._state_openai(body))
            if name is None:
                msg = {"role": "assistant", "content": payload}
            else:
                msg = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call_{self.requests}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(payload, ensure_ascii=False)}}]}
        return httpx.Response(200, json={
            "id": f"chatcmpl-{self.requests}", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    def client(self, retry=False):
        from groq import Groq
        return Groq(api_key="fake-key", max_retries=3 if retry else 0,
                    http_client=httpx.Client(transport=httpx.MockTransport(self.handler)))
