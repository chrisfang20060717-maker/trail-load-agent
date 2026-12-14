"""行程資料、固定流程（不用 LLM 的計算模式）、背包重量變化，以及 Agent 結果的檢核。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tools import (DEFAULT_K, DEFAULT_TERRAIN, FOOD_KCAL_PER_G, LOAD_LIMIT, WATER_L_PER_H,
                    calc_base_weight, check_load_safety, estimate_energy, estimate_time,
                    plan_food, plan_water)

YES = ("是", "y", "yes", "true", "1", "v", "✓", "o")


@dataclass
class Segment:
    day: int
    name: str
    distance_km: float
    ascent_m: float
    descent_m: float = 0.0
    light: bool = False      # 輕裝（例如攻頂往返，大背包留在山屋）
    refill: bool = False     # 出發前可以補水


@dataclass
class Trip:
    body_kg: float
    gear_text: str
    segments: list = field(default_factory=list)
    fuel_kg: float = 0.3
    light_pack_kg: float = 2.0
    k: float = DEFAULT_K
    terrain: float = DEFAULT_TERRAIN
    water_rate: float = WATER_L_PER_H
    kcal_per_g: float = FOOD_KCAL_PER_G
    limit: float = LOAD_LIMIT

    @property
    def days(self) -> list:
        return sorted({s.day for s in self.segments})

    @property
    def total_km(self) -> float:
        return round(sum(s.distance_km for s in self.segments), 2)


YUSHAN_SEGMENTS = """日,路段,里程km,爬升m,下降m,輕裝,出發前可補水
1,塔塔加登山口→排雲山莊,8.5,790,0,否,是
2,排雲山莊→玉山主峰,2.4,550,0,是,是
2,玉山主峰→排雲山莊,2.4,0,550,是,否
2,排雲山莊→塔塔加登山口,8.5,0,790,否,是"""

YUSHAN_GEAR = """背包:1.6
睡袋:1.1
睡墊:0.5
雨衣雨褲:0.6
保暖外套:0.5
換洗衣物:0.6
頭燈:0.1
爐頭鍋具:0.5
急救包:0.3
登山杖:0.5
其他雜物:0.8"""


def parse_segments(text: str) -> tuple:
    """把「日,路段,里程,爬升,下降,輕裝,可補水」的文字表格轉成 Segment；回傳 (segments, errors)。"""
    segs, errors = [], []
    for i, raw in enumerate(str(text).strip().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("日") or line.startswith("#"):
            continue
        cols = [c.strip() for c in re.split(r"[,，\t]", line)]
        try:
            if len(cols) < 4:
                raise ValueError("欄位不足，至少要有 日,路段,里程,爬升")
            try:
                day, name, dist, asc = int(cols[0]), cols[1], float(cols[2]), float(cols[3])
                desc = float(cols[4]) if len(cols) > 4 and cols[4] else 0.0
            except ValueError:
                raise ValueError("日、里程、爬升、下降要填阿拉伯數字（例如 8.5）")
            light = len(cols) > 5 and cols[5].lower() in YES
            refill = len(cols) > 6 and cols[6].lower() in YES
            if day < 1 or dist <= 0 or dist > 60 or asc < 0 or asc > 3000 or desc < 0:
                raise ValueError("數值超出合理範圍（天數≥1、0<里程≤60、0≤爬升≤3000）")
            segs.append(Segment(day, name, dist, asc, desc, light, refill))
        except ValueError as e:
            errors.append(f"第 {i} 行「{line}」：{e}")
    days = sorted({s.day for s in segs})
    if days and days != list(range(1, days[-1] + 1)):
        errors.append(f"天數要從第 1 天開始連續編號，目前讀到的天數：{days}")
    return segs, errors


def validate_trip(trip: Trip) -> list:
    errs = []
    if not (30 <= trip.body_kg <= 150):
        errs.append("體重請填 30–150 kg")
    if not trip.segments:
        errs.append("至少要有一段路線")
    if not (1.0 <= trip.k <= 2.5):
        errs.append("修正係數 k 請填 1.0–2.5")
    if not (0.1 <= trip.limit <= 0.4):
        errs.append("背包門檻請填 10%–40%")
    return errs


# ---------- 背包重量：出發時最重、逐日變輕 ----------
def carried_water(trip: Trip, water_by_seg: list) -> list:
    """每段出發時身上要背的水：從這段開始，一路背到下一個可補水的地方。"""
    out = []
    n = len(trip.segments)
    for i in range(n):
        total = water_by_seg[i]
        j = i + 1
        while j < n and not trip.segments[j].refill:
            total += water_by_seg[j]
            j += 1
        out.append(round(total, 2))
    return out


def pack_at(trip: Trip, i: int, base_kg: float, food_by_day: dict, water_carried: list) -> dict:
    s = trip.segments[i]
    food_left = sum(v for d, v in food_by_day.items() if d >= s.day)
    if s.light:
        gear, food, fuel = trip.light_pack_kg, 0.0, 0.0   # 輕裝：行動糧算在輕裝包裡
    else:
        gear, food, fuel = base_kg, food_left, trip.fuel_kg
    return {"gear": round(gear, 2), "food": round(food, 2), "fuel": fuel, "water": water_carried[i],
            "total": round(gear + food + fuel + water_carried[i], 2)}


# ---------- 計算模式：固定順序呼叫 6 個工具 ----------
def run_plan(trip: Trip, call=None) -> dict:
    """不用 LLM 的計算模式。call(name, func, **kwargs) 可用來記錄每次工具呼叫。"""
    call = call or (lambda name, f, **kw: f(**kw))
    base = call("calc_base_weight", calc_base_weight, gear_list=trip.gear_text)
    base_kg = base["base_kg"]
    heavy = "、".join(f"{d['item']} {d['kg']} kg" for d in base["top3"])
    segs = trip.segments

    times = [call("estimate_time", estimate_time, day=s.day, segment=s.name, distance_km=s.distance_km,
                  ascent_m=s.ascent_m, k=trip.k) for s in segs]
    waters = [call("plan_water", plan_water, day=s.day, segment=s.name, hours=t["hours"],
                   liters_per_hour=trip.water_rate) for s, t in zip(segs, times)]
    water_by_seg = [w["liters"] for w in waters]
    w_carry = carried_water(trip, water_by_seg)

    # 熱量要用「背重」，背重又含食物 → 先用 0 食物估一次，再用估出的食物重算（兩輪就收斂）
    food_by_day = {d: 0.0 for d in trip.days}
    last_day = trip.days[-1]
    for _ in range(2):
        energies = [estimate_energy(day=s.day, segment=s.name, body_kg=trip.body_kg,
                                    load_kg=pack_at(trip, i, base_kg, food_by_day, w_carry)["total"],
                                    hours=times[i]["hours"], distance_km=s.distance_km, ascent_m=s.ascent_m,
                                    terrain=trip.terrain) for i, s in enumerate(segs)]
        foods = {}
        for d in trip.days:
            walk = sum(e["kcal"] for e, s in zip(energies, segs) if s.day == d)
            hrs = sum(t["hours"] for t, s in zip(times, segs) if s.day == d)
            rest = max(0.0, 24 - hrs) if d < last_day else 0.0
            foods[d] = plan_food(day=d, walk_kcal=walk, body_kg=trip.body_kg, rest_hours=round(rest, 2),
                                 kcal_per_g=trip.kcal_per_g)
        food_by_day = {d: f["food_kg"] for d, f in foods.items()}
    # 最後一輪才正式記錄（讓工具呼叫紀錄乾淨）
    energies = [call("estimate_energy", estimate_energy, day=s.day, segment=s.name, body_kg=trip.body_kg,
                     load_kg=pack_at(trip, i, base_kg, food_by_day, w_carry)["total"],
                     hours=times[i]["hours"], distance_km=s.distance_km, ascent_m=s.ascent_m,
                     terrain=trip.terrain) for i, s in enumerate(segs)]
    foods = {}
    for d in trip.days:
        walk = sum(e["kcal"] for e, s in zip(energies, segs) if s.day == d)
        hrs = sum(t["hours"] for t, s in zip(times, segs) if s.day == d)
        rest = max(0.0, 24 - hrs) if d < last_day else 0.0
        foods[d] = call("plan_food", plan_food, day=d, walk_kcal=walk, body_kg=trip.body_kg,
                        rest_hours=round(rest, 2), kcal_per_g=trip.kcal_per_g)
    food_by_day = {d: f["food_kg"] for d, f in foods.items()}

    packs = [pack_at(trip, i, base_kg, food_by_day, w_carry) for i in range(len(segs))]
    safety = []
    for i, s in enumerate(segs):
        p = packs[i]
        if s.light:
            continue
        safety.append(call("check_load_safety", check_load_safety, label=f"第 {s.day} 天 {s.name} 出發",
                           body_kg=trip.body_kg, base_kg=p["gear"], water_kg=p["water"], food_kg=p["food"],
                           fuel_kg=p["fuel"], limit=trip.limit, heavy_items=heavy))
    return assemble(trip, base, times, energies, waters, w_carry, foods, packs, safety)


def assemble(trip, base, times, energies, waters, w_carry, foods, packs, safety) -> dict:
    rows = []
    for i, s in enumerate(trip.segments):
        rows.append({
            "日": s.day, "路段": s.name + ("（輕裝）" if s.light else ""),
            "里程 km": s.distance_km, "爬升 m": s.ascent_m,
            "時間 h": times[i]["hours"], "熱量 kcal": energies[i]["kcal"],
            "需水 L": waters[i]["liters"], "出發時背水 L": w_carry[i],
            "背包 kg": packs[i]["total"], "占體重": f"{packs[i]['total'] / trip.body_kg:.1%}",
        })
    worst = max(safety, key=lambda r: r["ratio"]) if safety else None
    return {"base": base, "rows": rows, "foods": foods, "packs": packs, "safety": safety, "worst": worst,
            "times": times, "energies": energies, "waters": waters, "water_carried": w_carry}


# ---------- 檢核：Agent 的工具呼叫是否完整、數字是否接對 ----------
def _close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def verify_log(trip: Trip, log: list, reference: dict, explanation: str = "") -> list:
    """回傳檢核清單 [(通過?, 說明)]。log 是 [{'tool','args','result'}]。"""
    checks = []
    by = {}
    for e in log:
        by.setdefault(e["tool"], []).append(e)

    bw = by.get("calc_base_weight", [])
    checks.append((bool(bw) and _close(bw[-1]["result"]["base_kg"], reference["base"]["base_kg"], 0.01),
                   "有計算基礎重量，且結果正確" if bw else "沒有呼叫 calc_base_weight"))

    ref_names = [s.name for s in trip.segments]
    for i, s in enumerate(trip.segments):
        t = [e for e in by.get("estimate_time", []) if e["args"].get("segment") == s.name]
        en = [e for e in by.get("estimate_energy", []) if e["args"].get("segment") == s.name]
        wa = [e for e in by.get("plan_water", []) if e["args"].get("segment") == s.name]
        if not (t and en and wa):
            missing = [n for n, v in (("estimate_time", t), ("estimate_energy", en), ("plan_water", wa)) if not v]
            checks.append((False, f"第 {s.day} 天「{s.name}」漏呼叫：{', '.join(missing)}"))
            continue
        t, en, wa = t[-1], en[-1], wa[-1]
        ok_in = _close(t["args"]["distance_km"], s.distance_km, 0.05) and _close(t["args"]["ascent_m"], s.ascent_m, 5)
        ok_hand = _close(en["args"]["hours"], t["result"]["hours"], 0.05) and _close(wa["args"]["hours"], t["result"]["hours"], 0.05)
        ok_kcal = _close(en["result"]["kcal"], reference["energies"][i]["kcal"], 0.1 * reference["energies"][i]["kcal"] + 20)
        msg = f"第 {s.day} 天「{s.name}」"
        if not ok_in:
            msg += "：里程或爬升填錯"
        elif not ok_hand:
            msg += "：時間沒有正確傳給熱量／需水工具"
        elif not ok_kcal:
            msg += f"：熱量 {en['result']['kcal']} 與檢核值 {reference['energies'][i]['kcal']} 差超過 10%（背重估法不同）"
        else:
            msg += "：時間→熱量→需水 接力正確"
        checks.append((ok_in and ok_hand and ok_kcal, msg))

    extra = [e["args"].get("segment") for e in by.get("estimate_time", []) if e["args"].get("segment") not in ref_names]
    if extra:
        checks.append((False, f"出現行程以外的路段：{extra}"))

    for d in trip.days:
        f = [e for e in by.get("plan_food", []) if int(e["args"].get("day", -1)) == d]
        if not f:
            checks.append((False, f"第 {d} 天沒有計算食物"))
            continue
        ok = _close(f[-1]["result"]["food_kg"], reference["foods"][d]["food_kg"], 0.15 * reference["foods"][d]["food_kg"] + 0.05)
        checks.append((ok, f"第 {d} 天食物 {f[-1]['result']['food_kg']} kg" + ("，與檢核值一致" if ok else f"，檢核值 {reference['foods'][d]['food_kg']} kg")))

    sf = by.get("check_load_safety", [])
    checks.append((bool(sf), "有做背包安全檢查" if sf else "沒有呼叫 check_load_safety"))

    if explanation:
        checks.append(check_explanation_numbers(explanation, log, reference))
    return checks


NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|公斤|L|公升|kcal|大卡|小時|h|%)")


def check_explanation_numbers(text: str, log: list, reference: dict) -> tuple:
    """解說裡帶單位的數字，必須是工具算過的數字（或輸入值）。"""
    pool = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, (int, float)):
            for nd in (0, 1, 2):
                pool.add(round(float(v), nd))
            pool.add(round(float(v) * 100, 1))       # 比例 → 百分比
            pool.add(round(float(v) * 100, 0))
        elif isinstance(v, str):
            for m in re.findall(r"\d+(?:\.\d+)?", v):
                pool.add(round(float(m), 2))
    for e in log:
        walk(e["args"])
        walk(e["result"])
    walk(reference)
    bad = []
    for num, unit in NUM_UNIT.findall(text):
        x = float(num)
        if not any(abs(x - p) <= 0.051 for p in pool):
            bad.append(f"{num}{unit}")
    return (not bad, "解說裡的數字都來自工具結果" if not bad else f"解說裡有工具沒算過的數字：{bad}")
