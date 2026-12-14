"""山行配重官：6 個計算工具。

原則：精確的數字一律由這些 Python 函式計算，LLM 只負責決定呼叫哪個工具、填參數、解說結果。
每個工具都回傳 dict，並把「依據」寫在結果裡，讓 LLM 解說時可以引用。

參數來源（已查證，見 docs/sources.md）：
- Naismith：每 5 km 1 小時＋每爬升 600 m 1 小時
- Pandolf (1977)：背重行走代謝率；地形係數 柏油 1.0／泥土路 1.1／輕度灌叢 1.2／重度灌叢 1.5
- 需水量：中等強度、中等氣溫約 0.5 L/h（REI）
- 乾糧熱量密度：100–125 kcal/oz ≈ 3.5–4.4 kcal/g，預設 4.0
- 背包總重：過夜背包約 ≤ 20% 體重（REI；經驗法則，可調）
"""
import re

# ---------- 可調參數（預設值與來源） ----------
NAISMITH_KMH = 5.0          # 平地每小時 5 km
NAISMITH_CLIMB_MPH = 600.0  # 每小時爬升 600 m
DEFAULT_K = 1.4             # 時間修正係數：以玉山塔塔加→排雲約 4.3 h 校準（純 Naismith 約 3.0 h）
DEFAULT_TERRAIN = 1.2       # Pandolf 地形係數：山徑視為輕度灌叢
WATER_L_PER_H = 0.5         # 每小時需水量
FOOD_KCAL_PER_G = 4.0       # 乾糧熱量密度
REST_KCAL_PER_KG_H = 1.0    # 非行走時間：1 MET ≈ 1 kcal/kg/h
LOAD_LIMIT = 0.20           # 背包總重 / 體重 的警示門檻

CONSUMABLE_WORDS = ("水", "飲用", "食物", "糧", "乾糧", "行動糧", "瓦斯", "燃料", "gas", "water", "food", "fuel")


def _r(x, n=1):
    return round(float(x), n)


# ---------- 工具 1：基礎重量 ----------
def calc_base_weight(gear_list: str) -> dict:
    """計算基礎重量（背包裡不含水、食物、燃料的裝備總重）。

    Args:
        gear_list: 裝備清單，每行一項，格式「品項:重量」，重量可寫 kg 或 g，例如「睡袋:1.2」「頭燈:80g」。

    Returns:
        base_kg 基礎重量、items 依重量排序的清單、top3 最重的三項、
        excluded 被排除的消耗品（水/食物/燃料）、errors 看不懂的行。
    """
    items, excluded, errors = [], [], []
    for raw in str(gear_list).replace("，", "\n").replace(",", "\n").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(.+?)\s*[:：=]\s*([\d.]+)\s*(kg|公斤|g|公克|克)?\s*$", line, re.I)
        if not m:
            errors.append(line)
            continue
        name, val, unit = m.group(1).strip(), float(m.group(2)), (m.group(3) or "kg").lower()
        kg = val / 1000 if unit in ("g", "公克", "克") else val
        if kg <= 0 or kg > 30:
            errors.append(line)
            continue
        if any(w in name.lower() for w in CONSUMABLE_WORDS):
            excluded.append({"item": name, "kg": _r(kg, 2)})
            continue
        items.append({"item": name, "kg": _r(kg, 2)})
    items.sort(key=lambda d: d["kg"], reverse=True)
    base = sum(d["kg"] for d in items)
    return {
        "base_kg": _r(base, 2),
        "items": items,
        "top3": items[:3],
        "excluded": excluded,
        "errors": errors,
        "basis": "基礎重量＝裝備加總，不含水、食物、燃料（這些另外由 plan_water / plan_food 計算）",
    }


# ---------- 工具 2：行走時間 ----------
def estimate_time(day: int, segment: str, distance_km: float, ascent_m: float, k: float = DEFAULT_K) -> dict:
    """用 Naismith 公式估計一段路的行走時間，再乘上修正係數 k。

    Args:
        day: 第幾天（從 1 開始）。
        segment: 路段名稱，例如「塔塔加登山口→排雲山莊」。
        distance_km: 這段路的距離（公里）。
        ascent_m: 這段路的累積爬升（公尺）。
        k: 時間修正係數，預設 1.4（以玉山塔塔加→排雲官方步程校準）。

    Returns:
        hours 估計行走時間（小時）、naismith_hours 純公式時間。
    """
    d, h, k = max(0.0, float(distance_km)), max(0.0, float(ascent_m)), float(k)
    base = d / NAISMITH_KMH + h / NAISMITH_CLIMB_MPH
    return {
        "day": int(day), "segment": segment,
        "naismith_hours": _r(base, 2), "k": k, "hours": _r(base * k, 2),
        "basis": f"Naismith：{d} km ÷ 5 + {h} m ÷ 600 = {base:.2f} h；× k {k} = {base * k:.2f} h",
    }


# ---------- 工具 3：熱量消耗 ----------
def estimate_energy(day: int, segment: str, body_kg: float, load_kg: float, hours: float,
                    distance_km: float, ascent_m: float, terrain: float = DEFAULT_TERRAIN) -> dict:
    """用 Pandolf 公式估計背重行走的熱量消耗。

    Args:
        day: 第幾天。
        segment: 路段名稱。
        body_kg: 體重（公斤）。
        load_kg: 這段路背在身上的重量（公斤）。
        hours: 這段路的行走時間（小時），應使用 estimate_time 的結果。
        distance_km: 距離（公里）。
        ascent_m: 累積爬升（公尺）；下坡路段填 0。
        terrain: 地形係數，柏油 1.0、泥土路 1.1、山徑 1.2、密林 1.5。

    Returns:
        kcal 熱量消耗、watts 平均代謝率、speed_ms 速度、grade_pct 平均坡度。
    """
    W, L, t, eta = float(body_kg), max(0.0, float(load_kg)), max(1e-6, float(hours)), float(terrain)
    dist_m = max(1e-6, float(distance_km) * 1000)
    V = dist_m / (t * 3600)
    G = max(0.0, float(ascent_m)) / dist_m * 100
    M = 1.5 * W + 2.0 * (W + L) * (L / W) ** 2 + eta * (W + L) * (1.5 * V ** 2 + 0.35 * V * G)
    kcal = M * t * 3600 / 4184
    return {
        "day": int(day), "segment": segment,
        "watts": _r(M, 0), "kcal": _r(kcal, 0), "speed_ms": _r(V, 2), "grade_pct": _r(G, 1),
        "basis": "Pandolf：M = 1.5W + 2.0(W+L)(L/W)² + η(W+L)(1.5V² + 0.35VG)；kcal = M × 秒 ÷ 4184。"
                 "下坡未另外修正，且 Pandolf 對長時間背重會偏低估。",
    }


# ---------- 工具 4：需水量 ----------
def plan_water(day: int, segment: str, hours: float, liters_per_hour: float = WATER_L_PER_H) -> dict:
    """依行走時間估計這段路要帶的水。

    Args:
        day: 第幾天。
        segment: 路段名稱。
        hours: 行走時間（小時），應使用 estimate_time 的結果。
        liters_per_hour: 每小時需水量，預設 0.5 L（炎熱或高海拔可調高到 0.6–1.0）。

    Returns:
        liters 需水量（公升，1 L ≈ 1 kg）。
    """
    liters = max(0.0, float(hours)) * float(liters_per_hour)
    return {"day": int(day), "segment": segment, "liters": _r(liters, 1),
            "basis": f"{float(hours):.2f} h × {liters_per_hour} L/h"}


# ---------- 工具 5：食物重量 ----------
def plan_food(day: int, walk_kcal: float, body_kg: float, rest_hours: float,
              kcal_per_g: float = FOOD_KCAL_PER_G) -> dict:
    """依一整天的熱量需求估計要帶的食物重量。

    Args:
        day: 第幾天。
        walk_kcal: 這一天所有路段的行走熱量總和（kcal），應使用 estimate_energy 的結果加總。
        body_kg: 體重（公斤）。
        rest_hours: 這一天在山上「沒在走路」的時數（休息、睡覺）。在山上過夜的日子約 24 − 行走時數；下山回家那天填 0。
        kcal_per_g: 食物熱量密度，乾糧約 3.5–4.4 kcal/g，預設 4.0。

    Returns:
        food_kg 食物重量、day_kcal 當天總熱量。
    """
    rest_kcal = max(0.0, float(rest_hours)) * float(body_kg) * REST_KCAL_PER_KG_H
    total = max(0.0, float(walk_kcal)) + rest_kcal
    food_kg = total / float(kcal_per_g) / 1000
    return {"day": int(day), "walk_kcal": _r(walk_kcal, 0), "rest_kcal": _r(rest_kcal, 0),
            "day_kcal": _r(total, 0), "food_kg": _r(food_kg, 2),
            "basis": f"(行走 {float(walk_kcal):.0f} + 休息 {rest_kcal:.0f} kcal) ÷ {kcal_per_g} kcal/g"}


# ---------- 工具 6：背包安全檢查 ----------
def check_load_safety(label: str, body_kg: float, base_kg: float, water_kg: float, food_kg: float,
                      fuel_kg: float = 0.0, limit: float = LOAD_LIMIT, heavy_items: str = "") -> dict:
    """檢查背包總重占體重的比例，超過門檻就發出警示並建議減重。

    Args:
        label: 檢查的時間點，例如「第 1 天出發」。
        body_kg: 體重（公斤）。
        base_kg: 基礎重量（公斤），應使用 calc_base_weight 的結果。
        water_kg: 當下背的水（公斤）。
        food_kg: 當下背的食物（公斤）。
        fuel_kg: 燃料（公斤）。
        limit: 警示門檻（占體重比例），預設 0.20。
        heavy_items: 最重的幾項裝備，用逗號分隔，用來產生減重建議。

    Returns:
        total_kg 背包總重、ratio 比例、level 等級（輕鬆／合理／超重／危險）、suggestion 建議。
    """
    W = float(body_kg)
    total = float(base_kg) + float(water_kg) + float(food_kg) + float(fuel_kg)
    ratio = total / W
    lim = float(limit)
    if ratio <= lim * 0.75:
        level = "輕鬆"
    elif ratio <= lim:
        level = "合理"
    elif ratio <= lim + 0.05:
        level = "超重"
    else:
        level = "危險"
    over = max(0.0, total - lim * W)
    suggestion = ""
    if over > 0:
        suggestion = f"需減少約 {over:.1f} kg 才能回到 {lim:.0%} 以內。"
        if heavy_items:
            suggestion += f"優先檢查最重的裝備：{heavy_items}。"
        suggestion += "也可以確認沿途水源，改成分段補水。"
    return {"label": label, "total_kg": _r(total, 1), "ratio": _r(ratio, 3), "ratio_pct": f"{ratio:.1%}",
            "limit_pct": f"{lim:.0%}", "level": level, "over_kg": _r(over, 1), "suggestion": suggestion,
            "basis": f"({base_kg} + {water_kg} + {food_kg} + {fuel_kg}) kg ÷ {W} kg；過夜背包常見經驗門檻約 20% 體重"}


TOOLS = [calc_base_weight, estimate_time, estimate_energy, plan_water, plan_food, check_load_safety]
