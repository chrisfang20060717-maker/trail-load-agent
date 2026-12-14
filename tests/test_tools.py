"""工具與計算流程的測試：對照提案手算、多種情境、錯誤輸入。執行：python3 -m pytest -q"""
import pytest

from trail.planner import (YUSHAN_GEAR, YUSHAN_SEGMENTS, Trip, carried_water, parse_segments,
                           run_plan, validate_trip, verify_log, check_explanation_numbers)
from trail.tools import (calc_base_weight, check_load_safety, estimate_energy, estimate_time,
                         plan_food, plan_water)


def yushan(**kw):
    segs, _ = parse_segments(YUSHAN_SEGMENTS)
    return Trip(body_kg=kw.pop("body_kg", 65), gear_text=kw.pop("gear", YUSHAN_GEAR), segments=segs, **kw)


# ---------- 1. 對照提案手算（玉山第 1 天：8.5 km、爬升 800 m、體重 65、背 10.7 kg） ----------
def test_proposal_time_k15():
    assert estimate_time(1, "D1", 8.5, 800, k=1.5)["hours"] == pytest.approx(4.5, abs=0.06)


def test_proposal_pure_naismith_is_3h():
    assert estimate_time(1, "D1", 8.5, 800, k=1.0)["hours"] == pytest.approx(3.0, abs=0.05)


def test_proposal_energy_k15():
    t = estimate_time(1, "D1", 8.5, 800, k=1.5)["hours"]
    assert estimate_energy(1, "D1", 65, 10.7, t, 8.5, 800, 1.2)["kcal"] == pytest.approx(1149, abs=5)


def test_proposal_energy_k10_about_1089():
    t = estimate_time(1, "D1", 8.5, 800, k=1.0)["hours"]
    assert estimate_energy(1, "D1", 65, 10.7, t, 8.5, 800, 1.2)["kcal"] == pytest.approx(1089, abs=10)


# ---------- 2. 基礎重量解析 ----------
def test_base_weight_units_and_sorting():
    r = calc_base_weight("睡袋:1.2\n頭燈: 80g\n背包：1500 公克")
    assert r["base_kg"] == pytest.approx(2.78, abs=0.01)
    assert [d["item"] for d in r["top3"]] == ["背包", "睡袋", "頭燈"]


def test_base_weight_excludes_consumables_and_reports_errors():
    r = calc_base_weight("睡袋:1\n飲用水:2\n行動糧:0.5\n瓦斯罐:0.3\n這行沒寫重量\n帳篷:-1")
    assert r["base_kg"] == 1.0
    assert {d["item"] for d in r["excluded"]} == {"飲用水", "行動糧", "瓦斯罐"}
    assert len(r["errors"]) == 2


def test_base_weight_comma_separated():
    assert calc_base_weight("睡袋:1, 睡墊:0.5，頭燈:0.1")["base_kg"] == 1.6


# ---------- 3. 單一工具的邊界 ----------
def test_water_and_food():
    assert plan_water(1, "x", 4.0)["liters"] == 2.0
    assert plan_water(1, "x", 4.0, 0.75)["liters"] == 3.0
    f = plan_food(1, walk_kcal=1200, body_kg=60, rest_hours=20)
    assert f["day_kcal"] == 2400 and f["food_kg"] == 0.6


def test_downhill_grade_is_zero():
    assert estimate_energy(2, "down", 65, 9, 2.4, 8.5, 0)["grade_pct"] == 0.0


@pytest.mark.parametrize("total,level", [(9, "輕鬆"), (12.5, "合理"), (15, "超重"), (18, "危險")])
def test_safety_levels(total, level):
    r = check_load_safety("x", 65, base_kg=total, water_kg=0, food_kg=0)
    assert r["level"] == level
    assert (r["over_kg"] > 0) == (total > 13)


# ---------- 4. 玉山完整流程 ----------
def test_yushan_plan_shape_and_heaviest_at_start():
    r = run_plan(yushan())
    assert len(r["rows"]) == 4
    full = [p["total"] for p, s in zip(r["packs"], yushan().segments) if not s.light]
    assert full[0] == max(full)                    # 出發時最重
    assert r["worst"]["label"].startswith("第 1 天")
    assert r["worst"]["level"] in ("輕鬆", "合理")


def test_yushan_summit_is_light_and_water_carried_to_next_refill():
    r = run_plan(yushan())
    # 攻頂往返：上去那段要背「上去＋下來」的水（主峰沒有水源）
    assert r["water_carried"][1] == pytest.approx(r["waters"][1]["liters"] + r["waters"][2]["liters"], abs=0.01)
    assert r["packs"][1]["total"] < 4


def test_proposal_claim_base_13kg_triggers_warning():
    r = run_plan(yushan(gear="全部裝備:13"))
    assert r["worst"]["level"] in ("超重", "危險")
    assert "需減少" in r["worst"]["suggestion"]


# ---------- 5. 不同情境 ----------
def test_three_day_trip_food_decreases_each_day():
    text = "1,A→B,10,900,100\n2,B→C,12,600,600\n3,C→D,9,100,1200"
    segs, errs = parse_segments(text)
    assert not errs
    r = run_plan(Trip(body_kg=70, gear_text="裝備:8", segments=segs))
    full = [p["total"] for p in r["packs"]]
    assert full[0] > full[1] > full[2]


def test_heavier_person_burns_more_and_lighter_person_hits_limit_sooner():
    light = run_plan(yushan(body_kg=45))
    heavy = run_plan(yushan(body_kg=90))
    assert heavy["energies"][0]["kcal"] > light["energies"][0]["kcal"]
    assert light["worst"]["ratio"] > heavy["worst"]["ratio"]


def test_no_refill_means_carry_all_day():
    segs, _ = parse_segments("1,A,5,300,0,否,是\n1,B,5,300,0,否,否\n1,C,5,0,600,否,否")
    trip = Trip(body_kg=60, gear_text="裝備:6", segments=segs)
    w = carried_water(trip, [1.0, 1.0, 0.5])
    assert w == [2.5, 1.5, 0.5]


# ---------- 6. 錯誤輸入 ----------
def test_parse_errors_are_reported_not_crashing():
    segs, errs = parse_segments("1,A,abc,100\n1,B,5\n3,C,5,100")
    assert len(segs) == 1
    assert any("欄位不足" in e for e in errs) and any("連續編號" in e for e in errs)
    assert any("阿拉伯數字" in e for e in errs)


def test_validate_trip_ranges():
    assert validate_trip(Trip(body_kg=10, gear_text="", segments=[])) == ["體重請填 30–150 kg", "至少要有一段路線"]


# ---------- 7. 檢核 Agent 的工具呼叫 ----------
def _log_of(trip):
    log = []
    def call(name, f, **kw):
        res = f(**kw)
        log.append({"tool": name, "args": kw, "result": res})
        return res
    return run_plan(trip, call), log


def test_verify_passes_for_complete_correct_log():
    trip = yushan()
    ref, log = _log_of(trip)
    checks = verify_log(trip, log, ref)
    assert all(ok for ok, _ in checks), [m for ok, m in checks if not ok]


def test_verify_catches_wrong_handoff_and_missing_tool():
    trip = yushan()
    ref, log = _log_of(trip)
    for e in log:                                  # 模擬 LLM 把時間抄錯
        if e["tool"] == "estimate_energy" and e["args"]["segment"] == trip.segments[0].name:
            e["args"]["hours"] = 3.0
    log = [e for e in log if not (e["tool"] == "plan_water" and e["args"]["segment"] == trip.segments[3].name)]
    msgs = [m for ok, m in verify_log(trip, log, ref) if not ok]
    assert any("沒有正確傳給" in m for m in msgs)
    assert any("漏呼叫" in m and "plan_water" in m for m in msgs)


def test_explanation_number_check():
    trip = yushan()
    ref, log = _log_of(trip)
    ok, _ = check_explanation_numbers(f"第 1 天背包 {ref['packs'][0]['total']} kg，約 {ref['worst']['ratio_pct']}。", log, ref)
    assert ok
    ok, msg = check_explanation_numbers("建議帶 3.7 L 的水，背包 12.3 kg。", log, ref)
    assert not ok and "12.3kg" in msg
