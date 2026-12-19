"""用假的 Gemini 伺服器測試真正的 google-genai SDK 自動工具呼叫流程（不需要金鑰與網路）。"""
from tests.fake_gemini import FakeGemini
from trail.agent import log_as_text, run_agent
from trail.planner import YUSHAN_GEAR, YUSHAN_SEGMENTS, Trip, parse_segments


def yushan():
    segs, _ = parse_segments(YUSHAN_SEGMENTS)
    return Trip(body_kg=65, gear_text=YUSHAN_GEAR, segments=segs)


def test_good_model_passes_checks_and_uses_agent_numbers():
    fake = FakeGemini("good")
    out = run_agent(yushan(), client=fake.client(), model="gemini-test")
    assert out["mode"].startswith("Agent 模式"), out["checks"]
    tools = [e["tool"] for e in out["log"]]
    assert tools[0] == "calc_base_weight" and tools.count("estimate_time") == 4 and "check_load_safety" in tools
    assert all(ok for ok, _ in out["checks"])
    assert "kg" in out["explanation"]
    print("\n" + log_as_text(out["log"]))


def test_sloppy_model_is_caught_then_fixed_in_one_round():
    fake = FakeGemini("sloppy")
    out = run_agent(yushan(), client=fake.client(), model="gemini-test")
    assert any("檢核沒過" in n for n in out["notes"])
    first_problems = out["notes"][0]
    assert "沒有正確傳給" in first_problems and "plan_water" in first_problems
    assert out["mode"].startswith("Agent 模式"), out["checks"]


def test_sloppy_model_without_fix_round_falls_back_to_calculation():
    out = run_agent(yushan(), client=FakeGemini("sloppy").client(), model="gemini-test", max_fix_rounds=0)
    assert out["mode"].startswith("計算模式")
    assert out["result"]["rows"]           # 使用者仍然拿得到完整結果


def test_missing_model_name_falls_through_to_next():
    fake = FakeGemini("good", missing_model="gemini-3.8-flash")
    out = run_agent(yushan(), client=fake.client())
    assert out["model"] == "gemini-3.6-flash"
    assert any("不可用" in n for n in out["notes"])


def test_busy_model_is_retried_then_succeeds():
    waits = []
    fake = FakeGemini("good", busy={"gemini-3.8-flash": 1})
    out = run_agent(yushan(), client=fake.client(), sleep=waits.append)
    assert out["model"] == "gemini-3.8-flash" and out["mode"].startswith("Agent 模式")
    assert waits == [3] and any("暫時忙碌" in n for n in out["notes"])


def test_model_busy_every_time_falls_through_to_next():
    waits = []
    fake = FakeGemini("good", busy={"gemini-3.8-flash": 99})
    out = run_agent(yushan(), client=fake.client(), sleep=waits.append)
    assert out["model"] == "gemini-3.6-flash" and out["mode"].startswith("Agent 模式")
    assert waits == [3, 8] and any("一直忙碌" in n for n in out["notes"])
