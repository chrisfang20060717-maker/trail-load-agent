"""用假的 Gemini 伺服器測試真正的 google-genai SDK 自動工具呼叫流程（不需要金鑰與網路）。"""
from tests.fake_gemini import FakeGemini, FakeGroq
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



def test_busy_once_is_retried_by_sdk_on_same_model():
    fake = FakeGemini("good", busy={"gemini-3.8-flash": 1})
    out = run_agent(yushan(), client=fake.client(retry=True))
    assert out["model"] == "gemini-3.8-flash" and out["mode"].startswith("Agent 模式")


def test_model_busy_every_time_falls_through_to_next():
    fake = FakeGemini("good", busy={"gemini-3.8-flash": 99})
    out = run_agent(yushan(), client=fake.client(retry=True))
    assert out["model"] == "gemini-3.6-flash" and out["mode"].startswith("Agent 模式")
    assert any("忙碌，改試下一個" in n for n in out["notes"])


def test_failure_in_the_middle_does_not_restart_with_other_models():
    fake = FakeGemini("good", fail_after=5, fail_code=429)
    out = run_agent(yushan(), client=fake.client(retry=True))
    assert out["mode"].startswith("計算模式") and out["result"]["rows"]
    assert "免費額度" in out["checks"][0][1]
    assert fake.requests <= 5 + 3                  # 失敗後只在同一個請求上重試，不會整段重來


def test_invalid_key_gives_clear_message():
    fake = FakeGemini("good", fail_after=0, fail_code=400)
    out = run_agent(yushan(), client=fake.client())
    assert "金鑰無效" in out["checks"][0][1]


def test_check_key_reports_ok_and_bad_key():
    from trail.agent import check_key
    assert check_key(client=FakeGemini("good").client())["ok"]
    bad = check_key(client=FakeGemini("good", fail_after=0, fail_code=400).client())
    assert not bad["ok"] and "金鑰無效" in bad["message"]


def test_progress_callback_counts_tool_calls():
    steps = []
    out = run_agent(yushan(), client=FakeGemini("good").client(), on_step=lambda n, name: steps.append(n))
    assert steps == list(range(1, len(out["log"]) + 1))



# ---------- Groq（OpenAI 相容格式）----------
def test_groq_good_model_passes_checks():
    out = run_agent(yushan(), client=FakeGroq("good").client(), provider="groq")
    assert out["mode"].startswith("Agent 模式"), out["checks"]
    assert out["provider"] == "Groq" and out["model"] == "openai/gpt-oss-120b"
    assert [e["tool"] for e in out["log"]].count("estimate_time") == 4


def test_groq_sloppy_model_is_caught_then_fixed():
    out = run_agent(yushan(), client=FakeGroq("sloppy").client(), provider="groq")
    assert any("檢核沒過" in n for n in out["notes"]) and out["mode"].startswith("Agent 模式")


def test_groq_missing_or_busy_model_falls_through():
    out = run_agent(yushan(), client=FakeGroq("good", missing_model="openai/gpt-oss-120b").client(), provider="groq")
    assert out["model"] == "llama-3.3-70b-versatile"
    out = run_agent(yushan(), client=FakeGroq("good", busy={"openai/gpt-oss-120b": 1}).client(retry=True), provider="groq")
    assert out["model"] == "openai/gpt-oss-120b"


def test_groq_bad_key_message_and_key_check():
    from trail.agent import check_key
    out = run_agent(yushan(), client=FakeGroq("good", fail_after=0, fail_code=400).client(), provider="groq")
    assert "Groq 金鑰無效" in out["checks"][0][1] and "GROQ_API_KEY" in out["checks"][0][1]
    assert check_key(client=FakeGroq("good").client(), provider="groq")["ok"]


def test_tool_schemas_have_types_and_required():
    from trail.agent import tool_schemas
    from trail.tools import TOOLS
    sch = {s["function"]["name"]: s["function"]["parameters"] for s in tool_schemas(TOOLS)}
    assert sch["estimate_time"]["properties"]["distance_km"]["type"] == "number"
    assert sch["estimate_time"]["properties"]["day"]["type"] == "integer"
    assert "k" not in sch["estimate_time"]["required"] and "distance_km" in sch["estimate_time"]["required"]
    assert sch["plan_food"]["properties"]["rest_hours"]["description"]
