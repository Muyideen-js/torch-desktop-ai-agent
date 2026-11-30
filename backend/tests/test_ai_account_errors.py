"""An empty AI account or a refused key must be named, not called a glitch.

A user's DeepSeek balance ran out and TORCH said "Something didn't go as
planned while running this step" - three times - which gave them no way to
fix it.
"""
import pytest

from agent import vision_model
from errors.plain_language import ai_account_problem, translate_error


@pytest.mark.parametrize(
    "raw",
    [
        "Error code: 402 - Insufficient Balance (request_id: 897c3422)",
        "Your credit balance is too low to access the Anthropic API.",
        "Error code: 429 - {'error': {'code': 'insufficient_quota'}}",
    ],
)
def test_out_of_credit_is_named(raw):
    assert translate_error(raw)["what_happened"] == "Your AI account has run out of credit."


def test_refused_key_is_named():
    raw = "Error code: 401 - Authentication Fails (auth header format should be Bearer sk-...)"
    assert translate_error(raw)["what_happened"] == "Your AI key wasn't accepted."


def test_numbers_inside_other_text_do_not_match():
    assert ai_account_problem("could not open C:/scans/1401.pdf or 402.png") is None


def test_rate_limit_is_still_a_rate_limit():
    assert "allowance" in translate_error("Error code: 429 - rate limit reached")["what_happened"]


def test_vision_says_out_of_credit_not_unreachable(monkeypatch):
    def broke(*_args, **_kwargs):
        raise RuntimeError("Error code: 402 - Insufficient Balance")

    monkeypatch.setitem(vision_model._PROVIDERS, "deepseek", broke)
    monkeypatch.setitem(vision_model._RETRY_PROVIDERS, "deepseek", broke)
    with pytest.raises(vision_model.VisionUnavailable, match="run out of credit"):
        vision_model.ask_vision_sync("system", "text", ["aGk="], providers=["deepseek"])


def test_plain_error_survives_plan_validation():
    """brain.py's finished sentence must reach the user as written."""
    from agent.planner import validate_plan

    message = "Your AI account has run out of credit. Top up your account."
    steps = validate_plan([
        {"tool": "error", "label": "Your AI account has run out of credit.", "args": {},
         "requires_approval": False, "error": message, "error_is_plain": True}
    ])
    assert steps[0]["error_is_plain"] is True
    assert steps[0]["error"] == message
