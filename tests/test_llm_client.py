"""
Tests for app/llm_client.py prompt construction (no OpenAI calls).

The model is predictive, not causal: the prompt must not ask the LLM for
effect sizes, and any what-if numbers must reach it labelled as such.
"""

import re

from app.llm_client import SYSTEM_PROMPT, WHAT_IF_HEADING, _build_retention_messages

CHURN_RESULT = {
    "churn_probability": 0.6477,
    "risk_level": "Very High",
    "retention_flag": True,
    "decision_threshold": 0.17,
    "risk_factors": ["Two-year contract: No — increases the model's churn score by 9.1 percentage points vs. the average customer"],
    "risk_source": "shap",
    "model_what_if": [
        {"field": "Contract", "from_value": "Month-to-month", "to_value": "Two year",
         "churn_probability": 0.2512, "delta_pp": -39.7, "label": "model what-if (not causal)"},
    ],
    "customer_summary": "Customer profile: tenure=3 months, contract=Month-to-month",
}


class TestSystemPrompt:
    def test_no_effect_size_instruction(self):
        assert "Estimate" not in SYSTEM_PROMPT
        # No example effect sizes the LLM could copy (e.g. "by ~30%").
        assert not re.search(r"~\s*\d+\s*%", SYSTEM_PROMPT)

    def test_frames_factors_as_associations(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "not causal" in lowered
        assert "associat" in lowered
        assert "do not estimate" in lowered
        assert "a/b test" in lowered
        assert WHAT_IF_HEADING in SYSTEM_PROMPT


class TestRetentionMessages:
    def test_context_contains_band_flag_and_labelled_what_if(self):
        messages = _build_retention_messages(CHURN_RESULT)
        assert messages[0]["role"] == "system"
        user = messages[-1]["content"]
        assert "64.8%" in user
        assert "Very High" in user
        assert "Retention action recommended by the model**: YES" in user
        assert "17.0% decision threshold" in user
        assert "not causes" in user
        assert f"### {WHAT_IF_HEADING}" in user
        assert "Month-to-month -> Two year: model score 25.1% (-39.7 pp)" in user

    def test_older_results_without_new_fields_still_work(self):
        legacy = {k: CHURN_RESULT[k] for k in
                  ("churn_probability", "risk_level", "risk_factors", "customer_summary")}
        user = _build_retention_messages(legacy, user_message="Why?")[-1]["content"]
        assert WHAT_IF_HEADING not in user
        assert "Retention action" not in user
        assert user.endswith("**Agent question**: Why?")

    def test_history_is_kept_in_order(self):
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        messages = _build_retention_messages(CHURN_RESULT, conversation_history=history)
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
