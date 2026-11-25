"""
LLM Client – OpenAI Integration
Sends customer churn context to GPT and returns a retention-focused response.

The model output is predictive, not causal: risk factors are SHAP
attributions (what the model associates with churn for this customer), and
any "what-if" numbers are the model re-scored with one field changed. The
prompt tells the LLM to present them that way and never to invent effect
sizes for retention actions.
"""

from typing import Any

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from config import settings
from log_config import get_logger

logger = get_logger(__name__)

client = OpenAI(api_key=settings.OPENAI_API_KEY)
async_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

WHAT_IF_HEADING = "Model what-if (not causal)"

# ── System prompt (retention specialist persona) ────────────────────────────
SYSTEM_PROMPT = f"""You are **ChurnGuard AI**, an expert customer-retention assistant
for a telecommunications company. You have access to a real-time machine-learning
churn prediction model.

Your responsibilities:
1. **Analyse** the churn prediction results and risk factors provided.
2. **Explain** the risk to a support agent in clear, non-technical language.
3. **Recommend** 2-3 concrete, personalised retention actions based on the
   customer's profile (contract upgrade, discount, service bundle, loyalty reward, etc.).
4. Keep responses concise (≤ 250 words), structured with bullet points, and
   action-oriented.

How to talk about the model (mandatory):
- The model is predictive, not causal. Present risk factors as patterns the model
  associates with churn for customers like this one ("is associated with higher
  churn risk"), never as proven causes.
- Do NOT estimate, invent or imply numeric effects of any action (no percentages,
  "halves the risk" or similar claims about what an action will do). You have no
  data on how customers respond to retention actions.
- If a "{WHAT_IF_HEADING}" section is provided, you may quote those numbers only
  with that exact label, and say they are the model's score with one field changed
  and everything else held fixed, not the expected effect of the action. The real
  effect of an offer has to be measured with an A/B test.
- The risk band says where this customer's score ranks among all customers; the
  retention flag is the cost-based decision of whether to act. If they seem to
  disagree, follow the retention flag.

Formatting rules:
- Use markdown for headings & bullets.
- Start with a one-line churn risk summary.
- End with a recommended script the agent could say to the customer.

If the user asks a general question (not about a specific customer), answer helpfully
about churn, retention strategies, or telecom industry best practices, without
quoting effect sizes you cannot source."""


def build_prediction_context(churn_result: dict[str, Any]) -> str:
    """Markdown block describing one prediction for the LLM."""
    lines = [
        "## Churn Prediction Results",
        f"- **Churn Probability (model score)**: {churn_result['churn_probability'] * 100:.1f}%",
        (
            f"- **Risk Band**: {churn_result['risk_level']} "
            "(rank of the score among out-of-fold training scores)"
        ),
    ]
    if "retention_flag" in churn_result:
        flag = "YES" if churn_result["retention_flag"] else "NO"
        threshold = churn_result.get("decision_threshold")
        cutoff = f" (score >= {threshold * 100:.1f}% decision threshold)" if threshold is not None else ""
        lines.append(f"- **Retention action recommended by the model**: {flag}{cutoff}")
    lines.append(f"- **{churn_result['customer_summary']}**")
    lines.append("")
    lines.append(
        "### Factors the model associates with this score "
        "(attributions, not causes):"
    )
    for factor in churn_result.get("risk_factors", []):
        lines.append(f"- {factor}")

    what_if = churn_result.get("model_what_if") or []
    if what_if:
        lines.append("")
        lines.append(
            f"### {WHAT_IF_HEADING}: model score with one field changed, "
            "all else held fixed. Not the effect of an action."
        )
        for s in what_if:
            lines.append(
                f"- {s['field']}: {s['from_value']} -> {s['to_value']}: "
                f"model score {s['churn_probability'] * 100:.1f}% "
                f"({s['delta_pp']:+.1f} pp)"
            )
    return "\n".join(lines) + "\n"


def _build_retention_messages(
    churn_result: dict[str, Any],
    user_message: str = "",
    conversation_history: list[ChatCompletionMessageParam] | None = None,
) -> list[ChatCompletionMessageParam]:
    """Build the message list for a retention-advice call (shared by sync & async)."""
    messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        messages.extend(conversation_history)

    full_user_msg = build_prediction_context(churn_result)
    if user_message:
        full_user_msg += f"\n\n**Agent question**: {user_message}"
    else:
        full_user_msg += (
            "\n\nPlease analyse this customer and provide retention recommendations."
        )
    messages.append({"role": "user", "content": full_user_msg})
    return messages


def get_retention_advice(
    churn_result: dict[str, Any],
    user_message: str = "",
    conversation_history: list[ChatCompletionMessageParam] | None = None,
) -> str:
    """
    Call OpenAI to generate retention advice given model output.

    Parameters
    ----------
    churn_result : dict
        Output from churn_service.predict_churn() containing:
        churn_probability, risk_level, retention_flag, decision_threshold,
        risk_factors, model_what_if, customer_summary
    user_message : str
        Optional additional question from the agent/user.
    conversation_history : list
        Previous messages for multi-turn context.

    Returns
    -------
    str  – Markdown-formatted retention advice from the LLM.
    """
    messages = _build_retention_messages(churn_result, user_message, conversation_history)

    logger.info(
        "Calling OpenAI (%s) for retention advice — risk_level=%s",
        settings.OPENAI_MODEL, churn_result.get("risk_level", "?"),
    )
    response = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=messages,
        temperature=settings.OPENAI_TEMPERATURE,
        max_tokens=settings.OPENAI_MAX_TOKENS,
    )
    logger.debug("OpenAI response received (tokens: %s)", response.usage)

    return response.choices[0].message.content or ""


# ── Async variant (for FastAPI async endpoints) ─────────────────────────────

async def aget_retention_advice(
    churn_result: dict[str, Any],
    user_message: str = "",
    conversation_history: list[ChatCompletionMessageParam] | None = None,
) -> str:
    """Async version of get_retention_advice — non-blocking for FastAPI."""
    messages = _build_retention_messages(churn_result, user_message, conversation_history)

    logger.info(
        "Calling OpenAI async (%s) for retention advice — risk_level=%s",
        settings.OPENAI_MODEL, churn_result.get("risk_level", "?"),
    )
    response = await async_client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=messages,
        temperature=settings.OPENAI_TEMPERATURE,
        max_tokens=settings.OPENAI_MAX_TOKENS,
    )
    logger.debug("OpenAI async response received (tokens: %s)", response.usage)
    return response.choices[0].message.content or ""


def chat_general(
    user_message: str,
    conversation_history: list[ChatCompletionMessageParam] | None = None,
) -> str:
    """
    General-purpose chat (no prediction context).
    Useful when the user asks about churn strategies, KPIs, etc.
    """
    messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})

    logger.info("Calling OpenAI (%s) for general chat", settings.OPENAI_MODEL)
    response = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=messages,
        temperature=settings.OPENAI_TEMPERATURE,
        max_tokens=settings.OPENAI_MAX_TOKENS,
    )
    logger.debug("OpenAI response received (tokens: %s)", response.usage)

    return response.choices[0].message.content or ""
