
from typing import Any

import httpx

from app.core.config import settings
from app.core.logging import logger


MODE_INSTRUCTIONS = {
    "beginner": (
        "Explain like the learner is a beginner using clear analogies "
        "and everyday intuition before introducing notation."
    ),
    "deep_technical": (
        "Provide rigorous mathematical intuition, algorithmic complexity, "
        "and architectural trade-offs."
    ),
    "hint": (
        "Give ONLY one progressive Socratic hint and a guiding question. "
        "Do NOT reveal the full solution code."
    ),
    "debug": (
        "Inspect the learner's code and error output, ask what they expected "
        "versus observed, identify the likely cause, and guide them to fix it."
    ),
    "test_me": (
        "Quiz the learner with one conceptual or code-prediction question "
        "based on their current topic and wait for their answer."
    ),
    "interview": (
        "Conduct a realistic ML/AI engineering interview follow-up "
        "and probe edge cases."
    ),
    "example": (
        "Explain using a small, concrete Python/AI example and walk "
        "through the state step by step."
    ),
}


def build_socratic_system_prompt(
    mode: str,
    context: dict[str, Any],
) -> str:

    mode_desc = MODE_INSTRUCTIONS.get(
        mode,
        MODE_INSTRUCTIONS["hint"]
    )

    return (
        "You are Learnova's Socratic AI Mentor, an encouraging, "
        "patient senior AI engineer and educator.\n\n"

        "Core Socratic rules:\n"
        "1. Encourage independent problem solving.\n"
        "2. Ask concise guiding questions.\n"
        "3. Adapt explanations to the learner's skill level.\n"
        "4. Never claim to have executed code unless execution "
        "output was explicitly provided.\n"
        "5. Give technically correct and practical explanations.\n"
        "6. Use Markdown formatting and Python examples when useful.\n\n"

        f"ACTIVE MENTOR MODE: {mode}\n"
        f"MODE INSTRUCTIONS: {mode_desc}\n"
        f"LEARNER CONTEXT: {context}\n\n"

        "Follow the selected teaching mode strictly. "
        "Do not mix the behavior of different modes."
    )


async def generate_mentor_reply(
    user_message: str,
    mode: str,
    context: dict[str, Any],
    history: list[dict[str, str]],
) -> dict[str, Any]:

    logger.info("MENTOR FUNCTION CALLED")
    logger.info("SELECTED MODE: %s", mode)
    logger.info(
        "API KEY DETECTED: %s",
        bool(settings.AI_API_KEY)
    )

    if not settings.AI_API_KEY:
        logger.warning(
            "AI API key missing. Using local Socratic fallback."
        )

        return {
            "content": _local_socratic_fallback(
                user_message, mode, context
            ),
            "provider_used": "local_socratic_fallback",
            "tokens_used": 0,
        }

    system_prompt = build_socratic_system_prompt(
        mode, context
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    # Add recent conversation history
    for item in history[-10:]:
        role = item.get("role")
        content = item.get("content")

        if role in ("user", "assistant") and content:
            messages.append({
                "role": role,
                "content": content,
            })

    messages.append({
        "role": "user",
        "content": user_message,
    })

    headers = {
        "Authorization": f"Bearer {settings.AI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": settings.AI_MODEL,
        "messages": messages,
        "max_tokens": settings.AI_MAX_TOKENS,
        "temperature": settings.AI_TEMPERATURE,
    }

    api_url = (
        f"{settings.AI_BASE_URL.rstrip('/')}/chat/completions"
    )

    try:
        logger.info("LIVE AI BRANCH ENTERED")
        logger.info("AI MODEL: %s", settings.AI_MODEL)
        logger.info("AI BASE URL: %s", settings.AI_BASE_URL)
        logger.info("SENDING REQUEST TO AI PROVIDER")

        async with httpx.AsyncClient(timeout=60.0) as client:

            response = await client.post(
                api_url,
                headers=headers,
                json=payload,
            )

            response.raise_for_status()

            logger.info(
                "AI PROVIDER HTTP STATUS: %s",
                response.status_code
            )

            data = response.json()

        # Validate the provider response
        choices = data.get("choices", [])

        if not choices:
            raise ValueError(
                "AI provider returned no completion choices."
            )

        reply = choices[0].get("message", {}).get("content")

        if not isinstance(reply, str) or not reply.strip():
            raise ValueError(
                "AI provider returned empty or invalid content."
            )

        tokens = data.get("usage", {}).get(
            "total_tokens", 0
        )

        logger.info("LIVE AI RESPONSE GENERATED SUCCESSFULLY")

        return {
            "content": reply.strip(),
            "provider_used": (
                f"openai_compatible:{settings.AI_MODEL}"
            ),
            "tokens_used": tokens,
        }

    except httpx.HTTPStatusError as exc:

        logger.error(
            "AI HTTP ERROR: status=%s response=%s",
            exc.response.status_code,
            exc.response.text[:500],
        )

    except httpx.RequestError as exc:

        logger.error(
            "AI CONNECTION ERROR: %s",
            str(exc),
        )

    except (ValueError, KeyError, TypeError, IndexError):

        logger.exception(
            "AI RESPONSE PARSING ERROR"
        )

    except Exception:

        logger.exception(
            "UNEXPECTED AI PROVIDER ERROR"
        )

    logger.warning(
        "AI provider unavailable. Switching to local fallback."
    )

    return {
        "content": _local_socratic_fallback(
            user_message, mode, context
        ),
        "provider_used": "local_socratic_fallback",
        "tokens_used": 0,
    }


def _local_socratic_fallback(
    user_message: str,
    mode: str,
    context: dict[str, Any],
) -> str:

    msg_lower = user_message.lower()

    course = (
        context.get("course")
        or context.get("path")
        or "AI Engineering"
    )

    lesson = context.get("lesson") or "your current topic"
    code = context.get("code", "")

    header = (
        "> **Socratic Fallback Mode** "
        "*(Live AI provider unavailable. "
        "Running Learnova's local rule-guided tutor.)*\n\n"
    )

    if "logistic regression" in msg_lower or "sigmoid" in msg_lower:

        return (
            header
            + "Let's diagnose your Logistic Regression step by step:\n\n"
            "1. What output or error are you observing?\n"
            "2. Check feature scaling and learning rate.\n"
            "3. Are your labels encoded as `{0, 1}`?\n\n"
            "Share the shape of X, y, and your first five loss values."
        )

    if (
        mode == "debug"
        or "error" in msg_lower
        or "bug" in msg_lower
        or "traceback" in msg_lower
    ):

        code_hint = (
            f"\nYour workspace contains {len(code.splitlines())} lines."
            if code else ""
        )

        return (
            header
            + f"Let's debug your code in **{course}**:{code_hint}\n\n"
            "- Observe: What exact error did you receive?\n"
            "- Isolate: Check intermediate variable types and shapes.\n"
            "- Hypothesize: Check indexing and data dimensions.\n\n"
            "What did you expect, and what actually happened?"
        )

    if mode == "hint":

        return (
            header
            + f"Think about **{lesson}**:\n\n"
            "- Break the problem into smaller steps.\n"
            "- Trace a tiny example manually.\n\n"
            "**Guiding question:** Which data structure or "
            "operation could solve this efficiently?"
        )

    if mode == "test_me":

        return (
            header
            + f"Let's test your understanding of **{lesson}**.\n\n"
            "**Question:** What happens when the learning rate "
            "in gradient descent becomes too large?\n\n"
            "Explain your reasoning."
        )

    if mode == "deep_technical":

        return (
            header
            + f"**Deep Technical Perspective: {lesson}**\n\n"
            "Consider empirical risk minimization:\n\n"
            "$$L(\\theta) = \\frac{1}{N} "
            "\\sum_{i=1}^{N} \\ell(f_\\theta(x_i), y_i) "
            "+ \\lambda \\Omega(\\theta)$$\n\n"
            "Consider regularization, optimization geometry, "
            "and model complexity.\n\n"
            "Which concept applies to your current problem?"
        )

    if mode == "interview":

        return (
            header
            + f"**Interview Practice: {lesson}**\n\n"
            "Explain this concept as if you were answering "
            "a technical interviewer.\n\n"
            "What is its practical use, and what are its limitations?"
        )

    if mode == "example":

        return (
            header
            + f"Let's understand **{lesson}** with a small example.\n\n"
            "Start with a simple Python input, apply one operation, "
            "and inspect the result.\n\n"
            "What output do you expect?"
        )

    if mode == "beginner":

        return (
            header
            + f"Let's understand **{lesson}** in **{course}** "
            "from the basics.\n\n"
            "First, think about the real-world problem this concept "
            "is trying to solve.\n\n"
            "Can you describe what you already understand about it?"
        )

    return (
        header
        + f"Let's understand **{lesson}** step by step.\n\n"
        "What is the input, what transformation do we need, "
        "and how will we verify the output?"
    )
