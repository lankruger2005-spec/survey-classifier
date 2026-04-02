import time
import anthropic
from models import BatchClassificationResult
from config import ANTHROPIC_API_KEY, DEFAULT_MODEL, MAX_TOKENS, MAX_RESPONSE_LENGTH


def build_system_prompt(themes: list[str]) -> str:
    themes_formatted = "\n".join(f"  - {theme}" for theme in themes)
    return f"""You are a precise survey response classifier. Your job is to read qualitative survey responses and assign them to one or more predefined themes.

PREDEFINED THEMES:
{themes_formatted}

CLASSIFICATION RULES:
1. Each response can be assigned ZERO or MORE themes from the list above.
2. ONLY assign themes from the predefined list. Never invent new themes.
3. If a response does not clearly relate to any theme, set no_theme_match to true and leave assigned_themes empty.
4. Assign a confidence score between 0.0 and 1.0 for each theme assignment:
   - 0.9-1.0: The response explicitly and clearly discusses this theme
   - 0.7-0.89: The response strongly implies this theme
   - 0.5-0.69: The response is somewhat related to this theme
   - Below 0.5: Do not assign the theme
5. Only assign themes where confidence >= 0.5.
6. Provide a brief reasoning (1 sentence) for each theme assignment.
7. Process each response independently."""


def build_user_message(responses: list[str]) -> str:
    numbered = "\n".join(
        f"[{i}] {resp[:MAX_RESPONSE_LENGTH]}" for i, resp in enumerate(responses)
    )
    return f"""Classify each of the following survey responses against the predefined themes.

SURVEY RESPONSES:
{numbered}

For each response, identify which predefined themes apply (if any) and provide confidence scores and reasoning."""


def classify_batch(
    responses: list[str],
    themes: list[str],
    model: str = DEFAULT_MODEL,
    max_retries: int = 3,
) -> BatchClassificationResult:
    """Classify a batch of survey responses against predefined themes."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system_prompt = build_system_prompt(themes)
    user_message = build_user_message(responses)

    for attempt in range(max_retries):
        try:
            response = client.messages.parse(
                model=model,
                max_tokens=MAX_TOKENS,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                output_format=BatchClassificationResult,
            )
            return response.parsed_output
        except anthropic.RateLimitError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise
