import time
from typing import Any, Callable, Dict

import requests

import accl.synthetic_generation.settings as settings


def build_rewrite_prompt(language: str, rule_id: str, target_status: str, segment_text: str) -> str:
    if language == "Chinese":
        return (
            f"语言={language}; rule_id={rule_id}; target_status={target_status}。"
            "仅重写下面这个片段，使其满足目标规则状态。"
            "修改应局部、自然，并保留原有可读性。"
            "必须只使用中文，不要夹杂英文、数字代码或其他语言。"
            "只返回改写后的片段正文。"
            f"\n片段：\n{segment_text}"
        )

    return (
        f"Language={language}; rule_id={rule_id}; target_status={target_status}. "
        "Rewrite only the segment below so it matches the target rule status. "
        "Keep the change local, natural, and readable. "
        "Use English only; do not mix in other languages. "
        "Return only the rewritten segment text."
        f"\nSegment:\n{segment_text}"
    )


def _rewrite_model_for_language(language: str) -> str:
    return settings.REWRITE_MODELS.get(
        language,
        settings.LLM_MODELS.get(language, settings.LLM_MODELS["English"]),
    )


def _extract_text_content(payload: Dict[str, Any]) -> str:
    try:
        return payload["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError("Invalid rewrite response payload") from exc


def rewrite_segment(
    language: str,
    rule_id: str,
    target_status: str,
    segment_text: str,
    requester: Callable[..., Any] = requests.post,
) -> str:
    if not settings.LLM_API_KEY:
        raise ValueError("LLM_API_KEY is empty")

    prompt = build_rewrite_prompt(language, rule_id, target_status, segment_text)
    payload = {
        "model": _rewrite_model_for_language(language),
        "messages": [
            {"role": "system", "content": "Return plain text only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": min(settings.LLM_MAX_TOKENS, 1200),
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.LLM_API_KEY}",
    }

    last_exc = None
    for attempt in range(1, settings.LLM_RETRY_TIMES + 1):
        try:
            response = requester(
                settings.LLM_API_BASE_URL,
                headers=headers,
                json=payload,
                timeout=settings.LLM_TIMEOUT,
            )
            raise_for_status = getattr(response, "raise_for_status", None)
            if callable(raise_for_status):
                raise_for_status()
            return _extract_text_content(response.json())
        except (requests.exceptions.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            last_exc = exc
            if attempt >= settings.LLM_RETRY_TIMES:
                break
            time.sleep(min(2 * attempt, 5))

    raise RuntimeError("rewrite_segment failed after retries") from last_exc


def safe_rewrite_segment(
    language: str,
    rule_id: str,
    target_status: str,
    segment_text: str,
    inherited_status: str = "unknown",
    rewrite_func: Callable[..., str] = None,
) -> str:
    if inherited_status and inherited_status != "unknown" and inherited_status == target_status:
        return segment_text

    if rewrite_func is None:
        rewrite_func = rewrite_segment

    return rewrite_func(language, rule_id, target_status, segment_text)
