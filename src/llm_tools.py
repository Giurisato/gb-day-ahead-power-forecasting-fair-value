"""Utilities for the AI/LLM note-generation component.

The goal of this module is not to let the LLM invent forecasts. Instead, it
turns structured outputs from the forecasting pipeline into a short,
analyst-style daily note. Prompt and output logging are explicit so the AI
component is auditable and easy to review.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import LLM_OUTPUT_LOG_PATH, LLM_PROMPT_LOG_PATH, ensure_project_dirs

DEFAULT_LLM_MODEL = "gpt-5.4-mini"
DEFAULT_INVALIDATION_CONDITIONS: tuple[str, ...] = (
    "material weather revision",
    "wind or solar forecast revision",
    "demand revision",
    "outage or derating update",
    "interconnector flow change",
)


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM client cannot be configured safely."""



def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()



def _to_jsonable(value: Any) -> Any:
    """Recursively convert common Python/pandas values into JSON-safe types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (datetime, date, Path)):
        return str(value)

    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]

    # numpy / pandas scalars often expose item()
    if hasattr(value, 'item'):
        try:
            return _to_jsonable(value.item())
        except Exception:
            pass

    return str(value)



def _append_json_record(path: Path, record: Mapping[str, Any]) -> None:
    """Append a record to a JSON log file.

    The file format is a JSON array to keep it human-readable for reviewers.
    This is small-scale and appropriate for a case-study repository.
    """
    ensure_project_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = [existing]
        except json.JSONDecodeError:
            existing = []
    else:
        existing = []

    existing.append(_to_jsonable(dict(record)))
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")



def build_llm_payload(
    trading_row: Mapping[str, Any],
    qa_summary: Mapping[str, Any] | None = None,
    model_summary: Mapping[str, Any] | None = None,
    invalidation_conditions: Sequence[str] | None = None,
    additional_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact structured payload for the analyst note generator.

    Parameters
    ----------
    trading_row
        One daily row from the final trading view table.
    qa_summary
        Optional high-level QA information to expose to the LLM.
    model_summary
        Optional model summary such as MAE/RMSE and key caveats.
    invalidation_conditions
        Optional list of conditions that would invalidate the view.
    additional_context
        Optional extra metadata, e.g. market name or benchmark description.
    """
    payload = {
        "generated_at_utc": _utc_now_iso(),
        "trading_view": dict(trading_row),
        "qa_summary": dict(qa_summary or {}),
        "model_summary": dict(model_summary or {}),
        "invalidation_conditions": list(invalidation_conditions or DEFAULT_INVALIDATION_CONDITIONS),
        "additional_context": dict(additional_context or {}),
    }
    return payload



def build_llm_prompt(payload: Mapping[str, Any]) -> str:
    """Build the exact prompt sent to the LLM."""
    payload_json = json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    return (
        "You are writing a short analyst-style daily note for a European power fair-value prototype.\n"
        "Use only the structured information provided. Do not invent extra data, prices, outages, flows, or market events.\n"
        "Keep the tone practical, concise, and professional. It should read like a brief internal desk note, not like an academic summary or a chatbot answer.\n"
        "\n"
        "Write exactly four sections with these headings:\n"
        "1. Daily fair-value view\n"
        "2. Shape view\n"
        "3. Confidence\n"
        "4. Key invalidation risks\n"
        "\n"
        "Writing rules:\n"
        "- Use plain professional English.\n"
        "- Keep the whole note to roughly 90-130 words.\n"
        "- Write in full sentences.\n"
        "- Do not use bullet points inside the sections.\n"
        "- Do not mechanically repeat raw labels.\n"
        "- Avoid fragment lines such as 'Bearish versus the market reference.' or 'Peak-led.'\n"
        "- In the first section, state the directional view naturally versus the market-aware reference and include the baseload forecast, reference level, and 80% interval if available.\n"
        "- In the second section, explain whether the day looks more peak-led, more broad-based, or close to the reference shape.\n"
        "- If the raw shape label is neutral-shape, describe it as close to reference or broadly balanced rather than repeating the label.\n"
        "- If the shape is peak-led or broad-based, do not soften it with wording that makes it sound neutral unless the signal is explicitly close to reference.\n"
        "- In the third section, reflect the conviction level naturally. Low conviction should sound cautious; medium conviction should sound usable but not strong; high conviction should sound more actionable.\n"
        "- If model validation was mixed, mention that briefly without overstating confidence.\n"
        "- In the fourth section, mention the main invalidation risks in one compact sentence.\n"
        "- The final note should sound like something a human analyst would actually send internally.\n"
        "\n"
        "Structured input:\n"
        f"{payload_json}"
    )



def get_openai_client(api_key: str | None = None):
    """Create an OpenAI client from an explicit key or environment variable.

    API keys are intentionally not read from any project file. The expected
    setup is the standard OPENAI_API_KEY environment variable.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMConfigurationError(
            "The 'openai' package is not installed. Add it to requirements and install dependencies."
        ) from exc

    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise LLMConfigurationError(
            "OPENAI_API_KEY is not set. Export it as an environment variable before running the LLM step."
        )

    return OpenAI(api_key=resolved_key)



def extract_response_text(response: Any) -> str:
    """Extract plain text from an OpenAI Responses API object.

    The modern Python SDK exposes `output_text` for convenient text access.
    A small fallback keeps the case-study code resilient to minor SDK changes.
    """
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    # Fallback: try to serialize and recover text fragments if needed.
    try:
        response_dict = response.model_dump()
    except AttributeError:
        response_dict = None

    if isinstance(response_dict, dict):
        output_items = response_dict.get("output", [])
        text_chunks: list[str] = []
        for item in output_items:
            for content_item in item.get("content", []):
                text_value = content_item.get("text")
                if isinstance(text_value, str):
                    text_chunks.append(text_value)
        if text_chunks:
            return "\n".join(text_chunks).strip()

    raise RuntimeError("Could not extract text from the LLM response.")



def save_prompt_log(
    payload: Mapping[str, Any],
    prompt_text: str,
    model_name: str,
    log_path: Path = LLM_PROMPT_LOG_PATH,
) -> None:
    """Append the exact prompt record to the prompt log."""
    _append_json_record(
        log_path,
        {
            "logged_at_utc": _utc_now_iso(),
            "model_name": model_name,
            "payload": dict(payload),
            "prompt_text": prompt_text,
        },
    )



def save_output_log(
    response_text: str,
    model_name: str,
    response_id: str | None = None,
    log_path: Path = LLM_OUTPUT_LOG_PATH,
) -> None:
    """Append the LLM output record to the output log."""
    _append_json_record(
        log_path,
        {
            "logged_at_utc": _utc_now_iso(),
            "model_name": model_name,
            "response_id": response_id,
            "response_text": response_text,
        },
    )



def call_llm(
    prompt_text: str,
    model_name: str = DEFAULT_LLM_MODEL,
    api_key: str | None = None,
) -> tuple[str, str | None]:
    """Call the OpenAI Responses API and return plain text plus response id."""
    client = get_openai_client(api_key=api_key)
    response = client.responses.create(
        model=model_name,
        input=prompt_text,
    )
    response_text = extract_response_text(response)
    response_id = getattr(response, "id", None)
    return response_text, response_id



def generate_daily_note(
    trading_row: Mapping[str, Any],
    qa_summary: Mapping[str, Any] | None = None,
    model_summary: Mapping[str, Any] | None = None,
    invalidation_conditions: Sequence[str] | None = None,
    additional_context: Mapping[str, Any] | None = None,
    model_name: str = DEFAULT_LLM_MODEL,
    api_key: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate and optionally call the LLM for a daily analyst note.

    When `dry_run=True`, the function builds the payload and prompt but skips the
    API call. This is useful for repository reviewers and for avoiding accidental
    spend while debugging the rest of the pipeline.
    """
    payload = build_llm_payload(
        trading_row=trading_row,
        qa_summary=qa_summary,
        model_summary=model_summary,
        invalidation_conditions=invalidation_conditions,
        additional_context=additional_context,
    )
    prompt_text = build_llm_prompt(payload)
    save_prompt_log(payload, prompt_text, model_name=model_name)

    if dry_run:
        return {
            "payload": payload,
            "prompt_text": prompt_text,
            "response_text": None,
            "response_id": None,
            "dry_run": True,
        }

    response_text, response_id = call_llm(
        prompt_text=prompt_text,
        model_name=model_name,
        api_key=api_key,
    )
    save_output_log(response_text, model_name=model_name, response_id=response_id)

    return {
        "payload": payload,
        "prompt_text": prompt_text,
        "response_text": response_text,
        "response_id": response_id,
        "dry_run": False,
    }


__all__ = [
    "DEFAULT_LLM_MODEL",
    "DEFAULT_INVALIDATION_CONDITIONS",
    "LLMConfigurationError",
    "build_llm_payload",
    "build_llm_prompt",
    "get_openai_client",
    "extract_response_text",
    "save_prompt_log",
    "save_output_log",
    "call_llm",
    "generate_daily_note",
]
