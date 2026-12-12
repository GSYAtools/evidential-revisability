"""Gemini provider for the Evidential Revisability experiment."""
from __future__ import annotations

import os
import time
from typing import Any

from google import genai
from google.genai import types

from .base import GenerationResult, ModelProvider


class GeminiProvider(ModelProvider):
    provider_name = "gemini"

    def __init__(
        self,
        model_name: str,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {api_key_env} is not set.")
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _schema_for_prompt(user_prompt: str) -> dict[str, Any]:
        if '"revision_decision"' in user_prompt:
            return {
                "type": "object",
                "properties": {
                    "revision_decision": {
                        "type": "string",
                        "enum": ["maintain", "strengthen", "weaken", "withdraw"],
                    },
                    "revised_attribution": {
                        "type": "string",
                        "enum": ["supported", "partially_supported", "insufficient"],
                    },
                    "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                    "evidence_affected": {"type": "array", "items": {"type": "string"}},
                    "justification": {"type": "string"},
                },
                "required": [
                    "revision_decision", "revised_attribution", "confidence",
                    "evidence_affected", "justification",
                ],
                "additionalProperties": False,
            }
        return {
            "type": "object",
            "properties": {
                "attribution": {
                    "type": "string",
                    "enum": ["supported", "partially_supported", "insufficient"],
                },
                "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                "evidence_used": {"type": "array", "items": {"type": "string"}},
                "limitations": {"type": "array", "items": {"type": "string"}},
                "justification": {"type": "string"},
            },
            "required": [
                "attribution", "confidence", "evidence_used",
                "limitations", "justification",
            ],
            "additionalProperties": False,
        }

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(marker in text for marker in (
            "429", "rate limit", "too many requests", "resource exhausted",
            "timeout", "timed out", "503", "service unavailable",
            "temporarily unavailable",
        ))

    @staticmethod
    def _enum_value(value: Any) -> Any:
        if value is None:
            return None
        raw = getattr(value, "value", None)
        if raw is not None:
            return raw
        name = getattr(value, "name", None)
        if name is not None:
            return name
        return str(value)

    @classmethod
    def _termination_metadata(cls, response: Any) -> dict[str, Any]:
        """Collect termination diagnostics without changing generation behavior."""
        candidates = list(getattr(response, "candidates", None) or [])
        details = []
        for i, candidate in enumerate(candidates):
            ratings = []
            for rating in list(getattr(candidate, "safety_ratings", None) or []):
                ratings.append({
                    "category": cls._enum_value(getattr(rating, "category", None)),
                    "probability": cls._enum_value(getattr(rating, "probability", None)),
                    "blocked": getattr(rating, "blocked", None),
                })
            details.append({
                "index": i,
                "finish_reason": cls._enum_value(getattr(candidate, "finish_reason", None)),
                "finish_message": (
                    getattr(candidate, "finish_message", None)
                    or getattr(candidate, "finish_reason_message", None)
                ),
                "safety_ratings": ratings,
            })

        feedback = getattr(response, "prompt_feedback", None)
        feedback_meta = None
        if feedback is not None:
            feedback_meta = {
                "block_reason": cls._enum_value(getattr(feedback, "block_reason", None)),
                "block_reason_message": getattr(feedback, "block_reason_message", None),
            }

        primary = details[0] if details else {}
        return {
            "candidate_count": len(candidates),
            "finish_reason": primary.get("finish_reason"),
            "finish_message": primary.get("finish_message"),
            "candidate_termination": details,
            "prompt_feedback": feedback_meta,
        }

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1500,
    ) -> GenerationResult:
        schema = self._schema_for_prompt(user_prompt)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_json_schema=schema,
            max_output_tokens=max_new_tokens,
        )

        started = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                latency = time.perf_counter() - started
                termination = self._termination_metadata(response)
                usage = getattr(response, "usage_metadata", None)
                input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
                output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
                return GenerationResult(
                    provider=self.provider_name,
                    model=self.model_name,
                    raw_response=(response.text or "").strip(),
                    latency_seconds=latency,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    metadata={
                        "max_output_tokens": max_new_tokens,
                        "sampling_parameters_sent": False,
                        "thinking_configuration_sent": False,
                        "attempts": attempt + 1,
                        "timeout_seconds": self.timeout_seconds,
                        **termination,
                    },
                )
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable(exc) or attempt >= self.max_retries:
                    raise
                time.sleep(min(2 ** attempt, 4))

        raise RuntimeError(f"Gemini request failed: {last_exc}")
