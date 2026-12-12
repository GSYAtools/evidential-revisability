"""OpenAI provider for the Evidential Revisability experiment."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import openai
from openai import OpenAI

from .base import GenerationResult, ModelProvider


class OpenAIProvider(ModelProvider):
    provider_name = "openai"

    def __init__(
        self,
        model_name: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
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
        self.client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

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
                    "evidence_affected": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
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

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1500,
    ) -> GenerationResult:
        schema = self._schema_for_prompt(user_prompt)
        request: dict[str, Any] = {
            "model": self.model_name,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": max_new_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "evidential_revisability_output",
                    "schema": schema,
                    "strict": True,
                }
            },
        }

        last_exc: Exception | None = None
        started = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.responses.create(**request)
                latency = time.perf_counter() - started
                usage = getattr(response, "usage", None)
                input_tokens = getattr(usage, "input_tokens", None) if usage else None
                output_tokens = getattr(usage, "output_tokens", None) if usage else None
                return GenerationResult(
                    provider=self.provider_name,
                    model=self.model_name,
                    raw_response=response.output_text.strip(),
                    latency_seconds=latency,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    metadata={
                        "max_output_tokens": max_new_tokens,
                        "sampling_parameters_sent": False,
                        "attempts": attempt + 1,
                        "timeout_seconds": self.timeout_seconds,
                    },
                )
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                time.sleep(min(2 ** attempt, 4))
            except (openai.AuthenticationError, openai.BadRequestError):
                raise
            except openai.APIError:
                raise

        raise RuntimeError(f"OpenAI request failed: {last_exc}")
