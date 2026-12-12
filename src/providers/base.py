"""Common provider interface for all evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class GenerationResult:
    provider: str
    model: str
    raw_response: str
    latency_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelProvider(ABC):
    """Minimal interface shared by hosted and local model providers."""

    provider_name: str

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
    ) -> GenerationResult:
        """Generate one model response."""
        raise NotImplementedError

    def close(self) -> None:
        """Release resources held by the provider."""
        return None

    def __enter__(self) -> "ModelProvider":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
