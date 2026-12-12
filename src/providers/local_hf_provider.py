"""Local Hugging Face provider with frozen 4-bit NF4 inference settings."""
from __future__ import annotations
import gc
import time
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from .base import GenerationResult, ModelProvider

class LocalHFProvider(ModelProvider):
    provider_name = "local_hf"

    def __init__(self, model_name: str, *, quantization: str = "nf4-4bit",
                 enable_thinking: bool | None = None,
                 trust_remote_code: bool = False,
                 attn_implementation: str | None = None) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; an NVIDIA GPU is required.")
        self.model_name = model_name
        self.quantization = quantization
        self.enable_thinking = enable_thinking
        self.trust_remote_code = trust_remote_code
        self.attn_implementation = attn_implementation
        self.tokenizer = None
        self.model = None
        self.compute_dtype = None
        self._load()

    def _load(self) -> None:
        if self.quantization != "nf4-4bit":
            raise ValueError("Frozen local configuration is nf4-4bit.")
        self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.compute_dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code
        )
        kwargs: dict[str, Any] = {
            "quantization_config": quant_config,
            "device_map": "auto",
            "dtype": self.compute_dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        self.model.eval()
        cfg = self.model.generation_config
        cfg.do_sample = False
        cfg.temperature = None
        cfg.top_p = None
        cfg.top_k = None

    def _apply_chat_template(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded.")
        if not getattr(self.tokenizer, "chat_template", None):
            raise RuntimeError(f"{self.model_name} tokenizer has no chat template.")
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        try:
            encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            if "enable_thinking" not in kwargs:
                raise
            kwargs.pop("enable_thinking")
            encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
        if "input_ids" not in encoded:
            raise RuntimeError("Chat template did not return input_ids.")
        if "attention_mask" not in encoded:
            encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
        return encoded

    def generate(self, *, system_prompt: str, user_prompt: str,
                 max_new_tokens: int = 512) -> GenerationResult:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Provider is closed or model failed to load.")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        encoded = self._apply_chat_template(messages)
        try:
            device = self.model.get_input_embeddings().weight.device
        except Exception:
            device = next(self.model.parameters()).device
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        input_tokens = int(input_ids.shape[-1])
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        latency = time.perf_counter() - started
        generated = output[0, input_tokens:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        metadata = {
            "quantization": self.quantization,
            "quantization_type": "nf4",
            "double_quantization": True,
            "compute_dtype": str(self.compute_dtype).replace("torch.", ""),
            "do_sample": False,
            "decoding": "greedy",
            "enable_thinking": self.enable_thinking,
            "max_new_tokens": max_new_tokens,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
        }
        return GenerationResult(
            provider=self.provider_name,
            model=self.model_name,
            raw_response=raw,
            latency_seconds=latency,
            input_tokens=input_tokens,
            output_tokens=int(generated.shape[-1]),
            metadata=metadata,
        )

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
