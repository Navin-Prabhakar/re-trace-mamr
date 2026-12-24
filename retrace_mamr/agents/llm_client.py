"""LLM Client abstraction supporting local HuggingFace models (Qwen2.5-3B on PARAM Rudra),
OpenAI-compatible APIs, and Mock engines for local debugging.
"""

from typing import List, Dict, Any, Optional, Tuple
import os
import sys
import time
import json
import logging

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified client for multi-agent reasoning with HPC GPU support."""

    def __init__(
        self,
        backend: str = "mock",
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: str = "cpu",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        torch_dtype: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        allow_mock_fallback: bool = False,
    ):
        self.backend = backend.lower()
        self.model_name = model_name
        self.device = device.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_dir = cache_dir or os.getenv("HF_HOME") or os.getenv("TRANSFORMERS_CACHE")
        self.local_files_only = local_files_only
        self.torch_dtype = torch_dtype
        self.api_base = api_base or os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")
        self.allow_mock_fallback = allow_mock_fallback
        self.actual_backend = self.backend
        self.actual_device = self.device

        self._hf_pipeline = None
        self._hf_tokenizer = None
        self._hf_model = None
        self._mock_responses: Dict[str, List[str]] = {}
        self.last_metadata: Dict[str, Any] = {}

        if self.backend == "huggingface":
            self._init_huggingface()

    @staticmethod
    def get_device_info() -> Dict[str, Any]:
        """Inspects and returns hardware execution environment info."""
        info: Dict[str, Any] = {
            "platform": sys.platform,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
        }
        try:
            import torch
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["device_count"] = torch.cuda.device_count()
                info["cuda_version"] = torch.version.cuda
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    info["devices"].append({
                        "id": i,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                        "major": props.major,
                        "minor": props.minor,
                        "bf16_supported": torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else (props.major >= 8),
                    })
        except Exception as e:
            info["error"] = str(e)
        return info

    def _resolve_device_and_dtype(self):
        """Resolves optimal device and tensor precision (e.g. bfloat16 for A100)."""
        import torch

        # Device resolution
        target_device = self.device
        if target_device in ("cuda", "gpu", "auto"):
            if torch.cuda.is_available():
                resolved_device = "cuda"
            else:
                logger.warning("CUDA requested but not available. Falling back to CPU.")
                resolved_device = "cpu"
        else:
            resolved_device = "cpu"

        # Dtype resolution
        if self.torch_dtype:
            dt_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            resolved_dtype = dt_map.get(self.torch_dtype, torch.float32)
        elif resolved_device == "cuda":
            # NVIDIA A100 has native hardware bfloat16 tensor cores
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                resolved_dtype = torch.bfloat16
            else:
                resolved_dtype = torch.float16
        else:
            resolved_dtype = torch.float32

        return resolved_device, resolved_dtype

    def _init_huggingface(self):
        """Initializes Hugging Face model and tokenizer for local or HPC cluster inference."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

            resolved_device, resolved_dtype = self._resolve_device_and_dtype()
            logger.info(
                "Initializing Hugging Face model '%s' (device=%s, dtype=%s, cache_dir=%s)",
                self.model_name, resolved_device, resolved_dtype, self.cache_dir
            )

            t0 = time.time()
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                trust_remote_code=True,
            )

            # Ensure pad token exists
            if self._hf_tokenizer.pad_token is None:
                self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

            device_map = "auto" if resolved_device == "cuda" else None

            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=resolved_dtype,
                device_map=device_map,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                trust_remote_code=True,
            )

            self._hf_pipeline = pipeline(
                "text-generation",
                model=self._hf_model,
                tokenizer=self._hf_tokenizer,
            )
            self.actual_backend = "huggingface"
            self.actual_device = resolved_device

            load_time = time.time() - t0
            logger.info("Successfully loaded '%s' in %.2f seconds.", self.model_name, load_time)

        except Exception as e:
            if not self.allow_mock_fallback:
                raise RuntimeError(
                    f"Failed to initialize Hugging Face model '{self.model_name}' "
                    f"(allow_mock_fallback=False): {e}"
                ) from e
            logger.warning(
                "Could not initialize HF model %s (%s). Falling back to mock backend.",
                self.model_name, e
            )
            self.backend = "mock"
            self.actual_backend = "mock_fallback"
            self.actual_device = "cpu"

    def register_mock_response(self, prompt_substring: str, response: str):
        """Registers a predefined response for testing."""
        if prompt_substring not in self._mock_responses:
            self._mock_responses[prompt_substring] = []
        self._mock_responses[prompt_substring].append(response)

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens_override: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generates completion and returns (response_text, metadata_dict)."""
        history = history or []
        t0 = time.time()
        tokens_generated = 0
        effective_max_tokens = (
            max(1, min(self.max_tokens, int(max_new_tokens_override)))
            if max_new_tokens_override is not None
            else self.max_tokens
        )

        if self.backend == "mock":
            combined = f"{system_prompt}\n{user_prompt}\n" + "\n".join(
                f"{m.get('role')}: {m.get('content')}" for m in history
            )
            response_text = None
            for key, responses in self._mock_responses.items():
                if key in combined and responses:
                    response_text = responses.pop(0)
                    break

            if response_text is None:
                # Default heuristic mock behavior
                if "[FINISH]" in system_prompt or "meta-think" in system_prompt.lower():
                    if len(history) >= 4:
                        response_text = "The solution is complete and verified. [FINISH]"
                    else:
                        response_text = f"Step {len(history)//2 + 1}: Let's break down the calculations step by step."
                else:
                    response_text = "Proceeding with calculations: \\boxed{0}"

            tokens_generated = max(1, int(len(response_text.split()) * 1.3))
            latency = time.time() - t0
            meta = {
                "backend": "mock",
                "model_name": self.model_name,
                "latency_s": round(latency, 4),
                "tokens_generated": tokens_generated,
            }
            self.last_metadata = meta
            return response_text, meta

        elif self.backend == "api":
            try:
                import urllib.request

                messages = [{"role": "system", "content": system_prompt}]
                messages.extend(history)
                messages.append({"role": "user", "content": user_prompt})

                req_data = json.dumps({
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }).encode("utf-8")

                req = urllib.request.Request(
                    f"{self.api_base}/chat/completions",
                    data=req_data,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {})
                    tokens_generated = usage.get("completion_tokens", max(1, int(len(text.split()) * 1.3)))
                    latency = time.time() - t0
                    meta = {
                        "backend": "api",
                        "model_name": self.model_name,
                        "latency_s": round(latency, 4),
                        "tokens_generated": tokens_generated,
                    }
                    self.last_metadata = meta
                    return text, meta
            except Exception as e:
                logger.error("API generation failed: %s", e)
                return "Error generating response.", {"error": str(e)}

        elif self.backend == "huggingface":
            try:
                import torch

                messages = [{"role": "system", "content": system_prompt}]
                messages.extend(history)
                messages.append({"role": "user", "content": user_prompt})

                prompt_text = self._hf_tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                input_length = len(self._hf_tokenizer.encode(prompt_text, add_special_tokens=False))

                outputs = self._hf_pipeline(
                    prompt_text,
                    max_new_tokens=effective_max_tokens,
                    temperature=self.temperature,
                    do_sample=self.temperature > 0,
                    pad_token_id=self._hf_tokenizer.pad_token_id,
                )
                full_out = outputs[0]["generated_text"]
                response_text = full_out[len(prompt_text):].strip()

                # Calculate token count
                if self._hf_tokenizer:
                    tokens_generated = len(self._hf_tokenizer.encode(response_text, add_special_tokens=False))
                else:
                    tokens_generated = max(1, int(len(response_text.split()) * 1.3))

                stop_reason = "length" if tokens_generated >= effective_max_tokens else "stop"
                latency = time.time() - t0
                meta = {
                    "backend": "huggingface",
                    "actual_backend": self.actual_backend,
                    "actual_device": self.actual_device,
                    "model_name": self.model_name,
                    "input_length": input_length,
                    "max_new_tokens": effective_max_tokens,
                    "stop_reason": stop_reason,
                    "latency_s": round(latency, 4),
                    "tokens_generated": tokens_generated,
                }
                self.last_metadata = meta
                return response_text, meta

            except Exception as e:
                # Catch CUDA Out of Memory specifically
                if "CUDA out of memory" in str(e) or "OutOfMemoryError" in type(e).__name__:
                    logger.error("CUDA Out of Memory during inference! Clearing cache.")
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    return "Error: CUDA Out of Memory.", {"error": "CUDA OOM", "latency_s": time.time() - t0}
                logger.error("Hugging Face generation error: %s", e)
                return f"Error: {e}", {"error": str(e), "latency_s": time.time() - t0}

        return "", {"error": "Unknown backend"}

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens_override: Optional[int] = None,
    ) -> str:
        """Generates completion text (backward-compatible signature)."""
        text, _ = self.generate_with_metadata(
            system_prompt,
            user_prompt,
            history,
            max_new_tokens_override=max_new_tokens_override,
        )
        return text
