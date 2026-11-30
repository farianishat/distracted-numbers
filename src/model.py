"""Model loading and deterministic CPU inference wrapper for Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def build_prompt_messages(
    question: str,
    instruction: str,
    system_message: str,
    extra_instruction: str | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages for a single math problem."""
    user_parts = [instruction]
    if extra_instruction:
        user_parts.append(extra_instruction)
    user_parts.append(question)
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


class LocalLLMRunner:
    """Wrapper around HuggingFace causal LM for greedy CPU generation."""

    def __init__(self, config: dict[str, Any]) -> None:
        model_cfg = config["model"]
        self.model_name: str = model_cfg["name"]
        self.device: str = model_cfg.get("device", "cpu")
        self.max_new_tokens: int = int(model_cfg["max_new_tokens"])
        self.do_sample: bool = bool(model_cfg.get("do_sample", False))
        self.batch_size: int = int(model_cfg.get("batch_size", 1))

        num_threads = model_cfg.get("num_threads")
        if num_threads is not None:
            torch.set_num_threads(int(num_threads))

        dtype_name = str(model_cfg.get("dtype", "float32"))
        if dtype_name not in DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype_name}'. Expected one of {list(DTYPE_MAP)}")
        self.dtype = DTYPE_MAP[dtype_name]

        local_only = bool(model_cfg.get("local_files_only", False))
        self.tokenizer = self._load_tokenizer(local_only)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = self._load_model(local_only)
        self.model.eval()

    def _load_tokenizer(self, local_only: bool) -> Any:
        try:
            return AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only)
        except OSError:
            if local_only:
                raise
            return AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)

    def _load_model(self, local_only: bool) -> Any:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                local_files_only=local_only,
            )
        except OSError:
            if local_only:
                raise
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                local_files_only=True,
            )
        return model.to(self.device)

    def _format_prompt(
        self,
        question: str,
        instruction: str,
        system_message: str,
        extra_instruction: str | None = None,
    ) -> str:
        messages = build_prompt_messages(
            question=question,
            instruction=instruction,
            system_message=system_message,
            extra_instruction=extra_instruction,
        )
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _count_output_tokens(self, generated_ids: torch.Tensor) -> int:
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None:
            eos_positions = (generated_ids == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                return int(eos_positions[0].item()) + 1
        return int(generated_ids.shape[0])

    def generate(
        self,
        question: str,
        instruction: str,
        system_message: str,
        extra_instruction: str | None = None,
    ) -> dict[str, Any]:
        """Run greedy decoding for a single question."""
        return self.generate_batch(
            questions=[question],
            instruction=instruction,
            system_message=system_message,
            extra_instruction=extra_instruction,
        )[0]

    def generate_batch(
        self,
        questions: list[str],
        instruction: str,
        system_message: str,
        extra_instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run greedy decoding for a batch of questions and return outputs and token stats."""
        if not questions:
            return []

        prompt_texts = [
            self._format_prompt(
                question=q,
                instruction=instruction,
                system_message=system_message,
                extra_instruction=extra_instruction,
            )
            for q in questions
        ]
        inputs = self.tokenizer(prompt_texts, return_tensors="pt", padding=True).to(self.device)
        padded_prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if not self.do_sample:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        batch_latency = time.perf_counter() - t0
        per_item_latency = round(batch_latency / len(questions), 4)

        results: list[dict[str, Any]] = []
        for idx, prompt_text in enumerate(prompt_texts):
            generated_ids = outputs[idx][padded_prompt_len:]
            prompt_tokens = int(inputs["attention_mask"][idx].sum().item())
            output_tokens = self._count_output_tokens(generated_ids)
            raw_output = self.tokenizer.decode(
                generated_ids[:output_tokens], skip_special_tokens=True
            )
            results.append(
                {
                    "prompt_text": prompt_text,
                    "raw_output": raw_output,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "latency_sec": per_item_latency,
                }
            )
        return results
