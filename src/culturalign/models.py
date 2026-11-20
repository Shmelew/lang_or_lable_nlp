"""Hugging Face model wrapper: label log-probabilities and generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOMOGLYPHS = {"A": "\u0410", "B": "\u0412", "C": "\u0421", "E": "\u0415", "H": "\u041d"}


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    revision: str | None = None
    load_in_4bit: bool = True


def _merge_system(messages: list[dict]) -> list[dict]:
    """Move the system message into the user turn."""
    if messages and messages[0]["role"] == "system":
        sys_msg, rest = messages[0]["content"], messages[1:]
        rest = [dict(m) for m in rest]
        rest[0]["content"] = sys_msg + "\n\n" + rest[0]["content"]
        return rest
    return messages


class _HFModel:
    def __init__(self, spec: ModelSpec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.spec = spec
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        quant = None
        if spec.load_in_4bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, revision=spec.revision, quantization_config=quant,
            device_map="auto", torch_dtype=torch.float16)
        self.model.eval()

    def render(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return self.tokenizer.apply_chat_template(_merge_system(messages), tokenize=False,
                                                      add_generation_prompt=True)

    def encode(self, texts: list[str]):
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.model.device) for k, v in enc.items()}


class LogprobScorer(_HFModel):
    """Option-label probabilities and text generation."""

    def label_token_ids(self, label: str, cyrillic: bool = True) -> list[int]:
        """Token ids of a label."""
        ids = set()
        forms = [label] + ([HOMOGLYPHS[label]] if cyrillic and label in HOMOGLYPHS else [])
        for variant in [f for form in forms for f in (form, " " + form)]:
            toks = self.tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        if not ids or (cyrillic and not self.label_token_ids(label, cyrillic=False)):
            raise ValueError(f"label {label!r} is not a single token for {self.spec.hf_id}")
        return sorted(ids)

    def score(self, batch: list[list[dict]], labels: list[list[str]]) -> list[tuple]:
        """Label probabilities, label mass and top-5 next tokens per prompt."""
        texts = [self.render(m) for m in batch]
        enc = self.encode(texts)
        with self.torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
        probs = self.torch.softmax(logits, dim=-1).cpu().numpy()
        out = []
        for row, labs in zip(probs, labels):
            p = np.array([row[self.label_token_ids(l)].sum() for l in labs])
            p_lat = np.array([row[self.label_token_ids(l, cyrillic=False)].sum() for l in labs])
            mass = float(p.sum())
            top = [(self.tokenizer.decode([int(i)]), round(float(row[i]), 4)) for i in np.argsort(row)[::-1][:5]]
            out.append((p / mass if mass > 0 else np.full(len(labs), 1 / len(labs)), mass, top,
                        (p_lat / p_lat.sum()).tolist() if p_lat.sum() > 0 else None, float(p_lat.sum())))
        return out


    def generate(self, messages: list[dict], n: int = 1, temperature: float = 1.0,
                 max_new_tokens: int = 8, seed: int = 0) -> list[str]:
        self.torch.manual_seed(seed)
        enc = self.encode([self.render(messages)])
        with self.torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, temperature=temperature,
                                      top_p=1.0, max_new_tokens=max_new_tokens,
                                      num_return_sequences=n,
                                      pad_token_id=self.tokenizer.pad_token_id)
        start = enc["input_ids"].shape[1]
        return [self.tokenizer.decode(o[start:], skip_special_tokens=True) for o in out]


Sampler = LogprobScorer
