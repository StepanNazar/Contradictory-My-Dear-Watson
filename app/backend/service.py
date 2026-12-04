from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import nltk
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABEL_MAPPING = {
    0: "entailment",
    1: "neutral",
    2: "contradiction",
}
CANONICAL_LABELS = ["entailment", "neutral", "contradiction"]
DEFAULT_BASE_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


def _align_classifier_head(model: AutoModelForSequenceClassification) -> None:
    id2label = getattr(model.config, "id2label", None) or {}
    if not id2label:
        return
    norm = {int(k): str(v).lower() for k, v in id2label.items()}
    try:
        perm = [next(k for k, v in norm.items() if lbl in v) for lbl in CANONICAL_LABELS]
    except StopIteration:
        return
    if perm != [0, 1, 2] and hasattr(model, "classifier"):
        with torch.no_grad():
            model.classifier.weight.copy_(model.classifier.weight[perm])
            if model.classifier.bias is not None:
                model.classifier.bias.copy_(model.classifier.bias[perm])
        model.config.id2label = {i: lbl for i, lbl in enumerate(CANONICAL_LABELS)}
        model.config.label2id = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)}


class PredictionService:
    def __init__(self, model_dir: str | Path = "models/current") -> None:
        self.model_dir = Path(model_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: AutoModelForSequenceClassification | None = None
        self.tokenizer: AutoTokenizer | None = None
        self.temperature: float = 1.0
        self.metadata: dict[str, Any] = {}
        self.load_error: str | None = None

        try:
            nltk.data.find("tokenizers/punkt")
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)

        self.reload()

    def reload(self) -> None:
        try:
            if not self.model_dir.exists():
                raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

            files = list(self.model_dir.rglob("*"))
            adapter_cfg_path = next((f for f in files if f.name == "adapter_config.json"), None)
            config_path = next((f for f in files if f.name == "config.json"), None)

            if adapter_cfg_path is None and config_path is None:
                raise FileNotFoundError(
                    f"No adapter_config.json or config.json found in {self.model_dir}"
                )

            # Metadata & calibration temperature
            metadata_path = self.model_dir / "metadata.json"
            if metadata_path.exists():
                self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            else:
                self.metadata = {"serving_type": "lora_mdeberta_nli"}

            cal_path = next((f for f in files if f.name == "calibration.json"), None)
            cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path else {}
            self.temperature = float(
                cal_data.get("optimal_temperature")
                or self.metadata.get("optimal_temperature")
                or self.metadata.get("temperature")
                or 1.0
            )
            self.metadata["optimal_temperature"] = self.temperature

            if adapter_cfg_path is not None:
                hf_dir = adapter_cfg_path.parent
                peft_cfg = PeftConfig.from_pretrained(hf_dir)
                base_name = peft_cfg.base_model_name_or_path or DEFAULT_BASE_MODEL
                base_model = AutoModelForSequenceClassification.from_pretrained(
                    base_name, num_labels=3
                )
                _align_classifier_head(base_model)
                peft_model = PeftModel.from_pretrained(base_model, hf_dir)
                self.model = peft_model.merge_and_unload()
                tok_source = hf_dir if (hf_dir / "tokenizer_config.json").exists() else base_name
                self.tokenizer = AutoTokenizer.from_pretrained(tok_source)
            else:
                hf_dir = config_path.parent
                self.model = AutoModelForSequenceClassification.from_pretrained(hf_dir)
                _align_classifier_head(self.model)
                self.tokenizer = AutoTokenizer.from_pretrained(hf_dir)

            self.model.to(self.device).eval()
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.tokenizer = None
            self.metadata = {}
            self.load_error = str(exc)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def model_info(self) -> dict[str, Any]:
        if not self.is_ready:
            return {"loaded": False, "error": self.load_error}
        return {
            "loaded": True,
            "model_dir": str(self.model_dir),
            "device": self.device,
            "temperature": self.temperature,
            "metadata": self.metadata,
            "labels": LABEL_MAPPING,
        }

    @torch.inference_mode()
    def _predict_batch(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[list[float]]:
        assert self.model is not None and self.tokenizer is not None
        all_probs: list[list[float]] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs = torch.softmax(logits / self.temperature, dim=-1).cpu().tolist()
            all_probs.extend(probs)
        return all_probs

    def predict(self, premise: str, hypothesis: str, language: str | None = None) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        raw_probabilities = self._predict_batch([(premise, hypothesis)], batch_size=1)[0]
        prediction = int(max(range(len(raw_probabilities)), key=lambda idx: raw_probabilities[idx]))
        probabilities = {
            LABEL_MAPPING[i]: float(raw_probabilities[i])
            for i in range(len(LABEL_MAPPING))
        }

        return {
            "label": prediction,
            "label_name": LABEL_MAPPING[prediction],
            "probabilities": probabilities,
        }

    def detect_contradictions(self, text: str, language: str) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        sentences = nltk.sent_tokenize(text)
        if len(sentences) < 2:
            return {"contradictions": [], "total_pairs_checked": 0}

        directed_pairs: list[tuple[str, str]] = []
        for s1, s2 in itertools.combinations(sentences, 2):
            directed_pairs.append((s1, s2))
            directed_pairs.append((s2, s1))

        batch_probs = self._predict_batch(directed_pairs, batch_size=16)
        results = [
            {
                "premise": p,
                "hypothesis": h,
                "probability": float(probs[2]),
            }
            for (p, h), probs in zip(directed_pairs, batch_probs)
            if probs[2] > 0.5
        ]
        results.sort(key=lambda x: x["probability"], reverse=True)

        return {
            "contradictions": results,
            "total_pairs_checked": len(directed_pairs),
        }