"""
LoRA fine-tuning + Temperature Scaling calibration for Multilingual NLI (#80).
Logs metrics and packaged adapter artifacts to the shared DagsHub MLflow experiment.

Usage:
    python scripts/train_lora_nli.py --max-train-samples 200 --epochs 1   # smoke-test
    python scripts/train_lora_nli.py --epochs 3 --batch-size 16           # full run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from helpers.metrics import compute_all_metrics
from helpers.mlflow import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    log_common_context,
    log_metrics,
    log_model_artifacts,
    setup_mlflow,
)

DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
CANONICAL_LABELS = ["entailment", "neutral", "contradiction"]


class NLIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 128) -> None:
        self.encodings = tokenizer(
            df["premise"].astype(str).tolist(),
            df["hypothesis"].astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(df["label"].astype(int).tolist(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def resolve_lora_target_modules(model_type: str) -> list[str]:
    mtype = model_type.lower()
    if "deberta" in mtype:
        return ["query_proj", "key_proj", "value_proj", "dense"]
    return ["query", "key", "value", "dense"]


def select_torch_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return torch.float32


def align_classifier_head(model) -> None:
    """Гарантує порядок виходів [0: entailment, 1: neutral, 2: contradiction]."""
    id2label = getattr(model.config, "id2label", None)
    if not id2label:
        return
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    perm = []
    for target in CANONICAL_LABELS:
        idx = next((k for k, v in normalized.items() if target in v), None)
        if idx is None:
            return
        perm.append(idx)

    if perm == [0, 1, 2]:
        return

    with torch.no_grad():
        classifier = getattr(model, "classifier", None)
        if classifier is not None and hasattr(classifier, "weight"):
            classifier.weight.copy_(classifier.weight[perm])
            if getattr(classifier, "bias", None) is not None:
                classifier.bias.copy_(classifier.bias[perm])
        elif classifier is not None and hasattr(classifier, "out_proj"):
            classifier.out_proj.weight.copy_(classifier.out_proj.weight[perm])
            if classifier.out_proj.bias is not None:
                classifier.out_proj.bias.copy_(classifier.out_proj.bias[perm])

    model.config.id2label = {i: lbl for i, lbl in enumerate(CANONICAL_LABELS)}
    model.config.label2id = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)}


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Підбирає оптимальну температуру T > 0 для мінімізації NLL на валідації."""
    if not np.isfinite(logits).all():
        raise ValueError("Validation logits contain NaN or Inf; cannot fit temperature scaling.")

    def nll_objective(log_temp: np.ndarray) -> float:
        temp = float(np.exp(log_temp[0]))
        scaled = logits / temp
        scaled -= np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return float(log_loss(y_true, probs, labels=[0, 1, 2]))

    res = minimize(nll_objective, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / temperature
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


@torch.inference_mode()
def collect_logits(model, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        labels = batch.pop("labels").numpy()
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits.float().cpu().numpy()
        all_logits.append(logits)
        all_labels.append(labels)
    return np.vstack(all_logits), np.concatenate(all_labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning & calibration for NLI (#80).")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train_split.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val_split.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/lora_nli"))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = select_torch_dtype(device)
    print(f"Training LoRA on device: {device} ({model_dtype}) | Base model: {args.model_name}")

    setup_mlflow(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        require_credentials=args.tracking_uri.startswith("http"),
    )

    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=42).reset_index(drop=True)
    if args.max_val_samples:
        val_df = val_df.sample(n=min(args.max_val_samples, len(val_df)), random_state=42).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        dtype=model_dtype,
    )
    align_classifier_head(base_model)

    target_modules = resolve_lora_target_modules(base_model.config.model_type)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        modules_to_save=["classifier", "pooler"],
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    train_loader = DataLoader(NLIDataset(train_df, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(NLIDataset(val_df, tokenizer, args.max_length), batch_size=args.batch_size * 2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "adapter"

    with mlflow.start_run(run_name=f"issue80_lora_{args.model_name.replace('/', '__')}"):
        mlflow.set_tag("stage", "issue_80_lora_finetuning")
        mlflow.set_tag("issue", "80")
        mlflow.set_tag("model_family", "LoRA-NLI")
        log_common_context()

        mlflow.log_params(
            {
                "task": "issue_80_lora_finetuning",
                "base_model": args.model_name,
                "dtype": str(model_dtype),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "max_length": args.max_length,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "target_modules": ",".join(target_modules),
                "train_samples": len(train_df),
                "val_samples": len(val_df),
            }
        )

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
                optimizer.zero_grad()
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = criterion(outputs.logits.float(), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss detected at epoch {epoch}: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += loss.item()

            train_loss = running_loss / max(len(train_loader), 1)
            val_logits, y_true = collect_logits(model, val_loader, device)
            uncal_probs = apply_temperature(val_logits, 1.0)
            y_pred = np.argmax(uncal_probs, axis=1)
            epoch_metrics = compute_all_metrics(val_df, y_pred)

            print(
                f"[Epoch {epoch}] train_loss={train_loss:.4f} | "
                f"val_acc={epoch_metrics['accuracy']:.4f} | val_f1={epoch_metrics['f1_macro']:.4f}"
            )
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "epoch_val_accuracy": epoch_metrics["accuracy"],
                    "epoch_val_f1_macro": epoch_metrics["f1_macro"],
                },
                step=epoch,
            )

            if epoch_metrics["f1_macro"] > best_f1:
                best_f1 = epoch_metrics["f1_macro"]
                model.save_pretrained(adapter_dir)
                tokenizer.save_pretrained(adapter_dir)

        # Завантажуємо найкращий чекпоінт і виконуємо Temperature Scaling калібрацію
        reloaded_base = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=3,
            dtype=model_dtype,
        )
        align_classifier_head(reloaded_base)
        best_model = PeftModel.from_pretrained(reloaded_base, adapter_dir).to(device)

        val_logits, y_true = collect_logits(best_model, val_loader, device)
        probs_before = apply_temperature(val_logits, 1.0)
        temperature = fit_temperature_scaling(val_logits, y_true)
        probs_after = apply_temperature(val_logits, temperature)

        y_pred_final = np.argmax(probs_after, axis=1)
        final_metrics = compute_all_metrics(val_df, y_pred_final)

        cal_report = {
            "base_model": args.model_name,
            "temperature": round(temperature, 6),
            "log_loss_before_calibration": round(float(log_loss(y_true, probs_before, labels=[0, 1, 2])), 6),
            "log_loss_after_calibration": round(float(log_loss(y_true, probs_after, labels=[0, 1, 2])), 6),
            "ece_before_calibration": round(compute_ece(probs_before, y_true), 6),
            "ece_after_calibration": round(compute_ece(probs_after, y_true), 6),
        }
        cal_path = args.output_dir / "calibration.json"
        cal_path.write_text(json.dumps(cal_report, indent=2), encoding="utf-8")

        log_metrics(final_metrics)
        mlflow.log_metrics(
            {
                "calibration_temperature": cal_report["temperature"],
                "log_loss_before_calibration": cal_report["log_loss_before_calibration"],
                "log_loss_after_calibration": cal_report["log_loss_after_calibration"],
                "ece_before_calibration": cal_report["ece_before_calibration"],
                "ece_after_calibration": cal_report["ece_after_calibration"],
            }
        )

        # Пакуємо модельний артефакт у форматі репозиторію (log_model_artifacts)
        log_model_artifacts(
            artifacts={
                "adapter": adapter_dir,
                "calibration.json": cal_path,
            },
            metadata={
                "task": "nli_lora_calibrated",
                "base_model": args.model_name,
                "labels": CANONICAL_LABELS,
                "max_length": args.max_length,
                **cal_report,
            },
            artifact_path="model",
        )

        print("\n=== LoRA + Calibration Summary ===")
        print(
            json.dumps(
                {
                    **cal_report,
                    "accuracy": round(final_metrics["accuracy"], 4),
                    "f1_macro": round(final_metrics["f1_macro"], 4),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()