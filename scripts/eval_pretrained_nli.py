"""
Zero-shot evaluation of pretrained multilingual NLI models (#78).
Logs directly to the shared 'contradictory-my-dear-watson' MLflow experiment using repo helpers.

Usage:
    python scripts/eval_pretrained_nli.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, log_loss
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from helpers.metrics import compute_all_metrics
from helpers.mlflow import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    log_common_context,
    log_metrics,
    setup_mlflow,
)

CANONICAL_LABELS = ["entailment", "neutral", "contradiction"]

CANDIDATE_MODELS = [
    "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "joeddav/xlm-roberta-large-xnli",
]


def load_validation_data(val_path: Path, max_samples: int | None = None) -> pd.DataFrame:
    if not val_path.exists():
        raise FileNotFoundError(
            f"Validation file not found at {val_path}. Run `dvc pull -r origin` first."
        )
    df = pd.read_csv(val_path)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    return df


def build_label_permutation(id2label: dict[int, str]) -> list[int]:
    normalized = {int(idx): str(name).strip().lower() for idx, name in id2label.items()}
    perm = []
    for target_name in CANONICAL_LABELS:
        matched_idx = next(
            (idx for idx, name in normalized.items() if target_name in name),
            None,
        )
        if matched_idx is None:
            raise ValueError(f"Could not map '{target_name}' from model id2label: {id2label}")
        perm.append(matched_idx)
    return perm


@torch.inference_mode()
def predict_nli(
    model_name: str,
    df: pd.DataFrame,
    batch_size: int = 32,
    max_length: int = 128,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    perm = build_label_permutation(model.config.id2label)

    premises = df["premise"].astype(str).tolist()
    hypotheses = df["hypothesis"].astype(str).tolist()

    all_probs = []
    start_time = time.perf_counter()

    for i in tqdm(range(0, len(df), batch_size), desc=model_name):
        batch_premises = premises[i : i + batch_size]
        batch_hypotheses = hypotheses[i : i + batch_size]

        encoded = tokenizer(
            batch_premises,
            batch_hypotheses,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        aligned_probs = probs[:, perm]
        all_probs.append(aligned_probs)

    elapsed_sec = time.perf_counter() - start_time
    latency_ms = (elapsed_sec / len(df)) * 1000.0
    return np.vstack(all_probs), latency_ms


def evaluate_and_log(
    model_name: str,
    df: pd.DataFrame,
    batch_size: int,
    max_length: int,
    device: str,
    output_dir: Path,
) -> dict[str, float | str | None]:
    y_true = df["label"].astype(int).to_numpy()
    probs, latency_ms = predict_nli(
        model_name=model_name,
        df=df,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    y_pred = np.argmax(probs, axis=1)

    team_metrics = compute_all_metrics(df, y_pred, label_column="label")
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    en_acc = team_metrics["per_language"].get("en", {}).get("accuracy")
    non_en_accs = [
        m["accuracy"] for lang, m in team_metrics["per_language"].items() if lang != "en"
    ]
    non_en_acc = float(np.mean(non_en_accs)) if non_en_accs else None

    safe_name = model_name.replace("/", "__")
    report_txt = classification_report(
        y_true, y_pred, target_names=CANONICAL_LABELS, digits=4, zero_division=0
    )
    report_path = output_dir / f"report_{safe_name}.txt"
    report_path.write_text(report_txt, encoding="utf-8")

    with mlflow.start_run(run_name=f"issue78_{safe_name}"):
        mlflow.set_tag("stage", "issue_78_evaluation")
        mlflow.set_tag("issue", "78")
        mlflow.set_tag("model_family", "Multilingual-NLI")
        log_common_context()

        mlflow.log_params(
            {
                "task": "issue_78_pretrained_multilingual_nli",
                "model_name": model_name,
                "batch_size": batch_size,
                "max_length": max_length,
                "num_samples": len(df),
                "device": device,
            }
        )

        log_metrics(team_metrics)
        extra_metrics = {
            "log_loss": loss,
            "latency_ms_per_sample": latency_ms,
        }
        if en_acc is not None:
            extra_metrics["accuracy_en"] = float(en_acc)
        if non_en_acc is not None:
            extra_metrics["accuracy_non_en_macro"] = non_en_acc
        mlflow.log_metrics(extra_metrics)
        mlflow.log_artifact(str(report_path), artifact_path="reports")

    return {
        "model": model_name,
        "accuracy": round(team_metrics["accuracy"], 4),
        "f1_macro": round(team_metrics["f1_macro"], 4),
        "acc_en": round(en_acc, 4) if en_acc is not None else None,
        "acc_non_en": round(non_en_acc, 4) if non_en_acc is not None else None,
        "log_loss": round(loss, 4),
        "latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained multilingual NLI models (#78).")
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val_split.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/issue_78"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--models", nargs="+", default=CANDIDATE_MODELS)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running evaluation on device: {device}")

    setup_mlflow(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        require_credentials=args.tracking_uri.startswith("http"),
    )

    df = load_validation_data(args.val_path, max_samples=args.max_samples)
    print(f"Loaded {len(df)} validation samples from {args.val_path}")

    summary_rows = []
    for model_name in args.models:
        print(f"\n--- Evaluating: {model_name} ---")
        res = evaluate_and_log(
            model_name=model_name,
            df=df,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=device,
            output_dir=args.output_dir,
        )
        summary_rows.append(res)
        print(res)

    summary_df = pd.DataFrame(summary_rows).sort_values(by="f1_macro", ascending=False)
    summary_path = args.output_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n=== Summary saved to {summary_path} ===")
    print(summary_df.to_markdown(index=False))


if __name__ == "__main__":
    main()