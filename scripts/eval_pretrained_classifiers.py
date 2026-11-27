"""
Evaluate pretrained zero-shot text-classification models (GLiClass v3/v4 & alternatives) on NLI (#81).
Logs directly to the shared 'contradictory-my-dear-watson' MLflow experiment using repo helpers.

Usage:
    python scripts/eval_pretrained_classifiers.py --max-samples 300
    python scripts/eval_pretrained_classifiers.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Додаємо корінь репо в sys.path, щоб імпортувати helpers/* при запуску як скрипт
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from tqdm import tqdm
from transformers import AutoTokenizer

from helpers.metrics import compute_all_metrics
from helpers.mlflow import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    log_common_context,
    log_metrics,
    setup_mlflow,
)

CANONICAL_LABELS = ["entailment", "neutral", "contradiction"]

# Описові NLI-лейбли у стилі Hugging Face NLI-прикладів для GLiClass v3/v4
DESCRIPTIVE_LABELS = [
    "entailment: the hypothesis is definitely true given the premise",
    "neutral: the hypothesis might be true or false given the premise",
    "contradiction: the hypothesis is definitely false given the premise",
]
DESC_TO_ID = {desc.lower(): idx for idx, desc in enumerate(DESCRIPTIVE_LABELS)}

NLI_PROMPT = (
    "Determine the Natural Language Inference (NLI) relationship between the Premise and Hypothesis. "
    "Choose entailment if the hypothesis follows from the premise, contradiction if it conflicts, "
    "or neutral if there is not enough information."
)


def load_validation_data(val_path: Path, max_samples: int | None = None) -> pd.DataFrame:
    if not val_path.exists():
        raise FileNotFoundError(f"Validation split not found: {val_path}")
    df = pd.read_csv(val_path)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    return df


def format_pair_texts(df: pd.DataFrame) -> list[str]:
    return [
        f"Premise: {p}\nHypothesis: {h}"
        for p, h in zip(df["premise"].astype(str), df["hypothesis"].astype(str))
    ]


def predict_gliclass_3way(
    model_name: str,
    texts: list[str],
    use_prompt: bool = False,
    batch_size: int = 16,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """3-класова NLI-класифікація для GLiClass v3 та v4 (з prompt для v4)."""
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = GLiClassModel.from_pretrained(model_name)
    clf = ZeroShotClassificationPipeline(
        model,
        tokenizer,
        classification_type="single-label",
        device=device,
    )

    all_probs = []
    start_time = time.perf_counter()

    for i in tqdm(range(0, len(texts), batch_size), desc=model_name):
        batch = texts[i : i + batch_size]
        kwargs = {"threshold": 0.0}
        if use_prompt:
            kwargs["prompt"] = NLI_PROMPT

        try:
            results = clf(batch, DESCRIPTIVE_LABELS, **kwargs)
        except TypeError:
            # Fallback, якщо версія пакету gliclass не підтримує аргумент prompt
            results = clf(batch, DESCRIPTIVE_LABELS, threshold=0.0)

        for item_preds in results:
            probs = np.full(3, 1e-6, dtype=np.float64)
            for pred in item_preds:
                lbl = pred["label"].lower()
                if lbl in DESC_TO_ID:
                    probs[DESC_TO_ID[lbl]] = float(pred["score"])
                else:
                    for idx, key in enumerate(CANONICAL_LABELS):
                        if key in lbl:
                            probs[idx] = float(pred["score"])
            probs /= probs.sum()
            all_probs.append(probs)

    latency_ms = ((time.perf_counter() - start_time) / len(texts)) * 1000.0
    return np.vstack(all_probs), latency_ms


def predict_gliclass_pairwise_nli(
    model_name: str,
    df: pd.DataFrame,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """
    Офіційний приклад NLI зі сторінки GLiClass v3/v4 на Hugging Face:
    text = premise, labels = [hypothesis] -> оцінка entailment.
    Оскільки один прогін дає лише ймовірність entailment p_ent,
    решту ймовірності (1 - p_ent) ділимо між neutral та contradiction для порівняння,
    а в метрики додатково пишемо binary_entailment_accuracy.
    """
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = GLiClassModel.from_pretrained(model_name)
    clf = ZeroShotClassificationPipeline(
        model,
        tokenizer,
        classification_type="multi-label",
        device=device,
    )

    premises = df["premise"].astype(str).tolist()
    hypotheses = df["hypothesis"].astype(str).tolist()

    all_probs = []
    start_time = time.perf_counter()

    for premise, hypothesis in tqdm(
        zip(premises, hypotheses), total=len(df), desc=f"{model_name} [pairwise]"
    ):
        res = clf(premise, [hypothesis], threshold=0.0)[0]
        p_ent = float(res[0]["score"]) if res else 0.5
        p_ent = float(np.clip(p_ent, 1e-6, 1.0 - 1e-6))
        rem = (1.0 - p_ent) / 2.0
        all_probs.append([p_ent, rem, rem])

    latency_ms = ((time.perf_counter() - start_time) / len(df)) * 1000.0
    return np.array(all_probs, dtype=np.float64), latency_ms


def run_single_evaluation(
    model_name: str,
    mode: str,
    df: pd.DataFrame,
    texts: list[str],
    batch_size: int,
    device: str,
    output_dir: Path,
) -> dict[str, float | str | None]:
    y_true = df["label"].astype(int).to_numpy()

    if mode == "gliclass_v3_3way":
        probs, latency_ms = predict_gliclass_3way(
            model_name, texts, use_prompt=False, batch_size=batch_size, device=device
        )
    elif mode == "gliclass_v4_prompt":
        probs, latency_ms = predict_gliclass_3way(
            model_name, texts, use_prompt=True, batch_size=batch_size, device=device
        )
    elif mode == "gliclass_pairwise":
        probs, latency_ms = predict_gliclass_pairwise_nli(model_name, df, device=device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    y_pred = np.argmax(probs, axis=1)

    # Рахуємо всі стандартні командні метрики через helpers/metrics.py
    team_metrics = compute_all_metrics(df, y_pred, label_column="label")
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    # Окремо рахуємо binary entailment accuracy (0 vs {1, 2}) — важливо для pairwise-режиму GLiClass
    y_true_bin = (y_true == 0).astype(int)
    y_pred_bin = (probs[:, 0] >= 0.5).astype(int)
    bin_ent_acc = float(accuracy_score(y_true_bin, y_pred_bin))
    bin_ent_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

    en_acc = team_metrics["per_language"].get("en", {}).get("accuracy")
    non_en_accs = [
        m["accuracy"] for lang, m in team_metrics["per_language"].items() if lang != "en"
    ]
    non_en_acc = float(np.mean(non_en_accs)) if non_en_accs else None

    safe_name = f"{model_name.replace('/', '__')}__{mode}"
    report_txt = classification_report(
        y_true, y_pred, target_names=CANONICAL_LABELS, digits=4, zero_division=0
    )
    report_path = output_dir / f"report_{safe_name}.txt"
    report_path.write_text(report_txt, encoding="utf-8")

    with mlflow.start_run(run_name=f"issue81_{safe_name}"):
        mlflow.set_tag("stage", "issue_81_evaluation")
        mlflow.set_tag("issue", "81")
        mlflow.set_tag("model_family", "GLiClass")
        log_common_context()

        mlflow.log_params(
            {
                "task": "issue_81_pretrained_text_classification",
                "model_name": model_name,
                "inference_mode": mode,
                "batch_size": batch_size,
                "num_samples": len(df),
            }
        )

        # Логуємо стандартний словник метрик проєкту + додаткові метрики калібрування/швидкості
        log_metrics(team_metrics)
        extra_metrics = {
            "log_loss": loss,
            "latency_ms_per_sample": latency_ms,
            "binary_entailment_accuracy": bin_ent_acc,
            "binary_entailment_f1": bin_ent_f1,
        }
        if en_acc is not None:
            extra_metrics["accuracy_en"] = float(en_acc)
        if non_en_acc is not None:
            extra_metrics["accuracy_non_en_macro"] = non_en_acc
        mlflow.log_metrics(extra_metrics)
        mlflow.log_artifact(str(report_path), artifact_path="reports")

    return {
        "model": model_name,
        "mode": mode,
        "accuracy": round(team_metrics["accuracy"], 4),
        "f1_macro": round(team_metrics["f1_macro"], 4),
        "bin_ent_acc": round(bin_ent_acc, 4),
        "acc_en": round(en_acc, 4) if en_acc is not None else None,
        "acc_non_en": round(non_en_acc, 4) if non_en_acc is not None else None,
        "log_loss": round(loss, 4),
        "latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GLiClass v3/v4 models on NLI (#81).")
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val_split.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/issue_81_v3_v4"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")

    setup_mlflow(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        require_credentials=args.tracking_uri.startswith("http"),
    )

    df = load_validation_data(args.val_path, max_samples=args.max_samples)
    texts = format_pair_texts(df)
    print(f"Loaded {len(df)} samples from {args.val_path}")

    # Кандидати GLiClass v3 та v4 у різних NLI-режимах
    candidates = [
        ("knowledgator/gliclass-base-v3.0", "gliclass_v3_3way"),
        ("knowledgator/gliclass-modern-base-v3.0", "gliclass_v3_3way"),
        ("knowledgator/gliclass-base-v3.0", "gliclass_pairwise"),
        ("knowledgator/gliclass-v4-edge", "gliclass_v4_prompt"),
    ]

    summary_rows = []
    for model_name, mode in candidates:
        print(f"\n--- Evaluating: {model_name} [{mode}] ---")
        try:
            row = run_single_evaluation(
                model_name=model_name,
                mode=mode,
                df=df,
                texts=texts,
                batch_size=args.batch_size,
                device=device,
                output_dir=args.output_dir,
            )
            summary_rows.append(row)
            print(row)
        except Exception as exc:
            print(f"[ERROR] Failed on {model_name} ({mode}): {exc}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(by="f1_macro", ascending=False)
        summary_path = args.output_dir / "summary_v3_v4.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n=== Summary saved to {summary_path} ===")
        print(summary_df.to_markdown(index=False))


if __name__ == "__main__":
    main()