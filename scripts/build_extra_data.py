from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

LABELS = [0, 1, 2]
# Translation artefacts that pd.read_csv would turn into NaN.
EMPTY_TEXTS = {"", "n/a", "na", "nan", "null", "none", "-"}


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def normalize_text(value) -> str:
    return re.sub(r"\W+", " ", str(value).lower()).strip()


def download_source(hf_dataset: str, languages: list[str], subsets: list[str]) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(hf_dataset, repo_type="dataset")
    frames = []
    for language in languages:
        for subset in subsets:
            prefix = f"data/{language}_{subset}-"
            for name in [file for file in files if file.startswith(prefix)]:
                frame = pd.read_parquet(hf_hub_download(hf_dataset, name, repo_type="dataset"))
                frames.append(frame.assign(lang_abv=language, source=subset))
    return pd.concat(frames, ignore_index=True)


def clean(
    extra: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    report = {"input_rows": int(len(extra))}

    extra = extra.dropna(subset=["premise", "hypothesis", "label"])
    for column in ["premise", "hypothesis"]:
        extra = extra[~extra[column].str.strip().str.lower().isin(EMPTY_TEXTS)]
    extra = extra[extra["label"].isin(LABELS)].copy()
    report["after_invalid_removed"] = int(len(extra))

    extra["_premise"] = extra["premise"].map(normalize_text)
    extra["_hypothesis"] = extra["hypothesis"].map(normalize_text)
    extra["_premise_original"] = extra["premise_original"].map(normalize_text)

    extra = extra.drop_duplicates(subset=["_premise", "_hypothesis"])
    report["after_duplicates_removed"] = int(len(extra))

    train_pairs = set(zip(train["premise"].map(normalize_text), train["hypothesis"].map(normalize_text)))
    in_train = [pair in train_pairs for pair in zip(extra["_premise"], extra["_hypothesis"])]
    extra = extra[~pd.Series(in_train, index=extra.index)]
    report["after_train_duplicates_removed"] = int(len(extra))

    held_out = set(pd.concat([val["premise"], test["premise"]]).map(normalize_text))
    leaked = extra["_premise"].isin(held_out) | extra["_premise_original"].isin(held_out)
    report["leaked_rows_removed"] = int(leaked.sum())
    extra = extra[~leaked]
    report["clean_rows"] = int(len(extra))

    return extra.drop(columns=["_premise", "_hypothesis", "_premise_original"]), report


def sample_balanced(extra: pd.DataFrame, per_language: int, random_state: int) -> pd.DataFrame:
    per_label = per_language // len(LABELS)
    groups = []
    for _, group in extra.groupby(["lang_abv", "label"]):
        groups.append(group.sample(n=min(per_label, len(group)), random_state=random_state))
    return pd.concat(groups).sample(frac=1, random_state=random_state).reset_index(drop=True)


def to_project_format(extra: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    language_names = dict(zip(train["lang_abv"], train["language"]))
    result = pd.DataFrame(
        {
            "id": [f"26lang_{lang}_{source}_{index}" for lang, source, index in zip(extra["lang_abv"], extra["source"], extra.index)],
            "premise": extra["premise"].to_numpy(),
            "hypothesis": extra["hypothesis"].to_numpy(),
            "lang_abv": extra["lang_abv"].to_numpy(),
            "language": extra["lang_abv"].map(language_names).to_numpy(),
            "label": extra["label"].astype(int).to_numpy(),
            "source": extra["source"].to_numpy(),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    inputs, outputs = config["inputs"], config["outputs"]
    source, sampling = config["source"], config["sampling"]

    train = pd.read_csv(inputs["train_split_path"])
    val = pd.read_csv(inputs["val_split_path"])
    test = pd.read_csv(inputs["kaggle_test_path"])

    raw = download_source(source["hf_dataset"], source["languages"], source["subsets"])
    cleaned, report = clean(raw, train, val, test)
    sampled = sample_balanced(cleaned, sampling["per_language"], sampling["random_state"])
    extra = to_project_format(sampled, train)

    Path(outputs["extra_train_path"]).parent.mkdir(parents=True, exist_ok=True)
    extra.to_csv(outputs["extra_train_path"], index=False)

    metadata = {
        "hf_dataset": source["hf_dataset"],
        "languages": source["languages"],
        "subsets": source["subsets"],
        **sampling,
        "cleaning": report,
        "output_rows": int(len(extra)),
        "rows_per_language": {k: int(v) for k, v in extra["lang_abv"].value_counts().sort_index().items()},
        "rows_per_label": {str(k): int(v) for k, v in extra["label"].value_counts().sort_index().items()},
        "rows_per_source": {k: int(v) for k, v in extra["source"].value_counts().sort_index().items()},
    }
    with Path(outputs["metadata_path"]).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
