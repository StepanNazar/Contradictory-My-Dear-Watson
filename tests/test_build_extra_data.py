from __future__ import annotations

import pandas as pd

from scripts.build_extra_data import clean, sample_balanced, to_project_format


def extra_row(premise, hypothesis, label, premise_original="", lang="fr", source="mnli"):
    return {
        "premise": premise,
        "hypothesis": hypothesis,
        "label": label,
        "premise_original": premise_original,
        "hypothesis_original": "",
        "lang_abv": lang,
        "source": source,
    }


def frame(rows):
    return pd.DataFrame(rows, columns=["premise", "hypothesis", "lang_abv", "language", "label"])


TRAIN = frame([("Le chat dort.", "Un animal dort.", "fr", "French", 0)])
VAL = frame([("A man plays guitar.", "Music is played.", "en", "English", 0)])
TEST = frame([("Il pleut.", "Il fait beau.", "fr", "French", None)])


def test_clean_removes_invalid_duplicates_and_leakage() -> None:
    extra = pd.DataFrame(
        [
            extra_row("Un homme lit.", "Quelqu'un lit.", 0),
            extra_row("Un homme lit!", "quelqu'un lit", 0),
            extra_row("Un texte.", "Autre.", 7),
            extra_row("", "Vide.", 1),
            extra_row("Un texte.", "n/a", 1),
            extra_row("le chat dort", "Un animal dort.", 0),
            extra_row("Un homme joue de la guitare.", "De la musique.", 0, premise_original="A man plays guitar."),
            extra_row("Il pleut.", "Il neige.", 2),
            extra_row("Une femme court.", "Une femme dort.", 2),
        ]
    )

    cleaned, report = clean(extra, TRAIN, VAL, TEST)

    assert sorted(cleaned["premise"]) == ["Un homme lit.", "Une femme court."]
    assert report["input_rows"] == 9
    assert report["after_invalid_removed"] == 6
    assert report["after_duplicates_removed"] == 5
    assert report["after_train_duplicates_removed"] == 4
    assert report["leaked_rows_removed"] == 2
    assert report["clean_rows"] == 2


def test_sample_balanced_caps_each_language_label_group() -> None:
    rows = [extra_row(f"p{i}", f"h{i}", i % 3, lang=lang) for lang in ["fr", "de"] for i in range(30)]
    sampled = sample_balanced(pd.DataFrame(rows), per_language=9, random_state=0)

    counts = sampled.groupby(["lang_abv", "label"]).size()
    assert (counts == 3).all()
    assert len(sampled) == 18


def test_to_project_format_matches_split_columns() -> None:
    extra = pd.DataFrame([extra_row("Un homme lit.", "Quelqu'un lit.", 0)])
    result = to_project_format(extra, TRAIN)

    assert list(result.columns) == ["id", "premise", "hypothesis", "lang_abv", "language", "label", "source"]
    assert result.loc[0, "language"] == "French"
    assert result.loc[0, "id"] == "26lang_fr_mnli_0"
