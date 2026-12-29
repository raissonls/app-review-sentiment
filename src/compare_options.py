"""Compare three options on the 100 labeled Google Play reviews.

1. The current model, trained on the stars of the older Amazon reviews.
2. A new model with the same settings, trained only on the stars of Google Play reviews.
3. Claude Haiku, with the answers saved by ask_haiku.py. This script makes no calls.

Only totals are printed, because these reviews are private.
"""

import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ask_haiku import ANSWERS
from baseline import NO_ANSWER, report, train_current_model
from collect_google_play import FOLDER
from freeze_labels import FROZEN
from grade import grade, stars_to_sentiment
from prepare_sample import DATA
from train_model import build_model, model_input, normalize

CURRENT_CORRECT = 83  # measured by baseline.py
RULE_3_CASES = [f"t{number:03d}" for number in range(1, 11)]  # labeling rule 3 came from these


def read(name):
    return pd.read_csv(FOLDER / name, keep_default_na=False)


def train_google_play_model(test):
    """Train with the current settings on every Google Play training review."""
    reviews = read("training.csv")
    training = reviews.merge(read("training_stars.csv"), on="case", validate="one_to_one")
    if len(training) != len(reviews):
        sys.exit("Stopped: some training reviews have no stars.")
    if normalize(training["text"]).isin(normalize(test["text"])).any():
        sys.exit("Stopped: a training review has the same text as a test review.")
    print(f"New model: {len(training)} training reviews")
    model = build_model(TfidfVectorizer(ngram_range=(1, 2)), class_weight="balanced")
    return model.fit(model_input(training.assign(title="")), training["stars"].map(stars_to_sentiment))


def is_correct(answers, labels):
    """Return True or False for each case, in the order of the labels."""
    _, mistakes = grade(answers, labels)
    return ~labels["case"].isin(mistakes["case"])


def main():
    for path in (FROZEN, ANSWERS):
        if not path.exists():
            sys.exit(f"{path.as_posix()} is missing. Run freeze_labels.py and ask_haiku.py first.")
    labels = pd.read_csv(FROZEN)
    test = read("test.csv").assign(title="")  # Google Play reviews have no title
    haiku = pd.read_csv(ANSWERS)[["case", "sentiment"]].fillna({"sentiment": NO_ANSWER})
    if not sorted(labels["case"]) == sorted(test["case"]) == sorted(haiku["case"]):
        sys.exit("Stopped: the labels, the reviews and Haiku's answers do not have the same cases.")

    # 1. Get the answers of each option
    current, _ = train_current_model(pd.read_csv(DATA / "sample.csv", keep_default_na=False))
    new = train_google_play_model(test)
    texts = model_input(test)
    options = {
        "Current model": test[["case"]].assign(sentiment=current.predict(texts)),
        "New model": test[["case"]].assign(sentiment=new.predict(texts)),
        "Claude Haiku": haiku,
    }
    correct = {name: is_correct(answers, labels) for name, answers in options.items()}
    if correct["Current model"].sum() != CURRENT_CORRECT:
        sys.exit(f"Stopped: the current model did not repeat {CURRENT_CORRECT} correct answers.")

    # 2. Grade each option, also without the cases that led to labeling rule 3
    others = ~labels["case"].isin(RULE_3_CASES)
    for name, answers in options.items():
        report(name, answers, labels)
        right = correct[name][others]
        print(f"Without the first {len(RULE_3_CASES)} cases: {right.mean():.1%} ({right.sum()} of {len(right)})")

    # 3. Compare each option with the current model, case by case
    before = correct["Current model"]
    for name in ("New model", "Claude Haiku"):
        after = correct[name]
        print(f"\n{name} and the current model, case by case:")
        print(f"  both right: {(before & after).sum()}")
        print(f"  only the current model right: {(before & ~after).sum()}")
        print(f"  only {name} right: {(~before & after).sum()}")
        print(f"  both wrong: {(~before & ~after).sum()}")


if __name__ == "__main__":
    main()
