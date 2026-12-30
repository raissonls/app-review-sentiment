"""Last round of stage 3: train versions A and C again, without class weights.

The hypothesis is that the balanced weights made C answer neutral too often. A2 and C2 use the
same split, seed and other settings as A and C. The first answers are only read, never changed.
The right answers are the star ratings, and only totals are printed.
"""

import sys

import pandas as pd

from compare_pretrained import (  # first: it sets offline mode
    ANSWERS,
    MIN_GAIN,
    SPLIT,
    STAGE3,
    FineTunedDistilBERT,
    WordCounting,
    load_reviews,
    print_pairs,
)

from compare_models import CLASSES

NEW_ANSWERS = STAGE3 / "round2_answers.csv"
NEW_WINNER = STAGE3 / "round2_winner.txt"


def totals(answers, right_answers):
    """Return the numbers of one version, for the table and the decision."""
    correct = answers == right_answers
    accuracy = correct.mean()
    is_neutral = answers == "neutral"
    row = {
        "correct": correct.sum(),
        "accuracy": f"{accuracy:.1%}",
        "margin": f"+/-{1.96 * (accuracy * (1 - accuracy) / len(answers)) ** 0.5:.1%}",
    }
    for sentiment in CLASSES:
        row[f"{sentiment} found"] = (correct & (right_answers == sentiment)).sum()
    row["neg/pos confused"] = (~correct & ~is_neutral & (right_answers != "neutral")).sum()
    row["wrong neutral"] = (~correct & is_neutral).sum()
    return row


def decide(rows, total):
    """Compare C2 with the better of A and A2. Return that one, and True if C2 wins."""
    reference = max(("A", "A2"), key=lambda name: (rows[name]["correct"], rows[name]["negative found"]))
    gain = rows["C2"]["correct"] - rows[reference]["correct"]
    enough_negatives = rows["C2"]["negative found"] >= rows[reference]["negative found"]
    return reference, bool(gain >= MIN_GAIN * total and enough_negatives)


def main():
    if NEW_ANSWERS.exists():
        sys.exit(f"Stopped, nothing was changed: {NEW_ANSWERS.as_posix()} already exists.")
    if not ANSWERS.exists():
        sys.exit(f"{ANSWERS.as_posix()} is missing. Run compare_pretrained.py first.")

    # 1. Repeat the first split, with the reviews in the same order
    split = pd.read_csv(SPLIT).merge(load_reviews(), on="case", how="left", validate="one_to_one")
    train = split[split["part"] == "training"]
    valid = split[split["part"] == "validation"].reset_index(drop=True)
    saved = pd.read_csv(ANSWERS)
    if not saved[["case", "sentiment"]].equals(valid[["case", "sentiment"]]):
        sys.exit("Stopped: the hidden reviews are not the same as in the first round.")
    first = WordCounting()
    first.fit(train["text"], train["sentiment"])
    if list(first.predict(valid["text"])) != list(saved["A"]):
        sys.exit("Stopped: version A does not repeat its saved answers.")
    print(f"{len(train)} reviews to train, {len(valid)} to validate. A repeats its first answers.")

    # 2. Train the two versions without class weights, once each
    new = valid[["case", "sentiment"]].copy()
    for name, model in (
        ("A2", WordCounting(balanced=False)),
        ("C2", FineTunedDistilBERT(balanced=False)),
    ):
        model.fit(train["text"], train["sentiment"])
        new[name] = model.predict(valid["text"])
        folder = STAGE3 / f"model_{name}"
        folder.mkdir(exist_ok=True)
        model.save(folder)
    new.to_csv(NEW_ANSWERS, index=False, mode="x")  # "x" never replaces a file

    # 3. Show the five versions together
    everything = saved.assign(A2=new["A2"], C2=new["C2"])
    right_answers = everything["sentiment"]
    rows = {name: totals(everything[name], right_answers) for name in ("A", "A2", "B", "C", "C2")}
    print("\n" + pd.DataFrame(rows).to_string())
    print("Hidden reviews:", right_answers.value_counts().reindex(CLASSES).to_dict())

    # 4. Decide
    reference, wins = decide(rows, len(valid))
    correct = {name: everything[name] == right_answers for name in (reference, "C2")}
    print_pairs(reference, "C2", correct[reference], correct["C2"])
    NEW_WINNER.write_text("C2" if wins else "none", encoding="utf-8")
    print(f"\nC2 against {reference}: {'C2 wins' if wins else 'C2 does not win, the current model stays'}")


if __name__ == "__main__":
    main()
