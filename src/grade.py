"""Grade a set of answers against the hand-written labels.

Running this file grades the star ratings, as if they were a model.
"""

import pandas as pd

FLOOR = 0.80


def stars_to_sentiment(stars):
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def grade(answers, labels):
    """Return the accuracy and the cases where the answer is wrong.

    Both arguments are tables with the columns `case` and `sentiment`.
    """
    # A left join keeps every labeled case, so a missing answer counts as wrong
    results = labels.merge(
        answers, on="case", how="left", suffixes=("_label", "_answer"), validate="one_to_one"
    )
    correct = results["sentiment_label"] == results["sentiment_answer"]
    return correct.mean(), results[~correct]


def main():
    labels = pd.read_csv("labels.csv")[["case", "sentiment"]]
    stars = pd.read_csv("data/stars.csv")
    stars["sentiment"] = stars["stars"].map(stars_to_sentiment)

    accuracy, mistakes = grade(stars[["case", "sentiment"]], labels)

    print(f"Accuracy: {accuracy:.0%} ({len(labels) - len(mistakes)} of {len(labels)})")
    print(f"Floor: {FLOOR:.0%} ({'passed' if accuracy >= FLOOR else 'not passed'})")
    print("\nCases that differ:")
    print(mistakes.to_string(index=False))


if __name__ == "__main__":
    main()
