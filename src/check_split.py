"""Check the files created by collect_google_play.py, without any requests.

It never shows the star ratings of the test set.
"""

import sys
from datetime import datetime, timezone

import pandas as pd

from collect_google_play import (
    COLUMNS,
    FOLDER,
    MONTHS,
    OUTPUTS,
    TEST_SIZE,
    TRAINING_SIZE,
    quotas,
    read_apps,
)
from prepare_sample import MAX_CHARS, MIN_CHARS
from train_model import normalize

SHEET_COLUMNS = ["case", "app", "title", "review", "sentiment", "doubt (optional)"]


def read(name):
    return pd.read_csv(FOLDER / name, dtype=str, keep_default_na=False)


def stars_match(reviews, stars):
    """Every case has exactly one rating from 1 to 5."""
    return (
        list(stars.columns) == ["case", "stars"]
        and sorted(stars["case"]) == sorted(reviews["case"])
        and stars["stars"].isin(list("12345")).all()
    )


def main():
    sys.stdout.reconfigure(errors="replace")
    apps, _ = read_apps()
    names = list(apps.values())
    missing = [name for name in OUTPUTS if not (FOLDER / name).exists()]
    if missing:
        sys.exit(f"Missing in {FOLDER.as_posix()}: {', '.join(missing)}")

    test, training = read("test.csv"), read("training.csv")
    sheet = pd.read_excel(FOLDER / "test_labels.xlsx", dtype=str)
    if list(test.columns) != COLUMNS or list(training.columns) != COLUMNS:
        sys.exit(f"FAILED  The review files must have only these columns: {', '.join(COLUMNS)}")

    everything = pd.concat([test, training])
    texts = normalize(everything["text"])
    lengths = everything["text"].str.len()
    dates = pd.to_datetime(everything["date"], format="%Y-%m-%d")
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    training_counts = training["app"].value_counts()
    training_quotas = quotas(TRAINING_SIZE, names)

    checks = {
        f"The test set has {TEST_SIZE} reviews, divided equally among the apps": (
            test["app"].value_counts().to_dict() == quotas(TEST_SIZE, names)
        ),
        "The training set has only the listed apps, none above its share": (
            training["app"].isin(names).all()
            and all(training_counts.get(name, 0) <= training_quotas[name] for name in names)
        ),
        "No text is repeated within or between the sets": not texts.duplicated().any(),
        "No case is repeated": not everything["case"].duplicated().any(),
        f"All texts have {MIN_CHARS} to {MAX_CHARS} characters": (
            lengths.between(MIN_CHARS, MAX_CHARS).all()
        ),
        f"All dates fit in {MONTHS} months, none in the future": (
            dates.max() <= today and dates.min() >= dates.max() - pd.DateOffset(months=MONTHS)
        ),
        "Each test case has one star rating, in the separate file": (
            stars_match(test, read("test_stars.csv"))
        ),
        "Each training case has one star rating, in the separate file": (
            stars_match(training, read("training_stars.csv"))
        ),
        "The labeling sheet has the same test cases and no stars": (
            list(sheet.columns) == SHEET_COLUMNS and list(sheet["case"]) == list(test["case"])
        ),
    }
    for description, passed in checks.items():
        print(f"{'ok    ' if passed else 'FAILED'}  {description}")

    print(f"\nTraining reviews: {len(training)} of {TRAINING_SIZE} planned")
    by_month = pd.crosstab(training["date"].str[:7], training["app"], margins=True)
    by_month.columns.name, by_month.index.name = None, "month"
    print(by_month.to_string())
    if not all(checks.values()):
        sys.exit("\nSome checks failed.")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
