"""Check the 100 hand-written labels and save a frozen copy of them.

The labeling sheet is only read, never changed. The copy is saved once, before the labels
are compared with any answer, so later results cannot influence them.
"""

import sys

import pandas as pd

from collect_google_play import FOLDER, TEST_SIZE
from compare_models import CLASSES

SHEET = FOLDER / "test_labels.xlsx"
FROZEN = FOLDER / "test_labels_frozen.csv"


def find_problems(sheet, expected_cases):
    """Return a description of each problem, with the ids of its cases."""
    cases, sentiment = sheet["case"], sheet["sentiment"]
    empty = sentiment.str.strip() == ""
    groups = {
        "Repeated cases": cases[cases.duplicated()],
        "Cases missing from the sheet": expected_cases[~expected_cases.isin(cases)],
        "Cases that are not in test.csv": cases[~cases.isin(expected_cases)],
        "Empty sentiment": cases[empty],
        f"Sentiment other than {', '.join(CLASSES)}": cases[~empty & ~sentiment.isin(CLASSES)],
    }
    problems = [f"{name}: {', '.join(ids)}" for name, ids in groups.items() if len(ids)]
    if len(sheet) != TEST_SIZE:
        problems.append(f"The sheet has {len(sheet)} rows, not {TEST_SIZE}")
    return problems


def main():
    if FROZEN.exists():
        sys.exit(f"Stopped, nothing was changed: {FROZEN.as_posix()} already exists.")

    sheet = pd.read_excel(SHEET, dtype=str, keep_default_na=False)
    test = pd.read_csv(FOLDER / "test.csv", dtype=str, keep_default_na=False)
    problems = find_problems(sheet, test["case"])
    if problems:
        sys.exit("Stopped, nothing was saved. Fix the sheet first:\n" + "\n".join(problems))

    labels = sheet[["case", "sentiment"]]
    labels.to_csv(FROZEN, index=False, mode="x")  # "x" never replaces a file
    print(f"{len(labels)} labels checked and saved in {FROZEN.as_posix()}")
    print(labels["sentiment"].value_counts().reindex(CLASSES, fill_value=0).to_string())


if __name__ == "__main__":
    main()
