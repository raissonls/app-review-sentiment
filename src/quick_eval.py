"""Quick eval: check that the chosen model still passes the floor.

Run it before sending a change to the prompt, the rules or the model. It ends
with an error code when the accuracy falls below the floor.

This project is educational: the code shows how a quick eval works, but it is not
meant to run often.
"""

import sys

import pandas as pd

from ask_claude import ask_model
from grade import FLOOR, grade

MODEL = "claude-haiku-5-5"


def main():
    labels = pd.read_csv("labels.csv")[["case", "sentiment"]]
    sample = pd.read_csv("data/sample.csv").fillna("")

    answers = ask_model(MODEL, sample)
    accuracy, mistakes = grade(answers[["case", "sentiment"]], labels)

    print(f"{MODEL}: {accuracy:.0%} ({len(labels) - len(mistakes)} of {len(labels)})")
    if not mistakes.empty:
        print(mistakes.to_string(index=False))

    if accuracy < FLOOR:
        sys.exit(f"FAILED: below the {FLOOR:.0%} floor. Review the change before sending it.")
    print(f"PASSED: at or above the {FLOOR:.0%} floor.")


if __name__ == "__main__":
    main()
