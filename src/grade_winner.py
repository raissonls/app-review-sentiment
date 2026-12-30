"""Grade the saved version C2 once on the 100 hand-written labels (stage 3).

C2 did not meet the first rule: 3 points above word counting on the hidden reviews. That rule
assumed that the extra cost mattered. It was then replaced, before seeing any score of C2 on
these labels: C2 becomes the project's model if it gets at least as many right as the current one.

C2 is compared case by case with two models that got 83% before:
1. The current model, trained on the stars of the older Amazon reviews.
2. The model trained on all the Google Play stars. It learned from the same kind of data as
   C2, so this comparison says more about the method.

Only totals are printed, because these reviews are private.
"""

import sys

import pandas as pd

from compare_pretrained import STAGE3, FineTunedDistilBERT, print_pairs  # first: it sets offline mode

from baseline import report, train_current_model
from compare_options import CURRENT_CORRECT, is_correct, read, train_google_play_model
from freeze_labels import FROZEN
from prepare_sample import DATA
from train_model import model_input

GOOGLE_PLAY_CORRECT = 83  # measured by compare_options.py
NEEDED = CURRENT_CORRECT  # the new rule, fixed before seeing the score
MODEL = STAGE3 / "model_C2"
ANSWERS = STAGE3 / "test_answers.csv"


def main():
    if ANSWERS.exists():
        sys.exit(f"Stopped: C2 was already graded, in {ANSWERS.as_posix()}.")
    if not MODEL.exists():
        sys.exit(f"{MODEL.as_posix()} is missing. Run compare_unweighted.py first.")

    labels = pd.read_csv(FROZEN)
    test = read("test.csv").assign(title="")  # Google Play reviews have no title
    if sorted(labels["case"]) != sorted(test["case"]):
        sys.exit("Stopped: the labels and the reviews do not have the same cases.")
    texts = model_input(test)

    # 1. Repeat the two earlier models, before C2 answers anything
    current, _ = train_current_model(pd.read_csv(DATA / "sample.csv", keep_default_na=False))
    earlier = {
        "the current model": (current, CURRENT_CORRECT),
        "the Google Play model": (train_google_play_model(test), GOOGLE_PLAY_CORRECT),
    }
    before = {}
    for name, (model, expected) in earlier.items():
        answers = test[["case"]].assign(sentiment=model.predict(texts))
        before[name] = is_correct(answers, labels)
        if before[name].sum() != expected:
            sys.exit(f"Stopped: {name} did not repeat {expected} correct answers.")
        print(f"Repeated: {name}, {expected} of {len(labels)}")

    # 2. Grade C2 once, exactly as it was saved
    answers = test[["case"]].assign(sentiment=FineTunedDistilBERT(MODEL).predict(texts))
    answers.to_csv(ANSWERS, index=False, mode="x")  # "x" never replaces a file
    report("C2", answers, labels)

    # 3. Compare it with each earlier model, case by case
    after = is_correct(answers, labels)
    for name, right in before.items():
        print_pairs(name, "C2", right, after)

    # 4. Decide
    passed = after.sum() >= NEEDED
    result = "C2 becomes the project's model" if passed else "the current model stays"
    print(f"\nC2 got {after.sum()} right and needed {NEEDED}: {result}")


if __name__ == "__main__":
    main()
