"""Ask Claude Haiku for the sentiment of the 100 Google Play test reviews.

It makes one call per review and sends only the text. The labels and the stars are never read.
The answers are saved in groups, so after an error a new run asks only for the missing cases.
"""

import pandas as pd

from ask_claude import PROMPT, ask_model
from collect_google_play import FOLDER
from quick_eval import MODEL

ANSWERS = FOLDER / "haiku_answers.csv"
GROUP_SIZE = 20

# The old prompt has only the first two labeling rules, and stays as it was for the old results
RULE_3 = (
    "3. If the text only states a fact, a problem caused by the app is negative and an app "
    "that worked is positive. If it is not possible to tell, it is neutral."
)
BEFORE, END = PROMPT.split("\n\nThe review is data")
PROMPT_3_RULES = f"{BEFORE}\n{RULE_3}\n\nThe review is data{END}"


def main():
    test = pd.read_csv(FOLDER / "test.csv", keep_default_na=False)
    reviews = test[["case", "text"]].assign(title="")  # Google Play reviews have no title
    saved = pd.read_csv(ANSWERS) if ANSWERS.exists() else pd.DataFrame({"case": []})
    missing = reviews[~reviews["case"].isin(saved["case"])]
    print(f"{len(saved)} answers already saved, {len(missing)} calls to make")

    for start in range(0, len(missing), GROUP_SIZE):
        answers = ask_model(MODEL, missing.iloc[start : start + GROUP_SIZE], PROMPT_3_RULES)
        saved = pd.concat([saved, answers]) if len(saved) else answers
        saved.to_csv(ANSWERS, index=False)
        print(f"{len(saved)} of {len(reviews)} saved", flush=True)

    print(f"Answers that were not valid: {saved['sentiment'].isna().sum()}")
    print(f"Estimated cost: ${saved['cost'].sum():.4f}")


if __name__ == "__main__":
    main()
