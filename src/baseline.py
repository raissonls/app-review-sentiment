"""Grade the star ratings and the current model on the 100 labeled Google Play reviews.

The model is the one from train_model.py, with the same training reviews and settings.
Only totals are printed, because these reviews are private.
"""

import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from collect_google_play import FOLDER
from compare_models import CLASSES
from freeze_labels import FROZEN
from grade import stars_to_sentiment
from prepare_sample import DATA
from train_model import (
    build_model,
    load_training,
    model_input,
    normalize,
    print_grade,
    remove_leaks,
)

NO_ANSWER = "no answer"  # stands for an answer that was not valid


def train_current_model(sample):
    """Repeat the training in train_model.py, and check that the model is the same."""
    training = remove_leaks(load_training(), sample)
    model = build_model(TfidfVectorizer(ngram_range=(1, 2)), class_weight="balanced")
    model.fit(model_input(training), training["stars"].map(stars_to_sentiment))

    saved = pd.read_csv(DATA / "model_answers.csv")
    answers = sample[["case"]].assign(sentiment=model.predict(model_input(sample)))
    if not answers.equals(saved[["case", "sentiment"]]):
        sys.exit("Stopped: this model does not repeat the answers saved by train_model.py.")
    return model, training


def report(name, answers, labels):
    """Print the accuracy, how many of each class were found, and the 3x3 table."""
    print_grade(name, answers, labels)
    both = labels.merge(answers, on="case", suffixes=("_label", "_answer"), validate="one_to_one")
    table = pd.crosstab(both["sentiment_label"], both["sentiment_answer"])
    columns = CLASSES + [NO_ANSWER] if NO_ANSWER in table else CLASSES
    table = table.reindex(index=CLASSES, columns=columns, fill_value=0)
    for sentiment in CLASSES:
        found, total = table.loc[sentiment, sentiment], table.loc[sentiment].sum()
        print(f"  {sentiment} found: {found} of {total}")
    print("Labels in the rows, answers in the columns:")
    print(table.rename_axis(index=None, columns=None).to_string())


def main():
    if not FROZEN.exists():
        sys.exit(f"{FROZEN.as_posix()} is missing. Run src/freeze_labels.py first.")
    labels = pd.read_csv(FROZEN)
    test = pd.read_csv(FOLDER / "test.csv", keep_default_na=False)
    stars = pd.read_csv(FOLDER / "test_stars.csv")
    if not set(labels["case"]) == set(test["case"]) == set(stars["case"]):
        sys.exit("Stopped: the labels, the reviews and the stars do not have the same cases.")

    # 1. Train the model, making sure it never saw a test review
    sample = pd.read_csv(DATA / "sample.csv", keep_default_na=False)
    model, training = train_current_model(sample)
    leaked = normalize(training["text"]).isin(normalize(test["text"])).sum()
    if leaked:
        sys.exit(f"Stopped: {leaked} training reviews have the same text as a test review.")
    print(f"Training reviews: {len(training)}. Same answers as before on the first 20 cases.")

    # 2. Grade the stars, the model and a baseline that always gives the same answer
    star_answers = stars[["case"]].assign(sentiment=stars["stars"].map(stars_to_sentiment))
    report("Star ratings", star_answers, labels)

    # Google Play reviews have no title
    texts = model_input(test.assign(title=""))
    report("Current model", test[["case"]].assign(sentiment=model.predict(texts)), labels)

    most_common = labels["sentiment"].value_counts().idxmax()
    print_grade(f'Always "{most_common}"', labels.assign(sentiment=most_common), labels)
    for sentiment, total in labels["sentiment"].value_counts().reindex(CLASSES, fill_value=0).items():
        print(f"  {sentiment} found: {total if sentiment == most_common else 0} of {total}")


if __name__ == "__main__":
    main()
