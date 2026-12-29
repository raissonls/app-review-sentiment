"""Train a first sentiment model and grade it on the 20 labeled reviews.

The model learns from the star ratings of other reviews, because only 20 were labeled by hand.
"""

import random

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from grade import FLOOR, grade, stars_to_sentiment
from prepare_sample import DATA, app_names, collect_candidates, save_csv

TRAINING_SEED = 7  # different from the sample's seed, to read other parts of the file
TRAINING = DATA / "training.csv"


def load_training():
    """Return the training reviews, downloading them only the first time."""
    if not TRAINING.exists():
        reviews = collect_candidates(random.Random(TRAINING_SEED), app_names())
        save_csv(TRAINING, ["title", "text", "stars"], reviews)
    return pd.read_csv(TRAINING, keep_default_na=False)  # an empty title stays as empty text


def normalize(texts):
    """Ignore case and extra whitespace when comparing texts."""
    return texts.str.lower().str.split().str.join(" ")


def remove_leaks(training, sample):
    """Remove the reviews used in the grading, so the model never sees them."""
    sample_texts = normalize(sample["text"])
    clean = training[~normalize(training["text"]).isin(sample_texts)]
    assert not normalize(clean["text"]).isin(sample_texts).any()
    return clean


def model_input(reviews):
    """Join title and text. The app name stays out: the labels were made without it."""
    return reviews["title"] + "\n" + reviews["text"]


def build_model(features, class_weight="balanced"):
    """Turn texts into numbers with `features`, then learn the weight of each one."""
    return make_pipeline(
        features,
        LogisticRegression(class_weight=class_weight, max_iter=1000, random_state=42),
    )


def print_grade(name, answers, labels):
    accuracy, mistakes = grade(answers, labels)
    print(f"\n{name}: {accuracy:.0%} ({len(labels) - len(mistakes)} of {len(labels)})")
    print(f"Floor: {FLOOR:.0%} ({'passed' if accuracy >= FLOOR else 'not passed'})")
    return mistakes


def main():
    labels = pd.read_csv("labels.csv")[["case", "sentiment"]]
    sample = pd.read_csv(DATA / "sample.csv", keep_default_na=False)

    # 1. Prepare the training reviews
    downloaded = load_training()
    training = remove_leaks(downloaded, sample)
    sentiment = training["stars"].map(stars_to_sentiment)
    print(f"Training reviews: {len(training)} ({len(downloaded) - len(training)} leaked removed)")
    print(sentiment.value_counts(normalize=True).map("{:.1%}".format).to_string())

    # 2. Train: TF-IDF turns words and word pairs into numbers, and the regression
    #    learns their weights. "balanced" makes the rarer classes count as much as positive.
    model = build_model(TfidfVectorizer(ngram_range=(1, 2)), class_weight="balanced")
    model.fit(model_input(training), sentiment)

    # 3. Answer the 20 cases and grade the answers
    answers = sample[["case"]].assign(sentiment=model.predict(model_input(sample)))
    answers.to_csv(DATA / "model_answers.csv", index=False)
    mistakes = print_grade("Model", answers, labels)
    print("\nCases that differ:")
    print(mistakes.to_string(index=False))

    # 4. Compare with a baseline that always answers "positive"
    print_grade("Always positive", labels.assign(sentiment="positive"), labels)


if __name__ == "__main__":
    main()
