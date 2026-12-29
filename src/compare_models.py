"""Compare model versions on training reviews set aside for validation.

The right answers here are the star ratings. The 20 hand-written labels are not used, so
choosing a version from these results does not spoil the final grade.
"""

import time

import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_union

from grade import stars_to_sentiment
from prepare_sample import DATA
from train_model import build_model, load_training, model_input, normalize, remove_leaks

CLASSES = ["negative", "neutral", "positive"]


def words_and_characters():
    """Words and word pairs, plus pieces of 3 to 5 letters, which cope better with typos."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )


# min_df=2 ignores terms seen in only one review; sublinear_tf reduces the effect of repetition
VERSIONS = {
    "a. always positive": DummyClassifier(strategy="constant", constant="positive"),
    "b. current": build_model(TfidfVectorizer(ngram_range=(1, 2))),
    "c. b, not balanced": build_model(TfidfVectorizer(ngram_range=(1, 2)), class_weight=None),
    "d. words 1-3": build_model(TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
    "e. words + characters": build_model(words_and_characters()),
    "f. e, not balanced": build_model(words_and_characters(), class_weight=None),
}


def validate(name, model, train_texts, train_answers, texts, answers):
    """Train one version and measure it on the validation reviews."""
    start = time.perf_counter()
    model.fit(train_texts, train_answers)
    seconds = time.perf_counter() - start

    predicted = model.predict(texts)
    accuracy = accuracy_score(answers, predicted)
    margin = 1.96 * (accuracy * (1 - accuracy) / len(answers)) ** 0.5  # 95% confidence
    recalls = recall_score(answers, predicted, labels=CLASSES, average=None)
    return {
        "version": name,
        "accuracy": f"{accuracy:.1%}",
        "margin": f"+/-{margin:.1%}",
        "macro F1": f"{f1_score(answers, predicted, average='macro'):.3f}",
        **{f"{c} found": f"{recall:.1%}" for c, recall in zip(CLASSES, recalls)},
        "fit time": f"{seconds:.0f}s",
    }


def main():
    # 1. Prepare the reviews
    sample = pd.read_csv(DATA / "sample.csv", keep_default_na=False)
    reviews = remove_leaks(load_training(), sample)
    repeated = normalize(model_input(reviews)).duplicated()
    reviews = reviews[~repeated]
    texts = model_input(reviews)
    sentiment = reviews["stars"].map(stars_to_sentiment)

    # 2. Set 20% aside for validation, with the same mix of classes as the rest
    train_texts, valid_texts, train_answers, valid_answers = train_test_split(
        texts, sentiment, test_size=0.2, stratify=sentiment, random_state=42
    )
    print(f"{repeated.sum()} repeated reviews removed")
    print(f"{len(train_texts)} reviews to train, {len(valid_texts)} to validate")
    print(valid_answers.value_counts(normalize=True).map("{:.1%}".format).to_string())

    # 3. Compare the versions, three at a time to save time
    split = (train_texts, train_answers, valid_texts, valid_answers)
    rows = Parallel(n_jobs=3)(
        delayed(validate)(name, model, *split) for name, model in VERSIONS.items()
    )
    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
