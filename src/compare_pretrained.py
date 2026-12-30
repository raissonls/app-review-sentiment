"""Compare word counting with two models that already learned English (stage 3).

A. The current method: TF-IDF with words and word pairs, and a logistic regression.
B. MiniLM, frozen: it turns each text into numbers, and a logistic regression learns from them.
C. DistilBERT, fine-tuned on the training reviews.

All are trained and validated on the same Google Play reviews, and the right answers are the
star ratings. The 100 hand-written labels are never read here. Only totals are printed.
Run it once with --download to get the two models. After that, it works offline.
"""

import os
import sys
import time

from collect_google_play import FOLDER

STAGE3 = FOLDER / "stage3"
# These must be set before the libraries are imported
os.environ["HF_HOME"] = str((STAGE3 / "downloads").resolve())
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"  # do not download extra code to run the models
os.environ["HF_HUB_OFFLINE"] = "0" if "--download" in sys.argv else "1"

import joblib
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from compare_models import CLASSES
from compare_options import read
from grade import stars_to_sentiment
from train_model import build_model, model_input, normalize

# Each model is fixed to one exact version
MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
DISTILBERT = ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be")
NEEDED_FILES = ["*.json", "*.txt", "model.safetensors"]

SEED = 42
EPOCHS, LEARNING_RATE, BATCH_SIZE, MAX_TOKENS = 3, 2e-5, 16, 128
TIMING_REVIEWS, MAX_HOURS = 200, 2
MIN_GAIN, SIMILAR = 0.03, 0.02  # the decision rule, fixed before seeing any result

SPLIT = STAGE3 / "split.csv"
ANSWERS = STAGE3 / "validation_answers.csv"
WINNER = STAGE3 / "winner.txt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def model_folder(model):
    """Return the folder of a downloaded model."""
    name, revision = model
    return snapshot_download(name, revision=revision, allow_patterns=NEEDED_FILES)


def load_reviews():
    """Return the Google Play training reviews with their sentiment, checked for leaks."""
    reviews = read("training.csv")
    training = reviews.merge(read("training_stars.csv"), on="case", validate="one_to_one")
    if len(training) != len(reviews):
        sys.exit("Stopped: some training reviews have no stars.")
    if normalize(training["text"]).isin(normalize(read("test.csv")["text"])).any():
        sys.exit("Stopped: a training review has the same text as a test review.")
    return pd.DataFrame(
        {
            "case": training["case"],
            "text": model_input(training.assign(title="")),  # there are no titles
            "sentiment": training["stars"].map(stars_to_sentiment),
        }
    )


def split_reviews(reviews):
    """Hide 20% for validation, with the same mix of classes, and save which cases they are."""
    train, valid = train_test_split(
        reviews, test_size=0.2, stratify=reviews["sentiment"], random_state=SEED
    )
    parts = [train[["case"]].assign(part="training"), valid[["case"]].assign(part="validation")]
    pd.concat(parts).to_csv(SPLIT, index=False)
    return train, valid


class WordCounting:
    """Version A."""

    def __init__(self, balanced=True):
        self.class_weight = "balanced" if balanced else None

    def fit(self, texts, answers):
        model = build_model(TfidfVectorizer(ngram_range=(1, 2)), class_weight=self.class_weight)
        self.model = model.fit(texts, answers)

    def predict(self, texts):
        return self.model.predict(texts)

    def save(self, folder):
        joblib.dump(self.model, folder / "model.joblib")


class FrozenMiniLM:
    """Version B."""

    def __init__(self, folder=None):
        self.encoder = SentenceTransformer(model_folder(MINILM), device=DEVICE)
        if folder:
            self.model = joblib.load(folder / "model.joblib")

    def numbers(self, texts):
        return self.encoder.encode(list(texts), batch_size=64, show_progress_bar=False)

    def fit(self, texts, answers):
        self.model = build_model("passthrough").fit(self.numbers(texts), answers)

    def predict(self, texts):
        return self.model.predict(self.numbers(texts))

    def save(self, folder):
        joblib.dump(self.model, folder / "model.joblib")


class FineTunedDistilBERT:
    """Version C."""

    def __init__(self, folder=None, balanced=True):
        self.balanced = balanced
        source = folder or model_folder(DISTILBERT)
        torch.manual_seed(SEED)  # the new last layer starts with random weights
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=len(CLASSES), dtype=torch.float32
        ).to(DEVICE)

    def tokens(self, texts):
        return self.tokenizer(
            list(texts), truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        ).to(DEVICE)

    def fit(self, texts, answers):
        texts = list(texts)
        targets = torch.tensor([CLASSES.index(answer) for answer in answers])
        weights = None
        if self.balanced:  # the same formula as the logistic regression
            counts = torch.bincount(targets, minlength=len(CLASSES))
            weights = len(texts) / (len(CLASSES) * counts).to(DEVICE)
        loss_function = torch.nn.CrossEntropyLoss(weights)

        batches = -(-len(texts) // BATCH_SIZE)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        schedule = get_linear_schedule_with_warmup(optimizer, 0, batches * EPOCHS)
        order = torch.Generator().manual_seed(SEED)
        self.model.train()
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(texts), generator=order).split(BATCH_SIZE):
                scores = self.model(**self.tokens([texts[i] for i in batch])).logits
                loss_function(scores, targets[batch].to(DEVICE)).backward()
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()

    @torch.no_grad()
    def predict(self, texts):
        self.model.eval()
        texts, answers = list(texts), []
        for start in range(0, len(texts), 64):
            scores = self.model(**self.tokens(texts[start : start + 64])).logits
            answers += [CLASSES[i] for i in scores.argmax(dim=1).tolist()]
        return answers

    def save(self, folder):
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)


VERSIONS = {"A": WordCounting, "B": FrozenMiniLM, "C": FineTunedDistilBERT}


def check_time(train):
    """Train version C on a few reviews, estimate the total, and stop if it is too long."""
    few = train.sample(TIMING_REVIEWS, random_state=SEED)
    trial = FineTunedDistilBERT()
    start = time.perf_counter()
    trial.fit(few["text"], few["sentiment"])
    seconds = time.perf_counter() - start
    batches = [-(-size // BATCH_SIZE) for size in (len(train), len(few))]
    hours = seconds * batches[0] / batches[1] / 3600
    print(f"C, timing with {len(few)} reviews: {seconds:.0f}s. Estimated total: {hours * 60:.1f} min")
    if hours > MAX_HOURS:
        sys.exit(f"Stopped: training C would take more than {MAX_HOURS} hours.")


def report(name, answers, right_answers, fit_seconds, answer_seconds):
    """Print the totals of one version, and return how many negatives it found."""
    accuracy = (answers == right_answers).mean()
    margin = 1.96 * (accuracy * (1 - accuracy) / len(answers)) ** 0.5  # 95% confidence
    table = confusion_matrix(right_answers, answers, labels=CLASSES)
    print(f"\n{name}: {accuracy:.1%} +/-{margin:.1%} ({(answers == right_answers).sum()} of {len(answers)})")
    for i, sentiment in enumerate(CLASSES):
        print(f"  {sentiment} found: {table[i, i]} of {table[i].sum()} ({table[i, i] / table[i].sum():.1%})")
    print("Stars in the rows, answers in the columns:")
    print(pd.DataFrame(table, index=CLASSES, columns=CLASSES).to_string())
    print(f"Time to train: {fit_seconds:.1f}s. Time to answer: {answer_seconds:.2f}s")
    return table[0, 0]


def print_pairs(first, second, before, after):
    """Count the cases that both, only one or none got right."""
    print(f"\n{second} and {first}, case by case:")
    print(f"  both right: {(before & after).sum()}")
    print(f"  only {first} right: {(before & ~after).sum()}")
    print(f"  only {second} right: {(~before & after).sum()}")
    print(f"  both wrong: {(~before & ~after).sum()}")


def choose(correct, negatives, total):
    """Apply the decision rule. Return B, C or, when neither passes, A."""
    passed = [
        name
        for name in ("B", "C")
        if correct[name] - correct["A"] >= MIN_GAIN * total and negatives[name] >= negatives["A"]
    ]
    if len(passed) == 2:
        if abs(correct["B"] - correct["C"]) < SIMILAR * total:
            return "B"
        return max(passed, key=correct.get)
    return passed[0] if passed else "A"


def main():
    if "--download" in sys.argv:
        for model in (MINILM, DISTILBERT):
            model_folder(model)
        sys.exit("Models downloaded. Run again without --download.")
    if ANSWERS.exists():
        sys.exit(f"Stopped, nothing was changed: {ANSWERS.as_posix()} already exists.")

    # 1. Prepare the reviews
    STAGE3.mkdir(exist_ok=True)
    train, valid = split_reviews(load_reviews())
    print(f"{len(train)} reviews to train, {len(valid)} to validate. A uses the CPU; B and C, {DEVICE}")
    check_time(train)

    # 2. Train each version once, and measure it on the hidden reviews
    right_answers = valid["sentiment"].to_numpy()
    saved, correct, negatives = valid[["case", "sentiment"]].copy(), {}, {}
    for name, version in VERSIONS.items():
        model = version()
        start = time.perf_counter()
        model.fit(train["text"], train["sentiment"])
        trained = time.perf_counter()
        saved[name] = model.predict(valid["text"])
        answered = time.perf_counter()
        folder = STAGE3 / f"model_{name}"
        folder.mkdir(exist_ok=True)
        model.save(folder)
        answers = saved[name].to_numpy()
        negatives[name] = report(name, answers, right_answers, trained - start, answered - trained)
        correct[name] = answers == right_answers
    saved.to_csv(ANSWERS, index=False)
    for name in ("B", "C"):
        print_pairs("A", name, correct["A"], correct[name])

    # 3. Decide
    winner = choose({name: right.sum() for name, right in correct.items()}, negatives, len(valid))
    WINNER.write_text(winner, encoding="utf-8")
    print(f"\nDecision: {winner}" + (" stays, because B and C did not pass" if winner == "A" else " wins"))


if __name__ == "__main__":
    main()
