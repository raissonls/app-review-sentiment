"""Collect Google Play reviews from a chosen group of apps and split them into two sets.

The test set will be labeled by hand. The training set stays unlabeled for now.
The apps are listed in a private file, data/google_play/apps.txt, which Git ignores.
Star ratings go to separate files, so they do not influence the labels.
"""

import random
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, app, reviews
from google_play_scraper.exceptions import NotFoundError
from google_play_scraper.utils import request as scraper_request
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from prepare_sample import DATA, MAX_CHARS, MIN_CHARS, save_csv, save_sheet
from train_model import normalize

FOLDER = DATA / "google_play"
APPS = FOLDER / "apps.txt"
OUTPUTS = [
    "test.csv",
    "test_stars.csv",
    "training.csv",
    "training_stars.csv",
    "test_labels.xlsx",
]
COLUMNS = ["case", "app", "date", "app_version", "text"]  # no stars here

LANGUAGE, COUNTRY = "en", "us"
MONTHS = 12
TEST_SIZE = 100
TRAINING_SIZE = 10_000
SEED = 42

PAGE_SIZE = 200
MAX_REQUESTS = 150  # per app
PAUSE = 2  # seconds before every request
RETRY_WAITS = (10, 20, 30)  # seconds before each new try of a failed request

APPS_FORMAT = """Each line must have one of these formats:
  package.id | App name
  private-word | a word that must not appear in the repository
At least one line of each is needed. Lines starting with # are ignored."""


def read_apps():
    """Return the apps (package ID to name) and the private words from apps.txt."""
    if not APPS.exists():
        sys.exit(f"{APPS.as_posix()} is missing. Create it first.\n{APPS_FORMAT}")
    apps, private_words = {}, []
    lines = APPS.read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.strip().startswith("#"):
            continue
        key, _, value = (part.strip() for part in line.partition("|"))
        if value and key.lower() == "private-word":
            private_words.append(value)
        elif value and re.fullmatch(r"[A-Za-z]\w*(\.\w+)+", key):
            if key in apps or value in apps.values():
                sys.exit(f"{APPS.as_posix()}, line {number}: this app is repeated.")
            apps[key] = value
        else:
            sys.exit(f"{APPS.as_posix()}, line {number} is not valid.\n{APPS_FORMAT}")
    if not apps or not private_words:
        sys.exit(f"{APPS.as_posix()} is incomplete.\n{APPS_FORMAT}")
    return apps, private_words


def stop_if_collected():
    """Never replace files from an earlier run, such as a sheet already filled in."""
    existing = [name for name in OUTPUTS if (FOLDER / name).exists()]
    if existing:
        sys.exit(
            f"Stopped, nothing was changed: {FOLDER.as_posix()} already has "
            f"{', '.join(existing)}.\nTo collect again, move these files to another folder in data/."
        )


class Pacer:
    """Pause before every request the library makes, and count them.

    The library can send several requests in one call and has its own retries, both without
    a pause. Wrapping its lowest-level function is the only way to cover all of them, which
    is why requirements.txt fixes the library version.
    """

    def __init__(self):
        self.requests = 0
        self.send = scraper_request._urlopen
        scraper_request._urlopen = self.paced_send
        scraper_request.MAX_RETRIES = 1  # try_request handles the retries

    def paced_send(self, *args, **kwargs):
        time.sleep(PAUSE)
        self.requests += 1
        return self.send(*args, **kwargs)


def try_request(function, *args, **kwargs):
    """Call the library, and stop the program if it keeps failing."""
    for wait in (*RETRY_WAITS, None):
        try:
            return function(*args, **kwargs)
        except NotFoundError:
            raise  # trying again would not help
        except Exception as error:
            if wait is None:
                sys.exit(f"Stopped, nothing was saved. The request kept failing: {error}")
            print(f"  Request failed ({error}). Trying again in {wait} seconds.")
            time.sleep(wait)


def check_titles(apps):
    """Stop if a package ID does not belong to the expected app."""
    for package, name in apps.items():
        try:
            title = try_request(app, package, lang=LANGUAGE, country=COUNTRY)["title"]
        except NotFoundError:
            sys.exit(f"Stopped: {package} ({name}) was not found on Google Play.")
        if " ".join(name.lower().split()) not in " ".join((title or "").lower().split()):
            sys.exit(
                f"Stopped: {package} is called '{title}' on Google Play, not '{name}'.\n"
                f"Check the ID, or correct the name in {APPS.as_posix()}."
            )


def clean_text(text):
    """Remove characters that Excel does not accept, and spaces around the text."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return ILLEGAL_CHARACTERS_RE.sub("", text).strip()


def collect_app(package, name, cutoff, pacer):
    """Read the reviews of one app, newest first, until the cutoff date."""
    rows, token, oldest = [], None, None
    first_request = pacer.requests
    while True:
        page, token = try_request(
            reviews,
            package,
            lang=LANGUAGE,
            country=COUNTRY,
            sort=Sort.NEWEST,
            count=PAGE_SIZE,
            continuation_token=token,
        )
        for review in page:
            # The library gives local time. UTC gives the same date on any computer.
            oldest = review["at"].astimezone(timezone.utc).date()
            text = clean_text(review["content"])
            # Copy only these fields: names, photos and review IDs are left behind
            if oldest >= cutoff and MIN_CHARS <= len(text) <= MAX_CHARS:
                rows.append(
                    {
                        "app": name,
                        "date": oldest.isoformat(),
                        "app_version": review["appVersion"] or "",
                        "text": text,
                        "stars": review["score"],
                    }
                )
        used = pacer.requests - first_request
        if oldest and oldest < cutoff:
            reason = f"reached the {MONTHS}-month limit"
        elif token.token is None:
            reason = "Google Play has no more reviews"
        elif used >= MAX_REQUESTS:
            reason = f"stopped at {MAX_REQUESTS} requests, so older months are missing"
        else:
            continue
        print(f"{name}: {len(rows)} reviews kept, {used} requests, back to {oldest} ({reason})")
        return rows


def remove_duplicates(rows):
    """Keep only the newest copy of each text, across all apps."""
    table = pd.DataFrame(rows, columns=["app", "date", "app_version", "text", "stars"])
    table = table.sort_values("date", ascending=False, kind="stable")
    return table[~normalize(table["text"]).duplicated()].to_dict("records")


def quotas(total, names):
    """Divide a total equally among the apps. Any remainder goes to the first ones."""
    share, remainder = divmod(total, len(names))
    return {name: share + (position < remainder) for position, name in enumerate(names)}


def spread_by_month(rng, rows, size):
    """Draw reviews taking one from each month in turn, until there are enough."""
    months = {}
    for row in rng.sample(rows, len(rows)):
        months.setdefault(row["date"][:7], []).append(row)
    chosen = []
    while len(chosen) < size and any(months.values()):
        for month in sorted(months):
            if months[month] and len(chosen) < size:
                chosen.append(months[month].pop())
    return chosen


def split(rng, rows, names):
    """Draw the test set first, then the training set from what is left."""
    test, training = [], []
    test_quotas, training_quotas = quotas(TEST_SIZE, names), quotas(TRAINING_SIZE, names)
    for name in names:
        available = [row for row in rows if row["app"] == name]
        size = test_quotas[name]
        if len(available) < size:
            sys.exit(
                f"Stopped, nothing was saved: {name} has only {len(available)} usable "
                f"reviews, and the test set needs {size}."
            )
        rng.shuffle(available)
        test += available[:size]
        chosen = spread_by_month(rng, available[size:], training_quotas[name])
        training += chosen
        missing = training_quotas[name] - len(chosen)
        note = f" ({missing} fewer than planned)" if missing else ""
        print(f"{name}: {size} for testing, {len(chosen)} for training{note}")
    rng.shuffle(test)
    rng.shuffle(training)
    for number, row in enumerate(test, start=1):
        row["case"] = f"t{number:03d}"
    for number, row in enumerate(training, start=1):
        row["case"] = f"p{number:05d}"
    return test, training


def save(test, training):
    """Write everything to a temporary folder first, so a failure leaves no partial result."""
    with tempfile.TemporaryDirectory(dir=DATA) as temporary:
        temporary = Path(temporary)
        for name, rows in (("test", test), ("training", training)):
            save_csv(temporary / f"{name}.csv", COLUMNS, rows)
            save_csv(temporary / f"{name}_stars.csv", ["case", "stars"], rows)
        # Google Play reviews have no title, so that column stays empty
        save_sheet(temporary / "test_labels.xlsx", [{**row, "title": ""} for row in test])
        stop_if_collected()  # check again, because collecting takes a while
        for name in OUTPUTS:
            (temporary / name).rename(FOLDER / name)


def main():
    sys.stdout.reconfigure(errors="replace")  # an unusual character must not stop the run
    apps, _ = read_apps()
    stop_if_collected()

    today = pd.Timestamp(datetime.now(timezone.utc).date())
    cutoff = (today - pd.DateOffset(months=MONTHS)).date()
    pacer = Pacer()
    check_titles(apps)
    collected = []
    for package, name in apps.items():
        collected += collect_app(package, name, cutoff, pacer)

    unique = remove_duplicates(collected)
    print(f"\n{len(collected)} reviews kept, {len(collected) - len(unique)} duplicates removed")
    test, training = split(random.Random(SEED), unique, list(apps.values()))
    save(test, training)
    print(f"\nSaved {len(test)} test and {len(training)} training reviews in {FOLDER.as_posix()}")
    print("Open test_stars.csv only after labeling.")


if __name__ == "__main__":
    main()
