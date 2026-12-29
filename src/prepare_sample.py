"""Sample 20 Android app reviews and create the labeling sheet.

Source: Amazon Reviews 2023 (McAuley Lab), Software category.
Star ratings go to a separate file, so they do not influence the labels.
"""

import csv
import json
import random
import re
import urllib.request
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
REVIEWS = f"{BASE}/review_categories/Software.jsonl"
PRODUCTS = f"{BASE}/meta_categories/meta_Software.jsonl"

SEED = 42  # the same seed always draws the same sample
CHUNKS = 40  # pieces of the file read at random positions
CHUNK_SIZE = 500_000  # bytes per piece
SAMPLE_SIZE = 20
MIN_CHARS, MAX_CHARS = 20, 400

# Amazon fills some titles with the rating, such as "Five Stars", which would give the answer away
RATING_TITLE = re.compile(r"(one|two|three|four|five) stars?", re.IGNORECASE)

DATA = Path("data")


def app_names():
    """Map each Android app store product ID to the app name."""
    apps = {}
    with urllib.request.urlopen(PRODUCTS) as response:
        for row in response:
            product = json.loads(row)
            if product["main_category"] == "Appstore for Android":
                apps[product["parent_asin"]] = product["title"]
    return apps


def read_chunk(start):
    """Read one piece of the file and return only its complete lines."""
    end = start + CHUNK_SIZE - 1
    request = urllib.request.Request(REVIEWS, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request) as response:
        rows = response.read().split(b"\n")
    return [json.loads(row) for row in rows[1:-1]]


def file_size():
    request = urllib.request.Request(REVIEWS, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request) as response:
        return int(response.headers["Content-Range"].split("/")[1])


def collect_candidates(rng, apps):
    """Read random pieces of the file and keep the reviews that pass the filters."""
    limit = file_size() - CHUNK_SIZE
    candidates, seen = [], set()
    for _ in range(CHUNKS):
        for review in read_chunk(rng.randrange(limit)):
            text = review["text"].replace("<br />", "\n").strip()
            if (
                review["parent_asin"] in apps
                and MIN_CHARS <= len(text) <= MAX_CHARS
                and text not in seen
            ):
                seen.add(text)
                title = review["title"].strip()
                if RATING_TITLE.fullmatch(title):
                    title = ""
                candidates.append(
                    {
                        "app": apps[review["parent_asin"]],
                        "title": title,
                        "text": text,
                        "stars": int(review["rating"]),
                    }
                )
    return candidates


def save_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_sheet(path, rows):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Labels"
    sheet.append(["case", "app", "title", "review", "sentiment", "doubt (optional)"])
    for row in rows:
        sheet.append([row["case"], row["app"], row["title"], row["text"]])
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(cell.value, str):
                cell.data_type = "s"  # text starting with "=" must not become a formula
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for column, width in zip("ABCDEF", (7, 30, 28, 80, 14, 34)):
        sheet.column_dimensions[column].width = width
    options = DataValidation(type="list", formula1='"positive,neutral,negative"', allow_blank=True)
    options.error = "Choose positive, neutral or negative."
    sheet.add_data_validation(options)
    options.add(f"E2:E{len(rows) + 1}")
    sheet.freeze_panes = "A2"
    workbook.save(path)


def main():
    DATA.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    apps = app_names()
    candidates = collect_candidates(rng, apps)
    sample = rng.sample(candidates, SAMPLE_SIZE)
    for number, row in enumerate(sample, start=1):
        row["case"] = f"r{number:02d}"

    labels = DATA / "labels.xlsx"
    if not labels.exists():  # never overwrite labels already filled in
        save_sheet(labels, sample)
    save_csv(DATA / "sample.csv", ["case", "app", "title", "text"], sample)
    save_csv(DATA / "stars.csv", ["case", "stars"], sample)
    print(f"{len(apps)} apps, {len(candidates)} candidate reviews, {len(sample)} sampled")


if __name__ == "__main__":
    main()
