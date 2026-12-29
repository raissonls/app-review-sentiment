# App review sentiment

A study project: classify the sentiment of Android app reviews, and use an evaluation (eval) to find out which model is accurate enough at the lowest cost.

**Accuracy floor:** 80%, or at most 4 mistakes in 20. Apps get many reviews, so a few mistakes are not a big problem. More than 20% wrong is too much.

## Steps

- [x] 1. Label 20 reviews by hand, without seeing the star ratings
- [x] 2. Compare the labels with the star ratings
- [x] 3. Write the code that grades the answers
- [ ] 4. Train a first model
- [ ] 5. Test Claude on the same cases
- [ ] 6. Choose a model by the floor, then by cost
- [ ] 7. Run a quick eval on every pull request

## Labeling rules

1. If a review has both praise and complaints, the main problem decides.
2. If the text shows no clear opinion, the label is neutral.

The labels are in `labels.csv`, with the reason for each one.

## How to run

```bash
pip install -r requirements.txt
python src/prepare_sample.py  # download the reviews
python src/grade.py           # compare the star ratings with the labels
```

The first script creates a `data/` folder with three files:

- `labels.xlsx`: the sheet to fill in with the sentiment
- `sample.csv`: the 20 reviews, with the app each one is about
- `stars.csv`: the star rating of each one. Open it only after labeling.

Running it again keeps a `labels.xlsx` that already exists, so your labels are safe.

## Results

| Answers | Accuracy | Passes the 80% floor? |
|---|---|---|
| Star ratings | 65% (13 of 20) | No |

The stars rate the whole experience, while the labels only consider the text, so the two often differ.

## Data

[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), from the McAuley Lab: the Software category, keeping only Android app store products. The reviews are in English.

- The sample is random, with no quotas, so its mix of praise and complaints is close to the real one.
- Only reviews with 20 to 400 characters are included, to keep reading quick. Longer ones are left out.
- Review texts are not stored on GitHub. The script downloads the data and draws the same 20 again.
