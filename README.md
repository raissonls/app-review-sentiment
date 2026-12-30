# App review sentiment

A study project: classify the sentiment of Android app reviews, and use evaluations (evals) to find out which model is accurate enough at the lowest cost.

It has three stages. The first two were made to practice a course, and the third one was my own idea:

1. **Choose a model**, with 20 Amazon reviews. Course: [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals).
2. **Test a no-cost model on current reviews**, with 100 Google Play reviews and safer ways of working with Claude Code. Course: [Claude Code in action](https://academy.claude.com/courses/claude-code-in-action).
3. **Look for a better no-cost model**, with two free models that already learned English. Part of the reviews was hidden to compare the models with more precision.

## TL;DR

- **Question:** which model can judge the sentiment of app reviews well enough, at the lowest cost?
- **Tests:** 20 and then 100 real reviews, labeled by hand before seeing any model's answer. Stage 3 also used 1,690 hidden reviews, with the star ratings as the right answers, to choose which model would take the 100-case test.
- **Bar to pass:** at least 80% correct.

| Who answered | Stage 1: 20 Amazon reviews | Stages 2 and 3: 100 Google Play reviews | Estimated cost per correct answer (stage 1) |
|---|---|---|---|
| Star ratings | 65% | 90% | - |
| Trained model (TF-IDF + logistic regression) | 75% | 83% | - |
| Same model, trained on Google Play stars | Not tested | 83% | - |
| **C2: fine-tuned DistilBERT (stage 3)** | Not tested | **88%** | - |
| Claude Haiku 5.5 | 90% | 88% | $0.0002 |
| Claude Sonnet 5.6 | 90% | Not tested | $0.0041 |
| Claude Opus 5.6 | 85% | Not tested | $0.0084 |

- **Stage 1 answer:** Claude Haiku 5.5, the cheapest model that passed. The trained model did not pass.
- **Stage 2 answer:** the same trained model, with no cost per review, passed with 83%. Haiku's lead may be chance.
- **Stage 3 answer:** C2, a DistilBERT model fine-tuned on Google Play stars, got 88%. It missed the first bar, suggested by Claude, and I changed the rule before the final score. [The full story is below](#the-rule-change).
- **Final answer:** use C2 to tell positive from negative reviews. It has no cost per review, and the same score as Claude Haiku in the 100-case test.
- **Conclusion:** for store reviews, follow the stars for the trend, and use the text to find the reasons behind low and high ratings.
- **Limits:** both hand-labeled tests are small. The margin is about 7 points with 100 cases, and much larger with 20, so C2's lead over the 83% models may be chance. C2 almost never recognizes neutral reviews. The two tests have different reviews, so a higher score in the second one does not mean that a model improved.

## Who did what

- **Me:** labeled the 120 reviews, set the 80% floor, decided on the labeling rules, noticed a privacy risk in a plan before any code existed, had the idea for stage 3 (hiding part of the reviews to compare models with more precision), questioned the 3-point bar and changed the rule, reviewed the plans and the code, and approved each step.
- **Claude:** wrote the code and this README, and suggested the labeling rules and the 3-point bar of stage 3.

## What I practiced from Claude Code in action

| From the course | In this project |
|---|---|
| Plan mode | The review collection and the model comparisons were planned and reviewed before any code |
| `CLAUDE.md` | [Five short project rules](CLAUDE.md), such as keeping review texts only in `data/` |
| Skills | [verify-before-commit](.claude/skills/verify-before-commit/SKILL.md) checks the changes and shows the evidence for each step |
| Hooks | A [Claude Code hook](.claude/hooks/guard_commit.py) blocks commits and pushes with private terms. [Git hooks](.githooks) do the same for commits made by hand |
| Running Claude from a script | `ask_claude.py` and `ask_haiku.py` call Claude Code without opening a conversation |
| Code review | `/code-review` found gaps in the private check, such as encoded text, and they were fixed |
| Verifying the work | Read the diff before the summary, and run the checks before every commit |

## Accuracy floor

80%, or at most 4 mistakes in 20 and 20 mistakes in 100. Apps get many reviews, so a few mistakes are not a big problem. More than 20% wrong is too much.

## How we decided

This flowchart, from my course notes, guided stage 1. The green steps are the path we followed. It ends at choosing the model, because nothing here runs in production. The trained model was tested first and did not pass, so "the cheapest model" is the cheapest of the three Claude models.

```mermaid
flowchart TD
    A["Define the task and the impact of a mistake"] --> B["Set the accuracy floor (most mistakes allowed)"]
    B --> C["Collect 20 to 50 real cases and write the right answers"]
    C --> D{"Is there only one right answer?"}
    D -->|Yes| D1["Code grades the answers"]
    D -->|"No, it is free text"| D2["An AI judge grades, and a person checks a sample"]
    D1 --> E["Run all the cases on each model"]
    D2 --> E
    E --> F{"Did the cheapest model pass the floor?"}
    F -->|Yes| Z(["Choose it and put it to use"])
    F -->|No| G{"Does changing the prompt still improve the score?"}
    G -->|"Yes, or not tried yet"| H["Read the mistakes, find the pattern and adjust the prompt"]
    H --> E
    G -->|No| I{"Did another model pass the floor?"}
    I -->|"Yes, use the cheapest of them"| Z
    I -->|No| J["Do not launch yet: rethink the task or keep a person reviewing"]

    classDef path fill:#d4f4dd,stroke:#2e7d32,color:#1b3a20
    class A,B,C,D,D1,E,F,Z path
```

## Steps

**Stage 1: choose a model**

- [x] 1. Label 20 reviews by hand, without seeing the star ratings
- [x] 2. Compare the labels with the star ratings
- [x] 3. Write the code that grades the answers
- [x] 4. Train a first model
- [x] 5. Test Claude on the same cases
- [x] 6. Choose a model by the floor, then by cost
- [x] 7. Run a quick eval before every change

**Stage 2: test it on Google Play reviews**

- [x] 1. Plan the collection, and keep the list of apps private
- [x] 2. Collect the reviews and split them into test and training
- [x] 3. Write the project rules, the verification skill and the hooks
- [x] 4. Label 100 reviews by hand, without seeing the star ratings
- [x] 5. Freeze the labels and measure the current model
- [x] 6. Compare it with a model trained on Google Play stars and with Claude Haiku

**Stage 3: look for a better no-cost model**

- [x] 1. Hide 20% of the training reviews, and set the rule to choose a model
- [x] 2. Compare word counting with two models that already learned English
- [x] 3. Repeat the comparison once, without class weights
- [x] 4. Change the rule, before the final score
- [x] 5. Grade the chosen model once on the 100 labels

## Labeling rules

1. If a review has both praise and complaints, the main problem decides.
2. If the text shows no clear opinion, the label is neutral.
3. If the text only states a fact, a problem caused by the app is negative and an app that worked is positive. If it is not possible to tell, it is neutral.

Rules 1 and 2 come from stage 1. Rule 3 was added in stage 2, after labeling the first 10 of the 100 reviews.

The labels of the 20 reviews are in `labels.csv`, with the reason for each one. The labels of the 100 reviews stay out of this repository, like the reviews.

## How to run

First, create a virtual environment in the project folder:

```bash
python -m venv .venv
```

Then activate it. Do this again in each new terminal, before running any script in this README:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Git Bash): `source .venv/Scripts/activate`
- macOS and Linux: `source .venv/bin/activate`

With it active, install the libraries and run the scripts of stage 1:

```bash
pip install -r requirements.txt
python src/prepare_sample.py  # download the reviews
python src/grade.py           # compare the star ratings with the labels
python src/train_model.py     # train the model and grade it
python src/compare_models.py  # compare versions of the model
python src/ask_claude.py      # test Claude (needs Claude Code, signed in)
python src/quick_eval.py      # check that the model chosen in stage 1 still passes the floor
```

The quick eval is here for educational purposes: it shows how a check before each change works, but it is not meant to run often.

The first script creates a `data/` folder with three files:

- `labels.xlsx`: the sheet to fill in with the sentiment
- `sample.csv`: the 20 reviews, with the app each one is about
- `stars.csv`: the star rating of each one. Open it only after labeling.

Running it again keeps a `labels.xlsx` that already exists, so your labels are safe.

## Stage 2: Google Play reviews

The goal of this stage was a no-cost model that passes the floor on current reviews from a chosen group of apps. It does not change the 20 cases or the results of stage 1.

### Collecting the reviews

The apps are listed in a private file, `data/google_play/apps.txt`. Git ignores it, so create your own:

```
com.spotify.music | Spotify
com.duolingo | Duolingo
private-word | example
```

Each `private-word` line has a word that must not appear in this repository. There can be several. They match as whole words, so add plurals on their own lines.

```bash
python src/collect_google_play.py  # collect the reviews and split them
python src/check_split.py          # check the saved files
python src/check_private.py        # before every commit and push: search for private terms
```

The first script saves these files in `data/google_play/`, also ignored by Git:

- `test_labels.xlsx`: the sheet to fill in with the sentiment of 100 reviews
- `test.csv` and `training.csv`: the app, date, app version and text of each review
- `test_stars.csv` and `training_stars.csv`: the star ratings. Open the test one only after labeling.

How it works:

- It uses [google-play-scraper](https://github.com/JoMingyu/google-play-scraper), an unofficial library, and reads reviews in English from the US store. It pauses for 2 seconds before each request.
- It aims for 10,000 training reviews from the last 12 months. Each app has the same share, spread across the months. If an app has too few, the others do not fill the gap.
- The test set has the same number of reviews from each app, drawn at random.
- Repeated texts are removed before the split, so no text is in both sets.
- Names, photos and review IDs are not saved.
- Only reviews with 20 to 400 characters are included, so very short ones such as "Great app" are left out.
- Each app is limited to 150 requests. For an app with many reviews, the oldest months may be missing, and the script says so.
- If any of these files already exists, it stops without changing anything. New reviews appear every day, so collecting again would give a different split.

### Measuring the baseline

After filling in the sheet, check the labels and measure the current model on them:

```bash
python src/freeze_labels.py  # check the labels and save a frozen copy
python src/baseline.py       # grade the star ratings and the current model
```

The first script never changes the sheet. It saves the labels in `data/google_play/test_labels_frozen.csv`, and stops if that file already exists. The second one needs the files created by `prepare_sample.py` and `train_model.py`, and prints only totals.

### Comparing three options

These scripts compare the current model, a new model with the same settings trained only on Google Play stars, and Claude Haiku:

```bash
python src/ask_haiku.py        # ask Claude Haiku (100 calls, needs Claude Code, signed in)
python src/compare_options.py  # train the new model and grade the three options
```

- The first script sends the 100 review texts to Claude, without the app names, stars or labels. Its prompt has the three labeling rules. The answers are saved in `data/google_play/haiku_answers.csv`, and running it again asks only for the missing cases.
- The second one makes no calls and prints only totals. It also shows the accuracy without the first 10 cases, because labeling rule 3 came from them.

## Stage 3: models that already learned English

This stage uses the files of stages 1 and 2, and needs three more libraries. The libraries and the two models are a download of about 2.4 GB. The PyTorch version in the file is for NVIDIA GPUs.

```bash
pip install -r requirements-stage3.txt
python src/compare_pretrained.py --download  # download the two models, only once
python src/compare_pretrained.py             # first round: train and compare A, B and C
python src/compare_unweighted.py             # last round: train A2 and C2, without class weights
python src/grade_winner.py                   # grade C2 once on the 100 labels
```

- Apart from the `--download` step, the scripts run in offline mode, so no review text leaves the computer.
- The split, the answers and the models are saved in `data/google_play/stage3/`, also ignored by Git.
- Each script stops if its answers already exist, so a result is not replaced and C2 is graded only once.
- Training C2 took about 2 minutes on a laptop GPU with 6 GB.

## Automatic private checks

Hooks run `src/check_private.py` automatically and stop the action if it finds a private term:

- **Claude Code hook** (`.claude/hooks/guard_commit.py`): runs before Claude commits or pushes. It also checks the command itself, including a commit message written in it.
- **Git hooks** (`.githooks/pre-commit` and `.githooks/pre-push`): run on every commit and push, no matter who makes them. A new commit message is only checked at the push.

The Git hooks need the virtual environment and `apps.txt`. Turn them on once in each clone:

```bash
git config core.hooksPath .githooks
```

## Results of stage 1: 20 Amazon reviews

| Answers | Accuracy | Passes the 80% floor? |
|---|---|---|
| Always "positive" | 55% (11 of 20) | No |
| Star ratings | 65% (13 of 20) | No |
| Trained model | 75% (15 of 20) | No |
| Claude Haiku 5.5 | 90% (18 of 20) | Yes |
| Claude Sonnet 5.6 | 90% (18 of 20) | Yes |
| Claude Opus 5.6 | 85% (17 of 20) | Yes |

The stars rate the whole experience, while the labels only consider the text, so the two often differ.

### The trained model

It is a classic machine learning model: TF-IDF turns words and word pairs into numbers, and a logistic regression learns their weights. It learned from the star ratings of about 34,000 other reviews. Any review with the same text as one of the 20 was removed from the training.

```mermaid
flowchart TD
    subgraph train ["Training"]
        A["Amazon reviews of Android apps"] --> B["Keep reviews with 20 to 400 characters"]
        B --> C["Remove any review that is also in the test"]
        C --> D["Turn stars into sentiment<br/>1-2 negative, 3 neutral, 4-5 positive"]
        D --> E["Join title and text"]
        E --> F["TF-IDF: turn words and word pairs into numbers"]
        F --> G["Logistic regression: learn the weight of each one<br/>(rarer sentiments count more)"]
    end
    subgraph test ["Test"]
        H["20 reviews, title and text only"] --> M(["Trained model"])
        M --> P["Predicted sentiment"]
        P --> Q["Compare with the hand-written labels"]
        Q --> R["15 of 20 right (75%): below the 80% floor"]
    end
    G --> M
```

It missed all 3 neutral cases (r04, r08 and r12), plus r09 and r10.

### Comparing versions

These versions were compared on 6,818 training reviews set aside for validation. The right answers here are the star ratings, not the labels, so these numbers cannot be compared with the table above. The margin of each accuracy is about 1 point.

| Version | Accuracy | Negative found | Neutral found | Positive found |
|---|---|---|---|---|
| Always "positive" | 71.4% | 0.0% | 0.0% | 100.0% |
| **Current: words and pairs, balanced** | 81.8% | 81.4% | 46.8% | 86.6% |
| Current, not balanced | 85.0% | 74.4% | 16.4% | 97.0% |
| Groups of up to 3 words, balanced | 82.1% | 81.2% | 46.2% | 87.2% |
| Words and pieces of words, balanced | 81.8% | 79.2% | 46.9% | 87.1% |
| Words and pieces of words, not balanced | 85.3% | 77.9% | 18.4% | 96.2% |

The current model stays. Without balancing, accuracy goes up, but most neutral reviews are missed. The extra features change little.

One tuned version without balancing was also graded on the 20 labels, and got 70% (14 of 20). So these 20 cases are no longer completely new for this choice.

### Claude

The prompt has the first two labeling rules and no examples. Using test cases as examples would give away the answers.

| Model | Estimated cost per correct answer |
|---|---|
| Claude Haiku 5.5 | $0.0002 |
| Claude Sonnet 5.6 | $0.0041 |
| Claude Opus 5.6 | $0.0084 |

The costs are estimates from Claude Code and include the text it adds to each request. Use them to compare the three models, not as exact prices.

The comparison with the trained model is not fully equal: Claude got the labeling rules, while the trained model learned only from the stars.

Every model missed r04 and r10. The labels were not changed after seeing the answers.

### Choice

**Claude Haiku 5.5.** The three Claude models pass the floor, and Haiku has the lowest cost per correct answer. With 20 cases, a difference of one mistake does not show that one model is more accurate than another.

## Results of stage 2: 100 Google Play reviews

These are the totals for 100 other reviews, also labeled by hand. They are separate from the 20-case results above.

| Answers | Accuracy | Passes the 80% floor? |
|---|---|---|
| Always "negative" | 49% | No |
| Current model (the one from stage 1) | 83% | Yes |
| Model trained on Google Play stars | 83% | Yes |
| Claude Haiku 5.5 | 88% | Yes |
| Star ratings | 90% | Yes |

- **The goal was met:** the current model has no cost per review and is above 80%. The margin is about 7 points, so its true accuracy could still be below the floor.
- **Haiku's lead over the current model may be chance.** With 100 cases, a difference of 5 points is too small to be sure.
- **Conclusion:** for store reviews, follow the stars for the trend, and use text classification to find the reasons behind low and high ratings. Finding the reasons is a next step, not tested here.

## Results of stage 3: models that already learned English

The 100-case test has a margin of about 7 points, too wide to compare similar models. So 20% of the Google Play training reviews were hidden: 1,690 reviews that no version saw during training. With them, the margin is less than 2 points.

**The right answers here are the star ratings, not the hand-written labels.** These scores cannot be compared with the ones on the 100 labels.

### The five versions

All of them learned from the stars of the same 6,758 reviews:

- **A:** the current method, TF-IDF with a balanced logistic regression.
- **B:** MiniLM, not changed, turns each text into numbers, and a balanced logistic regression learns from them.
- **C:** DistilBERT, fine-tuned with balanced class weights.
- **A2 and C2:** the same as A and C, without class weights. They came in a last round, because C was answering neutral too often.

| On the 1,690 hidden reviews | A | A2 | B | C | C2 |
|---|---|---|---|---|---|
| Accuracy | 86.7% | 87.6% | 79.2% | 83.5% | **89.5%** |
| Correct answers | 1,465 | 1,481 | 1,338 | 1,411 | **1,512** |
| Negative found (of 686) | 614 | 617 | 538 | 603 | **646** |
| Neutral found (of 81) | 26 | 0 | 35 | **43** | 7 |
| Positive found (of 923) | 825 | **864** | 765 | 765 | 859 |
| Negative and positive confused | 107 | 128 | 64 | **56** | 89 |
| Wrong neutral answers | 63 | 0 | 242 | 185 | 15 |

A2 has no wrong neutral answers because it never answers neutral.

Without class weights, DistilBERT went from 83.5% to 89.5%, but it almost stopped answering neutral.

### The rule change

1. **First rule, set before training:** a new model needed at least 3 points more than word counting, which is 51 more correct answers, and at least as many negatives found.
2. **C2 missed it.** It had 31 more correct answers than A2, the better of the two word counting versions.
3. **I changed the rule after seeing these results, and before the final score.** The 3-point bar assumed that the extra cost of C2 mattered, but for me it is close to zero. The new rule: C2 is chosen if it gets at least 83 of the 100 labels right, like the current model.
4. **C2 then got 88 of 100.** It was graded once, and nothing changed after that.

### C2 on the 100 labels

| | C2 |
|---|---|
| Accuracy | 88% (88 of 100) |
| Negative found | 43 of 49 |
| Neutral found | 0 of 5 |
| Positive found | 45 of 46 |

- **The lead may be chance.** Only C2 was right in 10 cases, and only the current model in 5. That difference is too small to be sure.
- **C2 almost never recognizes neutral reviews:** 7 of 81 hidden ones, and 0 of 5 here.
- **The hidden reviews were used twice.** The idea for the last round came from the first one, so C2's score on them may be a little optimistic.

### Final choice

**C2, to tell positive from negative reviews.** It has no cost per review, and the same score as Claude Haiku in the 100-case test. It is not a good choice for finding neutral reviews.

## Flowcharts of the process

These are the steps that repeated during stages 2 and 3. Each flowchart says when to use it.

### 1. Making a change

**When to use:** for every new script or change to the project.

```mermaid
flowchart TD
    A["Write the goal and the limits"] --> B["Claude plans, without editing"]
    B --> C{"Is the plan clear and safe?"}
    C -->|No| C1["Ask for changes"]
    C1 --> B
    C -->|Yes| D["Claude writes and runs the code"]
    D --> E["Read the diff and run the checks"]
    E --> F{"Is everything right?"}
    F -->|No| F1["Ask for a fix"]
    F1 --> D
    F -->|Yes| G(["I approve the commit, then the push"])
```

### 2. Building a fair test

**When to use:** before comparing models, or when the kind of data changes.

```mermaid
flowchart TD
    A["Collect reviews and remove repeated texts"] --> B["Split them: 100 for the test, the rest for training"]
    B --> C["Label the first 10 without seeing the stars"]
    C --> D{"Did any case raise a doubt?"}
    D -->|Yes| D1["Write or adjust a labeling rule"]
    D1 --> D2["Check the first 10 again"]
    D2 --> E["Label the others with the same rules"]
    D -->|No| E
    E --> F["Check the sheet and freeze the labels"]
    F --> G(["Measure the current model: this is the baseline"])
```

After the freeze, a label does not change because a model or a star rating disagreed.

### 3. Keeping private information out of GitHub

**When to use:** on every commit and push. The hooks do it automatically.

```mermaid
flowchart TD
    A{"Who runs the commit or push?"}
    A -->|Claude Code| B["Claude Code hook checks the project and the command"]
    A -->|"Me, in the terminal"| C["Git hook checks the project"]
    B --> D{"Private term found?"}
    D -->|Yes| X(["Blocked: remove it and try again"])
    D -->|No| C
    C --> E{"Private term found?"}
    E -->|Yes| X
    E -->|No| F(["The commit or push continues"])
```

### 4. Deciding if a model is really better

**When to use:** every time two options have different scores on the same test.

```mermaid
flowchart TD
    S["Ask how much the extra cost matters, then set the bar"] --> A["Decide the settings before seeing the score"]
    A --> B["Grade the options on the same frozen labels"]
    B --> C{"Does it beat always answering the most common class?"}
    C -->|No| C1(["It is not useful yet"])
    C -->|Yes| D["Look at each class: where are the mistakes?"]
    D --> E["Count the cases that only one of them got right"]
    E --> F{"Is the difference clear, or could it be chance?"}
    F -->|"Could be chance"| F1(["Treat them as similar and compare the cost"])
    F -->|Clear| F2(["Prefer the better one, if the cost is worth it"])
```

### 5. Learning from store reviews

**When to use:** when the reviews already have star ratings. This is the conclusion of the project, not something it does today.

```mermaid
flowchart TD
    A["Store reviews with stars and text"] --> B["Stars: follow the trend of each app by month"]
    A --> C["Text: classify the reason for each review"]
    C --> D["Low ratings: what do people complain about?"]
    C --> E["High ratings: what do people like?"]
    D --> F["Check a sample by hand"]
    E --> F
    B --> G(["See what changed, when and why"])
    F --> G
```

## Data

**Stage 1:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), from the McAuley Lab: the Software category, keeping only Android app store products. The reviews are in English.

- The sample is random, with no quotas, so its mix of praise and complaints is close to the real one.
- Only reviews with 20 to 400 characters are included, to keep reading quick. Longer ones are left out.
- Review texts are not stored on GitHub. The script downloads the data and draws the same 20 again.

**Stage 2:** Google Play reviews in English, from the US store. The list of apps, the texts and the labels are private, so this repository only has the code and the totals.

**Stage 3:** the same Google Play reviews. The 8,448 training reviews were split into 6,758 to train and 1,690 hidden, with the same mix of negative, neutral and positive, and the 100 labeled reviews stayed apart until the final grade. The two models are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased), both free to use under the Apache 2.0 license. The trained models are not in this repository.
