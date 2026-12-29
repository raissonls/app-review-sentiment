# App review sentiment

A study project: classify the sentiment of Android app reviews, and use an evaluation (eval) to find out which model is accurate enough at the lowest cost.

## TL;DR

- **Question:** which model can judge the sentiment of app reviews well enough, at the lowest cost?
- **Test:** 20 real reviews, labeled by hand before seeing any model's answer. Every model takes the same test.
- **Bar to pass:** at least 80% correct.
- **Answer:** Claude Haiku 5.5. It got 18 of 20 right, at about 1/20 of the cost of the next cheapest model that passed.

| Who answered | Accuracy | Passes? | Estimated cost per correct answer |
|---|---|---|---|
| Star ratings | 65% | No | - |
| Trained model (TF-IDF + logistic regression) | 75% | No | - |
| **Claude Haiku 5.5** | **90%** | **Yes** | **$0.0002** |
| Claude Sonnet 5.6 | 90% | Yes | $0.0041 |
| Claude Opus 5.6 | 85% | Yes | $0.0084 |

- **Second test, 100 Google Play reviews:** a trained model with no cost per review got 83%, above the 80% floor. Claude Haiku 5.5 got 88%, but its lead may be chance.
- **Limit:** 20 cases are enough to learn the method, but too few to say that one Claude model is more accurate than another.

## Who did what

I made this project to practice what I learned in the course [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals), working with Claude.

- **Me:** labeled the 20 reviews, set the 80% floor, decided on the labeling rules, reviewed the code and chose the model.
- **Claude:** wrote the code and this README, and suggested the labeling rules.

## Accuracy floor

80%, or at most 4 mistakes in 20. Apps get many reviews, so a few mistakes are not a big problem. More than 20% wrong is too much.

## How we decided

This flowchart, from my course notes, guided the project. The green steps are the path we followed. It ends at choosing the model, because nothing here runs in production. The trained model was tested first and did not pass, so "the cheapest model" is the cheapest of the three Claude models.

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

- [x] 1. Label 20 reviews by hand, without seeing the star ratings
- [x] 2. Compare the labels with the star ratings
- [x] 3. Write the code that grades the answers
- [x] 4. Train a first model
- [x] 5. Test Claude on the same cases
- [x] 6. Choose a model by the floor, then by cost
- [x] 7. Run a quick eval before every change

## Labeling rules

1. If a review has both praise and complaints, the main problem decides.
2. If the text shows no clear opinion, the label is neutral.
3. If the text only states a fact, a problem caused by the app is negative and an app that worked is positive. If it is not possible to tell, it is neutral.

The labels are in `labels.csv`, with the reason for each one.

## How to run

First, create a virtual environment in the project folder:

```bash
python -m venv .venv
```

Then activate it. Do this again in each new terminal, before running any script in this README:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Git Bash): `source .venv/Scripts/activate`
- macOS and Linux: `source .venv/bin/activate`

With it active, install the libraries and run the scripts:

```bash
pip install -r requirements.txt
python src/prepare_sample.py  # download the reviews
python src/grade.py           # compare the star ratings with the labels
python src/train_model.py     # train the model and grade it
python src/compare_models.py  # compare versions of the model
python src/ask_claude.py      # test Claude (needs Claude Code, signed in)
python src/quick_eval.py      # check that the chosen model still passes the floor
```

The quick eval is here for educational purposes: it shows how a check before each change works, but it is not meant to run often.

The first script creates a `data/` folder with three files:

- `labels.xlsx`: the sheet to fill in with the sentiment
- `sample.csv`: the 20 reviews, with the app each one is about
- `stars.csv`: the star rating of each one. Open it only after labeling.

Running it again keeps a `labels.xlsx` that already exists, so your labels are safe.

## Collecting Google Play reviews

The next goal is a low-cost model that passes the floor and follows the sentiment of a chosen group of apps over time. This part only collects the reviews and splits them. It does not change the 20 cases or the results below.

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

### Automatic private checks

Hooks run `src/check_private.py` automatically and stop the action if it finds a private term:

- **Claude Code hook** (`.claude/hooks/guard_commit.py`): runs before Claude commits or pushes. It also checks the command itself, including a commit message written in it.
- **Git hooks** (`.githooks/pre-commit` and `.githooks/pre-push`): run on every commit and push, no matter who makes them. A new commit message is only checked at the push.

The Git hooks need the virtual environment and `apps.txt`. Turn them on once in each clone:

```bash
git config core.hooksPath .githooks
```

## Results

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

## Results on Google Play reviews

These are the totals for 100 other reviews, also labeled by hand. They are separate from the 20-case results above.

| Answers | Accuracy | Passes the 80% floor? |
|---|---|---|
| Always "negative" | 49% | No |
| Current model | 83% | Yes |
| Model trained on Google Play stars | 83% | Yes |
| Claude Haiku 5.5 | 88% | Yes |
| Star ratings | 90% | Yes |

- **The goal was met:** the current model has no cost per review and is above 80%. The margin is about 7 points, so its true accuracy could still be below the floor.
- **Haiku's lead over the current model may be chance.** With 100 cases, a difference of 5 points is too small to be sure.
- **Conclusion:** for store reviews, follow the stars for the trend, and use text classification to find the reasons behind low and high ratings. Finding the reasons is a next step, not tested here.

## Flowcharts of the process

These are the steps that repeated during this stage. Each flowchart says when to use it.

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
    A["Decide the settings before seeing the score"] --> B["Grade the options on the same frozen labels"]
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

[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), from the McAuley Lab: the Software category, keeping only Android app store products. The reviews are in English.

- The sample is random, with no quotas, so its mix of praise and complaints is close to the real one.
- Only reviews with 20 to 400 characters are included, to keep reading quick. Longer ones are left out.
- Review texts are not stored on GitHub. The script downloads the data and draws the same 20 again.
