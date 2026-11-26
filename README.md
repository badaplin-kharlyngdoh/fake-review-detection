# Fake Product Review Detection

Flags suspicious product reviews by combining text features (TF-IDF, sentiment) with reviewer behaviour signals.
**Stack**: Python, NLP, scikit-learn | **Type**: Pair project | **Team**: <your name>, <partner name>

> **Data status**: results below use a **synthetic** dataset. Real-data results (YelpChi) will replace them once available.

## Problem
Fake reviews mislead buyers and distort ratings. Text alone misses coordinated spammers, and behaviour alone misses single-review fraud, so this project tests both and their combination.

## Data
- **Source**: synthetic generator (`src/generate_data.py`); YelpChi planned (see `data/README.md`)
- **Size**: <n> reviews, <n> reviewers
- **Class balance**: <x>% fake
- **Noise**: <x>% label noise, <x>% text-style overlap between fake and genuine

## Approach
- **Text features**: TF-IDF (1-2 grams), VADER sentiment, review length, exclamation count
- **Behaviour features**: reviews per reviewer, mean rating, extreme-rating ratio, max reviews in 3 days (burst), deviation from product average rating
- **Models**: Logistic Regression, Random Forest (both `class_weight="balanced"`)
- **Split**: grouped by reviewer (80/20), so no reviewer appears in both train and test
- **Comparison**: text-only vs behaviour-only vs combined

## Results
| Features | Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| text | LogReg | <> | <> | <> | <> |
| behaviour | LogReg | <> | <> | <> | <> |
| combined | RandomForest | <> | <> | <> | <> |

Fill from `reports/results.csv` after running `python -m src.train`.

**Interpretation**: <what combined features added over each alone>

## Challenges
- **Class imbalance**: handled with class weights, stratified-by-group splits, and PR-AUC alongside F1
- **Noisy labels**: <how labels were produced and why they are only a proxy for ground truth>
- **Synthetic limits**: the generator encodes assumptions about spammer behaviour, so scores overstate real-world performance

## How to run
```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.train
```

## Repo structure
```
src/        data generation, loading, features, training
data/       data docs (raw files are gitignored)
notebooks/  EDA and experiments
reports/    results.csv and figures
```
