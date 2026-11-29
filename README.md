# Fake Product Review Detection

Flags suspicious product reviews by combining text features (TF-IDF, sentiment) with reviewer behaviour signals.
**Stack**: Python, NLP, scikit-learn |

> **Data status**: results below use a **synthetic** dataset. Real-data results (YelpChi) will replace them once available.

## Problem
Fake reviews mislead buyers and distort ratings. Text alone misses coordinated spammers, and behaviour alone misses single-review fraud, so this project tests both and their combination.

## Data
- **Source**: synthetic generator (`src/generate_data.py`); YelpChi planned (see `data/README.md`)
- **Size**: 12,057 reviews, 3,000 reviewers
- **Class balance**: 17.4% fake (after label noise)
- **Noise**: 5% of labels flipped; 25% of fake and 10% of genuine reviews use the opposite text style
- **Spammer share**: 15% of reviewers

## Approach
- **Text features**: TF-IDF (1-2 grams), VADER sentiment, review length, exclamation count
- **Behaviour features**: reviews per reviewer, mean rating, extreme-rating ratio, max reviews in 3 days (burst), deviation from product average rating
- **Models**: Logistic Regression, Random Forest (both `class_weight="balanced"`)
- **Split**: grouped by reviewer (80/20), so no reviewer appears in both train and test
- **Comparison**: text-only vs behaviour-only vs combined

## Results
| Features | Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| text | LogReg | 0.525 | 0.592 | 0.557 | 0.457 |
| text | RandomForest | 0.524 | 0.511 | 0.518 | 0.428 |
| behaviour | LogReg | 0.415 | 0.705 | 0.523 | 0.480 |
| behaviour | RandomForest | 0.503 | 0.651 | 0.568 | 0.486 |
| combined | LogReg | 0.492 | 0.739 | 0.591 | 0.656 |
| combined | RandomForest | 0.652 | 0.574 | 0.611 | 0.655 |

**Interpretation**:
- **Best overall**: combined features, with the highest F1 (0.611, Random Forest) and PR-AUC (0.656)
- **Biggest gain**: PR-AUC rises from about 0.43-0.49 (single feature sets) to about 0.66 (combined), so text and behaviour signals complement each other
- **Trade-off**: combined LogReg favours recall (0.739), combined Random Forest favours precision (0.652)
- **Caveat**: scores are on synthetic data and overstate real-world performance
![PR curves](reports/figures/pr_curves.png)
![Feature importance](reports/figures/feature_importance.png)

## Challenges
- **Class imbalance**: handled with class weights, stratified-by-group splits, and PR-AUC alongside F1
- **Noisy labels**: Synthetic labels come from a rule-based generator with 5% random flips, standing in for the proxy labels (Yelp filter) planned for the real data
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
