# Data

Raw data is not committed to the repo.

- **Synthetic (default)**: `python -m src.generate_data` writes `data/synthetic_reviews.csv`
- **YelpChi (planned)**: Rayana & Akoglu, KDD 2015. Available on request from the authors (https://odds.cs.stonybrook.edu/?p=552). Place files in `data/yelpchi/` and use `source="yelpchi"` in `src/data_loader.py`.

## Schema used by the pipeline
| column | meaning |
|---|---|
| review_id | unique id |
| reviewer_id | reviewer identifier |
| product_id | product / business identifier |
| rating | 1-5 stars |
| date | review date |
| text | review text |
| label | 1 = fake/suspicious, 0 = genuine |
