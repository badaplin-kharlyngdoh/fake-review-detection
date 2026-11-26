import pandas as pd

REQUIRED = ["review_id", "reviewer_id", "product_id", "rating", "date", "text", "label"]


def load_data(source="synthetic", path=None):
    """Return a DataFrame with the columns in REQUIRED."""
    if source == "synthetic":
        df = pd.read_csv(path or "data/synthetic_reviews.csv", parse_dates=["date"])
    elif source == "yelpchi":
        # TODO: map the YelpChi files to the schema once the dataset arrives
        # (label: filtered -> 1, recommended -> 0).
        raise NotImplementedError("Add the YelpChi adapter after receiving the data.")
    else:
        raise ValueError(f"Unknown source: {source}")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df
