import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

TEXT_NUM = ["sentiment", "text_len", "exclaim_count"]
BEHAVIOUR = ["reviewer_n_reviews", "reviewer_mean_rating", "reviewer_extreme_ratio",
             "reviewer_max_per_3d", "rating_dev"]


def add_text_features(df):
    df = df.copy()
    sia = SentimentIntensityAnalyzer()
    df["sentiment"] = df["text"].map(lambda t: sia.polarity_scores(t)["compound"])
    df["text_len"] = df["text"].str.split().str.len()
    df["exclaim_count"] = df["text"].str.count("!")
    return df


def _max_in_window(dates, days=3):
    d = np.sort(dates.values.astype("datetime64[D]").astype(int))
    return int((np.searchsorted(d, d + days, side="left") - np.arange(len(d))).max())


def add_behaviour_features(df):
    df = df.copy()
    prod_mean = df.groupby("product_id")["rating"].transform("mean")
    df["rating_dev"] = (df["rating"] - prod_mean).abs()
    g = df.groupby("reviewer_id")
    df["reviewer_n_reviews"] = g["review_id"].transform("count")
    df["reviewer_mean_rating"] = g["rating"].transform("mean")
    df["reviewer_extreme_ratio"] = df["rating"].isin([1, 5]).groupby(df["reviewer_id"]).transform("mean")
    burst = g["date"].apply(_max_in_window)
    df["reviewer_max_per_3d"] = df["reviewer_id"].map(burst)
    return df


def build_features(df):
    return add_behaviour_features(add_text_features(df))
