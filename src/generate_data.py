"""Synthetic fake-review dataset generator.

Spammer reviewers post more reviews in bursts with extreme ratings and
hype-style text. Overlap and label noise are added so the task is not trivial.
"""
import argparse
import numpy as np
import pandas as pd

DISHES = ["pasta", "biryani", "burger", "dosa", "pizza", "noodles", "salad", "coffee"]
DAYS = ["Monday", "Friday", "Saturday", "Sunday"]
GENUINE = [
    "Went on a {day} evening and the {dish} was decent.",
    "Service was fine but the wait was around {n} minutes.",
    "The {dish} was good, though a bit {flaw}.",
    "Parking was {parking} and the place was {crowd}.",
    "Would come back for the {dish} but not the {dish2}.",
    "Staff were polite and the {dish} arrived {n} minutes after ordering.",
]
FLAWS = ["salty", "cold", "oily", "bland", "pricey"]
PARKING = ["easy", "limited", "a hassle"]
CROWD = ["quiet", "busy", "packed"]
FAKE_POS = [
    "Absolutely amazing place!!! Best {dish} ever!",
    "Highly recommend to everyone, five stars!",
    "Perfect service and perfect food, will definitely come back!",
    "Unbelievable {dish}, you must try it!!!",
    "Truly the best experience of my life!",
]
FAKE_NEG = [
    "Worst experience ever, never going back!",
    "Terrible food and terrible service, avoid this place!!!",
    "Absolutely disgusting {dish}, total waste of money!",
    "Do not go here, complete scam!",
]


def _genuine_text(rng):
    k = rng.integers(2, 5)
    out = []
    for t in rng.choice(GENUINE, size=k, replace=False):
        out.append(t.format(
            day=rng.choice(DAYS), dish=rng.choice(DISHES), dish2=rng.choice(DISHES),
            n=int(rng.integers(5, 45)), flaw=rng.choice(FLAWS),
            parking=rng.choice(PARKING), crowd=rng.choice(CROWD)))
    return " ".join(out)


def _fake_text(rating, rng):
    pool = FAKE_POS if rating >= 4 else FAKE_NEG
    k = rng.integers(2, 4)
    return " ".join(t.format(dish=rng.choice(DISHES)) for t in rng.choice(pool, size=min(k, len(pool)), replace=False))


def make_dataset(n_reviewers=3000, spammer_frac=0.15, n_products=200,
                 text_overlap=0.25, label_noise=0.05, seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01")
    rows = []
    for rid in range(n_reviewers):
        spammer = rng.random() < spammer_frac
        n = int(rng.integers(4, 11)) if spammer else int(rng.integers(1, 7))
        burst_start = start + pd.Timedelta(days=int(rng.integers(0, 700)))
        for _ in range(n):
            fake = rng.random() < (0.5 if spammer else 0.02)
            if spammer and rng.random() < 0.7:
                date = burst_start + pd.Timedelta(days=int(rng.integers(0, 4)))
            else:
                date = start + pd.Timedelta(days=int(rng.integers(0, 730)))
            if fake:
                rating = 5 if rng.random() < 0.8 else 1
            else:
                rating = int(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.10, 0.17, 0.35, 0.30]))
            # text style overlap: some fakes read genuine and vice versa
            p_flip = text_overlap if fake else text_overlap * 0.4
            fake_style = fake != (rng.random() < p_flip)
            text = _fake_text(rating, rng) if fake_style else _genuine_text(rng)
            rows.append((f"u{rid}", f"p{int(rng.integers(0, n_products))}", rating, date, text, int(fake)))
    df = pd.DataFrame(rows, columns=["reviewer_id", "product_id", "rating", "date", "text", "label"])
    df.insert(0, "review_id", [f"r{i}" for i in range(len(df))])
    flip = rng.random(len(df)) < label_noise  # noisy labels
    df.loc[flip, "label"] = 1 - df.loc[flip, "label"]
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_reviews.csv")
    ap.add_argument("--n_reviewers", type=int, default=3000)
    ap.add_argument("--spammer_frac", type=float, default=0.15)
    ap.add_argument("--text_overlap", type=float, default=0.25)
    ap.add_argument("--label_noise", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    d = make_dataset(a.n_reviewers, a.spammer_frac, text_overlap=a.text_overlap,
                     label_noise=a.label_noise, seed=a.seed)
    d.to_csv(a.out, index=False)
    print(f"Saved {len(d)} reviews to {a.out} | fake rate: {d.label.mean():.1%}")
