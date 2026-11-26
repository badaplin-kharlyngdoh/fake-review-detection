"""Compare text-only, behaviour-only and combined feature sets."""
import argparse
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data
from src.features import BEHAVIOUR, TEXT_NUM, build_features


def make_matrices(train, test, feature_set):
    blocks_tr, blocks_te = [], []
    if feature_set in ("text", "combined"):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
        blocks_tr.append(tfidf.fit_transform(train["text"]))
        blocks_te.append(tfidf.transform(test["text"]))
    cols = (TEXT_NUM if feature_set in ("text", "combined") else []) + \
           (BEHAVIOUR if feature_set in ("behaviour", "combined") else [])
    sc = StandardScaler()
    blocks_tr.append(csr_matrix(sc.fit_transform(train[cols])))
    blocks_te.append(csr_matrix(sc.transform(test[cols])))
    return hstack(blocks_tr).tocsr(), hstack(blocks_te).tocsr()


def main(source, path, seed):
    df = build_features(load_data(source, path))
    print(f"Reviews: {len(df)} | fake rate: {df.label.mean():.1%}")
    # split by reviewer so the same reviewer never appears in train and test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, df["label"], groups=df["reviewer_id"]))
    train, test = df.iloc[tr_idx], df.iloc[te_idx]

    models = {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               n_jobs=-1, random_state=seed),
    }
    rows = []
    for fs in ["text", "behaviour", "combined"]:
        Xtr, Xte = make_matrices(train, test, fs)
        for name, model in models.items():
            model.fit(Xtr, train["label"])
            pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
            p, r, f1, _ = precision_recall_fscore_support(test["label"], pred, average="binary", zero_division=0)
            rows.append({"features": fs, "model": name, "precision": p, "recall": r,
                         "f1": f1, "pr_auc": average_precision_score(test["label"], proba)})
    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))
    res.to_csv("reports/results.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--path", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.source, a.path, a.seed)
