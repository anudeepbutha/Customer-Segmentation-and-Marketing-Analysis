import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

# Chosen in Task 1c (stratified 5-fold CV over 66 settings, macro-F1, one-standard-error rule): CV macro-F1 0.305 +/- 0.022, accuracy 0.312 +/- 0.021.
PARAMS = dict(kernel="linear", C=1.0, class_weight="balanced")
OUT_NAME, TITLE = "ovo.csv", "One-vs-one SVM"

# 1. Cleaning: learned from the training rows only (inside a Pipeline)
TARGET = "Segmentation"
ID_COL = "ID"

#  Attribute types
NUMERIC = ["Age", "Work_Experience", "Family_Size"]
# Only these numeric columns have gaps; their missingness gets an explicit 0/1 flag.
# (Work_Experience missingness is mildly related to the segment: D is 25% vs 30%.)
MISSING_FLAG = ["Work_Experience", "Family_Size"]
# Binary nominal attributes with a fixed 0/1 mapping (first value -> 0).
BINARY = {
    "Gender": ["Female", "Male"],
    "Ever_Married": ["No", "Yes"],
    "Graduated": ["No", "Yes"],
}
# Ordinal attribute: the order Low < Average < High is kept as 0 < 1 < 2.
ORDINAL = {"Spending_Score": ["Low", "Average", "High"]}
# Multi-level nominal attributes without a meaningful order -> one-hot.
NOMINAL = ["Profession", "Var_1"]

FEATURES = NUMERIC + list(BINARY) + list(ORDINAL) + NOMINAL


def build_preprocessor(scale=True):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]  # median: skewed columns
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    # An unseen value in a new file (e.g. Gender = "Other") is encoded as missing and
    # then filled with the training mode, instead of crashing. No effect on our data,
    # where every value is known.
    def fixed_codes(categories):
        return Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(categories=categories, handle_unknown="use_encoded_value",
                                      unknown_value=np.nan)),
            ("impute_unknown", SimpleImputer(strategy="most_frequent")),
        ])

    binary_pipe = fixed_codes(list(BINARY.values()))
    ordinal_pipe = fixed_codes(list(ORDINAL.values()))  # no gaps in train; safety for new files
    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC),
            # features="all": always the same two flag columns, whatever the fold contains.
            ("missing", MissingIndicator(features="all"), MISSING_FLAG),
            ("bin", binary_pipe, list(BINARY)),
            ("ord", ordinal_pipe, list(ORDINAL)),
            ("nom", nominal_pipe, NOMINAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# 2. Multiclass SVM built only from binary SVMs
class _BinarySVMMixin:
    def _make_svc(self):
        return SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, degree=self.degree,
                   coef0=self.coef0, class_weight=self.class_weight)

    def _fit_binary(self, X, y01):
        # Guard: every SVM must see exactly the two labels 0 and 1.
        labels = np.unique(y01)
        if not np.array_equal(labels, [0, 1]):
            raise ValueError(f"binary SVM must get labels {{0,1}}, got {labels}")
        # class_weight='balanced' is computed by SVC on *this* 0/1 target, so it
        # reflects the imbalance of this particular binary problem.
        return self._make_svc().fit(X, y01)

    def _prepare(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        # classes_ is only an index for storage; no prediction rule depends on its order.
        self.classes_, y_idx, counts = np.unique(y, return_inverse=True, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes")
        self.class_counts_ = counts
        self.n_features_in_ = X.shape[1]
        return X, y_idx


class OvOSVM(_BinarySVMMixin, ClassifierMixin, BaseEstimator):
    def __init__(self, kernel="rbf", C=1.0, gamma="scale", degree=3, coef0=0.0,
                 class_weight=None):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.class_weight = class_weight

    def fit(self, X, y):
        X, y_idx = self._prepare(X, y)
        self.pairs_ = []
        self.estimators_ = []
        for a, b in combinations(range(len(self.classes_)), 2):
            # Orient each pair by data, not by label name: the more frequent class of the
            # pair is the positive (1) side. The SVM solver stops at a tolerance, so
            # swapping 0/1 can move borderline decision values by ~1e-3; fixing the
            # orientation this way makes renamed/reordered labels give identical SVMs.
            # (Name order is used only if both classes have exactly equal counts.)
            i, j = (a, b) if self.class_counts_[b] >= self.class_counts_[a] else (b, a)
            rows = (y_idx == i) | (y_idx == j)          # only this pair's rows
            y01 = (y_idx[rows] == j).astype(int)        # 1 -> class j, 0 -> class i
            self.pairs_.append((i, j))
            self.estimators_.append(self._fit_binary(X[rows], y01))
        return self

    def votes_and_confidence(self, X):
        check_is_fitted(self, "estimators_")
        X = np.asarray(X, dtype=float)
        k = len(self.classes_)
        votes = np.zeros((X.shape[0], k))
        conf = np.zeros((X.shape[0], k))
        for (i, j), svm in zip(self.pairs_, self.estimators_):
            s = svm.decision_function(X)                 # > 0 favours j, < 0 favours i
            # A score of exactly 0 gives half a vote to each side, so not even that
            # case favours the class that happens to come first.
            votes[:, j] += (s > 0) + 0.5 * (s == 0)
            votes[:, i] += (s < 0) + 0.5 * (s == 0)
            conf[:, j] += s
            conf[:, i] -= s
        return votes, conf

    def decision_function(self, X):
        votes, conf = self.votes_and_confidence(X)
        return votes + conf / (3 * (np.abs(conf) + 1))

    def predict(self, X):
        idx, _ = self._predict_idx(X)
        return self.classes_[idx]

    def _predict_idx(self, X):
        votes, conf = self.votes_and_confidence(X)
        out = np.empty(len(votes), dtype=int)
        n_ties = 0
        for r in range(len(votes)):
            tied = np.flatnonzero(votes[r] == votes[r].max())
            if len(tied) > 1:
                n_ties += 1
                best_conf = conf[r, tied].max()
                tied = tied[conf[r, tied] == best_conf]              # rule 1
                if len(tied) > 1:
                    tied = tied[self.class_counts_[tied] == self.class_counts_[tied].max()]  # rule 2
            out[r] = tied[0]
        return out, n_ties

    def tie_rate(self, X):
        _, n_ties = self._predict_idx(X)
        return n_ties / len(np.asarray(X))


MODEL = OvOSVM

# 3. Command line: train on the labelled file, predict the test file
TRAIN_NAME = "Customer_train.csv"


def read_csv_checked(path, need_target=False):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + ([TARGET] if need_target else []) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing}")
    return df


def find_train_file(test_path):
    here = Path(__file__).resolve().parent
    for folder in [Path(test_path).resolve().parent, here, Path.cwd(), here / "data", here.parent]:
        if (folder / TRAIN_NAME).is_file():
            return folder / TRAIN_NAME
    raise FileNotFoundError(f"{TRAIN_NAME} not found next to the test file, this script or the "
                            f"current folder; pass it with --train <path>")


def main():
    parser = argparse.ArgumentParser(description=f"{TITLE} (team 44). Writes {OUT_NAME}.")
    parser.add_argument("test_file", help="CSV in the same format as Customer_test.csv")
    parser.add_argument("--train", help=f"labelled training CSV (default: search for {TRAIN_NAME})")
    args = parser.parse_args()

    try:
        train_path = Path(args.train) if args.train else find_train_file(args.test_file)
        train = read_csv_checked(train_path, need_target=True)
        test = read_csv_checked(args.test_file)
    except (OSError, ValueError, pd.errors.ParserError) as err:
        sys.exit(f"error: {err}")

    X, y = train[FEATURES], train[TARGET]          # ID is an identifier, not a trait: not used
    pipe = Pipeline([("prep", build_preprocessor(scale=True)), ("clf", MODEL(**PARAMS))])
    pipe.fit(X, y)
    pred = pipe.predict(test[FEATURES])

    out_path = Path.cwd() / OUT_NAME
    pd.DataFrame({"predicted": pred}).to_csv(out_path, index=False)
    counts = pd.Series(pred).value_counts().reindex(pipe.classes_, fill_value=0)
    print(f"{TITLE}: trained on {len(X)} rows of {train_path}, predicted {len(pred)} rows -> {out_path}")
    print("predicted segment counts:", ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
