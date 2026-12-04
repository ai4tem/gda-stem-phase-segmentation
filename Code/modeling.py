from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import chi2
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from geometry_features import PHASE_FEATURE_COLUMNS

FEATURE_COLUMNS = PHASE_FEATURE_COLUMNS
LABEL_ORDER = [0, 1, 3]
LABEL_NAMES = {0: "RS", 1: "O1", 3: "O3"}
LABEL_COLORS = {0: "#D4A33A", 1: "#D45D64", 3: "#387DB0"}


def balanced_sample(df: pd.DataFrame, label_col: str = "label", random_state: int = 42) -> pd.DataFrame:
    min_count = int(df[label_col].value_counts().min())
    pieces = []
    for label in sorted(df[label_col].unique()):
        group = df[df[label_col] == label]
        pieces.append(group.sample(n=min_count, random_state=random_state))
    return (
        pd.concat(pieces, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


class SupervisedGaussianClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        label_order: tuple[int, ...] = tuple(LABEL_ORDER),
        covariance_type: str = "full",
        reg_covar: float = 1e-6,
        random_state: int = 42,
        tail_threshold: float = 0.0,
    ) -> None:
        self.label_order = label_order
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.tail_threshold = tail_threshold

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SupervisedGaussianClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or X.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(f"X must have shape (n_samples, {len(FEATURE_COLUMNS)}).")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must contain the same nonzero number of rows.")
        if not np.isfinite(X).all():
            raise ValueError("Classifier inputs must be finite.")
        if not 0 <= self.tail_threshold < 1:
            raise ValueError("tail_threshold must be in [0, 1).")
        self.training_tail_probabilities_ = np.ones(len(y))
        self.training_retained_mask_ = np.ones(len(y), dtype=bool)
        if self.tail_threshold > 0:
            # Screen once using only this fit call's training data and labels.
            preliminary = SupervisedGaussianClassifier(
                label_order=self.label_order, covariance_type=self.covariance_type,
                reg_covar=self.reg_covar, random_state=self.random_state, tail_threshold=0.0,
            ).fit(X, y)
            scaled = preliminary.scaler_.transform(X)
            for label in preliminary.classes_:
                mask = y == label
                density = preliminary.models_[int(label)]
                delta = scaled[mask] - density.means_[0]
                covariance = density.covariances_[0]
                d2 = np.einsum('ij,ij->i', delta, np.linalg.solve(covariance, delta.T).T)
                self.training_tail_probabilities_[mask] = chi2.sf(d2, df=X.shape[1])
            self.training_retained_mask_ = self.training_tail_probabilities_ >= self.tail_threshold
            if any(np.sum(self.training_retained_mask_ & (y == label)) < 10
                   for label in preliminary.classes_):
                raise ValueError("Tail screening leaves fewer than 10 training motifs in a phase.")
        self.training_counts_before_ = {int(k): int(np.sum(y == k)) for k in np.unique(y)}
        X, y = X[self.training_retained_mask_], y[self.training_retained_mask_]
        self.training_counts_after_ = {int(k): int(np.sum(y == k)) for k in np.unique(y)}
        self.n_features_in_ = int(X.shape[1])
        self.scaler_ = MinMaxScaler().fit(X)
        Xs = self.scaler_.transform(X)
        present = [label for label in self.label_order if np.any(y == label)]
        self.classes_ = np.array(present, dtype=int)
        self.models_ = {}
        self.class_priors_ = {}
        uniform_prior = 1.0 / len(self.classes_)

        for label in self.classes_:
            density = GaussianMixture(
                n_components=1,
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                random_state=self.random_state,
                n_init=5,
            )
            density.fit(Xs[y == label])
            if not bool(density.converged_):
                raise RuntimeError(f"Gaussian density did not converge for phase label {int(label)}.")
            self.models_[int(label)] = density
            self.class_priors_[int(label)] = uniform_prior
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        columns = []
        for label in self.classes_:
            label_int = int(label)
            prior = np.log(self.class_priors_[label_int])
            columns.append(self.models_[label_int].score_samples(Xs) + prior)
        return np.vstack(columns).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(X)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))


class KMeansLabeler(BaseEstimator, ClassifierMixin):
    def __init__(
        self, label_order: tuple[int, ...] = tuple(LABEL_ORDER), n_init: int = 50, random_state: int = 42
    ) -> None:
        self.label_order = label_order
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KMeansLabeler":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.scaler_ = MinMaxScaler().fit(X)
        Xs = self.scaler_.transform(X)
        self.classes_ = np.array(self.label_order, dtype=int)
        self.model_ = KMeans(
            n_clusters=len(self.classes_), n_init=self.n_init, random_state=self.random_state
        ).fit(Xs)
        clusters = self.model_.labels_
        counts = np.zeros((len(self.classes_), len(self.classes_)), dtype=int)
        for cluster_id, label in zip(clusters, y):
            if label in self.classes_:
                label_idx = int(np.where(self.classes_ == label)[0][0])
                counts[int(cluster_id), label_idx] += 1

        rows, cols = linear_sum_assignment(-counts)
        self.cluster_to_label_ = {int(row): int(self.classes_[col]) for row, col in zip(rows, cols)}
        for cluster_id in range(len(self.classes_)):
            if cluster_id not in self.cluster_to_label_:
                majority = int(np.argmax(counts[cluster_id]))
                self.cluster_to_label_[cluster_id] = int(self.classes_[majority])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        clusters = self.model_.predict(Xs)
        return np.array([self.cluster_to_label_[int(c)] for c in clusters], dtype=int)


def make_models(
    random_state: int = 42,
    gaussian_tail_threshold: float = 0.025,
) -> dict[str, BaseEstimator]:
    return {
        "gmm": SupervisedGaussianClassifier(
            random_state=random_state,
            tail_threshold=gaussian_tail_threshold,
        ),
        "kmeans": KMeansLabeler(random_state=random_state),
        "logistic_regression": Pipeline(
            [
                ("scaler", MinMaxScaler()),
                (
                    "classifier",
                    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=random_state),
                ),
            ]
        ),
    }
