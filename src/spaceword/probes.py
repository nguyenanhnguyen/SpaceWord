"""Layer-wise probes on extracted hidden states, each with a shuffled-label control.

* k-NN (k=4, Euclidean), as in Kaplan et al. (2025, Sec. 3) for word vs nonword;
* logistic regression (standardized features), the usual linear probe.

Cross-validation is grouped (e.g. by target string or sentence), so the same word
never sits in both train and test: otherwise a probe can score by memorizing
words. A high probe score shows the information is decodable, NOT that the model
uses it (CLAUDE.md, section 8).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _make_probe(kind: str, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=4, metric="euclidean")
    if kind == "logreg":
        # Default regularization strength (C=1 / alpha=1; `C` is deprecated in sklearn 1.10).
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    raise ValueError(f"unknown probe kind {kind!r}")


def layerwise_probe(
    states: np.ndarray,  # [n, layers, hidden]
    labels: Sequence[int],
    groups: Sequence[str],
    *,
    kind: str = "logreg",
    n_splits: int = 5,
    seed: int = 0,
    shuffled_control: bool = True,
) -> dict:
    """Grouped-CV accuracy per layer, plus the same with labels shuffled (control).

    Labels are shuffled once, globally, with `seed`; the control keeps the group
    structure, so its accuracy is the chance level this design actually allows.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    x = np.asarray(states, dtype=np.float32)
    y = np.asarray(labels)
    g = np.asarray([str(v) for v in groups])
    if x.ndim != 3 or len(x) != len(y) or len(y) != len(g):
        raise ValueError("states must be [n, layers, hidden] and align with labels and groups")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(x[:, 0], y, g))
    y_shuf = np.random.default_rng(seed).permutation(y)

    def run(target: np.ndarray) -> list[float]:
        accs = []
        for layer in range(x.shape[1]):
            correct = 0
            for tr, te in folds:
                clf = _make_probe(kind, seed).fit(x[tr, layer], target[tr])
                correct += int((clf.predict(x[te, layer]) == target[te]).sum())
            accs.append(correct / len(target))
        return accs

    out = {
        "kind": kind,
        "n": int(len(y)),
        "n_groups": int(len(set(g))),
        "majority_rate": float(max(np.mean(y == c) for c in np.unique(y))),
        "accuracy": run(y),
    }
    if shuffled_control:
        out["accuracy_shuffled_labels"] = run(y_shuf)
    return out
