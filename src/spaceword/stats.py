"""Cluster (sentence-level) bootstrap confidence intervals.

Items from the same sentence share context and are not independent, so we resample
sentences (clusters), not items, as Gren et al. (2026) do. Percentile intervals.
Values are ``[n_items]`` or ``[n_items, n_layers]``; a layer curve gets pointwise
intervals from one consistent resampling of clusters.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

_CHUNK = 500  # bootstrap draws per chunk, bounds memory at _CHUNK x n_clusters


def _as_2d(values) -> tuple[np.ndarray, bool]:
    v = np.asarray(values, dtype=float)
    if v.ndim not in (1, 2) or v.shape[0] == 0:
        raise ValueError("values must be a non-empty [n] or [n, layers] array")
    return (v[:, None], True) if v.ndim == 1 else (v, False)


def _cluster_sums(v: np.ndarray, idx: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros((k, v.shape[1]))
    np.add.at(s, idx, v)
    return s, np.bincount(idx, minlength=k).astype(float)


def _draw_weights(k: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Chunks of ``[draws, k]`` multiplicities: how often each cluster was drawn."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(_CHUNK, n_boot - done)
        w = np.zeros((m, k))
        np.add.at(w, (np.arange(m)[:, None], rng.integers(0, k, size=(m, k))), 1.0)
        yield w
        done += m


def _out(x: np.ndarray, squeeze: bool):
    return float(x[0]) if squeeze else x.tolist()


def bootstrap_mean(values, clusters: Sequence[str] | None = None, *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Mean along items with a cluster-bootstrap percentile CI."""
    v, squeeze = _as_2d(values)
    clusters = list(range(v.shape[0])) if clusters is None else clusters
    if len(clusters) != v.shape[0]:
        raise ValueError("values and clusters differ in length")
    _, idx = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)
    k = int(idx.max()) + 1
    s, n = _cluster_sums(v, idx, k)
    boot = np.concatenate([(w @ s) / (w @ n)[:, None] for w in _draw_weights(k, n_boot, seed)])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
    return {
        "mean": _out(v.mean(axis=0), squeeze),
        "ci_low": _out(lo, squeeze),
        "ci_high": _out(hi, squeeze),
        "n_items": int(v.shape[0]),
        "n_clusters": k,
        "n_boot": n_boot,
        "alpha": alpha,
    }


def bootstrap_diff(a, clusters_a: Sequence[str], b, clusters_b: Sequence[str], *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> dict:
    """mean(a) - mean(b) with a CI, resampling the union of clusters jointly.

    For word vs control: when both conditions come from the same sentences, a
    sentence drawn into the resample brings its items of both conditions.
    Resamples in which one condition is empty are dropped (and counted).
    """
    a2, squeeze = _as_2d(a)
    b2, _ = _as_2d(b)
    if len(clusters_a) != len(a2) or len(clusters_b) != len(b2):
        raise ValueError("values and clusters differ in length")
    _, idx = np.unique(np.asarray([str(c) for c in [*clusters_a, *clusters_b]]), return_inverse=True)
    k = int(idx.max()) + 1
    sa, na = _cluster_sums(a2, idx[: len(a2)], k)
    sb, nb = _cluster_sums(b2, idx[len(a2) :], k)
    chunks = []
    for w in _draw_weights(k, n_boot, seed):
        ca, cb = w @ na, w @ nb
        ok = (ca > 0) & (cb > 0)
        chunks.append((w[ok] @ sa) / ca[ok, None] - (w[ok] @ sb) / cb[ok, None])
    boot = np.concatenate(chunks)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
    return {
        "diff": _out(a2.mean(axis=0) - b2.mean(axis=0), squeeze),
        "ci_low": _out(lo, squeeze),
        "ci_high": _out(hi, squeeze),
        "n_a": int(len(a2)),
        "n_b": int(len(b2)),
        "n_clusters": k,
        "n_boot_valid": int(len(boot)),
        "alpha": alpha,
    }
