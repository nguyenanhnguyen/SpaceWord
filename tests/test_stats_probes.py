import numpy as np
import pytest

from spaceword.stats import bootstrap_diff, bootstrap_mean


def test_bootstrap_mean_point_and_ci():
    rng = np.random.default_rng(0)
    v = rng.random(400) < 0.3
    r = bootstrap_mean(v, n_boot=2000, seed=0)
    assert r["mean"] == pytest.approx(v.mean())
    assert r["ci_low"] < r["mean"] < r["ci_high"]
    assert 0.2 < r["ci_low"] and r["ci_high"] < 0.4


def test_bootstrap_cluster_ci_is_wider_for_correlated_items():
    # 50 sentences x 8 items with identical outcomes within a sentence: effective n is 50, not 400.
    per_sent = np.random.default_rng(1).random(50) < 0.5
    v = np.repeat(per_sent, 8)
    clusters = np.repeat(np.arange(50), 8).astype(str)
    naive = bootstrap_mean(v, n_boot=2000, seed=0)
    clustered = bootstrap_mean(v, clusters, n_boot=2000, seed=0)
    assert (clustered["ci_high"] - clustered["ci_low"]) > 2 * (naive["ci_high"] - naive["ci_low"])
    assert clustered["n_clusters"] == 50


def test_bootstrap_mean_layer_curves():
    v = np.zeros((10, 3))
    v[:, 2] = 1
    r = bootstrap_mean(v, n_boot=200)
    assert r["mean"] == [0.0, 0.0, 1.0]
    assert r["ci_low"][2] == 1.0 and r["ci_high"][0] == 0.0


def test_bootstrap_diff():
    a = np.ones(100)
    b = np.zeros(80)
    r = bootstrap_diff(a, [f"s{i}" for i in range(100)], b, [f"s{i}" for i in range(80)], n_boot=500)
    assert r["diff"] == 1.0 and r["ci_low"] == 1.0
    assert r["n_clusters"] == 100


def test_layerwise_probe_finds_signal_and_control_is_at_chance():
    pytest.importorskip("sklearn")
    from spaceword.probes import layerwise_probe

    rng = np.random.default_rng(0)
    n, h = 200, 16
    y = np.arange(n) % 2
    x = rng.normal(size=(n, 2, h)).astype(np.float32)
    x[:, 1, 0] += 3 * (2 * y - 1)  # layer 1 carries the label, layer 0 does not
    groups = [f"g{i // 2}" for i in range(n)]
    r = layerwise_probe(x, y, groups, kind="logreg", n_splits=5, seed=0)
    assert r["accuracy"][1] > 0.9
    assert abs(r["accuracy"][0] - 0.5) < 0.15
    assert abs(r["accuracy_shuffled_labels"][1] - 0.5) < 0.15
