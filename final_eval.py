"""Evaluate a finished (manually refined) clustering result.

After several rounds of clustering, re-clustering and Merge Save, put one ``.npz``
per final class into one folder (file name = class name).  This module scores that
final partition with the Calinski–Harabasz, silhouette and Davies–Bouldin indices
and compares it with:

* every partition with two classes merged (k - 1),
* every partition with one class split in two by K-means (k + 1),
* randomly permuted labels (baseline),
* K-means / GMM / Ward clustering run directly with the same k (ARI agreement).

Feature extraction and dimensionality reduction are done by the caller, so the GUI
uses exactly the options selected on the clustering page.
"""
import glob
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture

KEYS = ("distance_array", "conductance_array", "length_array")


def load_class_folder(folder):
    """Load every ``*.npz`` in *folder* as one class.

    Returns distance, conductance, length (concatenated), integer labels and class names.
    """
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if len(files) < 2:
        raise ValueError("The folder must contain at least two .npz files (one file per class).")
    parts, names = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in KEYS if k not in data.files]
            if missing:
                raise ValueError(f"{os.path.basename(path)}: missing {', '.join(missing)}")
            parts.append(tuple(np.asarray(data[k]) for k in KEYS))
        names.append(os.path.splitext(os.path.basename(path))[0])
    width = parts[0][0].shape[1:]
    for (dist, cond, length), name in zip(parts, names):
        if dist.shape != cond.shape or dist.shape[1:] != width or length.shape[0] != dist.shape[0]:
            raise ValueError(f"{name}: array shapes differ from the other class files")
    distance = np.concatenate([p[0] for p in parts])
    conductance = np.concatenate([p[1] for p in parts])
    length = np.concatenate([p[2] for p in parts])
    labels = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
    return distance, conductance, length, labels, names


def _scores(z, labels, seed, sil_sample=5000):
    return (calinski_harabasz_score(z, labels),
            silhouette_score(z, labels, sample_size=min(sil_sample, len(z)), random_state=seed),
            davies_bouldin_score(z, labels))


def _cluster(method, z, k, seed):
    if method == "kmeans":
        return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit_predict(z)
    if method == "gmm":
        return GaussianMixture(n_components=k, n_init=3, random_state=seed).fit_predict(z)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(z)


def evaluate_partition(object_data, labels, names, seed=0):
    """Score the final partition and its alternatives.

    Returns ``(rows, ari)``: rows are ``(name, k, CH, silhouette, DB)`` with the final
    partition first; ari maps algorithm name to its ARI against the final labels.
    """
    z = np.asarray(object_data, dtype=float)
    labels = np.asarray(labels)
    k = len(names)
    rows = [("final", k, *_scores(z, labels, seed))]
    if k > 2:
        for i in range(k):
            for j in range(i + 1, k):
                merged = np.where(labels == j, i, labels)
                merged = np.unique(merged, return_inverse=True)[1]
                rows.append((f"merge {names[i]}+{names[j]}", k - 1, *_scores(z, merged, seed)))
    for i in range(k):
        idx = np.flatnonzero(labels == i)
        if len(idx) < 4:
            continue
        sub = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(z[idx])
        split = labels.copy()
        split[idx[sub == 1]] = k
        rows.append((f"split {names[i]}", k + 1, *_scores(z, split, seed)))
    rng = np.random.default_rng(seed)
    rows.append(("random labels", k, *_scores(z, rng.permutation(labels), seed)))
    ari = {m: adjusted_rand_score(labels, _cluster(m, z, k, seed)) for m in ("kmeans", "gmm", "ward")}
    return rows, ari


def save_report(out_dir, object_data, labels, names, rows, ari, seed=0):
    """Write CSV, metric bar chart and embedding scatter; return the combined figure path."""
    os.makedirs(out_dir, exist_ok=True)
    labels = np.asarray(labels)
    with open(os.path.join(out_dir, "final_partition_metrics.csv"), "w", encoding="utf-8-sig") as f:
        f.write("partition,k,calinski_harabasz,silhouette,davies_bouldin\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.4f},{r[4]:.4f}\n")
        f.write("\nclass,n_traces,fraction\n")
        for i, n in enumerate(names):
            f.write(f"{n},{int(np.sum(labels == i))},{np.mean(labels == i):.4f}\n")
        f.write("\nalgorithm (same k),ARI vs final\n")
        for m, v in ari.items():
            f.write(f"{m},{v:.4f}\n")

    z = np.asarray(object_data, dtype=float)
    p = z[:, :2] if z.shape[1] <= 3 else PCA(n_components=2, random_state=seed).fit_transform(z)
    fig, ax = plt.subplots(1, 4, figsize=(13.5, max(3.4, 0.28 * len(rows) + 1.4)))
    titles = ["Calinski–Harabasz (↑)", "Silhouette (↑)", "Davies–Bouldin (↓, log)"]
    for j in range(3):
        ax[j].barh(range(len(rows)), [r[2 + j] for r in rows],
                   color=["tab:red"] + ["tab:gray"] * (len(rows) - 1))
        ax[j].set_yticks(range(len(rows)))
        ax[j].set_yticklabels([r[0] for r in rows] if j == 0 else [], fontsize=8)
        ax[j].invert_yaxis()
        ax[j].set_title(titles[j], fontsize=10)
        if j < 2:
            ax[j].xaxis.set_major_locator(MaxNLocator(4))
        ax[j].tick_params(axis="x", labelsize=8)
    ax[2].set_xscale("log")
    for i, n in enumerate(names):
        m = labels == i
        ax[3].scatter(p[m, 0], p[m, 1], s=3, label=f"{n} (n={int(m.sum())})")
    ax[3].legend(markerscale=4, fontsize=8)
    ax[3].set_title("ARI " + ", ".join(f"{k}={v:.2f}" for k, v in ari.items()), fontsize=9)
    ax[3].tick_params(labelsize=8)
    fig.tight_layout()
    # 高分辨率版本用于论文/SI，低分辨率版本用于在界面中显示
    fig.savefig(os.path.join(out_dir, "final_partition_metrics.png"), dpi=300)
    path = os.path.join(out_dir, "final_partition_metrics_preview.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
