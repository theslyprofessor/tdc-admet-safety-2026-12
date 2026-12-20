"""Shared zero-leakage CV splitters, preprocessors, and fast kernels for TDC ADMET suite."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics.pairwise import manhattan_distances


def make_scaffold_cv_splits(
    smiles_list: list[str],
    n_splits: int = 5,
    n_repeats: int = 2,
    base_seed: int = 42,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Deterministic Murcko-scaffold-grouped CV splits (zero scaffold/SMILES overlap)."""
    scaff_to_idxs: dict[str, list[int]] = {}
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else s
        if not sc:
            sc = f"__acyclic__{s}"
        scaff_to_idxs.setdefault(sc, []).append(i)

    groups = list(scaff_to_idxs.values())
    n = len(smiles_list)
    all_idx = np.arange(n, dtype=np.int64)
    repeats: list[list[tuple[np.ndarray, np.ndarray]]] = []

    for rep in range(n_repeats):
        rng = np.random.default_rng(base_seed + 1000 * rep)
        order = np.arange(len(groups))
        rng.shuffle(order)
        order = sorted(order, key=lambda g_i: (-len(groups[g_i]), rng.random()))
        fold_bins: list[list[int]] = [[] for _ in range(n_splits)]
        fold_sizes = [0] * n_splits
        for g_i in order:
            smallest = int(np.argmin(fold_sizes))
            fold_bins[smallest].extend(groups[g_i])
            fold_sizes[smallest] += len(groups[g_i])

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for f in range(n_splits):
            va_mask = np.zeros(n, dtype=bool)
            va_mask[fold_bins[f]] = True
            tr_idx = all_idx[~va_mask]
            va_idx = all_idx[va_mask]
            folds.append((tr_idx, va_idx))
        repeats.append(folds)

    return repeats


def clean_fit_transform_multi(
    X_tr: np.ndarray,
    X_evs: list[np.ndarray],
    clip_val: float = 1e6,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Strictly fit-on-train median imputer + clip + nonzero-variance mask."""
    Xtr = np.asarray(X_tr, dtype=np.float32).copy()
    Xtr[~np.isfinite(Xtr)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    nan_mask = np.isnan(Xtr)
    if nan_mask.any():
        Xtr[nan_mask] = np.take(med, np.where(nan_mask)[1])
    np.clip(Xtr, -clip_val, clip_val, out=Xtr)

    std = Xtr.std(axis=0)
    keep = std > 1e-8
    Xtr = Xtr[:, keep]

    out_evs: list[np.ndarray] = []
    for Xe in X_evs:
        X = np.asarray(Xe, dtype=np.float32).copy()
        X[~np.isfinite(X)] = np.nan
        nm = np.isnan(X)
        if nm.any():
            X[nm] = np.take(med, np.where(nm)[1])
        np.clip(X, -clip_val, clip_val, out=X)
        out_evs.append(X[:, keep])
    return Xtr, out_evs


def ruzicka_kernel_fast(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Exact Ruzicka (continuous Tanimoto) similarity for non-negative vectors via L1 identity."""
    X = np.maximum(np.asarray(X, dtype=np.float32), 0.0)
    Y = X if Y is None else np.maximum(np.asarray(Y, dtype=np.float32), 0.0)
    sx = X.sum(axis=1, keepdims=True)
    sy = Y.sum(axis=1, keepdims=True).T
    s_sum = sx + sy
    d1 = manhattan_distances(X, Y).astype(np.float32)
    denom = np.maximum(s_sum + d1, 1e-12)
    K = np.maximum(s_sum - d1, 0.0) / denom
    return K.astype(np.float32)


def tanimoto_binary_kernel(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Exact Tanimoto similarity for binary {0, 1} matrices via SGEMM."""
    X = (np.asarray(X, dtype=np.float32) > 0).astype(np.float32)
    Y = X if Y is None else (np.asarray(Y, dtype=np.float32) > 0).astype(np.float32)
    dot = X @ Y.T
    sx = X.sum(axis=1, keepdims=True)
    sy = Y.sum(axis=1, keepdims=True).T
    denom = np.maximum(sx + sy - dot, 1e-12)
    return (dot / denom).astype(np.float32)


def rbf_kernel_fast(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    """Fast RBF kernel via squared Euclidean distance identity."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    x2 = (X * X).sum(axis=1, keepdims=True)
    y2 = (Y * Y).sum(axis=1, keepdims=True).T
    d2 = np.maximum(x2 + y2 - 2.0 * (X @ Y.T), 0.0)
    return np.exp(-gamma * d2).astype(np.float32)


def laplacian_kernel_fast(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    """Fast Laplacian kernel via L1 distance."""
    d1 = manhattan_distances(X, Y).astype(np.float32)
    return np.exp(-gamma * d1).astype(np.float32)


def build_fp_kernel_matrix(
    blocks: dict[str, np.ndarray],
    idx_a: np.ndarray,
    idx_b: np.ndarray | None = None,
) -> np.ndarray:
    """Composite multi-scale Ruzicka + Tanimoto fingerprint kernel (pure per-molecule)."""
    if idx_b is None:
        idx_b = idx_a

    def _cat(keys, idxs):
        return np.hstack([blocks[k][idxs] for k in keys])

    jobs = [
        (0.34, "ruz", ["morgan_r1_cnt", "morgan_r2_cnt", "morgan_r3_cnt", "morgan_r2_neutral_cnt"]),
        (0.24, "ruz", ["avalon_cnt", "avalon_neutral_cnt", "fmorgan_r2_cnt", "maccs"]),
        (0.18, "tan", ["rdkit_fp"]),
        (0.12, "ruz", ["atom_pair_cnt", "top_torsion_cnt"]),
        (0.12, "ruz", ["erg", "erg_neutral", "gobbi_2d"]),
    ]

    def _run(job):
        w, kind, keys = job
        if kind == "tan":
            return w * tanimoto_binary_kernel(blocks[keys[0]][idx_a], blocks[keys[0]][idx_b])
        return w * ruzicka_kernel_fast(_cat(keys, idx_a), _cat(keys, idx_b))

    with ThreadPoolExecutor(max_workers=5) as ex:
        parts = list(ex.map(_run, jobs))
    return sum(parts).astype(np.float32)
