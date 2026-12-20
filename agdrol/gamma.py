import numpy as np
from scipy.spatial import cKDTree


def kl_knn_estimator(sample_p, sample_q, k=5):
    """Existing kNN estimator of KL(P || Q)."""
    sample_p = np.asarray(sample_p, dtype=float)
    sample_q = np.asarray(sample_q, dtype=float)

    n, d = sample_p.shape
    m, d2 = sample_q.shape
    assert d == d2, "Dimension mismatch between sample_p and sample_q."
    if k >= n:
        raise ValueError("k must be smaller than len(sample_p).")
    if k >= m:
        raise ValueError("k must be smaller than len(sample_q).")

    tree_p = cKDTree(sample_p)
    tree_q = cKDTree(sample_q)

    rho = tree_p.query(sample_p, k=k + 1, p=2)[0][:, -1]
    nu = tree_q.query(sample_p, k=k, p=2)[0][:, -1]

    rho = np.maximum(rho, 1e-12)
    nu = np.maximum(nu, 1e-12)

    kl_hat = (d / n) * np.sum(np.log(nu / rho)) + np.log(m / (n - 1))
    return float(kl_hat)


def conditional_kl_via_joint_minus_marginal(
    Xp, Yp, Xq, Yq, k=5, clip_nonnegative=True
):
    """Estimate conditional KL through joint KL minus marginal KL."""
    Xp = np.asarray(Xp, dtype=float)
    Xq = np.asarray(Xq, dtype=float)
    Yp = np.asarray(Yp, dtype=float).reshape(-1, 1)
    Yq = np.asarray(Yq, dtype=float).reshape(-1, 1)

    joint_p = np.concatenate([Xp, Yp], axis=1)
    joint_q = np.concatenate([Xq, Yq], axis=1)

    joint_kl_hat = kl_knn_estimator(joint_p, joint_q, k=k)
    marginal_kl_hat = kl_knn_estimator(Xp, Xq, k=k)
    cond_kl_hat = joint_kl_hat - marginal_kl_hat

    if clip_nonnegative:
        cond_kl_hat = max(cond_kl_hat, 0.0)

    return float(cond_kl_hat), float(joint_kl_hat), float(marginal_kl_hat)


def pairwise_conditional_kl_max(X_list, Y_list, k=5, clip_nonnegative=True):
    """Existing directed pairwise conditional-KL maximum over sources."""
    K = len(X_list)
    cond_mat = np.zeros((K, K))
    joint_mat = np.zeros((K, K))
    marginal_mat = np.zeros((K, K))

    for z in range(K):
        for zp in range(K):
            if z == zp:
                continue
            cond_kl, joint_kl, marginal_kl = conditional_kl_via_joint_minus_marginal(
                X_list[z], Y_list[z], X_list[zp], Y_list[zp],
                k=k, clip_nonnegative=clip_nonnegative
            )
            cond_mat[z, zp] = cond_kl
            joint_mat[z, zp] = joint_kl
            marginal_mat[z, zp] = marginal_kl

    mask = ~np.eye(K, dtype=bool)
    idx = np.argmax(cond_mat[mask])
    pairs = np.argwhere(mask)
    max_pair = tuple(pairs[idx])
    max_val = cond_mat[max_pair]

    return max_val, max_pair


def estimate_gamma_multi(
    X_list,
    Y_list,
    method="pairwise_conditional_kl",
    scale=1.5,
    **kwargs,
):
    """Small adapter for optional Gamma proxy estimation."""
    if method == "pairwise_conditional_kl":
        raw, pair = pairwise_conditional_kl_max(X_list, Y_list, **kwargs)
        return {
            "gamma": scale * raw,
            "gamma_raw": raw,
            "gamma_scale": scale,
            "gamma_method": method,
            "gamma_pair": pair,
            "gamma_is_proxy": True,
        }
    raise ValueError(f"Unknown gamma_method: {method}")
