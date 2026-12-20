import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import LogisticRegression

from .continuous_basis import (
    make_bspline_from_data,
    median_bandwidth,
    gaussian_kernel,
    select_z_centers,
)


# ============================================================
# Utilities
# ============================================================

def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("Input must be a 1D or 2D array.")
    return X


def _check_xz(X, Z):
    X = _as_2d(X)
    Z = np.asarray(Z, dtype=float).reshape(-1)
    if X.shape[0] != Z.shape[0]:
        raise ValueError("X and Z must have the same number of rows.")
    return X, Z


def _clip_and_normalize(vals, clip=None, normalizer=None):
    vals = np.asarray(vals, dtype=float).reshape(-1)

    if clip is not None:
        low, high = clip
        vals = np.clip(vals, low, high)

    if normalizer is not None and normalizer > 0:
        vals = vals / normalizer

    return vals


def summarize_ratio_values(r):
    """Basic diagnostics for density-ratio values."""
    r = np.asarray(r, dtype=float).reshape(-1)

    ess = (np.sum(r) ** 2) / (np.sum(r ** 2) + 1e-12)

    return {
        "min": float(np.min(r)),
        "q05": float(np.quantile(r, 0.05)),
        "median": float(np.median(r)),
        "mean": float(np.mean(r)),
        "q95": float(np.quantile(r, 0.95)),
        "max": float(np.max(r)),
        "ess": float(ess),
        "n": int(r.size),
        "ess_ratio": float(ess / r.size),
    }


# ============================================================
# Method 1: conditional KMM
# ============================================================

def estimate_r_kmm(
    X_source,
    Z_source,
    X_target,
    phi_func,
    Bx_func,
    Bz_func,
    z_eval=None,
    bandwidth=None,
    z_eval_n=30,
    lambda_reg=1e-5,
    clip=(0.05, 20.0),
    normalize=True,
    return_info=False,
):
    """
    Estimate r(x,z) = dQ_X / dP_{X|Z=z} by conditional moment matching.

    Model:

        r(x,z) = B_x(x)^T Beta B_z(z).

    The normalization constant is computed once on the source training sample,
    not separately for every query batch.
    """
    X_source, Z_source = _check_xz(X_source, Z_source)
    X_target = _as_2d(X_target)

    Phi_source = phi_func(X_source)
    Phi_target = phi_func(X_target)
    mu_target = Phi_target.mean(axis=0)

    Bx_source = Bx_func(X_source)
    d_phi = Phi_source.shape[1]
    nbx = Bx_source.shape[1]

    if z_eval is None:
        if z_eval_n is not None:
            z_eval = np.percentile(Z_source, np.linspace(0, 100, z_eval_n))
        else:
            z_eval = np.unique(Z_source)
        z_eval = np.unique(Z_source)
        
    z_eval = np.asarray(z_eval, dtype=float).reshape(-1)
    

    if bandwidth is None:
        bandwidth = median_bandwidth(Z_source)

    Kz = gaussian_kernel(z_eval, Z_source, bandwidth)
    denom = np.maximum(Kz.sum(axis=1, keepdims=True), 1e-12)
    W = Kz / denom

    Bz_eval = Bz_func(z_eval)
    if Bz_eval.ndim == 1:
        Bz_eval = Bz_eval.reshape(-1, 1)

    nbz = Bz_eval.shape[1]
    n_eval = z_eval.shape[0]

    A_stack = np.zeros((n_eval, d_phi, nbx))

    for i in range(n_eval):
        w = W[i]
        A_stack[i] = Phi_source.T @ (w[:, None] * Bx_source)

    n_rows = n_eval * d_phi
    n_param = nbx * nbz

    M = np.zeros((n_rows, n_param))
    y = np.tile(mu_target, n_eval)

    for i in range(n_eval):
        A_i = A_stack[i]
        b_i = Bz_eval[i].reshape(-1)
        block = np.kron(b_i.reshape(1, -1), A_i)

        start = i * d_phi
        M[start:start + d_phi, :] = block

    lhs = M.T @ M + lambda_reg * np.eye(n_param)
    rhs = M.T @ y

    try:
        fac = cho_factor(lhs, lower=True, check_finite=False)
        vec_beta = cho_solve(fac, rhs, check_finite=False)
    except Exception:
        vec_beta = np.linalg.solve(lhs, rhs)

    Beta = vec_beta.reshape(nbx, nbz)

    def _raw_r(X_query, Z_query):
        X_query, Z_query = _check_xz(X_query, Z_query)

        Bx_q = Bx_func(X_query)
        Bz_q = Bz_func(Z_query)

        if Bz_q.ndim == 1:
            Bz_q = Bz_q.reshape(-1, 1)

        vals = np.sum(Bx_q * (Bz_q @ Beta.T), axis=1)
        return vals

    # Fixed normalizer estimated once on the training source sample.
    normalizer = None
    train_raw = _raw_r(X_source, Z_source)
    train_clipped = train_raw

    if clip is not None:
        low, high = clip
        train_clipped = np.clip(train_clipped, low, high)

    if normalize:
        normalizer = float(np.mean(train_clipped))
        if not np.isfinite(normalizer) or normalizer <= 0:
            normalizer = None

    def r_func(X_query, Z_query):
        vals = _raw_r(X_query, Z_query)
        return _clip_and_normalize(
            vals,
            clip=clip,
            normalizer=normalizer,
        )

    info = {
        "method": "kmm",
        "Beta": Beta,
        "bandwidth": bandwidth,
        "lambda_reg": lambda_reg,
        "clip": clip,
        "normalize": normalize,
        "normalizer": normalizer,
        "train_summary": summarize_ratio_values(r_func(X_source, Z_source)),
    }

    if return_info:
        return Beta, r_func, info

    return Beta, r_func


# ============================================================
# Method 2: pooled uLSIF, ignores Z
# ============================================================

def fit_pooled_ulsif_density_ratio(
    X_source,
    X_target,
    basis_func=None,
    lambda_reg=1e-3,
    clip=(0.05, 20.0),
    normalize=True,
    return_info=False,
):
    """
    Estimate dQ_X / dP_X using pooled source covariates, ignoring Z.

    This is not the target continuous conditional ratio, but it is useful as a
    stable baseline and debugging option.
    """
    X_source = _as_2d(X_source)
    X_target = _as_2d(X_target)

    if basis_func is None:
        basis_func, _ = make_bspline_from_data(
            np.vstack([X_source, X_target]),
            degree=3,
            df=5,
            include_intercept=False,
        )

    Phi_s = basis_func(X_source)
    Phi_t = basis_func(X_target)

    mu_t = Phi_t.mean(axis=0)
    Sigma_s = (Phi_s.T @ Phi_s) / X_source.shape[0]
    lhs = Sigma_s + lambda_reg * np.eye(Sigma_s.shape[0])

    theta = np.linalg.solve(lhs, mu_t)

    def _raw_r(X_query):
        X_query = _as_2d(X_query)
        return basis_func(X_query) @ theta

    normalizer = None
    train_raw = _raw_r(X_source)

    if clip is not None:
        low, high = clip
        train_raw = np.clip(train_raw, low, high)

    if normalize:
        normalizer = float(np.mean(train_raw))
        if not np.isfinite(normalizer) or normalizer <= 0:
            normalizer = None

    def r_func(X_query, Z_query=None):
        vals = _raw_r(X_query)
        return _clip_and_normalize(
            vals,
            clip=clip,
            normalizer=normalizer,
        )

    info = {
        "method": "pooled_ulsif",
        "theta": theta,
        "lambda_reg": lambda_reg,
        "clip": clip,
        "normalize": normalize,
        "normalizer": normalizer,
        "train_summary": summarize_ratio_values(r_func(X_source)),
    }

    if return_info:
        return r_func, info

    return r_func


# ============================================================
# Method 3: local logistic density ratio
# ============================================================

def fit_local_logistic_density_ratio(
    X_source,
    Z_source,
    X_target,
    n_centers=10,
    bandwidth=None,
    center_method="quantile",
    clip=(0.05, 20.0),
    normalize=True,
    model_params=None,
    random_state=123,
    return_info=False,
):
    """
    Estimate r(x,z) by local source-vs-target logistic classifiers.

    For each Z center, source observations receive kernel weights around that
    center. Target observations receive total weight matched to the local source
    weight, so the fitted class prior is approximately balanced. Then

        dQ_X / dP_{X|Z=z}(x) approx p(T=target|x) / p(T=source|x).
    """
    X_source, Z_source = _check_xz(X_source, Z_source)
    X_target = _as_2d(X_target)

    if bandwidth is None:
        bandwidth = median_bandwidth(Z_source)

    centers = select_z_centers(
        Z_source,
        n_centers=n_centers,
        method=center_method,
        random_state=random_state,
    )

    model_params = {} if model_params is None else dict(model_params)
    model_params.setdefault("C", 1.0)
    model_params.setdefault("solver", "lbfgs")
    model_params.setdefault("max_iter", 1000)
    model_params.setdefault("random_state", random_state)

    X_all = np.vstack([X_source, X_target])
    y_all = np.concatenate([
        np.zeros(X_source.shape[0], dtype=int),
        np.ones(X_target.shape[0], dtype=int),
    ])

    models = []
    source_weight_sums = []

    for j, center in enumerate(centers):
        w_source = np.exp(
            -0.5 * ((Z_source - center) / bandwidth) ** 2
        )

        source_sum = float(np.sum(w_source))
        source_weight_sums.append(source_sum)

        if source_sum <= 1e-12:
            w_source = np.ones_like(w_source)
            source_sum = float(np.sum(w_source))

        # Match total target weight to total local source weight.
        w_target = np.full(
            X_target.shape[0],
            source_sum / X_target.shape[0],
        )

        sample_weight = np.concatenate([w_source, w_target])

        model = LogisticRegression(**model_params)
        model.fit(X_all, y_all, sample_weight=sample_weight)

        models.append(model)

    centers = np.asarray(centers, dtype=float)
    source_weight_sums = np.asarray(source_weight_sums, dtype=float)

    if center_method == "quantile":
        edges = np.percentile(
            Z_source,
            np.linspace(0, 100, centers.shape[0] + 1),
        )
    else:
        edges = None

    def _labels(Z_query):
        Z_query = np.asarray(Z_query, dtype=float).reshape(-1)

        if edges is not None:
            labels = np.digitize(
                Z_query,
                edges[1:-1],
                right=True,
            )
            labels = np.clip(labels, 0, centers.shape[0] - 1)
            return labels

        dist = np.abs(Z_query[:, None] - centers[None, :])
        return np.argmin(dist, axis=1)

    def _raw_r(X_query, Z_query):
        X_query, Z_query = _check_xz(X_query, Z_query)
        labels = _labels(Z_query)

        out = np.zeros(X_query.shape[0])

        for j, model in enumerate(models):
            mask = labels == j
            if not np.any(mask):
                continue

            prob_target = model.predict_proba(X_query[mask])[:, 1]
            prob_target = np.clip(prob_target, 1e-6, 1.0 - 1e-6)

            # Balanced local classifier: ratio approx odds.
            out[mask] = prob_target / (1.0 - prob_target)

        return out

    normalizer = None
    train_raw = _raw_r(X_source, Z_source)

    if clip is not None:
        low, high = clip
        train_raw = np.clip(train_raw, low, high)

    if normalize:
        normalizer = float(np.mean(train_raw))
        if not np.isfinite(normalizer) or normalizer <= 0:
            normalizer = None

    def r_func(X_query, Z_query):
        vals = _raw_r(X_query, Z_query)
        return _clip_and_normalize(
            vals,
            clip=clip,
            normalizer=normalizer,
        )

    info = {
        "method": "local_logistic",
        "centers": centers,
        "bandwidth": bandwidth,
        "center_method": center_method,
        "clip": clip,
        "normalize": normalize,
        "normalizer": normalizer,
        "source_weight_sums": source_weight_sums,
        "train_summary": summarize_ratio_values(r_func(X_source, Z_source)),
    }

    if return_info:
        return r_func, info

    return r_func


# ============================================================
# Unified interface
# ============================================================

def fit_continuous_density_ratio(
    X_r,
    Z_r,
    X0,
    phi_func,
    method="kmm",
    x_basis_degree=3,
    x_basis_df=5,
    z_basis_degree=3,
    z_basis_df=5,
    bandwidth=None,
    lambda_reg=1e-5,
    clip=(0.05, 20.0),
    normalize=True,
    n_centers=10,
    center_method="quantile",
    model_params=None,
    oracle_func=None,
    random_state=123,
    return_info=False,
):
    """
    Fit r(x,z) on the r fold.

    Supported methods
    -----------------
    kmm:
        Conditional moment-matching estimator.

    pooled_ulsif:
        Pooled source-vs-target ratio estimator, ignoring Z.

    local_logistic:
        Local source-vs-target logistic density-ratio estimator over Z centers.

    oracle:
        Use a supplied oracle_func(X_query, Z_query), useful in simulations.

    Returns
    -------
    r_func : callable
        r_func(X_query, Z_query).

    info : dict, optional
        Returned when return_info=True.
    """
    X_r, Z_r = _check_xz(X_r, Z_r)
    X0 = _as_2d(X0)

    if method == "oracle":
        if oracle_func is None:
            raise ValueError("oracle_func must be provided when method='oracle'.")

        def r_func(X_query, Z_query):
            vals = oracle_func(X_query, Z_query)
            return _clip_and_normalize(
                vals,
                clip=clip,
                normalizer=None,
            )

        info = {
            "method": "oracle",
            "clip": clip,
            "normalize": False,
            "train_summary": summarize_ratio_values(r_func(X_r, Z_r)),
        }

        if return_info:
            return r_func, info

        return r_func

    if method == "kmm":
        Bx_func, _ = make_bspline_from_data(
            np.vstack([X_r, X0]),
            degree=x_basis_degree,
            df=x_basis_df,
            include_intercept=False,
        )

        Bz_func, _ = make_bspline_from_data(
            Z_r.reshape(-1, 1),
            degree=z_basis_degree,
            df=z_basis_df,
            include_intercept=False,
        )

        _, r_func, info = estimate_r_kmm(
            X_source=X_r,
            Z_source=Z_r,
            X_target=X0,
            phi_func=phi_func,
            Bx_func=Bx_func,
            Bz_func=Bz_func,
            bandwidth=bandwidth,
            lambda_reg=lambda_reg,
            clip=clip,
            normalize=normalize,
            return_info=True,
        )

        if return_info:
            return r_func, info

        return r_func

    if method == "pooled_ulsif":
        r_func, info = fit_pooled_ulsif_density_ratio(
            X_source=X_r,
            X_target=X0,
            lambda_reg=lambda_reg,
            clip=clip,
            normalize=normalize,
            return_info=True,
        )

        if return_info:
            return r_func, info

        return r_func

    if method == "local_logistic":
        r_func, info = fit_local_logistic_density_ratio(
            X_source=X_r,
            Z_source=Z_r,
            X_target=X0,
            n_centers=n_centers,
            bandwidth=bandwidth,
            center_method=center_method,
            clip=clip,
            normalize=normalize,
            model_params=model_params,
            random_state=random_state,
            return_info=True,
        )

        if return_info:
            return r_func, info

        return r_func

    raise ValueError(f"Unknown continuous density-ratio method: {method}")