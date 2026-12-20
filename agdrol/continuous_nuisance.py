import numpy as np
from numpy.linalg import pinv

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge

from .continuous_basis import select_z_centers


# ============================================================
# Basic feature construction
# ============================================================

def _add_intercept(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(X.shape[0]), X])


def make_xz_features(
    X,
    Z,
    z_degree=1,
    include_interaction=False,
):
    """
    Build global nuisance features from (X,Z).

    Default:
        [X, Z]

    If z_degree=2:
        [X, Z, Z^2]

    If include_interaction=True:
        [X, Z, ..., X*Z, X*Z^2, ...]
    """
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float).reshape(-1)

    if X.shape[0] != Z.shape[0]:
        raise ValueError("X and Z must have the same number of rows.")

    z_terms = [
        Z[:, None] ** power
        for power in range(1, z_degree + 1)
    ]

    parts = [X] + z_terms

    if include_interaction:
        for z_term in z_terms:
            parts.append(X * z_term)

    return np.concatenate(parts, axis=1)


# ============================================================
# Local ridge nuisance over Z
# ============================================================

def kernel_weighted_betas_for_centers(
    X,
    target,
    Z,
    centers,
    bandwidth=1.0,
    ridge_eps=1e-8,
    add_intercept=True,
    penalize_intercept=False,
):
    """
    Fit local weighted ridge regressions of target on X around each Z center.

    For each center c_j, solve

        min_b sum_i K_h(Z_i-c_j) (target_i - X_i^T b)^2
              + ridge_eps ||b||^2.

    Returns
    -------
    betas : list
        Local regression coefficients.

    pred_train : list
        Fitted values on training X for each local model.

    Wmat : np.ndarray
        Kernel weights, shape (n, n_centers).
    """
    X = np.asarray(X, dtype=float)
    target = np.asarray(target, dtype=float)
    Z = np.asarray(Z, dtype=float).reshape(-1)
    centers = np.asarray(centers, dtype=float).reshape(-1)

    if target.ndim == 1:
        target = target[:, None]

    if X.shape[0] != Z.shape[0] or X.shape[0] != target.shape[0]:
        raise ValueError("X, Z, and target must have the same number of rows.")

    if add_intercept:
        X_design = _add_intercept(X)
    else:
        X_design = X

    n, p = X_design.shape

    Wmat = np.exp(
        -0.5 * ((Z[:, None] - centers[None, :]) / bandwidth) ** 2
    )

    betas = []
    pred_train = []

    penalty = ridge_eps * np.eye(p)
    if add_intercept and not penalize_intercept:
        penalty[0, 0] = 0.0

    for j in range(centers.shape[0]):
        w = Wmat[:, j]

        XtW = X_design.T * w[None, :]
        lhs = XtW @ X_design + penalty
        rhs = XtW @ target

        beta_j = pinv(lhs) @ rhs

        betas.append(beta_j)
        pred_train.append(X_design @ beta_j)

    return betas, pred_train, Wmat


def fit_local_ridge_nuisance(
    X_train,
    Z_train,
    target_train,
    n_centers=10,
    bandwidth=1.0,
    center_method="quantile",
    ridge_eps=1e-8,
    add_intercept=True,
    random_state=123,
):
    """
    Fit local ridge nuisance model E[target | X, Z].

    Returns
    -------
    predictor : callable
        predictor(X_query, Z_query).
    """
    X_train = np.asarray(X_train, dtype=float)
    Z_train = np.asarray(Z_train, dtype=float).reshape(-1)
    target_train = np.asarray(target_train, dtype=float).reshape(-1)

    centers = select_z_centers(
        Z_train,
        n_centers=n_centers,
        method=center_method,
        random_state=random_state,
    )

    betas, _, _ = kernel_weighted_betas_for_centers(
        X=X_train,
        target=target_train,
        Z=Z_train,
        centers=centers,
        bandwidth=bandwidth,
        ridge_eps=ridge_eps,
        add_intercept=add_intercept,
    )

    if center_method == "quantile":
        edges = np.percentile(
            Z_train,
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

    def predictor(X_query, Z_query):
        X_query = np.asarray(X_query, dtype=float)
        Z_query = np.asarray(Z_query, dtype=float).reshape(-1)

        if X_query.shape[0] != Z_query.shape[0]:
            raise ValueError("X_query and Z_query must have the same number of rows.")

        if add_intercept:
            X_design = _add_intercept(X_query)
        else:
            X_design = X_query

        labels = _labels(Z_query)
        out = np.zeros(X_query.shape[0])

        for j in range(centers.shape[0]):
            mask = labels == j
            if not np.any(mask):
                continue

            pred_j = X_design[mask] @ betas[j]
            out[mask] = np.asarray(pred_j).reshape(-1)

        return out

    predictor.centers = centers
    predictor.method = "local_ridge"

    return predictor


# Backward-compatible alias.
fit_local_linear_nuisance = fit_local_ridge_nuisance


# ============================================================
# Global nuisance models over (X,Z)
# ============================================================

def _make_global_regressor(
    method,
    model_params=None,
    random_state=123,
):
    """
    Construct a global regression model for E[target | X,Z].
    """
    model_params = {} if model_params is None else dict(model_params)

    if method == "global_linear":
        return LinearRegression(**model_params)

    if method == "global_ridge":
        model_params.setdefault("alpha", 1.0)
        return Ridge(**model_params)

    if method == "global_lasso":
        model_params.setdefault("alpha", 1e-3)
        model_params.setdefault("max_iter", 5000)
        return Lasso(**model_params)

    if method == "global_elasticnet":
        model_params.setdefault("alpha", 1e-3)
        model_params.setdefault("l1_ratio", 0.5)
        model_params.setdefault("max_iter", 5000)
        return ElasticNet(**model_params)

    if method == "global_rf":
        model_params.setdefault("n_estimators", 200)
        model_params.setdefault("min_samples_leaf", 5)
        model_params.setdefault("random_state", random_state)
        model_params.setdefault("n_jobs", -1)
        return RandomForestRegressor(**model_params)

    if method == "global_gbm":
        model_params.setdefault("n_estimators", 200)
        model_params.setdefault("learning_rate", 0.05)
        model_params.setdefault("max_depth", 3)
        model_params.setdefault("random_state", random_state)
        return GradientBoostingRegressor(**model_params)

    if method == "global_mlp":
        model_params.setdefault("hidden_layer_sizes", (64,))
        model_params.setdefault("activation", "relu")
        model_params.setdefault("alpha", 1e-4)
        model_params.setdefault("max_iter", 500)
        model_params.setdefault("random_state", random_state)
        return MLPRegressor(**model_params)

    if method == "global_krr":
        model_params.setdefault("alpha", 1.0)
        model_params.setdefault("kernel", "rbf")
        return KernelRidge(**model_params)

    if hasattr(method, "fit") and hasattr(method, "predict"):
        return clone(method)

    raise ValueError(f"Unknown nuisance method: {method}")


def fit_global_nuisance(
    X_train,
    Z_train,
    target_train,
    method="global_ridge",
    z_degree=1,
    include_interaction=False,
    standardize=None,
    model_params=None,
    random_state=123,
):
    """
    Fit a global nuisance model E[target | X,Z].

    This is a more model-flexible alternative to local_ridge.
    """
    X_train = np.asarray(X_train, dtype=float)
    Z_train = np.asarray(Z_train, dtype=float).reshape(-1)
    target_train = np.asarray(target_train, dtype=float).reshape(-1)

    F_train = make_xz_features(
        X_train,
        Z_train,
        z_degree=z_degree,
        include_interaction=include_interaction,
    )

    model = _make_global_regressor(
        method=method,
        model_params=model_params,
        random_state=random_state,
    )

    if standardize is None:
        standardize = method in {
            "global_linear",
            "global_ridge",
            "global_lasso",
            "global_elasticnet",
            "global_mlp",
            "global_krr",
        }

    if standardize:
        fitted = make_pipeline(
            StandardScaler(),
            model,
        )
    else:
        fitted = model

    fitted.fit(F_train, target_train)

    def predictor(X_query, Z_query):
        X_query = np.asarray(X_query, dtype=float)
        Z_query = np.asarray(Z_query, dtype=float).reshape(-1)

        if X_query.shape[0] != Z_query.shape[0]:
            raise ValueError("X_query and Z_query must have the same number of rows.")

        F_query = make_xz_features(
            X_query,
            Z_query,
            z_degree=z_degree,
            include_interaction=include_interaction,
        )

        return np.asarray(fitted.predict(F_query), dtype=float).reshape(-1)

    predictor.method = method
    predictor.model = fitted

    return predictor


# ============================================================
# Unified nuisance interface
# ============================================================

def fit_continuous_nuisance(
    X_train,
    Z_train,
    target_train,
    method="local_ridge",
    n_centers=10,
    bandwidth=1.0,
    center_method="quantile",
    ridge_eps=1e-8,
    add_intercept=True,
    z_degree=1,
    include_interaction=False,
    standardize=None,
    model_params=None,
    random_state=123,
):
    """
    Unified interface for fitting E[target | X,Z].

    Supported methods
    -----------------
    Local:
        "local_ridge", "local_linear", "linear"

    Global:
        "global_linear", "global_ridge", "global_lasso",
        "global_elasticnet", "global_rf", "global_gbm",
        "global_mlp", "global_krr"
    """
    if method in {"linear", "local_linear", "local_ridge"}:
        return fit_local_ridge_nuisance(
            X_train=X_train,
            Z_train=Z_train,
            target_train=target_train,
            n_centers=n_centers,
            bandwidth=bandwidth,
            center_method=center_method,
            ridge_eps=ridge_eps,
            add_intercept=add_intercept,
            random_state=random_state,
        )

    if isinstance(method, str) and method.startswith("global_"):
        return fit_global_nuisance(
            X_train=X_train,
            Z_train=Z_train,
            target_train=target_train,
            method=method,
            z_degree=z_degree,
            include_interaction=include_interaction,
            standardize=standardize,
            model_params=model_params,
            random_state=random_state,
        )

    if hasattr(method, "fit") and hasattr(method, "predict"):
        return fit_global_nuisance(
            X_train=X_train,
            Z_train=Z_train,
            target_train=target_train,
            method=method,
            z_degree=z_degree,
            include_interaction=include_interaction,
            standardize=standardize,
            model_params=model_params,
            random_state=random_state,
        )

    raise ValueError(f"Unknown nuisance method: {method}")


def fit_continuous_nuisance_pair(
    X_train,
    Z_train,
    h_train,
    Y_train,
    method="local_ridge",
    n_centers=10,
    bandwidth=1.0,
    center_method="quantile",
    ridge_eps=1e-8,
    add_intercept=True,
    z_degree=1,
    include_interaction=False,
    standardize=None,
    model_params=None,
    random_state=123,
):
    """
    Fit the two nuisance functions:

        m(x,z) = E[Y h | X=x, Z=z],
        l(x,z) = E[h | X=x, Z=z].

    Returns
    -------
    dict
        {"m": m_model, "l": l_model}
    """
    X_train = np.asarray(X_train, dtype=float)
    Z_train = np.asarray(Z_train, dtype=float).reshape(-1)
    h_train = np.asarray(h_train, dtype=float).reshape(-1)
    Y_train = np.asarray(Y_train, dtype=float).reshape(-1)

    m_model = fit_continuous_nuisance(
        X_train=X_train,
        Z_train=Z_train,
        target_train=Y_train * h_train,
        method=method,
        n_centers=n_centers,
        bandwidth=bandwidth,
        center_method=center_method,
        ridge_eps=ridge_eps,
        add_intercept=add_intercept,
        z_degree=z_degree,
        include_interaction=include_interaction,
        standardize=standardize,
        model_params=model_params,
        random_state=random_state,
    )

    l_model = fit_continuous_nuisance(
        X_train=X_train,
        Z_train=Z_train,
        target_train=h_train,
        method=method,
        n_centers=n_centers,
        bandwidth=bandwidth,
        center_method=center_method,
        ridge_eps=ridge_eps,
        add_intercept=add_intercept,
        z_degree=z_degree,
        include_interaction=include_interaction,
        standardize=standardize,
        model_params=model_params,
        random_state=random_state + 1000,
    )

    return {
        "m": m_model,
        "l": l_model,
        "method": method,
    }


# ============================================================
# Target-side nuisance averages
# ============================================================
def predict_nuisance_target_average_by_centers(
    model,
    X0,
    Z_reference,
    centers,
    phi_X0=None,
):
    Z_reference = np.asarray(Z_reference).reshape(-1)
    centers = np.asarray(centers).reshape(-1)

    # 只在 centers 上预测
    pred_by_center = []
    for zc in centers:
        z0 = np.full(X0.shape[0], zc)
        pred_by_center.append(model(X0, z0))
    pred_by_center = np.asarray(pred_by_center)

    # 给每个 Z_reference 分配最近 center
    labels = np.argmin(
        np.abs(Z_reference[:, None] - centers[None, :]),
        axis=1,
    )

    return pred_by_center[labels]


def predict_nuisance_on_target_average(model, X0, Z_reference):
    """
    Evaluate nuisance model on target covariates for each reference Z.

    Returns
    -------
    pred : np.ndarray, shape (len(Z_reference), n0)

    pred[j, i] = model(X0_i, Z_reference_j).
    """
    X0 = np.asarray(X0, dtype=float)
    Z_reference = np.asarray(Z_reference, dtype=float).reshape(-1)

    out = []
    for z in Z_reference:
        z0 = np.full(X0.shape[0], z)
        out.append(model(X0, z0))

    return np.asarray(out, dtype=float)