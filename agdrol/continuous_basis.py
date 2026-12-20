import numpy as np
import pandas as pd

from patsy import dmatrix, build_design_matrices
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures, StandardScaler
from sklearn.kernel_approximation import RBFSampler


# ============================================================
# Input checks and folds
# ============================================================

def validate_continuous_inputs(X, Y, Z, X0):
    """Basic input checks for continuously indexed sources."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).reshape(-1)
    Z = np.asarray(Z, dtype=float).reshape(-1)
    X0 = np.asarray(X0, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if X0.ndim != 2:
        raise ValueError("X0 must be a 2D array.")
    if X.shape[0] != Y.shape[0] or X.shape[0] != Z.shape[0]:
        raise ValueError("X, Y, and Z must have the same number of rows.")
    if X.shape[1] != X0.shape[1]:
        raise ValueError(
            f"X has dimension {X.shape[1]}, but X0 has dimension {X0.shape[1]}."
        )

    return X, Y, Z, X0


def make_three_way_folds(n, n_splits=3, random_state=123):
    """
    Build three-way cross-fitting folds.

    For each fold:
        r sample   = fold
        pre sample = fold + 1
        opt sample = fold + 2
    """
    if n_splits < 3:
        raise ValueError("The continuous debiased estimator requires n_splits >= 3.")

    rng = np.random.RandomState(random_state)
    perm = rng.permutation(n)
    idx_splits = np.array_split(perm, n_splits)

    folds = []
    for fold_id in range(n_splits):
        folds.append(
            {
                "fold_id": fold_id,
                "idx_r": idx_splits[fold_id],
                "idx_pre": idx_splits[(fold_id + 1) % n_splits],
                "idx_opt": idx_splits[(fold_id + 2) % n_splits],
            }
        )

    return folds


# ============================================================
# Moment-matching basis
# ============================================================

def phi_func(X):
    """Simple basis expansion: [1, X_1, ..., X_d]."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    ones = np.ones((X.shape[0], 1))
    return np.concatenate([ones, X], axis=1)


# ============================================================
# Z basis for h(X,Y,Z)
# ============================================================

def make_z_spline_basis(Z, n_knots=8, degree=3, include_bias=True):
    """
    Construct B-spline basis Psi(Z).

    This basis is used in the varying coefficient representation

        h(X,Y,Z) = B(X,Y)^T {Psi(Z) C}.
    """
    Z = np.asarray(Z, dtype=float).reshape(-1, 1)

    transformer = SplineTransformer(
        n_knots=n_knots,
        degree=degree,
        include_bias=include_bias,
    )

    Psi = transformer.fit_transform(Z)
    return Psi, transformer


def transform_z_spline_basis(Z, transformer):
    """Evaluate a fitted Z-spline transformer."""
    Z = np.asarray(Z, dtype=float).reshape(-1, 1)
    return transformer.transform(Z)


# ============================================================
# (X,Y) basis for h(X,Y,Z)
# ============================================================


def _make_xy_array(X, Y):
    """Combine X and Y into [X, Y]."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).reshape(-1)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of rows.")

    return np.column_stack([X, Y])


def _compute_bounds(A, margin=0.05):
    """Column-wise bounds with a small margin."""
    A = np.asarray(A, dtype=float)

    lower = np.min(A, axis=0)
    upper = np.max(A, axis=0)
    width = upper - lower
    width = np.where(width > 0, width, 1.0)

    return lower - margin * width, upper + margin * width


def _clip_to_bounds(A, lower, upper):
    """Column-wise clipping."""
    A = np.asarray(A, dtype=float)
    return np.minimum(np.maximum(A, lower), upper)


def _median_rbf_gamma(A, max_samples=1000, random_state=123):
    """
    Median heuristic for RBFSampler.

    RBFSampler uses exp(-gamma ||x-y||^2), so we use
    gamma = 1 / (2 med^2).
    """
    A = np.asarray(A, dtype=float)

    if A.shape[0] < 2:
        return 1.0

    rng = np.random.RandomState(random_state)

    if A.shape[0] > max_samples:
        idx = rng.choice(A.shape[0], size=max_samples, replace=False)
        A = A[idx]

    diff = A[:, None, :] - A[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    vals = dist[dist > 0]

    if vals.size == 0:
        return 1.0

    med = np.median(vals)

    if not np.isfinite(med) or med <= 0:
        return 1.0

    return float(1.0 / (2.0 * med ** 2))


def shrinking_bandwidth(z, exponent=1 / 5):
    """
    Shrinking bandwidth for localization over the continuous source index.

    The bandwidth is measured on the original scale of Z and satisfies
    b_n -> 0 and n * b_n / log(n) -> infinity.
    """
    z = np.asarray(z, dtype=float).reshape(-1)
    n = z.size

    if n < 2:
        return 1.0

    scale = np.std(z, ddof=1)

    if not np.isfinite(scale) or scale <= 0:
        scale = np.ptp(z)

    if not np.isfinite(scale) or scale <= 0:
        return 1.0

    return float(1.06 * scale * n ** (-exponent))


def make_xy_basis(
    X,
    Y,
    basis="bspline",
    degree=3,
    n_knots=8,
    include_intercept=False,
    add_intercept=True,
    standardize=None,
    clip_input=True,
    bound_margin=0.05,
    poly_include_bias=True,
    n_components=100,
    gamma=None,
    random_state=123,
):
    """
    Fit and evaluate the (X,Y) basis used in h(X,Y,Z).

    Parameters
    ----------
    basis : {"bspline", "poly", "rbf"}
        Type of basis for the joint vector (X,Y).

    Returns
    -------
    B : np.ndarray
        Basis matrix on the input sample.

    basis_info : dict
        Fitted basis information. Pass this to transform_xy_basis
        to evaluate the same basis on another fold.
    """
    XY = _make_xy_array(X, Y)
    n_features = XY.shape[1]

    if standardize is None:
        use_standardize = basis in {"rbf"}
    else:
        use_standardize = bool(standardize)

    if use_standardize:
        scaler = StandardScaler()
        XY_fit = scaler.fit_transform(XY)
    else:
        scaler = None
        XY_fit = XY

    if basis == "bspline":
        lower, upper = _compute_bounds(XY_fit, margin=bound_margin)

        if clip_input:
            XY_fit_use = _clip_to_bounds(XY_fit, lower, upper)
        else:
            XY_fit_use = XY_fit

        colnames = [f"v{i}" for i in range(n_features)]
        data = pd.DataFrame(XY_fit_use, columns=colnames)

        terms = []
        for j, col in enumerate(colnames):
            terms.append(
                "bs("
                f"{col}, "
                f"df={n_knots}, "
                f"degree={degree}, "
                f"include_intercept={include_intercept}, "
                f"lower_bound={lower[j]}, "
                f"upper_bound={upper[j]}"
                ")"
            )

        formula = " + ".join(terms)
        if not add_intercept:
            formula = formula + " - 1"

        design = dmatrix(formula, data, return_type="dataframe")
        B = np.asarray(design, dtype=float)

        basis_info = {
            "basis": "bspline",
            "design_info": design.design_info,
            "colnames": colnames,
            "n_features": n_features,
            "scaler": scaler,
            "use_standardize": use_standardize,
            "lower": lower,
            "upper": upper,
            "clip_input": clip_input,
            "p_basis": B.shape[1],
        }

        return B, basis_info

    if basis == "poly":
        model = PolynomialFeatures(
            degree=degree,
            include_bias=poly_include_bias,
        )
        B = model.fit_transform(XY_fit)

        basis_info = {
            "basis": "poly",
            "model": model,
            "n_features": n_features,
            "scaler": scaler,
            "use_standardize": use_standardize,
            "p_basis": B.shape[1],
        }

        return np.asarray(B, dtype=float), basis_info

    if basis == "rbf":
        if gamma is None or gamma == "median":
            gamma_used = _median_rbf_gamma(
                XY_fit,
                random_state=random_state,
            )
        else:
            gamma_used = float(gamma)

        model = RBFSampler(
            gamma=gamma_used,
            n_components=n_components,
            random_state=random_state,
        )

        B = model.fit_transform(XY_fit)

        basis_info = {
            "basis": "rbf",
            "model": model,
            "n_features": n_features,
            "scaler": scaler,
            "use_standardize": use_standardize,
            "gamma": gamma_used,
            "n_components": n_components,
            "p_basis": B.shape[1],
        }

        return np.asarray(B, dtype=float), basis_info

    raise ValueError(f"Unknown XY basis: {basis}")


def transform_xy_basis(X, Y, basis_info):
    """
    Evaluate a fitted (X,Y) basis on a new sample.
    """
    XY = _make_xy_array(X, Y)

    if XY.shape[1] != basis_info["n_features"]:
        raise ValueError(
            f"Expected {basis_info['n_features']} joint features, "
            f"got {XY.shape[1]}."
        )

    if basis_info["use_standardize"]:
        XY_use = basis_info["scaler"].transform(XY)
    else:
        XY_use = XY

    basis = basis_info["basis"]

    if basis == "bspline":
        if basis_info["clip_input"]:
            XY_use = _clip_to_bounds(
                XY_use,
                basis_info["lower"],
                basis_info["upper"],
            )

        data = pd.DataFrame(
            XY_use,
            columns=basis_info["colnames"],
        )

        B = build_design_matrices(
            [basis_info["design_info"]],
            data,
        )[0]

        return np.asarray(B, dtype=float)

    if basis in {"poly", "rbf"}:
        return np.asarray(
            basis_info["model"].transform(XY_use),
            dtype=float,
        )

    raise ValueError(f"Unknown XY basis: {basis}")


def positive_link(raw, eps=1e-3, positive="clip", h_clip=None):
    """
    Map raw scores to positive h values.
    """
    raw = np.asarray(raw, dtype=float)

    if positive == "clip":
        h = np.maximum(raw, eps)

    elif positive == "softplus":
        h = eps + np.log1p(np.exp(-np.abs(raw))) + np.maximum(raw, 0.0)

    elif positive == "abs":
        h = np.sqrt(raw ** 2 + eps ** 2)

    else:
        raise ValueError(f"Unknown positive transform: {positive}")

    if h_clip is not None:
        low, high = h_clip
        h = np.clip(h, low, high)

    return h


def compute_h_continuous(
    B_xy,
    Psi_z,
    C,
    eps=1e-3,
    positive="clip",
    h_clip=None,
    return_raw=False,
):
    """
    Compute

        h(X,Y,Z) = sum_j B_j(X,Y) * {Psi(Z) C}_j.
    """
    B_xy = np.asarray(B_xy, dtype=float)
    Psi_z = np.asarray(Psi_z, dtype=float)
    C = np.asarray(C, dtype=float)

    if B_xy.ndim != 2:
        raise ValueError("B_xy must be a 2D array.")
    if Psi_z.ndim != 2:
        raise ValueError("Psi_z must be a 2D array.")
    if C.ndim != 2:
        raise ValueError("C must be a 2D array.")
    if B_xy.shape[0] != Psi_z.shape[0]:
        raise ValueError("B_xy and Psi_z must have the same number of rows.")
    if Psi_z.shape[1] != C.shape[0]:
        raise ValueError(
            f"Psi_z has {Psi_z.shape[1]} columns, but C has {C.shape[0]} rows."
        )
    if B_xy.shape[1] != C.shape[1]:
        raise ValueError(
            f"B_xy has {B_xy.shape[1]} columns, but C has {C.shape[1]} columns."
        )

    Theta_z = Psi_z @ C
    raw = np.sum(B_xy * Theta_z, axis=1)

    h = positive_link(
        raw,
        eps=eps,
        positive=positive,
        h_clip=h_clip,
    )

    if return_raw:
        return h, raw

    return h
# ============================================================
# Product structure h(X,Y,Z)
# ============================================================

def positive_link(raw, eps=1e-3, positive="clip", h_clip=None):
    """
    Map raw scores to positive h values.

    positive:
        clip     : max(raw, eps)
        softplus : eps + log(1 + exp(raw)), numerically stable
        abs      : sqrt(raw^2 + eps^2)
    """
    raw = np.asarray(raw, dtype=float)

    if positive == "clip":
        h = np.maximum(raw, eps)

    elif positive == "softplus":
        h = eps + np.log1p(np.exp(-np.abs(raw))) + np.maximum(raw, 0.0)

    elif positive == "abs":
        h = np.sqrt(raw ** 2 + eps ** 2)

    else:
        raise ValueError(f"Unknown positive transform: {positive}")

    if h_clip is not None:
        low, high = h_clip
        h = np.clip(h, low, high)

    return h


def compute_h_continuous(
    B_xy,
    Psi_z,
    C,
    eps=1e-3,
    positive="clip",
    h_clip=None,
    return_raw=False,
):
    """
    Compute

        h(X,Y,Z) = sum_j B_j(X,Y) * {Psi(Z) C}_j.

    Parameters
    ----------
    B_xy : np.ndarray, shape (n, m)
        Basis matrix for (X,Y).

    Psi_z : np.ndarray, shape (n, T)
        Basis matrix for Z.

    C : np.ndarray, shape (T, m)
        Coefficient matrix.

    Returns
    -------
    h : np.ndarray, shape (n,)
    """
    B_xy = np.asarray(B_xy, dtype=float)
    Psi_z = np.asarray(Psi_z, dtype=float)
    C = np.asarray(C, dtype=float)

    if B_xy.ndim != 2:
        raise ValueError("B_xy must be a 2D array.")
    if Psi_z.ndim != 2:
        raise ValueError("Psi_z must be a 2D array.")
    if C.ndim != 2:
        raise ValueError("C must be a 2D array.")
    if B_xy.shape[0] != Psi_z.shape[0]:
        raise ValueError("B_xy and Psi_z must have the same number of rows.")
    if Psi_z.shape[1] != C.shape[0]:
        raise ValueError(
            f"Psi_z has {Psi_z.shape[1]} columns, but C has {C.shape[0]} rows."
        )
    if B_xy.shape[1] != C.shape[1]:
        raise ValueError(
            f"B_xy has {B_xy.shape[1]} columns, but C has {C.shape[1]} columns."
        )

    Theta_z = Psi_z @ C
    raw = np.sum(B_xy * Theta_z, axis=1)

    h = positive_link(
        raw,
        eps=eps,
        positive=positive,
        h_clip=h_clip,
    )

    if return_raw:
        return h, raw

    return h


# ============================================================
# Spline basis helper for continuous density-ratio estimation
# ============================================================

def make_bspline_from_data(
    X,
    degree=3,
    df=5,
    include_intercept=False,
    add_patsy_intercept=True,
    clip_input=True,
    bound_margin=0.05,
):
    """
    Fit a patsy B-spline formula on X and return a callable basis evaluator.

    This is mainly used by the continuous density-ratio estimator.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("X must be a 1D or 2D array.")

    n, d = X.shape
    df_list = [df] * d if isinstance(df, int) else list(df)

    if len(df_list) != d:
        raise ValueError("df must be an int or a list with length equal to X.shape[1].")

    colnames = [f"x{i}" for i in range(d)]

    lower, upper = _compute_bounds(
        X,
        margin=bound_margin,
    )
    X_design = _clip_to_bounds(X, lower, upper) if clip_input else X

    data = pd.DataFrame(X_design, columns=colnames)

    terms = []
    for j, col in enumerate(colnames):
        terms.append(
            "bs("
            f"{col}, "
            f"df={df_list[j]}, "
            f"degree={degree}, "
            f"include_intercept={include_intercept}, "
            f"lower_bound={lower[j]}, "
            f"upper_bound={upper[j]}"
            ")"
        )

    formula = " + ".join(terms)
    if not add_patsy_intercept:
        formula = formula + " - 1"

    design = dmatrix(
        formula,
        data,
        return_type="dataframe",
    )

    design_info = design.design_info
    B = np.asarray(design, dtype=float)

    def basis_func(X_new):
        X_new = np.asarray(X_new, dtype=float)

        if X_new.ndim == 1:
            X_new_2d = X_new.reshape(-1, 1)
        else:
            X_new_2d = X_new

        if X_new_2d.ndim != 2:
            raise ValueError("X_new must be a 1D or 2D array.")
        if X_new_2d.shape[1] != d:
            raise ValueError(
                f"Expected {d} columns, got {X_new_2d.shape[1]}."
            )

        X_eval = (
            _clip_to_bounds(X_new_2d, lower, upper)
            if clip_input
            else X_new_2d
        )

        data_new = pd.DataFrame(X_eval, columns=colnames)
        B_new = build_design_matrices(
            [design_info],
            data_new,
        )[0]

        return np.asarray(B_new, dtype=float)

    basis_func.formula = formula
    basis_func.design_info = design_info
    basis_func.lower = lower
    basis_func.upper = upper
    basis_func.clip_input = clip_input

    return basis_func, B


# ============================================================
# Z kernel basis for conditional expectation
# ============================================================

def gaussian_kernel(z, z_ref, bandwidth=None):
    """Gaussian localization kernel between z and z_ref."""
    z = np.atleast_1d(z).astype(float).reshape(-1, 1)
    z_ref = np.atleast_1d(z_ref).astype(float).reshape(1, -1)

    if bandwidth is None:
        bandwidth = shrinking_bandwidth(z_ref.reshape(-1))

    bandwidth = float(bandwidth)

    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be a positive finite number.")

    d2 = (z - z_ref) ** 2
    return np.exp(-0.5 * d2 / bandwidth**2)


def median_bandwidth(z):
    """Median heuristic for a one-dimensional source index."""
    z = np.asarray(z, dtype=float).reshape(-1)

    if z.size < 2:
        return 1.0

    D = np.abs(z[:, None] - z[None, :])
    vals = D[D > 0]

    if vals.size == 0:
        return 1.0

    med = np.median(vals)

    if not np.isfinite(med) or med <= 0:
        sd = np.std(z)
        return float(sd) if sd > 0 else 1.0

    return float(med)


def make_z_kernel_matrix(Z, bandwidth=None):
    """Gaussian localization matrix for the continuous source index."""
    Z = np.asarray(Z, dtype=float).reshape(-1)

    if bandwidth is None:
        bandwidth = shrinking_bandwidth(Z)

    Kz = gaussian_kernel(Z, Z, bandwidth)
    return Kz, bandwidth

def normalized_z_kernel_weights(z_eval, Z, bandwidth=None):
    Z = np.asarray(Z, dtype=float).reshape(-1)
    z_eval = np.asarray(z_eval, dtype=float).reshape(-1)

    if bandwidth is None:
        bandwidth = shrinking_bandwidth(Z)

    W = gaussian_kernel(z_eval, Z, bandwidth)
    denom = np.sum(W, axis=1, keepdims=True)

    if np.any(denom <= 0):
        raise ValueError("Kernel weights have zero row sum.")

    return W / denom, bandwidth


def select_z_centers(
    Z,
    n_centers=10,
    method="quantile",
    random_state=123,
):
    """Select representative source-index centers."""
    Z = np.asarray(Z, dtype=float).reshape(-1)

    if Z.size == 0:
        raise ValueError("Z is empty.")

    if n_centers >= Z.shape[0]:
        return np.sort(Z)

    if method == "quantile":
        pct = np.linspace(0, 100, n_centers)
        return np.percentile(Z, pct)

    if method == "random":
        rng = np.random.RandomState(random_state)
        idx = rng.choice(Z.shape[0], size=n_centers, replace=False)
        return np.sort(Z[idx])

    raise ValueError(f"Unknown center selection method: {method}")