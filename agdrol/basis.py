import numpy as np
import pandas as pd
from patsy import dmatrix
from sklearn.preprocessing import PolynomialFeatures
from sklearn.kernel_approximation import RBFSampler


def _make_xy_dataframe(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).reshape(-1)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of rows.")

    data = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
    data["y"] = Y
    return data


def generate_bspline_basis_by_source(X_list, Y_list, degree=3, df=8):
    B_list = []
    p_basis_list = []

    for X, Y in zip(X_list, Y_list):
        data = _make_xy_dataframe(X, Y)
        d = np.asarray(X).shape[1]

        terms = [
            f"bs(x{j}, df={df}, degree={degree}, include_intercept=True)"
            for j in range(d)
        ]
        terms.append(f"bs(y, df={df}, degree={degree}, include_intercept=True)")

        formula = " + ".join(terms) + " - 1"

        B = dmatrix(formula, data=data, return_type="dataframe").to_numpy()

        B_list.append(B)
        p_basis_list.append(B.shape[1])

    return B_list, p_basis_list


def generate_poly_basis_by_source(X_list, Y_list, degree=2, include_bias=True):
    B_list = []
    p_basis_list = []

    for X, Y in zip(X_list, Y_list):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float).reshape(-1, 1)
        XY = np.hstack([X, Y])

        B = PolynomialFeatures(
            degree=degree,
            include_bias=include_bias,
        ).fit_transform(XY)

        B_list.append(B)
        p_basis_list.append(B.shape[1])

    return B_list, p_basis_list


def generate_rbf_basis_by_source(
    X_list,
    Y_list,
    n_components=100,
    gamma=1.0,
    random_state=None,
):
    B_list = []
    p_basis_list = []

    for k, (X, Y) in enumerate(zip(X_list, Y_list)):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float).reshape(-1, 1)
        XY = np.hstack([X, Y])

        B = RBFSampler(
            gamma=gamma,
            n_components=n_components,
            random_state=None if random_state is None else random_state + k,
        ).fit_transform(XY)

        B_list.append(B)
        p_basis_list.append(B.shape[1])

    return B_list, p_basis_list


def generate_h_basis_by_source(X_list, Y_list, basis="bspline", **kwargs):
    if basis == "bspline":
        return generate_bspline_basis_by_source(X_list, Y_list, **kwargs)

    if basis == "poly":
        return generate_poly_basis_by_source(X_list, Y_list, **kwargs)

    if basis == "rbf":
        return generate_rbf_basis_by_source(X_list, Y_list, **kwargs)

    raise ValueError(f"Unknown basis: {basis}")


def phi_func(X):
    """Simple basis expansion: [1, X_1, ..., X_d]."""
    n, d = X.shape
    ones = np.ones((n, 1))
    return np.concatenate([ones, X], axis=1)
