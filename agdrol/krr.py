#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 12 19:51:30 2026

@author: rzwang
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

from .basis import phi_func as default_phi_func
from .density_ratio import fit_density_ratios_for_fold
from .gamma import estimate_gamma_multi
from .nuisance import fit_conditional_expectation
from .multi_fit import (
    validate_multi_inputs,
    make_multi_source_folds,
    _build_fold_basis,
    _make_theta_slices,
)


def rbf_kernel(X, Y=None, bandwidth=1.0):
    """
    RBF kernel matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray or None, shape (m, d)
    bandwidth : float

    Returns
    -------
    K : np.ndarray
        If Y is None, shape (n, n). Otherwise shape (n, m).
    """
    X = np.asarray(X, dtype=float)

    if Y is None:
        Y = X
    else:
        Y = np.asarray(Y, dtype=float)

    X_exp = X[:, None, :]
    Y_exp = Y[None, :, :]
    sqdist = np.sum((X_exp - Y_exp) ** 2, axis=2)

    return np.exp(-sqdist / (2.0 * bandwidth ** 2))


def build_krr_operator(
    X0,
    X_centers,
    bandwidth=1.0,
    lambda_krr=1e-2,
    ridge=1e-8,
):
    """
    Build the finite-dimensional KRR operator on kernel centers.

    We represent a function as

        f(x) = k(x, X_centers)^T coef.

    The robust reward uses the quadratic form

        mu^T (Sigma + lambda_krr K_cc)^{-1} mu,

    where

        Sigma = E_Q[k(X, X_c) k(X, X_c)^T].
    """
    X0 = np.asarray(X0, dtype=float)
    X_centers = np.asarray(X_centers, dtype=float)

    K0c = rbf_kernel(X0, X_centers, bandwidth=bandwidth)
    Kcc = rbf_kernel(X_centers, X_centers, bandwidth=bandwidth)

    n0 = X0.shape[0]
    Sigma = (K0c.T @ K0c) / n0

    operator = Sigma + lambda_krr * Kcc * 0.5
    operator = operator + ridge * np.eye(operator.shape[0])

    cho_operator = cho_factor(
        operator,
        lower=True,
        check_finite=False,
    )

    return {
        "X_centers": X_centers,
        "K0c": K0c,
        "Kcc": Kcc,
        "Sigma": Sigma,
        "operator": operator,
        "cho_operator": cho_operator,
    }


def compute_kernel_mu(
    X_source,
    Y_source,
    X_centers,
    r_hat,
    h_hat,
    m_hat_source=None,
    bandwidth=1.0,
):
    """
    Compute source-specific projected kernel moment.

    Non-debiased version:

        E_P[ r(X) Y h(X,Y) k(X, X_c) ].

    Debiased version:

        E_P[ r(X) {Y h(X,Y) - m(X)} k(X, X_c) ].
    """
    X_source = np.asarray(X_source, dtype=float)
    Y_source = np.asarray(Y_source, dtype=float).reshape(-1)
    r_hat = np.asarray(r_hat, dtype=float).reshape(-1)
    h_hat = np.asarray(h_hat, dtype=float).reshape(-1)

    if m_hat_source is None:
        weight = r_hat * Y_source * h_hat
    else:
        m_hat_source = np.asarray(m_hat_source, dtype=float).reshape(-1)
        weight = r_hat * (Y_source * h_hat - m_hat_source)

    K_source_centers = rbf_kernel(
        X_source,
        X_centers,
        bandwidth=bandwidth,
    )

    mu = np.mean(weight[:, None] * K_source_centers, axis=0)

    return mu


def fit_agdrol_krr(
    X_list,
    Y_list,
    X0,
    Gamma=None,
    gamma_method="pairwise_conditional_kl",
    gamma_scale=1.5,
    gamma_params=None,
    phi_func=None,
    density_ratio="ulsif",
    density_ratio_params=None,
    h_basis="bspline",
    h_basis_params=None,
    n_splits=3,
    bandwidth=1.0,
    lambda_krr=1e-2,
    n_centers=500,
    centers=None,
    lambda_mm=1e4,
    lambda_fd=1e2,
    lambda_xi=1.0,
    degree=3,
    n_knots=8,
    eps=1e-3,
    debias_method="ridge",
    max_iter=200,
    max_fun=100000,
    random_state=123,
    verbose=False,
):
    """
    Cross-fitted multi-source AG-DRoL with kernel ridge prediction.

    This is the KRR analogue of fit_agdrol_multi. The same three-fold structure
    is used:

        r fold   : estimate density ratios r_z
        m fold   : preliminary plug-in optimization and nuisance regression
        opt fold : final fixed-nuisance one-step optimization

    The linear moment Xi is replaced by a kernel mean vector mu over centers.
    """
    X_list, Y_list, X0 = validate_multi_inputs(X_list, Y_list, X0)

    rng = np.random.RandomState(random_state)

    if phi_func is None:
        phi_func = default_phi_func

    if Gamma is None:
        gamma_params = gamma_params or {}
        Gamma_info = estimate_gamma_multi(
            X_list,
            Y_list,
            method=gamma_method,
            scale=gamma_scale,
            **gamma_params,
        )
        Gamma_used = Gamma_info["gamma"]
    else:
        Gamma_used = Gamma
        Gamma_info = {
            "gamma": Gamma_used,
            "gamma_raw": None,
            "gamma_scale": None,
            "gamma_method": "fixed",
            "gamma_pair": None,
            "gamma_is_proxy": False,
        }

    n0 = X0.shape[0]

    if centers is None:
        if n_centers > n0:
            raise ValueError("n_centers cannot be larger than X0.shape[0].")
        center_idx = rng.choice(n0, size=n_centers, replace=False)
        X_centers = X0[center_idx]
    else:
        X_centers = np.asarray(centers, dtype=float)
        n_centers = X_centers.shape[0]
        center_idx = None

    krr_info = build_krr_operator(
        X0=X0,
        X_centers=X_centers,
        bandwidth=bandwidth,
        lambda_krr=lambda_krr,
    )

    folds = make_multi_source_folds(
        X_list,
        n_splits=n_splits,
        random_state=random_state,
    )

    fold_results = []

    for fold in folds:
        fold_result = solve_agdrol_krr_fold(
            X_list=X_list,
            Y_list=Y_list,
            X0=X0,
            fold=fold,
            Gamma=Gamma_used,
            phi_func=phi_func,
            krr_info=krr_info,
            density_ratio=density_ratio,
            density_ratio_params=density_ratio_params,
            h_basis=h_basis,
            h_basis_params=h_basis_params,
            bandwidth=bandwidth,
            lambda_mm=lambda_mm,
            lambda_fd=lambda_fd,
            lambda_xi=lambda_xi,
            degree=degree,
            n_knots=n_knots,
            eps=eps,
            debias_method=debias_method,
            max_iter=max_iter,
            max_fun=max_fun,
            random_state=random_state,
            verbose=verbose,
        )
        fold_results.append(fold_result)

    result = aggregate_krr_results(
        fold_results=fold_results,
        Gamma_info=Gamma_info,
        krr_info=krr_info,
        center_idx=center_idx,
        bandwidth=bandwidth,
        lambda_krr=lambda_krr,
    )
    result["Gamma"] = Gamma_used

    return result

def solve_agdrol_krr_fold(
    X_list,
    Y_list,
    X0,
    fold,
    Gamma,
    phi_func,
    krr_info,
    density_ratio="ulsif",
    density_ratio_params=None,
    h_basis="bspline",
    h_basis_params=None,
    bandwidth=1.0,
    lambda_mm=1e4,
    lambda_fd=1e2,
    lambda_xi=10,
    degree=3,
    n_knots=8,
    eps=1e-3,
    debias_method="ridge",
    max_iter=200,
    max_fun=100000,
    random_state=123,
    verbose=False,
):
    """
    Solve one KRR cross-fitting fold.

    Difference from the linear multi-source version:
        Xi is replaced by mu, a vector of kernel moments over X_centers.

    This version caches all fixed quantities before the objective calls:
        - r_hat on m/opt folds,
        - phi(X) on m/opt folds,
        - K(X, X_centers) on m/opt folds,
        - fixed nuisance predictions on opt fold and X0.

    In this version, mu is not treated as an optimization variable.
    For each theta, source-specific mu_k's are computed first, and
    the shared mu is set to their empirical average.
    """
    density_ratio_params = density_ratio_params or {}

    K = len(X_list)
    n_centers = krr_info["X_centers"].shape[0]
    X_centers = krr_info["X_centers"]
    K0c = krr_info["K0c"]
    cho_operator = krr_info["cho_operator"]

    fold_seed = random_state + fold["fold_id"]
    rng = np.random.RandomState(fold_seed)

    idx_r_list = fold["idx_r_list"]
    idx_m_list = fold["idx_m_list"]
    idx_opt_list = fold["idx_opt_list"]

    n0 = X0.shape[0]
    phi_X0 = phi_func(X0)
    moment_rhs_prelim = np.mean(phi_X0, axis=0)

    def _compute_kernel_mu_from_K(
        K_source_centers,
        Y_source,
        r_hat,
        h_hat,
        m_hat_source=None,
    ):
        """
        Compute the kernel moment using a cached kernel matrix.

        K_source_centers has shape (n_source, n_centers).
        """
        Y_source = np.asarray(Y_source, dtype=float).reshape(-1)
        r_hat = np.asarray(r_hat, dtype=float).reshape(-1)
        h_hat = np.asarray(h_hat, dtype=float).reshape(-1)

        if m_hat_source is None:
            weight = r_hat * Y_source * h_hat
        else:
            m_hat_source = np.asarray(m_hat_source, dtype=float).reshape(-1)
            weight = r_hat * (Y_source * h_hat - m_hat_source)

        return np.mean(weight[:, None] * K_source_centers, axis=0)

    # ------------------------------------------------------------
    # Step 1: estimate density ratios on the r fold.
    # ------------------------------------------------------------
    X_r_list = [
        X_list[k][idx_r_list[k]]
        for k in range(K)
    ]

    r_est_func_fold = fit_density_ratios_for_fold(
        X_r_list,
        X0,
        method=density_ratio,
        **density_ratio_params,
    )

    # ------------------------------------------------------------
    # Step 2: build source-specific h_z basis on m and opt folds.
    # ------------------------------------------------------------
    B_list_m, p_basis_list_m = _build_fold_basis(
        X_list=X_list,
        Y_list=Y_list,
        idx_list=idx_m_list,
        h_basis=h_basis,
        h_basis_params=h_basis_params,
        degree=degree,
        n_knots=n_knots,
        random_state=fold_seed,
    )

    B_list_opt, p_basis_list_opt = _build_fold_basis(
        X_list=X_list,
        Y_list=Y_list,
        idx_list=idx_opt_list,
        h_basis=h_basis,
        h_basis_params=h_basis_params,
        degree=degree,
        n_knots=n_knots,
        random_state=fold_seed + 10_000,
    )

    if p_basis_list_opt != p_basis_list_m:
        raise ValueError(
            f"Basis dim mismatch: p_basis_list_m={p_basis_list_m}, "
            f"p_basis_list_opt={p_basis_list_opt}."
        )

    p_basis_list = p_basis_list_m
    theta_slices, total_p_basis = _make_theta_slices(p_basis_list)

    # ------------------------------------------------------------
    # Step 3: cache all fixed m-fold quantities for preliminary loss.
    # ------------------------------------------------------------
    X_m_list = [
        X_list[k][idx_m_list[k]]
        for k in range(K)
    ]
    Y_m_list = [
        Y_list[k][idx_m_list[k]]
        for k in range(K)
    ]

    r_hat_m_list = [
        np.ravel(r_est_func_fold[k](X_m_list[k]))
        for k in range(K)
    ]

    phi_m_list = [
        phi_func(X_m_list[k])
        for k in range(K)
    ]

    K_m_centers_list = [
        rbf_kernel(
            X_m_list[k],
            X_centers,
            bandwidth=bandwidth,
        )
        for k in range(K)
    ]

    # ------------------------------------------------------------
    # Step 4: preliminary plug-in optimization on the m fold.
    # Here mu is recomputed as mean_k mu_k, not optimized directly.
    # ------------------------------------------------------------
    theta0_prelim = rng.randn(total_p_basis)

    def compute_prelim_mu_from_theta(theta_flat):
        C_flat = theta_flat[:total_p_basis]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        mu_k_list = []

        for k in range(K):
            Y_m = Y_m_list[k]
            B_k_m = B_list_m[k]
            theta_k = thetas[k]

            r_hat_m = r_hat_m_list[k]
            h_tilde_k = np.sqrt((B_k_m @ theta_k)*(B_k_m @ theta_k)+eps*eps)

            mu_k = _compute_kernel_mu_from_K(
                K_source_centers=K_m_centers_list[k],
                Y_source=Y_m,
                r_hat=r_hat_m,
                h_hat=h_tilde_k,
                m_hat_source=None,
            )
            mu_k_list.append(mu_k)

        mu = np.mean(mu_k_list, axis=0)
        return mu, mu_k_list

    def prelim_loss(theta_flat):
        C_flat = theta_flat[:total_p_basis]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        mu_k_list = []
        L_mm = 0.0
        L_fd = 0.0

        for k in range(K):
            Y_m = Y_m_list[k]
            B_k_m = B_list_m[k]
            theta_k = thetas[k]

            r_hat_m = r_hat_m_list[k]
            phi_m = phi_m_list[k]
            
            B_k_theta_1 = B_k_m @ theta_k
            h_tilde_k = np.sqrt(B_k_theta_1*B_k_theta_1+eps* eps)

            mu_k = _compute_kernel_mu_from_K(
                K_source_centers=K_m_centers_list[k],
                Y_source=Y_m,
                r_hat=r_hat_m,
                h_hat=h_tilde_k,
                m_hat_source=None,
            )
            mu_k_list.append(mu_k)

            moment_lhs = np.mean(
                r_hat_m[:, None] * phi_m * h_tilde_k[:, None],
                axis=0,
            )
            L_mm += np.sum((moment_lhs - moment_rhs_prelim) ** 2)

            fd_k = np.mean(h_tilde_k * np.log(h_tilde_k + 1e-12)-h_tilde_k+1)
            L_fd += max(fd_k - Gamma, 0.0)

        mu = np.mean(mu_k_list, axis=0)

        L_align = 0.0
        for mu_k in mu_k_list:
            L_align += np.sum((mu_k - mu) ** 2)

        operator_inv_mu = cho_solve(
            cho_operator,
            mu,
            check_finite=False,
        )
        quad_term = mu @ operator_inv_mu

        loss = (
            quad_term
            + lambda_mm * L_mm
            + lambda_fd * L_fd
            + lambda_xi * L_align
        )

        return loss

    res_prelim = minimize(
        prelim_loss,
        theta0_prelim,
        method="L-BFGS-B",
        options={
            "maxiter": max_iter,
            "maxfun": max_fun,
            "disp": False,
            "maxls": 50,
        },
    )

    theta_prelim_flat = res_prelim.x[:total_p_basis]
    mu_prelim, _ = compute_prelim_mu_from_theta(theta_prelim_flat)

    theta_tilde_list = [
        theta_prelim_flat[theta_slices[k]]
        for k in range(K)
    ]

    # ------------------------------------------------------------
    # Step 5: fit nuisance functions on the m fold using h_tilde_z.
    # ------------------------------------------------------------
    nuisance_models = []

    for k in range(K):
        X_m = X_m_list[k]
        Y_m = Y_m_list[k]
        B_k_m = B_list_m[k]
        theta_tilde_k = theta_tilde_list[k]
        
        B_k_theta = B_k_m @ theta_tilde_k
        h_tilde_k_m = np.sqrt(B_k_theta*B_k_theta+eps* eps)

        m_hat_model = fit_conditional_expectation(
            X_m,
            Y_m * h_tilde_k_m,
            method=debias_method,
        )
        l_hat_model = fit_conditional_expectation(
            X_m,
            h_tilde_k_m,
            method=debias_method,
        )

        nuisance_models.append(
            {
                "m": m_hat_model,
                "l": l_hat_model,
            }
        )

    # ------------------------------------------------------------
    # Step 6: cache all fixed opt-fold quantities for final loss.
    # ------------------------------------------------------------
    X_opt_list = [
        X_list[k][idx_opt_list[k]]
        for k in range(K)
    ]
    Y_opt_list = [
        Y_list[k][idx_opt_list[k]]
        for k in range(K)
    ]

    r_hat_opt_list = [
        np.ravel(r_est_func_fold[k](X_opt_list[k]))
        for k in range(K)
    ]

    phi_opt_list = [
        phi_func(X_opt_list[k])
        for k in range(K)
    ]

    K_opt_centers_list = [
        rbf_kernel(
            X_opt_list[k],
            X_centers,
            bandwidth=bandwidth,
        )
        for k in range(K)
    ]

    m_hat_Xopt_list = []
    m_hat_X0_list = []
    l_hat_Xopt_list = []
    l_hat_X0_list = []

    target_m_term_list = []
    target_l_rhs_list = []

    for k in range(K):
        X_opt = X_opt_list[k]

        m_hat_model = nuisance_models[k]["m"]
        l_hat_model = nuisance_models[k]["l"]

        m_hat_Xopt = np.asarray(m_hat_model(X_opt), dtype=float).reshape(-1)
        m_hat_X0 = np.asarray(m_hat_model(X0), dtype=float).reshape(-1)

        l_hat_Xopt = np.asarray(l_hat_model(X_opt), dtype=float).reshape(-1)
        l_hat_X0 = np.asarray(l_hat_model(X0), dtype=float).reshape(-1)

        m_hat_Xopt_list.append(m_hat_Xopt)
        m_hat_X0_list.append(m_hat_X0)

        l_hat_Xopt_list.append(l_hat_Xopt)
        l_hat_X0_list.append(l_hat_X0)

        target_m_term_list.append(
            (K0c.T @ m_hat_X0) / n0
        )

        target_l_rhs_list.append(
            np.mean(
                phi_X0 * (1.0 - l_hat_X0)[:, None],
                axis=0,
            )
        )

    # ------------------------------------------------------------
    # Step 7: final fixed-nuisance optimization on the opt fold.
    # Here mu is recomputed as mean_k mu_k, not optimized directly.
    # ------------------------------------------------------------
    theta0_final = theta_prelim_flat.copy()

    def compute_final_mu_from_theta(theta_flat):
        C_flat = theta_flat[:total_p_basis]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        mu_k_list = []

        for k in range(K):
            Y_opt = Y_opt_list[k]
            B_k_opt = B_list_opt[k]
            theta_k = thetas[k]

            r_hat_opt = r_hat_opt_list[k]
            
            B_k_theta = B_k_opt @ theta_k
            h_k_opt = np.sqrt(B_k_theta*B_k_theta+eps* eps)

            mu_k = (
                _compute_kernel_mu_from_K(
                    K_source_centers=K_opt_centers_list[k],
                    Y_source=Y_opt,
                    r_hat=r_hat_opt,
                    h_hat=h_k_opt,
                    m_hat_source=m_hat_Xopt_list[k],
                )
                + target_m_term_list[k]
            )
            mu_k_list.append(mu_k)

        mu = np.mean(mu_k_list, axis=0)
        return mu, mu_k_list

    def final_loss(theta_flat):
        C_flat = theta_flat[:total_p_basis]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        mu_k_list = []
        L_mm = 0.0
        L_fd = 0.0

        for k in range(K):
            Y_opt = Y_opt_list[k]
            B_k_opt = B_list_opt[k]
            theta_k = thetas[k]

            r_hat_opt = r_hat_opt_list[k]
            phi_opt = phi_opt_list[k]
            
            B_k_theta = B_k_opt @ theta_k

            h_k_opt = np.sqrt(B_k_theta*B_k_theta+eps* eps)

            mu_k = (
                _compute_kernel_mu_from_K(
                    K_source_centers=K_opt_centers_list[k],
                    Y_source=Y_opt,
                    r_hat=r_hat_opt,
                    h_hat=h_k_opt,
                    m_hat_source=m_hat_Xopt_list[k],
                )
                + target_m_term_list[k]
            )
            mu_k_list.append(mu_k)

            moment_lhs = np.mean(
                r_hat_opt[:, None]
                * phi_opt
                * (h_k_opt[:, None] - l_hat_Xopt_list[k][:, None]),
                axis=0,
            )
            moment_rhs = target_l_rhs_list[k]

            L_mm += np.sum((moment_lhs - moment_rhs) ** 2)

            fd_k = np.mean(h_k_opt * np.log(h_k_opt + 1e-12)-h_k_opt+1)
            L_fd += max(fd_k - Gamma, 0.0)

        mu = np.mean(mu_k_list, axis=0)

        L_align = 0.0
        for mu_k in mu_k_list:
            L_align += np.sum((mu_k - mu) ** 2)

        operator_inv_mu = cho_solve(
            cho_operator,
            mu,
            check_finite=False,
        )
        quad_term = mu @ operator_inv_mu

        loss = (
            quad_term
            + lambda_mm * L_mm
            + lambda_fd * L_fd
            + lambda_xi * L_align
        )

        return loss

    res_fold = minimize(
        final_loss,
        theta0_final,
        method="L-BFGS-B",
        options={
            "maxiter": max_iter,
            "maxfun": max_fun,
            "disp": False,
            "maxls": 50,
        },
    )

    theta_final_flat = res_fold.x[:total_p_basis]
    mu_fold, mu_k_final_list = compute_final_mu_from_theta(theta_final_flat)

    coef_fold = cho_solve(
        cho_operator,
        mu_fold,
        check_finite=False,
    )

    # ------------------------------------------------------------
    # Residual diagnostics at the final solution.
    # ------------------------------------------------------------
    theta_final_list = [
        theta_final_flat[theta_slices[k]]
        for k in range(K)
    ]

    mm_residual_by_source = []
    fd_residual_by_source = []
    alignment_residual_by_source = []

    for k in range(K):
        B_k_opt = B_list_opt[k]
        theta_k = theta_final_list[k]
        r_hat_opt = r_hat_opt_list[k]
        phi_opt = phi_opt_list[k]

        B_k_theta = B_k_opt @ theta_k
        h_k_opt = np.sqrt(B_k_theta * B_k_theta + eps * eps)

        # Balancing / moment-matching residual.
        moment_lhs = np.mean(
            r_hat_opt[:, None]
            * phi_opt
            * (h_k_opt[:, None] - l_hat_Xopt_list[k][:, None]),
            axis=0,
        )
        moment_residual = moment_lhs - target_l_rhs_list[k]
        mm_residual_by_source.append(
            np.max(np.abs(moment_residual))
        )

        # Positive violation of the f-divergence constraint.
        fd_k = np.mean(
            h_k_opt * np.log(h_k_opt + 1e-12)
            - h_k_opt
            + 1.0
        )
        fd_residual_by_source.append(
            max(fd_k - Gamma, 0.0)
        )

        # KRR analogue of the Xi/alignment residual: deviation of the
        # source-specific kernel moment from the shared kernel moment.
        alignment_residual_by_source.append(
            np.max(np.abs(mu_k_final_list[k] - mu_fold))
        )

    mm_residual = float(np.max(mm_residual_by_source))
    fd_residual = float(np.max(fd_residual_by_source))
    alignment_residual = float(np.max(alignment_residual_by_source))

    # Backward-compatible name used by the linear residual diagnostics.
    xi_residual = alignment_residual

    if verbose:
        print(
            f"KRR fold {fold['fold_id'] + 1}: "
            f"prelim_success={res_prelim.success}, "
            f"final_success={res_fold.success}, "
            f"prelim_loss={res_prelim.fun:.4e}, "
            f"final_loss={res_fold.fun:.4e}, "
        )

    return {
        "fold_id": fold["fold_id"],

        "mu_fold": mu_fold,
        "coef_fold": coef_fold,

        "mu_prelim": mu_prelim,
        "theta_prelim": theta_prelim_flat,
        "theta_opt": theta_final_flat,

        # Final-solution residual diagnostics.
        "mm_residual": mm_residual,
        "fd_residual": fd_residual,
        "alignment_residual": alignment_residual,
        "xi_residual": xi_residual,

        # Source-specific residual diagnostics.
        "mm_residual_by_source": np.asarray(mm_residual_by_source),
        "fd_residual_by_source": np.asarray(fd_residual_by_source),
        "alignment_residual_by_source": np.asarray(
            alignment_residual_by_source
        ),
        "xi_residual_by_source": np.asarray(
            alignment_residual_by_source
        ),

        "prelim_success": res_prelim.success,
        "prelim_message": res_prelim.message,
        "prelim_loss": res_prelim.fun,
        "prelim_nit": res_prelim.nit,
        "prelim_nfev": res_prelim.nfev,

        "optimizer_success": res_fold.success,
        "optimizer_message": res_fold.message,
        "optimizer_loss": res_fold.fun,
        "optimizer_nit": res_fold.nit,
        "optimizer_nfev": res_fold.nfev,

        "p_basis_list": p_basis_list,
        "total_p_basis": total_p_basis,
        "h_basis": h_basis,
        "mu_as_variable": False,
        "n_centers": n_centers,
    }

def aggregate_krr_results(
    fold_results,
    Gamma_info,
    krr_info,
    center_idx,
    bandwidth,
    lambda_krr,
):
    """Average fold-level kernel moments and kernel coefficients."""
    mu_folds = [
        res["mu_fold"]
        for res in fold_results
    ]
    coef_folds = [
        res["coef_fold"]
        for res in fold_results
    ]

    mu_avg = np.mean(mu_folds, axis=0)
    coef_avg = np.mean(coef_folds, axis=0)

    diagnostics = {
        "Gamma_info": Gamma_info,

        "prelim_success": [
            res["prelim_success"]
            for res in fold_results
        ],
        "prelim_loss": [
            res["prelim_loss"]
            for res in fold_results
        ],
        "prelim_message": [
            str(res["prelim_message"])
            for res in fold_results
        ],
        "prelim_nit": [
            res["prelim_nit"]
            for res in fold_results
        ],
        "prelim_nfev": [
            res["prelim_nfev"]
            for res in fold_results
        ],

        "optimizer_success": [
            res["optimizer_success"]
            for res in fold_results
        ],
        "optimizer_loss": [
            res["optimizer_loss"]
            for res in fold_results
        ],
        "optimizer_message": [
            str(res["optimizer_message"])
            for res in fold_results
        ],
        "optimizer_nit": [
            res["optimizer_nit"]
            for res in fold_results
        ],
        "optimizer_nfev": [
            res["optimizer_nfev"]
            for res in fold_results
        ],

        "p_basis_list": [
            res["p_basis_list"]
            for res in fold_results
        ],
        "total_p_basis": [
            res["total_p_basis"]
            for res in fold_results
        ],
        "h_basis": [
            res["h_basis"]
            for res in fold_results
        ],

        "center_idx": center_idx,
        "bandwidth": bandwidth,
        "lambda_krr": lambda_krr,
        "operator": krr_info["operator"],
        "Sigma": krr_info["Sigma"],
        "Kcc": krr_info["Kcc"],
    }

    return {
        "mu_avg": mu_avg,
        "coef_avg": coef_avg,
        "mu_folds": mu_folds,
        "coef_folds": coef_folds,

        # Compatibility aliases.
        "Xi_avg": mu_avg,
        "beta_avg": coef_avg,
        "Xi_folds": mu_folds,
        "beta_folds": coef_folds,

        "X_centers": krr_info["X_centers"],
        "fold_results": fold_results,
        "diagnostics": diagnostics,
    }


class AGDRoLKRR:
    """Lightweight sklearn-style wrapper around fit_agdrol_krr."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X_list, Y_list, X0):
        self.result_ = fit_agdrol_krr(
            X_list,
            Y_list,
            X0,
            **self.params,
        )
        self.mu_ = self.result_["mu_avg"]
        self.coef_ = self.result_["coef_avg"]
        self.X_centers_ = self.result_["X_centers"]
        self.diagnostics_ = self.result_["diagnostics"]

        bandwidth = self.result_["diagnostics"]["bandwidth"]
        self.bandwidth_ = bandwidth

        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict.")

        K_query = rbf_kernel(
            np.asarray(X, dtype=float),
            self.X_centers_,
            bandwidth=self.bandwidth_,
        )

        return K_query @ self.coef_

    def __call__(self, X):
        return self.predict(X)