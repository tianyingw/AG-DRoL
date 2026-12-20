import numpy as np
from scipy.optimize import minimize

from .continuous_basis import (
    phi_func as default_phi_func,
    validate_continuous_inputs,
    make_three_way_folds,
    make_z_spline_basis,
    transform_z_spline_basis,
    make_xy_basis,
    transform_xy_basis,
    make_z_kernel_matrix,
    select_z_centers,
    compute_h_continuous,
)
from .continuous_density_ratio import (
    fit_continuous_density_ratio,
    summarize_ratio_values,
)
from .continuous_nuisance import (
    fit_continuous_nuisance_pair,
    predict_nuisance_on_target_average,
    predict_nuisance_target_average_by_centers,
)


def estimate_sigma0_inv(X0, ridge=1e-8):
    """Estimate inverse second moment E_Q[XX^T]^{-1}."""
    X0 = np.asarray(X0, dtype=float)
    d = X0.shape[1]
    Sigma0 = (X0.T @ X0) / X0.shape[0]
    return np.linalg.inv(Sigma0 + ridge * np.eye(d))


def _fit_density_ratio_with_info(
    X_r,
    Z_r,
    X0,
    phi_func,
    method="kmm",
    params=None,
    random_state=123,
):
    """Call fit_continuous_density_ratio and always return (r_func, info)."""
    params = dict(params or {})

    out = fit_continuous_density_ratio(
        X_r=X_r,
        Z_r=Z_r,
        X0=X0,
        phi_func=phi_func,
        method=method,
        random_state=random_state,
        return_info=True,
        **params,
    )

    if isinstance(out, tuple) and len(out) == 2:
        r_func, info = out
    else:
        r_func, info = out, {"method": method}

    return r_func, info


def fit_agdrol_continuous(
    X,
    Y,
    Z,
    X0,
    Gamma,
    phi_func=None,
    Sigma0_inv=None,
    n_splits=3,
    # (X,Y) basis for h
    xy_basis="bspline",
    xy_basis_params=None,
    xy_n_knots=8,
    xy_degree=3,
    # Z spline basis for h
    z_n_knots=8,
    z_degree=3,
    z_include_bias=True,
    h_positive="clip",
    h_clip=None,
    # density ratio
    density_ratio_method="kmm",
    density_ratio_params=None,
    # local Z moment tests
    z_kernel_bandwidth=None,
    n_test_centers=50,
    test_center_method="quantile",
    # nuisance estimation
    nuisance_method="local_ridge",
    nuisance_params=None,
    nuisance_n_centers=40,
    nuisance_bandwidth=1.0,
    nuisance_center_method="quantile",
    nuisance_ridge_eps=1e-8,
    # objective weights
    lambda_mm=1e2,
    lambda_fd=10.0,
    lambda_xi=1.0,
    lambda_c=10,
    eps=1e-3,
    max_iter=200,
    max_fun=200000,
    random_state=123,
    verbose=True,
):
    """
    Cross-fitted AG-DRoL for continuously indexed sources.

    Model structure:
        h(X,Y,Z) = B(X,Y)^T {Psi(Z) C}.

    Fold roles:
        r fold   : fit r(X,Z)
        pre fold : preliminary plug-in optimization and nuisance fitting
        opt fold : fixed-nuisance final optimization

    Notes
    -----
    The updated interface is aligned with the refactored modules:
        continuous_basis.make_xy_basis / transform_xy_basis
        continuous_density_ratio.fit_continuous_density_ratio
        continuous_nuisance.fit_continuous_nuisance_pair
    """
    X, Y, Z, X0 = validate_continuous_inputs(X, Y, Z, X0)

    if phi_func is None:
        phi_func = default_phi_func

    if Sigma0_inv is None:
        Sigma0_inv = estimate_sigma0_inv(X0)

    folds = make_three_way_folds(
        n=X.shape[0],
        n_splits=n_splits,
        random_state=random_state,
    )

    fold_results = []

    for fold in folds:
        fold_result = solve_agdrol_continuous_fold(
            X=X,
            Y=Y,
            Z=Z,
            X0=X0,
            fold=fold,
            Gamma=Gamma,
            phi_func=phi_func,
            Sigma0_inv=Sigma0_inv,
            xy_basis=xy_basis,
            xy_basis_params=xy_basis_params,
            xy_n_knots=xy_n_knots,
            xy_degree=xy_degree,
            z_n_knots=z_n_knots,
            z_degree=z_degree,
            z_include_bias=z_include_bias,
            h_positive=h_positive,
            h_clip=h_clip,
            density_ratio_method=density_ratio_method,
            density_ratio_params=density_ratio_params,
            z_kernel_bandwidth=z_kernel_bandwidth,
            n_test_centers=n_test_centers,
            test_center_method=test_center_method,
            nuisance_method=nuisance_method,
            nuisance_params=nuisance_params,
            nuisance_n_centers=nuisance_n_centers,
            nuisance_bandwidth=nuisance_bandwidth,
            nuisance_center_method=nuisance_center_method,
            nuisance_ridge_eps=nuisance_ridge_eps,
            lambda_mm=lambda_mm,
            lambda_fd=lambda_fd,
            lambda_xi=lambda_xi,
            lambda_c=lambda_c,
            eps=eps,
            max_iter=max_iter,
            max_fun=max_fun,
            random_state=random_state,
            verbose=verbose,
        )
        fold_results.append(fold_result)

    result = aggregate_continuous_results(
        fold_results=fold_results,
        Gamma=Gamma,
        Sigma0_inv=Sigma0_inv,
        settings={
            "xy_basis": xy_basis,
            "xy_basis_params": xy_basis_params,
            "z_n_knots": z_n_knots,
            "z_degree": z_degree,
            "z_include_bias": z_include_bias,
            "h_positive": h_positive,
            "h_clip": h_clip,
            "density_ratio_method": density_ratio_method,
            "density_ratio_params": density_ratio_params,
            "nuisance_method": nuisance_method,
            "nuisance_params": nuisance_params,
            "lambda_mm": lambda_mm,
            "lambda_fd": lambda_fd,
            "lambda_xi": lambda_xi,
            "lambda_c": lambda_c,
        },
    )

    return result


def solve_agdrol_continuous_fold(
    X,
    Y,
    Z,
    X0,
    fold,
    Gamma,
    phi_func,
    Sigma0_inv,
    xy_basis="bspline",
    xy_basis_params=None,
    xy_n_knots=8,
    xy_degree=3,
    z_n_knots=8,
    z_degree=3,
    z_include_bias=True,
    h_positive="clip",
    h_clip=None,
    density_ratio_method="kmm",
    density_ratio_params=None,
    z_kernel_bandwidth=None,
    n_test_centers=10,
    test_center_method="quantile",
    nuisance_method="local_ridge",
    nuisance_params=None,
    nuisance_n_centers=10,
    nuisance_bandwidth=1.0,
    nuisance_center_method="quantile",
    nuisance_ridge_eps=1e-8,
    lambda_mm=1e2,
    lambda_fd=10.0,
    lambda_xi=1.0,
    lambda_c=0.01,
    eps=1e-3,
    max_iter=200,
    max_fun=100000,
    random_state=123,
    verbose=False,
):
    """Solve one continuous-source cross-fitting fold."""
    xy_basis_params = dict(xy_basis_params or {})
    density_ratio_params = dict(density_ratio_params or {})
    nuisance_params = dict(nuisance_params or {})

    fold_seed = random_state + fold["fold_id"]
    rng = np.random.RandomState(fold_seed)

    idx_r = fold["idx_r"]
    idx_pre = fold["idx_pre"]
    idx_opt = fold["idx_opt"]

    X_r, Z_r = X[idx_r], Z[idx_r]
    X_pre, Y_pre, Z_pre = X[idx_pre], Y[idx_pre], Z[idx_pre]
    X_opt, Y_opt, Z_opt = X[idx_opt], Y[idx_opt], Z[idx_opt]

    n0, d = X0.shape
    phi_X0 = phi_func(X0)
    phi0_mean = np.mean(phi_X0, axis=0)
    phi_pre = phi_func(X_pre)
    phi_opt = phi_func(X_opt)

    # ------------------------------------------------------------
    # Step 1: fit r(x,z) on r fold.
    # ------------------------------------------------------------
    r_func, r_info = _fit_density_ratio_with_info(
        X_r=X_r,
        Z_r=Z_r,
        X0=X0,
        phi_func=phi_func,
        method=density_ratio_method,
        params=density_ratio_params,
        random_state=fold_seed,
    )

    r_pre = np.ravel(r_func(X_pre, Z_pre))
    r_opt = np.ravel(r_func(X_opt, Z_opt))

    r_pre_summary = summarize_ratio_values(r_pre)
    r_opt_summary = summarize_ratio_values(r_opt)

    # ------------------------------------------------------------
    # Step 2: build h bases on pre and opt folds.
    # ------------------------------------------------------------
    # Fit the (X,Y) basis on the pre fold and reuse it on the opt fold.
    # This keeps the coefficient matrix C in a fixed coordinate system.
    xy_kwargs = dict(xy_basis_params)
    xy_kwargs.setdefault("basis", xy_basis)
    xy_kwargs.setdefault("degree", xy_degree)
    xy_kwargs.setdefault("n_knots", xy_n_knots)
    xy_kwargs.setdefault("random_state", fold_seed)

    B_pre, xy_basis_info = make_xy_basis(
        X_pre,
        Y_pre,
        **xy_kwargs,
    )
    B_opt = transform_xy_basis(
        X_opt,
        Y_opt,
        xy_basis_info,
    )

    p_xy = int(xy_basis_info["p_basis"])

    # Fit one Z-spline transformer on pre+opt and transform both folds.
    # This is safer than fitting two separate spline bases.
    Z_basis_fit = np.concatenate([Z_pre, Z_opt])
    _, z_transformer = make_z_spline_basis(
        Z_basis_fit,
        n_knots=z_n_knots,
        degree=z_degree,
        include_bias=z_include_bias,
    )
    Psi_pre = transform_z_spline_basis(Z_pre, z_transformer)
    Psi_opt = transform_z_spline_basis(Z_opt, z_transformer)

    p_z = int(Psi_pre.shape[1])
    total_c = p_z * p_xy

    # Z-kernel moment tests and f-divergence localization.
    Kz_pre, bw_pre = make_z_kernel_matrix(Z_pre, z_kernel_bandwidth)
    Kz_opt, bw_opt = make_z_kernel_matrix(Z_opt, z_kernel_bandwidth)

    centers_pre = select_z_centers(
        Z_pre,
        n_centers=min(n_test_centers, Z_pre.shape[0]),
        method=test_center_method,
        random_state=fold_seed,
    )
    centers_opt = select_z_centers(
        Z_opt,
        n_centers=min(n_test_centers, Z_opt.shape[0]),
        method=test_center_method,
        random_state=fold_seed + 10_000,
    )

    K_centers_pre = np.exp(
        -0.5 * ((centers_pre[:, None] - Z_pre[None, :]) / bw_pre) ** 2
    )
    K_centers_opt = np.exp(
        -0.5 * ((centers_opt[:, None] - Z_opt[None, :]) / bw_opt) ** 2
    )

    row_sum_pre = Kz_pre.sum(axis=1)
    row_sum_opt = Kz_opt.sum(axis=1)
    Gamma_vec_pre = np.full(Z_pre.shape[0], float(Gamma)) * (row_sum_pre + 1e-12)
    Gamma_vec_opt = np.full(Z_opt.shape[0], float(Gamma)) * (row_sum_opt + 1e-12)

    # ------------------------------------------------------------
    # Step 3: preliminary plug-in optimization on pre fold.
    # ------------------------------------------------------------
    C0 = rng.uniform(0.0, 0.1, size=(p_z, p_xy))
    Xi0 = rng.uniform(0.0, 0.1, size=d)
    theta0_prelim = np.concatenate([C0.ravel(), Xi0])

    def prelim_loss(theta_flat):
        C = theta_flat[:total_c].reshape(p_z, p_xy)
        Xi = theta_flat[total_c: total_c + d]

        h_pre = compute_h_continuous(
            B_pre,
            Psi_pre,
            C,
            eps=eps,
            positive=h_positive,
            h_clip=h_clip,
        )
        hY_pre = h_pre * Y_pre

        m1 = r_pre[:, None] * hY_pre[:, None] * X_pre - Xi[None, :]
        m2 = r_pre[:, None] * h_pre[:, None] * phi_pre - phi0_mean[None, :]

        S1 = (K_centers_pre @ m1) / X_pre.shape[0]
        S2 = (K_centers_pre @ m2) / X_pre.shape[0]

        L_mm = np.sum(S1 ** 2) + np.sum(S2 ** 2)

        fd = h_pre * np.log(h_pre + 1e-12)-h_pre+1
        violation = np.maximum(Kz_pre @ fd - Gamma_vec_pre, 0.0)
        L_fd = np.sum(violation)

        quad = Xi @ Sigma0_inv @ Xi
        C_reg = np.sum(C ** 2)

        return quad + lambda_mm * L_mm + lambda_fd * L_fd + lambda_c * C_reg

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

    C_tilde = res_prelim.x[:total_c].reshape(p_z, p_xy)
    Xi_prelim = res_prelim.x[total_c: total_c + d]

    h_tilde_pre = compute_h_continuous(
        B_pre,
        Psi_pre,
        C_tilde,
        eps=eps,
        positive=h_positive,
        h_clip=h_clip,
    )

    # ------------------------------------------------------------
    # Step 4: fit fixed nuisance models on pre fold.
    # ------------------------------------------------------------
    nuisance = fit_continuous_nuisance_pair(
        X_train=X_pre,
        Z_train=Z_pre,
        h_train=h_tilde_pre,
        Y_train=Y_pre,
        method=nuisance_method,
        n_centers=nuisance_n_centers,
        bandwidth=nuisance_bandwidth,
        center_method=nuisance_center_method,
        ridge_eps=nuisance_ridge_eps,
        random_state=fold_seed,
        **nuisance_params,
    )

    m_model = nuisance["m"]
    l_model = nuisance["l"]

    m_hat_opt = m_model(X_opt, Z_opt)
    l_hat_opt = l_model(X_opt, Z_opt)
    
    '''
    # Target-side averages are evaluated at each opt Z.
    m_hat_X0_by_opt = predict_nuisance_on_target_average(m_model, X0, Z_opt)
    l_hat_X0_by_opt = predict_nuisance_on_target_average(l_model, X0, Z_opt)
    '''
    # Target-side nuisance averages are evaluated only at representative Z centers,
    # then assigned back to each opt observation.
    Z_avg_centers = select_z_centers(
        Z_opt,
        n_centers=min(nuisance_n_centers, Z_opt.shape[0]),
        method=nuisance_center_method,
        random_state=fold_seed + 20_000,
    )

    m_hat_X0_by_opt = predict_nuisance_target_average_by_centers(
        model=m_model,
        X0=X0,
        Z_reference=Z_opt,
        centers=Z_avg_centers,
        )

    l_hat_X0_by_opt = predict_nuisance_target_average_by_centers(
        model=l_model,
        X0=X0,
        Z_reference=Z_opt,
        centers=Z_avg_centers,
    )
    m_hat_X0_X_mean = (m_hat_X0_by_opt @ X0) / n0
    l_hat_X0_phi_mean = (l_hat_X0_by_opt @ phi_X0) / n0

    # ------------------------------------------------------------
    # Step 5: final fixed-nuisance optimization on opt fold.
    # ------------------------------------------------------------
    theta0_final = res_prelim.x.copy()

    def final_loss(theta_flat):
        C = theta_flat[:total_c].reshape(p_z, p_xy)
        Xi = theta_flat[total_c: total_c + d]

        h_opt = compute_h_continuous(
            B_opt,
            Psi_opt,
            C,
            eps=eps,
            positive=h_positive,
            h_clip=h_clip,
        )
        hY_opt = h_opt * Y_opt

        m1 = (
            r_opt[:, None]
            * (hY_opt - m_hat_opt)[:, None]
            * X_opt
            - Xi[None, :]
            + m_hat_X0_X_mean
        )
        m2 = (
            r_opt[:, None]
            * (h_opt - l_hat_opt)[:, None]
            * phi_opt
            + l_hat_X0_phi_mean
            - phi0_mean[None, :]
        )

        S1 = (K_centers_opt @ m1) / X_opt.shape[0]
        S2 = (K_centers_opt @ m2) / X_opt.shape[0]

        L_mm = np.sum(S1 ** 2) + np.sum(S2 ** 2)

        fd = h_opt * np.log(h_opt + 1e-12)-h_opt+1
        violation = np.maximum(Kz_opt @ fd - Gamma_vec_opt, 0.0)
        L_fd = np.sum(violation)

        quad = Xi @ Sigma0_inv @ Xi
        C_reg = np.sum(C ** 2)

        return quad + lambda_mm * L_mm + lambda_fd * L_fd + lambda_c * C_reg

    res_final = minimize(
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

    Xi_fold = res_final.x[total_c: total_c + d]
    beta_fold = Sigma0_inv @ Xi_fold
    
    # ------------------------------------------------------------
# Compute residuals at the final solution
# ------------------------------------------------------------
    C_final = res_final.x[:total_c].reshape(p_z, p_xy)

    h_final = compute_h_continuous(
    B_opt,
    Psi_opt,
    C_final,
    eps=eps,
    positive=h_positive,
    h_clip=h_clip,
)
    hY_final = h_final * Y_opt

    m1_final = (
    r_opt[:, None]
    * (hY_final - m_hat_opt)[:, None]
    * X_opt
    - Xi_fold[None, :]
    + m_hat_X0_X_mean
)

    m2_final = (
    r_opt[:, None]
    * (h_final - l_hat_opt)[:, None]
    * phi_opt
    + l_hat_X0_phi_mean
    - phi0_mean[None, :]
)

    S1_final = (K_centers_opt @ m1_final) / X_opt.shape[0]
    S2_final = (K_centers_opt @ m2_final) / X_opt.shape[0]

# Moment-matching residual:
# maximum absolute residual across centers and moment coordinates
    mm_residual = max(
    np.max(np.abs(S1_final)),
    np.max(np.abs(S2_final)),
)

# f-divergence constraint residual:
# maximum positive constraint violation
    fd_final = (
    h_final * np.log(h_final + 1e-12)
    - h_final
    + 1
)
    fd_violation_final = np.maximum(
    Kz_opt @ fd_final - Gamma_vec_opt,
    0.0,
)
    fd_residual = np.max(fd_violation_final)

# Xi residual:
# residual of the predictive-moment equation containing Xi
    xi_residual = np.max(np.abs(S1_final))

    if verbose:
        print(
        f"Continuous fold {fold['fold_id'] + 1}: "
        f"prelim_success={res_prelim.success}, "
        f"final_success={res_final.success}, "
        f"prelim_loss={res_prelim.fun:.4e}, "
        f"final_loss={res_final.fun:.4e}, "
        
    )

    return {
    "fold_id": fold["fold_id"],

    "Xi_fold": Xi_fold,
    "beta_fold": beta_fold,

    "Xi_prelim": Xi_prelim,
    "theta_prelim": res_prelim.x,
    "theta_opt": res_final.x,

    # Final-solution residual diagnostics
    "mm_residual": float(mm_residual),
    "fd_residual": float(fd_residual),
    "xi_residual": float(xi_residual),

    # Detailed residual arrays
    "mm_residual_S1": S1_final,
    "mm_residual_S2": S2_final,
    "fd_violation": fd_violation_final,

    "prelim_success": res_prelim.success,
    "prelim_message": res_prelim.message,
    "prelim_loss": res_prelim.fun,
    "prelim_nit": res_prelim.nit,
    "prelim_nfev": res_prelim.nfev,

    "optimizer_success": res_final.success,
    "optimizer_message": res_final.message,
    "optimizer_loss": res_final.fun,
    "optimizer_nit": res_final.nit,
    "optimizer_nfev": res_final.nfev,

    "p_xy": p_xy,
    "p_z": p_z,
    "total_c": total_c,
    "xy_basis": xy_basis,
    "xy_basis_info": xy_basis_info,
    "z_kernel_bandwidth_pre": bw_pre,
    "z_kernel_bandwidth_opt": bw_opt,

    "density_ratio_info": r_info,
    "r_pre_summary": r_pre_summary,
    "r_opt_summary": r_opt_summary,
    "nuisance_method": nuisance_method,
    }


def aggregate_continuous_results(fold_results, Gamma, Sigma0_inv, settings=None):
    """Average fold-level Xi and beta estimates."""
    Xi_folds = [res["Xi_fold"] for res in fold_results]
    beta_folds = [res["beta_fold"] for res in fold_results]

    Xi_avg = np.mean(Xi_folds, axis=0)
    beta_avg = np.mean(beta_folds, axis=0)

    diagnostics = {
        "Gamma": Gamma,
        "Sigma0_inv": Sigma0_inv,
        "settings": settings or {},

        "prelim_success": [res["prelim_success"] for res in fold_results],
        "prelim_loss": [res["prelim_loss"] for res in fold_results],
        "prelim_message": [str(res["prelim_message"]) for res in fold_results],
        "prelim_nit": [res["prelim_nit"] for res in fold_results],
        "prelim_nfev": [res["prelim_nfev"] for res in fold_results],

        "optimizer_success": [res["optimizer_success"] for res in fold_results],
        "optimizer_loss": [res["optimizer_loss"] for res in fold_results],
        "optimizer_message": [str(res["optimizer_message"]) for res in fold_results],
        "optimizer_nit": [res["optimizer_nit"] for res in fold_results],
        "optimizer_nfev": [res["optimizer_nfev"] for res in fold_results],

        "p_xy": [res["p_xy"] for res in fold_results],
        "p_z": [res["p_z"] for res in fold_results],
        "total_c": [res["total_c"] for res in fold_results],
        "xy_basis": [res["xy_basis"] for res in fold_results],
        "z_kernel_bandwidth_pre": [res["z_kernel_bandwidth_pre"] for res in fold_results],
        "z_kernel_bandwidth_opt": [res["z_kernel_bandwidth_opt"] for res in fold_results],

        "density_ratio_info": [res["density_ratio_info"] for res in fold_results],
        "r_pre_summary": [res["r_pre_summary"] for res in fold_results],
        "r_opt_summary": [res["r_opt_summary"] for res in fold_results],
        "nuisance_method": [res["nuisance_method"] for res in fold_results],
    }

    return {
        "Xi_avg": Xi_avg,
        "beta_avg": beta_avg,
        "Xi_folds": Xi_folds,
        "beta_folds": beta_folds,
        "fold_results": fold_results,
        "diagnostics": diagnostics,
        "Gamma": Gamma,
    }


class AGDRoLContinuous:
    """Lightweight sklearn-style wrapper around fit_agdrol_continuous."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X, Y, Z, X0):
        self.result_ = fit_agdrol_continuous(X, Y, Z, X0, **self.params)
        self.Xi_ = self.result_["Xi_avg"]
        self.beta_ = self.result_["beta_avg"]
        self.diagnostics_ = self.result_["diagnostics"]
        return self

    def predict(self, X):
        if not hasattr(self, "beta_"):
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        return X @ self.beta_
