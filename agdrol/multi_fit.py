import numpy as np
from scipy.optimize import minimize

from .basis import generate_h_basis_by_source, phi_func as default_phi_func
from .density_ratio import fit_density_ratios_for_fold
from .gamma import estimate_gamma_multi
from .nuisance import fit_conditional_expectation


def fit_agdrol_multi(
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
    lambda_mm=1e4,
    lambda_fd=1e2,
    lambda_xi=10,
    degree=3,
    n_knots=8,
    eps=1e-3,
    debias_method="ridge",
    debias_params=None,
    max_iter=1000,
    max_fun=100000,
    random_state=123,
    verbose=False,
):
    """
    Cross-fitted multi-source AG-DRoL.

    This version always estimates source-specific density ratios r_z.
    The r_z(x) = 1 case is intentionally excluded from this function.
    """
    X_list, Y_list, X0 = validate_multi_inputs(X_list, Y_list, X0)

    if phi_func is None:
        phi_func = default_phi_func

    Sigma0_inv = estimate_sigma0_inv(X0)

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

    folds = make_multi_source_folds(
        X_list,
        n_splits=n_splits,
        random_state=random_state,
    )

    fold_results = []
    for fold in folds:
        fold_result = solve_agdrol_multi_fold(
            X_list=X_list,
            Y_list=Y_list,
            X0=X0,
            fold=fold,
            Gamma=Gamma_used,
            phi_func=phi_func,
            Sigma0_inv=Sigma0_inv,
            density_ratio=density_ratio,
            density_ratio_params=density_ratio_params,
            h_basis=h_basis,
            h_basis_params=h_basis_params,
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

    result = aggregate_multi_results(
        fold_results=fold_results,
        Gamma_info=Gamma_info,
        Sigma0_inv=Sigma0_inv,
    )
    result["Gamma"] = Gamma_used

    return result


def validate_multi_inputs(X_list, Y_list, X0):
    """Basic input checks for multi-source AG-DRoL."""
    if len(X_list) == 0:
        raise ValueError("X_list is empty.")
    if len(X_list) != len(Y_list):
        raise ValueError("X_list and Y_list must have the same length.")

    X_list = [np.asarray(X, dtype=float) for X in X_list]
    Y_list = [np.asarray(Y, dtype=float).reshape(-1) for Y in Y_list]
    X0 = np.asarray(X0, dtype=float)

    if X0.ndim != 2:
        raise ValueError("X0 must be a 2D array.")

    d = X0.shape[1]

    for k, (X_k, Y_k) in enumerate(zip(X_list, Y_list)):
        if X_k.ndim != 2:
            raise ValueError(f"X_list[{k}] must be a 2D array.")
        if X_k.shape[1] != d:
            raise ValueError(
                f"X_list[{k}] has dimension {X_k.shape[1]}, "
                f"but X0 has dimension {d}."
            )
        if Y_k.shape[0] != X_k.shape[0]:
            raise ValueError(
                f"X_list[{k}] and Y_list[{k}] have incompatible lengths."
            )

    return X_list, Y_list, X0


def estimate_sigma0_inv(X0, ridge=1e-8):
    """Estimate inverse second moment E_Q[XX^T]^{-1} from target covariates."""
    d = X0.shape[1]
    Sigma0 = np.einsum("bi,bj->ij", X0, X0) / X0.shape[0]
    return np.linalg.inv(Sigma0 + ridge * np.eye(d))


def make_multi_source_folds(
    X_list,
    n_splits=3,
    random_state=123,
):
    """
    Build source-wise three-way cross-fitting folds.

    For each fold:
        r sample            = fold
        nuisance sample     = fold + 1
        optimization sample = fold + 2
    """
    if n_splits < 3:
        raise ValueError("The debiased multi-source version requires n_splits >= 3.")

    rng = np.random.RandomState(random_state)
    K = len(X_list)

    idx_splits_list = []
    for k in range(K):
        n_k = X_list[k].shape[0]
        perm = rng.permutation(n_k)
        idx_splits_list.append(np.array_split(perm, n_splits))

    folds = []
    for fold in range(n_splits):
        idx_r_list = [
            idx_splits_list[k][fold]
            for k in range(K)
        ]
        idx_m_list = [
            idx_splits_list[k][(fold + 1) % n_splits]
            for k in range(K)
        ]
        idx_opt_list = [
            idx_splits_list[k][(fold + 2) % n_splits]
            for k in range(K)
        ]

        folds.append(
            {
                "fold_id": fold,
                "idx_r_list": idx_r_list,
                "idx_m_list": idx_m_list,
                "idx_opt_list": idx_opt_list,
            }
        )

    return folds


def _basis_kwargs_for_fold(
    h_basis,
    h_basis_params,
    degree,
    n_knots,
    random_state=None,
):
    """
    Construct keyword arguments for generate_h_basis_by_source.

    For bspline:
        use degree and n_knots as default degree/df.

    For poly:
        use degree as default polynomial degree.

    For rbf:
        pass random_state if not supplied.
    """
    params = dict(h_basis_params or {})

    if h_basis == "bspline":
        params.setdefault("degree", degree)
        params.setdefault("df", n_knots)

    elif h_basis == "poly":
        params.setdefault("degree", degree)

    elif h_basis == "rbf":
        if random_state is not None:
            params.setdefault("random_state", random_state)

    return params


def _build_fold_basis(
    X_list,
    Y_list,
    idx_list,
    h_basis,
    h_basis_params,
    degree,
    n_knots,
    random_state=None,
):
    """
    Build source-specific h_z(X, Y) basis matrices on a fold role.

    This does not use X0, because h_z is a function of joint source variables
    (X, Y), and target Y is unobserved.
    """
    X_fold_list = [
        X_list[k][idx_list[k]]
        for k in range(len(X_list))
    ]
    Y_fold_list = [
        Y_list[k][idx_list[k]]
        for k in range(len(Y_list))
    ]

    basis_kwargs = _basis_kwargs_for_fold(
        h_basis=h_basis,
        h_basis_params=h_basis_params,
        degree=degree,
        n_knots=n_knots,
        random_state=random_state,
    )

    B_list, p_basis_list = generate_h_basis_by_source(
        X_fold_list,
        Y_fold_list,
        basis=h_basis,
        **basis_kwargs,
    )

    return B_list, p_basis_list


def _make_theta_slices(p_basis_list):
    """
    Create slices for source-specific theta blocks.
    """
    theta_slices = []
    start = 0

    for p_k in p_basis_list:
        stop = start + p_k
        theta_slices.append(slice(start, stop))
        start = stop

    total_p_basis = start

    return theta_slices, total_p_basis

def solve_agdrol_multi_fold(
    X_list,
    Y_list,
    X0,
    fold,
    Gamma,
    phi_func,
    Sigma0_inv,
    density_ratio="ulsif",
    density_ratio_params=None,
    h_basis="bspline",
    h_basis_params=None,
    lambda_mm=1e2,
    lambda_fd=1e2,
    lambda_xi=1e3,
    degree=3,
    n_knots=8,
    eps=1e-3,
    debias_method="ridge",
    debias_params=None,
    max_iter=200,
    max_fun=100000,
    random_state=123,
    verbose=False,
):
    """
    Solve one cross-fitting fold of the multi-source AG-DRoL estimator.

    Data roles:
        r fold   : estimate density ratios r_z
        m fold   : preliminary optimization for h_tilde_z and nuisance estimation
        opt fold : final fixed-nuisance optimization

    This version always estimates source-specific density ratios r_z.
    The r_z(x) = 1 case is not included.
    """
    if density_ratio == "identity":
        raise ValueError(
            "density_ratio='identity' is not supported in solve_agdrol_multi_fold."
        )

    density_ratio_params = density_ratio_params or {}

    K = len(X_list)
    d = X0.shape[1]
    fold_seed = random_state + fold["fold_id"]
    rng = np.random.RandomState(fold_seed)

    idx_r_list = fold["idx_r_list"]
    idx_m_list = fold["idx_m_list"]
    idx_opt_list = fold["idx_opt_list"]

    phi_X0 = phi_func(X0)

    # ------------------------------------------------------------
    # Step 1: estimate density-ratio functions on the r fold.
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
    # Step 2: build source-specific bases on the m fold and opt fold.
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
            f"p_basis_list_opt={p_basis_list_opt}"
        )

    p_basis_list = p_basis_list_m
    theta_slices, total_p_basis = _make_theta_slices(p_basis_list)

    # ------------------------------------------------------------
    # Step 3: preliminary optimization on the m fold.
    # This does not use m_z or l_z. It is the plug-in version.
    # ------------------------------------------------------------
    theta0_prelim = rng.randn(total_p_basis + d)

    def prelim_loss(theta_flat):
        C_flat = theta_flat[:total_p_basis]
        Xi = theta_flat[total_p_basis: total_p_basis + d]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        Xi_k_list = []
        L_mm = 0.0
        L_fd = 0.0
        L_align = 0.0

        for k in range(K):
            X_m = X_list[k][idx_m_list[k]]
            Y_m = Y_list[k][idx_m_list[k]]
            B_k_m = B_list_m[k]
            theta_k = thetas[k]

            r_hat_m = np.ravel(r_est_func_fold[k](X_m))
            h_tilde_k = np.maximum(B_k_m @ theta_k, eps)

            # Plug-in Xi_k without debiasing correction.
            XY_m = X_m * Y_m[:, None]
            Xi_k = np.mean(
                r_hat_m[:, None] * XY_m * h_tilde_k[:, None],
                axis=0,
            )
            Xi_k_list.append(Xi_k)

            # Plug-in moment matching:
            # E_Q phi(X) ≈ E_{P_z} r_z(X) phi(X) h_z(X,Y).
            phi_m = phi_func(X_m)
            moment_lhs = np.mean(
                r_hat_m[:, None] * phi_m * h_tilde_k[:, None],
                axis=0,
            )
            moment_rhs = np.mean(phi_X0, axis=0)
            L_mm += np.sum((moment_lhs - moment_rhs) ** 2)

            fd_k = np.mean(h_tilde_k * np.log(h_tilde_k + 1e-12)-h_tilde_k+1)
            L_fd += max(fd_k - Gamma, 0.0)

        for Xi_k in Xi_k_list:
            L_align += np.sum((Xi_k - Xi) ** 2)

        quad_term = Xi @ Sigma0_inv @ Xi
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
    Xi_prelim = res_prelim.x[total_p_basis: total_p_basis + d]

    theta_tilde_list = [
        theta_prelim_flat[theta_slices[k]]
        for k in range(K)
    ]

    # ------------------------------------------------------------
    # Step 4: fit nuisance functions on the m fold using h_tilde_z.
    # Fit:
    #   m_z(x)   ≈ E[Y h_tilde_z(X,Y) | X=x]
    #   ell_z(x) ≈ E[h_tilde_z(X,Y) | X=x]
    # ------------------------------------------------------------
    nuisance_models = []

    for k in range(K):
        X_m = X_list[k][idx_m_list[k]]
        Y_m = Y_list[k][idx_m_list[k]]
        B_k_m = B_list_m[k]
        theta_tilde_k = theta_tilde_list[k]

        h_tilde_k_m = np.maximum(B_k_m @ theta_tilde_k, eps)

        m_hat_model = fit_conditional_expectation(
            X_m,
            Y_m * h_tilde_k_m,
            method=debias_method,
            model_params=debias_params,
            random_state=fold_seed + k,
        )
        l_hat_model = fit_conditional_expectation(
            X_m,
            h_tilde_k_m,
            method=debias_method,
            model_params=debias_params,
            random_state=fold_seed + 1000 + k,
        )

        nuisance_models.append(
            {
                "m": m_hat_model,
                "l": l_hat_model,
            }
        )

    # ------------------------------------------------------------
    # Step 5: final fixed-nuisance optimization on the opt fold.
    # Here m_z and l_z are fixed. No nuisance regression inside objective.
    # ------------------------------------------------------------
    theta0_final = res_prelim.x.copy()

    def final_loss(theta_flat):
        C_flat = theta_flat[:total_p_basis]
        Xi = theta_flat[total_p_basis: total_p_basis + d]

        thetas = [
            C_flat[theta_slices[k]]
            for k in range(K)
        ]

        Xi_k_list = []
        L_mm = 0.0
        L_fd = 0.0
        L_align = 0.0

        for k in range(K):
            X_opt = X_list[k][idx_opt_list[k]]
            Y_opt = Y_list[k][idx_opt_list[k]]
            B_k_opt = B_list_opt[k]
            theta_k = thetas[k]

            r_hat_opt = np.ravel(r_est_func_fold[k](X_opt))
            h_k_opt = np.maximum(B_k_opt @ theta_k, eps)

            m_hat_model = nuisance_models[k]["m"]
            l_hat_model = nuisance_models[k]["l"]

            m_hat_Xopt = m_hat_model(X_opt)
            m_hat_X0 = m_hat_model(X0)
            l_hat_Xopt = l_hat_model(X_opt)
            l_hat_X0 = l_hat_model(X0)

            # Debiased Xi_k.
            XY_opt = X_opt * Y_opt[:, None]
            Xi_k = (
                np.mean(
                    r_hat_opt[:, None]
                    * (
                        XY_opt * h_k_opt[:, None]
                        - m_hat_Xopt[:, None] * X_opt
                    ),
                    axis=0,
                )
                + np.mean(m_hat_X0[:, None] * X0, axis=0)
            )
            Xi_k_list.append(Xi_k)

            # Debiased moment matching.
            phi_opt = phi_func(X_opt)
            moment_lhs = np.mean(
                r_hat_opt[:, None]
                * phi_opt
                * (h_k_opt[:, None] - l_hat_Xopt[:, None]),
                axis=0,
            )
            moment_rhs = np.mean(
                phi_X0 * (1.0 - l_hat_X0)[:, None],
                axis=0,
            )
            L_mm += np.sum((moment_lhs - moment_rhs) ** 2)

            fd_k = np.mean(h_k_opt * np.log(h_k_opt + 1e-12)-h_k_opt+1)
            L_fd += max(fd_k - Gamma, 0.0)

        for Xi_k in Xi_k_list:
            L_align += np.sum((Xi_k - Xi) ** 2)

        quad_term = Xi @ Sigma0_inv @ Xi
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

    Xi_fold = res_fold.x[total_p_basis: total_p_basis + d]
    beta_fold = Sigma0_inv @ Xi_fold
    
    # ------------------------------------------------------------
# Residual diagnostics at the final solution
# ------------------------------------------------------------
    C_final_flat = res_fold.x[:total_p_basis]
    theta_final_list = [
    C_final_flat[theta_slices[k]]
    for k in range(K)
]

    mm_residual_by_source = []
    fd_residual_by_source = []
    xi_residual_by_source = []

    for k in range(K):
        X_opt = X_list[k][idx_opt_list[k]]
        Y_opt = Y_list[k][idx_opt_list[k]]
        B_k_opt = B_list_opt[k]
        theta_k = theta_final_list[k]

        r_hat_opt = np.ravel(r_est_func_fold[k](X_opt))
        h_k_opt = np.maximum(B_k_opt @ theta_k, eps)

        m_hat_model = nuisance_models[k]["m"]
        l_hat_model = nuisance_models[k]["l"]

        m_hat_Xopt = np.ravel(m_hat_model(X_opt))
        m_hat_X0 = np.ravel(m_hat_model(X0))
        l_hat_Xopt = np.ravel(l_hat_model(X_opt))
        l_hat_X0 = np.ravel(l_hat_model(X0))

    # Xi/alignment residual
        XY_opt = X_opt * Y_opt[:, None]
        Xi_k = (
        np.mean(
            r_hat_opt[:, None]
            * (
                XY_opt * h_k_opt[:, None]
                - m_hat_Xopt[:, None] * X_opt
            ),
            axis=0,
        )
        + np.mean(m_hat_X0[:, None] * X0, axis=0)
    )

        xi_residual_by_source.append(
        np.max(np.abs(Xi_k - Xi_fold))
    )

    # Moment-matching residual
        phi_opt = phi_func(X_opt)

        moment_lhs = np.mean(
        r_hat_opt[:, None]
        * phi_opt
        * (h_k_opt[:, None] - l_hat_Xopt[:, None]),
        axis=0,
    )
        moment_rhs = np.mean(
        phi_X0 * (1.0 - l_hat_X0)[:, None],
        axis=0,
    )

        mm_residual_by_source.append(
        np.max(np.abs(moment_lhs - moment_rhs))
    )

    # f-divergence positive violation
        fd_k = np.mean(
        h_k_opt * np.log(h_k_opt + 1e-12)
        - h_k_opt
        + 1.0
    )
        fd_residual_by_source.append(
        max(fd_k - Gamma, 0.0)
    )

# Overall maximum residual across sources
    mm_residual = float(np.max(mm_residual_by_source))
    fd_residual = float(np.max(fd_residual_by_source))
    xi_residual = float(np.max(xi_residual_by_source))

    
    
    if verbose:
        print(
            f"Fold {fold['fold_id'] + 1}: "
            f"prelim_success={res_prelim.success}, "
            f"final_success={res_fold.success}, "
            f"prelim_loss={res_prelim.fun:.4e}, "
            f"final_loss={res_fold.fun:.4e},"
            
        )

    return {
        "fold_id": fold["fold_id"],

        "Xi_fold": Xi_fold,
        "beta_fold": beta_fold,

        "Xi_prelim": Xi_prelim,
        "theta_prelim": res_prelim.x,
        "theta_opt": res_fold.x,
        
        # Final residual diagnostics
        "mm_residual": mm_residual,
        "fd_residual": fd_residual,
        "xi_residual": xi_residual,

        "prelim_success": res_prelim.success,
        "prelim_message": res_prelim.message,
        "prelim_loss": res_prelim.fun,

        "optimizer_success": res_fold.success,
        "optimizer_message": res_fold.message,
        "optimizer_loss": res_fold.fun,

        "p_basis_list": p_basis_list,
        "total_p_basis": total_p_basis,
        "h_basis": h_basis,
    }

def aggregate_multi_results(fold_results, Gamma_info, Sigma0_inv):
    """Average fold-level Xi and beta estimates."""
    Xi_folds = [
        res["Xi_fold"]
        for res in fold_results
    ]
    beta_folds = [
        res["beta_fold"]
        for res in fold_results
    ]

    Xi_avg = np.mean(Xi_folds, axis=0)
    beta_avg = np.mean(beta_folds, axis=0)

    diagnostics = {
        "Gamma_info": Gamma_info,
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
        "Sigma0_inv": Sigma0_inv,
    }

    return {
        "Xi_avg": Xi_avg,
        "beta_avg": beta_avg,
        "Xi_folds": Xi_folds,
        "beta_folds": beta_folds,
        "fold_results": fold_results,
        "diagnostics": diagnostics,
    }


class AGDRoLMulti:
    """Lightweight sklearn-style wrapper around fit_agdrol_multi."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X_list, Y_list, X0):
        self.result_ = fit_agdrol_multi(X_list, Y_list, X0, **self.params)
        self.Xi_ = self.result_["Xi_avg"]
        self.beta_ = self.result_["beta_avg"]
        self.diagnostics_ = self.result_["diagnostics"]
        return self

    def predict(self, X):
        if not hasattr(self, "beta_"):
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        return X @ self.beta_