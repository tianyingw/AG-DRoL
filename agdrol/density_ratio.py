import numpy as np

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def default_r_feature_map(X):
    """
    Basic feature map for uLSIF: [1, X_1, ..., X_d].
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    return np.hstack([np.ones((n, 1)), X])


def fit_ulsif_density_ratio(
    X_source,
    X_target,
    feature_map=default_r_feature_map,
    lambda_reg=1e-2,
    clip=(0.0, np.inf),
    normalize=True,
):
    """
    Fit uLSIF-type density ratio r(x) = dQ_X / dP_X^z.

    Returns a callable r_fn(X_query).
    """
    X_source = np.asarray(X_source, dtype=float)
    X_target = np.asarray(X_target, dtype=float)

    Phi_source = feature_map(X_source)
    Phi_target = feature_map(X_target)

    mu_target = Phi_target.mean(axis=0)
    gram_source = (Phi_source.T @ Phi_source) / X_source.shape[0]
    gram_source = gram_source + lambda_reg * np.eye(gram_source.shape[0])

    theta = np.linalg.solve(gram_source, mu_target)

    def r_fn(X_query):
        Phi_query = feature_map(X_query)
        r = Phi_query @ theta
        r = np.asarray(r, dtype=float).reshape(-1)

        if clip is not None:
            low, high = clip
            r = np.clip(r, low, high)

        if normalize:
            mean_r = np.mean(r)
            if mean_r > 0:
                r = r / mean_r

        return r

    return r_fn


def fit_classifier_density_ratio(
    X_source,
    X_target,
    classifier="logistic",
    classifier_params=None,
    clip=(0.05, 20.0),
    normalize=True,
    random_state=None,
):
    """
    Fit density ratio by probabilistic classification.

    We train a classifier to distinguish target samples from source samples.
    If p(x) = P(label=target | X=x), then

        r(x) = q_X(x) / p_z,X(x)
             = p(x) / {1 - p(x)} * n_source / n_target.

    The sample-size correction accounts for the class prior used in the
    pooled classification problem.
    """
    X_source = np.asarray(X_source, dtype=float)
    X_target = np.asarray(X_target, dtype=float)

    n_source = X_source.shape[0]
    n_target = X_target.shape[0]

    X_train = np.vstack([X_source, X_target])
    y_train = np.concatenate([
        np.zeros(n_source, dtype=int),
        np.ones(n_target, dtype=int),
    ])

    classifier_params = dict(classifier_params or {})

    if classifier == "logistic":
        base = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            **classifier_params,
        )
        model = make_pipeline(StandardScaler(), base)

    elif classifier == "rf":
        model = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            random_state=random_state,
            **classifier_params,
        )

    elif classifier == "gbm":
        model = GradientBoostingClassifier(
            random_state=random_state,
            **classifier_params,
        )

    elif classifier == "mlp":
        base = MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=500,
            random_state=random_state,
            **classifier_params,
        )
        model = make_pipeline(StandardScaler(), base)

    else:
        # custom sklearn-style classifier
        model = clone(classifier)

    model.fit(X_train, y_train)

    def r_fn(X_query):
        proba = model.predict_proba(np.asarray(X_query, dtype=float))[:, 1]
        proba = np.clip(proba, 1e-6, 1.0 - 1e-6)

        odds = proba / (1.0 - proba)
        r = odds * (n_source / n_target)

        if clip is not None:
            low, high = clip
            r = np.clip(r, low, high)

        if normalize:
            mean_r = np.mean(r)
            if mean_r > 0:
                r = r / mean_r

        return r

    return r_fn


def fit_density_ratio(
    X_source,
    X_target,
    method="ulsif",
    random_state=None,
    **params,
):
    """
    Fit one source-to-target density ratio estimator.
    """
    if callable(method) and not isinstance(method, str):
        return method(X_source, X_target, **params)

    if method == "ulsif":
        return fit_ulsif_density_ratio(
            X_source,
            X_target,
            **params,
        )

    if method in {"logistic", "rf", "gbm", "mlp"}:
        return fit_classifier_density_ratio(
            X_source,
            X_target,
            classifier=method,
            random_state=random_state,
            **params,
        )

    raise ValueError(f"Unknown density-ratio method: {method}")


def fit_density_ratios_for_fold(
    X_list,
    X0,
    method="ulsif",
    random_state=None,
    **params,
):
    """
    Fit source-specific density ratios for one cross-fitting fold.

    Parameters
    ----------
    X_list : list of np.ndarray
        Source covariates from the r fold.

    X0 : np.ndarray
        Target covariates.

    method : str or callable
        Density-ratio method.

    Returns
    -------
    r_functions : list of callable
        r_functions[k](X_query) estimates dQ_X / dP_X^k.
    """
    r_functions = []

    for k, X_k in enumerate(X_list):
        seed_k = None if random_state is None else random_state + k

        r_k = fit_density_ratio(
            X_source=X_k,
            X_target=X0,
            method=method,
            random_state=seed_k,
            **params,
        )

        r_functions.append(r_k)

    return r_functions