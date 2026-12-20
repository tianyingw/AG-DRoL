import numpy as np

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_conditional_expectation(
    X,
    target,
    method="ridge",
    model_params=None,
    random_state=None,
):
    """
    Fit a conditional mean model E[target | X].

    Parameters
    ----------
    X : np.ndarray
        Covariates.

    target : np.ndarray
        Regression target.

    method : str or sklearn-style estimator
        Regression method.

    model_params : dict or None
        Extra model parameters.

    Returns
    -------
    predictor : callable
        predictor(X_query) returns predicted conditional mean.
    """
    X = np.asarray(X, dtype=float)
    target = np.asarray(target, dtype=float).reshape(-1)

    model_params = dict(model_params or {})

    if method == "linear":
        model = LinearRegression(**model_params)

    elif method == "ridge":
        model = Ridge(alpha=1.0, **model_params)

    elif method == "lasso":
        model = Lasso(alpha=1e-3, max_iter=5000, **model_params)

    elif method == "elasticnet":
        model = ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=5000, **model_params)

    elif method == "rf":
        model = RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=10,
            random_state=random_state,
            **model_params,
        )

    elif method == "gbm":
        model = GradientBoostingRegressor(
            random_state=random_state,
            **model_params,
        )

    elif method == "mlp":
        base = MLPRegressor(
            hidden_layer_sizes=(64,),
            max_iter=500,
            random_state=random_state,
            **model_params,
        )
        model = make_pipeline(StandardScaler(), base)

    elif method == "kernel_ridge":
        model = make_pipeline(
            StandardScaler(),
            KernelRidge(
                alpha=1.0,
                kernel="rbf",
                **model_params,
            ),
        )

    elif callable(method) and not isinstance(method, str):
        model = clone(method)

    else:
        raise ValueError(f"Unknown nuisance regression method: {method}")

    model.fit(X, target)

    def predictor(X_query):
        X_query = np.asarray(X_query, dtype=float)
        pred = model.predict(X_query)
        return np.asarray(pred, dtype=float).reshape(-1)

    return predictor