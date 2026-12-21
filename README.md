# AG-DRoL

Alignment-guided distributionally robust learning for multi-source domain adaptation.

Preprint (2026) · [arXiv:2612.14326](https://arxiv.org/abs/2612.14326)

Install the dependencies with `python -m pip install -r requirements.txt`.
Run Python from this directory or add it to your Python import path. The
release was checked with Python 3.12, NumPy 1.26.4, SciPy 1.13.1, pandas
2.2.2, Patsy 0.5.6 and scikit-learn 1.5.1.

| Method | Fitting function | Inputs | Principal outputs |
| --- | --- | --- | --- |
| Finite-source linear | `fit_agdrol_multi` | `X_list`, `Y_list`, `X0` | `beta_avg`, `Xi_avg` |
| Continuous-source linear | `fit_agdrol_continuous` | `X`, `Y`, `Z`, `X0`, `Gamma` | `beta_avg`, `Xi_avg` |
| Kernel ridge regression | `fit_agdrol_krr` | `X_list`, `Y_list`, `X0` | `coef_avg`, `mu_avg`, `X_centers` |

Covariates are two-dimensional arrays with observations in rows and the same
features in the same order across sources and target. Outcomes are aligned
vectors. `X0` contains unlabelled target covariates. For indexed sources, supply
one source index `Z` per labelled row and a divergence budget `Gamma`.
The finite-source and kernel functions can estimate the budget when omitted.
Each function returns a dictionary containing the fitted quantities,
fold-specific results and diagnostics.

Use the estimator wrappers for prediction on new covariates `X_new`.

```python
from agdrol import AGDRoLMulti, AGDRoLContinuous, AGDRoLKRR

linear = AGDRoLMulti().fit(X_list, Y_list, X0)
indexed = AGDRoLContinuous(Gamma=gamma).fit(X, Y, Z, X0)
kernel = AGDRoLKRR().fit(X_list, Y_list, X0)

linear_predictions = linear.predict(X_new)
indexed_predictions = indexed.predict(X_new)
kernel_predictions = kernel.predict(X_new)
```

The convenience function `fit_agdrol(method=..., **kwargs)` dispatches to the
fitting functions using `"multi"`, `"continuous"` or `"krr"`.
