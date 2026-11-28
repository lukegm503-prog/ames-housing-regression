"""Cross-validate the housing price models and fit the final one.

Usage:
    python src/evaluate.py

Every score here is out-of-sample: 5-fold cross-validation, where each fold's houses are priced
by a model that never saw them, including the feature preparation and the backward feature
selection. Errors are reported in dollars and on Kaggle's metric for this competition
(root mean squared error of log price).
"""
import json
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold

from prepare import NUMERIC, Preprocessor

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
CV = KFold(n_splits=5, shuffle=True, random_state=0)


def load():
    df = pd.read_csv(ROOT / "data" / "train.csv", keep_default_na=False, na_values=["NA", ""])
    # The dataset's author recommends removing houses over 4,000 sq ft: two are partial sales of
    # very large new homes at far below market, and the rest are unusual enough to dominate a
    # linear fit. (De Cock, 2011, Journal of Statistics Education.)
    big = df["GrLivArea"] > 4000
    return df[~big].reset_index(drop=True), int(big.sum())


def backward_select(X, y):
    sfs = SequentialFeatureSelector(LinearRegression(), n_features_to_select="auto", tol=0.0001,
                                    direction="backward", scoring="r2", cv=5, n_jobs=-1)
    sfs.fit(X, y)
    return list(X.columns[sfs.get_support()])


def model_median(tr, te, y_tr):
    return np.full(len(te), np.median(y_tr))


def model_area_only(tr, te, y_tr):
    x_tr, x_te = np.log(tr[["GrLivArea"]]), np.log(te[["GrLivArea"]])
    return LinearRegression().fit(x_tr, y_tr).predict(x_te)


def make_ols(extra):
    def fit_predict(tr, te, y_tr):
        prep = Preprocessor().fit(tr)
        X_tr, X_te = prep.transform(tr, extra), prep.transform(te, extra)
        cols = backward_select(X_tr, y_tr)
        return LinearRegression().fit(X_tr[cols], y_tr).predict(X_te[cols])
    return fit_predict


def model_ridge(tr, te, y_tr):
    prep = Preprocessor().fit(tr)
    X_tr, X_te = prep.transform(tr), prep.transform(te)
    return RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(X_tr, y_tr).predict(X_te)


MODELS = {
    "Median price for every house (baseline)": model_median,
    "Living area only (baseline)": model_area_only,
    "Original features, collinearity fixed": make_ols(extra=False),
    "Plus sale condition (final model)": make_ols(extra=True),
    "Ridge regression, all features (comparison)": model_ridge,
}


def scores(y_log, pred_log):
    price, pred = np.exp(y_log), np.exp(pred_log)
    return {
        "rmse_log_price": float(np.sqrt(np.mean((y_log - pred_log) ** 2))),
        "mean_abs_error_usd": float(np.mean(np.abs(price - pred))),
        "median_abs_pct_error": float(np.median(np.abs(price - pred) / price) * 100),
        "r2_log_price": float(1 - np.sum((y_log - pred_log) ** 2) / np.sum((y_log - y_log.mean()) ** 2)),
    }


def main():
    df, removed = load()
    y = np.log(df["SalePrice"].values)
    print(f"{len(df)} houses ({removed} over 4,000 sq ft removed). Median price ${np.median(df['SalePrice']):,.0f}.")

    rows, oof = [], pd.DataFrame({"Id": df["Id"], "actual": df["SalePrice"]})
    for name, fit_predict in MODELS.items():
        t = time.time()
        pred = np.zeros(len(df))
        for tr_idx, te_idx in CV.split(df):
            pred[te_idx] = fit_predict(df.iloc[tr_idx], df.iloc[te_idx], y[tr_idx])
        s = scores(y, pred)
        rows.append({"model": name, **{k: round(v, 4) for k, v in s.items()}})
        oof[name] = np.round(np.exp(pred), 0)
        print(f"{name:45s} RMSE(log) {s['rmse_log_price']:.4f}  MAE ${s['mean_abs_error_usd']:,.0f}  "
              f"median error {s['median_abs_pct_error']:.1f}%  ({time.time() - t:.0f}s)")
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
    oof.to_csv(OUT / "cv_predictions.csv", index=False)

    # ---- Final model on all houses, for interpretation ----
    prep = Preprocessor().fit(df)
    X = prep.transform(df)
    cols = backward_select(X, y)
    fit = sm.OLS(y, sm.add_constant(X[cols])).fit(cov_type="HC3")
    coef = pd.DataFrame({"coef": fit.params, "std_err": fit.bse, "p_value": fit.pvalues})
    coef["pct_effect"] = (np.exp(coef["coef"]) - 1) * 100
    coef.round(5).to_csv(OUT / "final_model_coefficients.csv")

    # Living area: coefficient is per standard deviation of ln(sq ft); convert to an elasticity
    sd_ln_area = prep.scale["GrLivArea"][1]
    area_10pct = (1.10 ** (fit.params["GrLivArea"] / sd_ln_area) - 1) * 100 if "GrLivArea" in cols else None
    summary = {
        "houses": len(df), "removed_over_4000_sqft": removed,
        "features_offered": X.shape[1], "features_kept": len(cols),
        "in_sample_r2_log_price": round(fit.rsquared, 4),
        "price_change_for_10pct_more_living_area": round(area_10pct, 2) if area_10pct else None,
        "max_vif_numeric": None,
    }
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    A = sm.add_constant(X[cols]).values
    vifs = {c: variance_inflation_factor(A, i + 1) for i, c in enumerate(cols)}
    summary["max_vif_numeric"] = round(max(v for c, v in vifs.items() if c in NUMERIC), 2)
    summary["max_vif_any"] = round(max(vifs.values()), 2)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
