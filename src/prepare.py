"""Feature preparation for the Ames housing model.

The cleaning decisions (which columns to use, transforms, outlier caps, category groupings)
come from the original exploration notebook. They are packaged here as a fit/transform step so
every value learned from the data (outlier caps, standardizing means, the lot frontage fill-in
model) is learned from the training rows only. That makes cross-validation honest: each
held-out fold is prepared using statistics from the other folds.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Columns kept from the original exploration (MSSubClass and GarageYrBlt were dropped there to
# reduce multicollinearity; GarageQual and GarageCond were flagged as nearly constant).
NUMERIC = ["LotArea", "LotFrontage", "GarageArea", "TotalBsmtSF", "GrLivArea", "1stFlrSF",
           "HouseAge", "AgeRemod", "YrSold"]
CATEGORICAL = ["LotConfig", "LandSlope", "Neighborhood", "OverallQual", "ExterQual", "Fireplaces",
               "FireplaceQu", "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath", "GarageType",
               "GarageFinish", "GarageCars", "PavedDrive", "OverallCond", "KitchenQual", "BsmtQual"]
# Added in v2: explains most of the unusually cheap sales the original notebook overwrote
EXTRA_CATEGORICAL = ["SaleCondition"]

# Transform applied before capping outliers, chosen in the original notebook to reduce skew
TRANSFORMS = {"LotArea": np.log10, "LotFrontage": np.log10, "TotalBsmtSF": np.sqrt,
              "GrLivArea": np.log, "1stFlrSF": np.log}
WINSORIZE = ["LotArea", "LotFrontage", "GarageArea", "TotalBsmtSF", "GrLivArea", "1stFlrSF",
             "HouseAge", "AgeRemod"]

GROUPS = {
    "LotConfig": {"Corner": "2Street", "FR2": "2Street", "CulDSac": "Other", "FR3": "Other"},
    "Neighborhood": {"NPkVill": "NAmes", "Blueste": "SWISU"},
    "OverallQual": {"1": "1-3", "2": "1-3", "3": "1-3"},
    "OverallCond": {"1": "1-3", "2": "1-3", "3": "1-3"},
    "FireplaceQu": {"Po": "Other", "None": "Other"},
    "GarageType": {"CarPort": "None", "Basment": "Other", "2Types": "Other"},
}
CAP_AT = {"Fireplaces": 2, "BsmtFullBath": 2, "BsmtHalfBath": 1, "HalfBath": 1, "GarageCars": 3}
FLOOR_AT = {"FullBath": 1}  # 0 and 1 full baths grouped together
# Levels given no column of their own. "No garage" is already GarageCars = 0, so a GarageFinish
# "None" column would make the garage-finish and garage-count columns add up to the same thing
# (perfect collinearity, the cause of the original model's infinite VIF and broken intercept).
NO_COLUMN = {"GarageFinish": "None"}


def base_features(df):
    """Row-level steps that don't learn anything from the data."""
    X = pd.DataFrame(index=df.index)
    X["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).astype(float)
    X["AgeRemod"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0).astype(float)
    X["YrSold"] = df["YrSold"].astype(float)
    for c in ["LotArea", "LotFrontage", "GarageArea", "TotalBsmtSF", "GrLivArea", "1stFlrSF"]:
        X[c] = df[c].astype(float)
    for c, f in TRANSFORMS.items():
        X[c] = f(X[c])

    for c in CATEGORICAL + EXTRA_CATEGORICAL:
        s = df[c]
        if c in CAP_AT:
            s = s.clip(upper=CAP_AT[c]).astype(int).astype(str).replace({str(CAP_AT[c]): f"{CAP_AT[c]}+"})
        elif c in FLOOR_AT:
            s = s.clip(lower=FLOOR_AT[c]).astype(int).astype(str).replace({"1": "0-1"})
        else:
            s = s.astype(str).replace({"nan": "None", "NA": "None"}).fillna("None")
        X[c] = s.replace(GROUPS.get(c, {}))
    return X


class Preprocessor:
    def fit(self, df):
        X = base_features(df)
        # Fill missing lot frontage from lot area (both logged), using rows that have it
        known = X["LotFrontage"].notna()
        self.frontage_model = LinearRegression().fit(X.loc[known, ["LotArea"]], X.loc[known, "LotFrontage"])
        X = self._fill_frontage(X)
        # Cap each numeric column at 3 standard deviations from its mean
        self.caps = {c: (X[c].mean() - 3 * X[c].std(), X[c].mean() + 3 * X[c].std()) for c in WINSORIZE}
        for c, (lo, hi) in self.caps.items():
            X[c] = X[c].clip(lo, hi)
        self.scale = {c: (X[c].mean(), X[c].std()) for c in NUMERIC}
        self.categories = {c: sorted(X[c].unique()) for c in CATEGORICAL + EXTRA_CATEGORICAL}
        return self

    def _fill_frontage(self, X):
        missing = X["LotFrontage"].isna()
        if missing.any():
            X.loc[missing, "LotFrontage"] = self.frontage_model.predict(X.loc[missing, ["LotArea"]])
        return X

    def transform(self, df, extra=True):
        X = self._fill_frontage(base_features(df))
        for c, (lo, hi) in self.caps.items():
            X[c] = X[c].clip(lo, hi)
        for c, (mu, sd) in self.scale.items():
            X[c] = (X[c] - mu) / sd
        cats = CATEGORICAL + (EXTRA_CATEGORICAL if extra else [])
        parts = [X[NUMERIC]]
        for c in cats:
            # One column per category except the first (the reference level); unseen levels are all zeros
            for level in self.categories[c][1:]:
                if NO_COLUMN.get(c) == level:
                    continue
                parts.append((X[c] == level).astype(float).rename(f"{c}_{level}"))
        return pd.concat(parts, axis=1)
