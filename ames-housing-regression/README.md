# Predicting Home Sale Prices in Ames, Iowa

A linear regression model of home sale prices, built on the [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (1,460 sales in Ames, Iowa, 2006 to 2010). The focus is careful feature preparation and an honest estimate of how well the model prices houses it has never seen.

## Results

Scored with 5-fold cross-validation, so every house is priced by a model that never saw it:

| Model | Average error per house | Typical miss | Kaggle metric (RMSE of log price) |
|---|---|---|---|
| Median price for every house | $54,869 | 24.6% | 0.397 |
| Living area only | $37,159 | 15.5% | 0.270 |
| **Final model** | **$14,676** | **6.3%** | **0.120** |

The final model cuts the average error by about 73% compared with pricing every house at the median, and by about 60% compared with a model that uses living area alone. "Typical miss" is the median percentage error. The model explains 91% of the variation in log price on houses it wasn't trained on.

![Error vs. baselines](outputs/figures/error_vs_baselines.png)

## Approach

**Feature preparation.** I picked 31 of the dataset's 79 descriptive columns covering lot, location, quality, size, age, rooms, garage, and basement, and prepared each one individually (the full exploration is in [the original notebook](notebooks/v1_exploration.ipynb)):
- Log or square-root transforms for skewed measurements like lot size and living area
- Outliers capped at 3 standard deviations
- Missing lot frontage filled from lot size with a small regression
- Rare categories merged with similar ones. For example, quality ratings 1 to 3 were grouped, and three or more garage spaces were grouped together.
- Years turned into ages at the time of sale

**Model.** An ordinary least squares regression on log price, with backward feature selection. It started from 86 candidate columns and kept 68.

**Evaluation.** Everything the preparation learns from the data, like outlier caps, fill-in values, and the selected features, is relearned inside each cross-validation fold from that fold's training houses only.

## What changed from the first version

The original notebook built a strong cleaning foundation but stopped before a trustworthy model:

1. **Perfect collinearity.** The "no garage" category appeared in garage type, finish, quality, and condition, so those columns added up to the same thing. The regression couldn't separate them, which showed up as an intercept of about -157 million and infinite VIF values. v2 drops the two garage columns the original notebook had already flagged as nearly constant, and removes the separate "no garage" column from garage finish so garage count alone carries it. The highest VIF among numeric features is now 7.3.
2. **Prices were overwritten.** Thirteen unusually cheap sales had their prices replaced with averages, which made the fit look better than it was. Most of them were foreclosures, family sales, or partial sales. v2 keeps the real prices and adds sale condition as a predictor, which is the information that explains them. Normal sales go for about 8% more than abnormal ones (such as foreclosures), all else equal.
3. **No out-of-sample test.** The original 0.935 R² was measured on the training houses after those prices were changed. v2 reports cross-validated error in dollars.
4. **Unusable units.** Price was logged, capped, and standardized, so errors couldn't be stated in dollars. v2 models log price directly and converts predictions back to dollars.

Following the dataset author's guidance, the 4 houses over 4,000 sq ft are removed before modeling. Two were partial sales of very large new homes at far below market value.

## What drives price

Effects from the final model, each holding the other features constant:

- **Overall quality:** homes rated 10 sold for about **60% more** than those rated 1 to 3, and each step up the scale added roughly 3 to 10%.
- **Neighborhood:** Crawford and Stone Brook sold for about **10% more** than the comparison group (Bloomington Heights, plus the neighborhoods the selection step folded into it), while Meadow Village and Iowa DOT and Rail Road sold for about **12% less**.
- **Size:** 10% more above-ground living area added about **3.5%** to the price. That's on top of the separate effects of basement size, bathrooms, and garage.
- **Garage:** having no garage cost about **10%**.
- **Age:** older homes sold for less after accounting for condition and remodeling. Each standard deviation of age (about 30 years) cost roughly 7%.

## Limitations

- **Extremes get pulled toward the middle.** For houses under $100K the model overestimates by about 7% at the median, and for houses over $400K it underestimates by about 8%. Only 26 sales in the data were above $400K, so there's little to learn from.
- **Ridge regression on all 86 columns does about as well** (average error $14,479). Backward selection adds little here beyond a smaller model that is easier to read.
- **One town, 2006 to 2010.** The housing crash falls inside this window, and the effects above shouldn't be assumed to hold for other markets.

## How to run

1. Download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). It requires a free Kaggle account. Put it in `data/`.
2. Run:

```bash
pip install -r requirements.txt
python src/evaluate.py      # cross-validation and final model (about 6 minutes, mostly feature selection)
python src/make_charts.py
```

## Repository structure

```
data/           train.csv goes here (not committed; Kaggle's terms cover redistribution)
notebooks/
  v1_exploration.ipynb   original variable-by-variable exploration (outputs removed)
src/
  prepare.py      feature preparation, learned from training rows only
  evaluate.py     cross-validation against baselines, final model, coefficients
  make_charts.py  README charts
outputs/        cross-validation results, predictions, coefficients, charts
```

---

Luke Morris | Business Analytics & Marketing, Trinity University
