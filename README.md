# BiPLS-Spectral-Feature-Selection
A clean, minimal Python implementation of Backward Interval Partial Least Squares (BiPLS) for wrapper-based feature (wavelength) selection in spectroscopic data analysis and chemometrics.

# Overview
BiPLS divides the full spectrum into $m$ equal intervals and builds a PLS regression model using all intervals. In each iteration, it temporarily removes one interval at a time and computes the Cross-Validation RMSE (RMSECV). The interval whose removal yields the lowest RMSECV is permanently discarded. This backward elimination continues until the optimal combination of spectral regions achieving the global minimum $RMSECV$ is identified.

# Requirements
- `numpy`
- `pandas`
- `openpyxl`
- `scikit-learn`
- `matplotlib`
