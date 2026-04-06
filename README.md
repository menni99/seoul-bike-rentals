# Seoul Bike Rentals

This project analyzes the Seoul Bike Sharing Demand dataset and builds a series of regression models to predict hourly bike rentals. The workflow starts with exploratory data analysis, moves through linear and non-linear baselines, and ends with a feature-engineered XGBoost model as the final choice.

## Dataset

Source: UCI Machine Learning Repository, Seoul Bike Sharing Demand dataset.

The target variable is `Rented Bike Count`. The predictors include hourly weather measurements, calendar information, and engineered time and weather features.

## Project Goal

The main objective is to predict hourly bike demand and compare how different model architectures behave on the same problem. A second goal is to understand which features matter most and whether feature engineering helps more than additional hyperparameter tuning.

## Workflow

The notebook covers:

- exploratory data analysis and data-quality checks
- baseline linear regression models
- non-linear models: SVR, Decision Tree, Random Forest, XGBoost, and PyTorch neural networks
- feature engineering for time and weather variables
- model comparison and final model selection
- SHAP-based interpretation of the final XGBoost model

## Final Model

The final model is a feature-engineered XGBoost regressor trained on a log-transformed target. It was chosen because it gave the best test performance while remaining simpler than the more heavily retuned XGBoost variant.

Final test results for the chosen model:

- Test RMSE: `154.02`
- Test R^2: `0.9396`
- Test RMSE (log): `0.2978`
- Test R^2 (log): `0.9277`

## Main Takeaways

- Non-linear models clearly outperform the linear baselines on this dataset.
- Feature engineering mattered more than a second round of hyperparameter tuning.
- Weather and time-related variables dominate the final model, especially temperature, humidity, cyclical hour effects, and engineered rush-hour and rainfall features.

## Repository Structure

- `notebooks/bike rentals.ipynb`: full analysis notebook
- `requirements.txt`: Python dependencies for the final notebook workflow

## Running the Project

Create a Python 3.11 environment, install the dependencies, and then run the notebook from top to bottom:

```bash
python -m pip install -r requirements.txt
```

The final published workflow uses XGBoost, PyTorch, and SHAP. Older experiments that depended on other libraries are not part of the final reproducible path.

## Limitations

- The project uses only variables already present in the dataset.
- Results are based on a single train/test split rather than repeated resampling.
- SHAP helps explain the model, but it should not be interpreted as a causal analysis.
