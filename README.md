# Project: Remaining Useful Life Prediction of Turbofan Engines

## Overview
This models investigates how well does machine learning and deep learning models predicts the Remaining Useful Life(RUL) of turbofan engines using the
NASA C-MAPS FD001 datasets.



## Objective

The objective for the research is to compare the three regression models predictive accuracy, its performance variability, statistical significance, and explainability for RUL estimation

## Models
- Linear Regression
- XGBoost
- Gated Recurrent Unit (GRU)

## Dataset

The NASA C-MAPSS FD001 dataset:

- 100 run-to-failure development engines
- 100 independent test engines
- 20,631 development observations
- 13,096 test observations
- 25 input features(including operating cycle, three operational settings, and 21 sensor measurements)

## Experimental Methodology

- Five repeated run experiments(random seeds 42, 100, 200, 300, and 400).
- Splitting into 80 training and 20 validation engines per run.(Splitted data based on engines to avoid data leakage)
- Feature were standardization exclusively on training data for Linear Regression and GRU to avoid data leakage.
- GRU sliding windows of 30 consecutive operating cycles was used.
- Evaluating on matching validation observations for fair judgment.
- Independent evaluation on the same 100 official NASA test engines.
- Nonnegative RUL predictions.

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- NASA asymmetric scoring function
- Paired t-test
- Nonparametric sign test

Statistical comparisons use 100 paired engine-level absolute errors averaged across the five runs, with a Bonferroni adjusted 
significance threshold of 0.0167(0.05/3) within each test method.

## Experimental Results

Average independent test accuracy across five runs:

Linear Regression: MAE = 26.23, RMSE = 31.62 and NASA Score = 8,189.45
XGBoost: MAE = 19.48, RMSE = 27.09 and NASA Score = 12,563.47
GRU:MAE **18.15**, RMSE = **24.93** and NASA Score = **4,048.98**

## Findings

- GRU achieved the best average performance accuracy across all the three evaluation metrics.
- GRU reduced average test MAE by approximately 30.83% and RMSE by 21.16% compared with baseline model Linear Regression.
- GRU reduced the average NASA test score by approximately 50.56% compared with baseline model Linear Regression.
- XGBoost has lower variability in test MAE and RMSE than GRU.
- Both XGBoost and GRU significantly outperformed Linear Regression in paired absolute error comparisons.
- There were no statistically significant difference that was established between XGBoost and GRU.
- Exact numerical reproducibility was obtainedfor seed 42 across all three models.

## Model Explainability
XGBoost was trained on all the 100 development engines and SHAP was applied to identify the most influential features. 
Operating cycle was identified as the most influential feature followed by sensor 11, 4, 9 and 14


## Project Structure

- `data/` - NASA C-MAPSS dataset
- `src/` - Model implementation and experimental pipeline
- `notebooks/` - Data exploration, preprocessing, and model analysis
- `results/` - Experimental results and statistical comparisons
- `figures/` - Performance visualizations and SHAP explanations
- `archive/` - Preliminary five-fold cross-validation results and figures
- `main.py` - Main experimental pipeline
- `requirements.txt` - Python dependencies

## Installation and Execution

Install dependencies:

`pip install -r requirements.txt`

Execute the complete experimental pipeline:

`python main.py`

Analyze existing results without retraining:

`python -m src.statistical_analysis`

Generate performance visualizations:

`python -m src.visualization`

Generate SHAP explanations:

`python -m src.explainability`

## Limitations

- The study is limited to FD001 simulated engine data, fixed model hyperparameters, a fixed GRU sequence length, and five experimental runs. 
- SHAP explanations are limited to XGBoost. 
- Statistical conclusions are conditional on the trained model versions.

## Conclusion

GRU achieved the best observed average predictive performance. However, statistical testing did not establish its superiority over XGBoost. The results demonstrate the importance of considering prediction accuracy, experimental variability, statistical significance, and explainability when evaluating RUL prediction models.

## AI Disclosure

ChatGPT was used to assist with project planning, debugging, help to check whether we met the requirements of the projects based on the project intructions and technical explanations, help summerize reference papers we used for the project, and grammar check and recomendatios. 
