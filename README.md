# Image Classification from Survey Responses

This project from a machine learning course builds a multiclass classifier that predicts **which of three images** a respondent is referring to based on their survey answers.

The dataset contains a mixture of:
- numerical ratings
- categorical perceptions
- free-text responses converted into engineered features

## Project goal

The goal is to compare several model families on a small structured dataset and identify a classifier that generalizes reasonably well to unseen responses.

## Models explored

The main model families considered are:
- **Multinomial Logistic Regression (MNL)**
- **K-Nearest Neighbors (KNN)**
- **Tree-based models** such as Decision Tree and AdaBoost

Additional robustness checks include:
- alternative preprocessing for skewed variables
- manual feature dropping
- random-forest-based feature selection

## Main workflow

1. Explore the raw survey data
2. Clean the data and feature engineering
3. Tune 3 models with 5-fold cross-validation
4. Compare model performances on a held-out test set

## Repository structure

- `project.ipynb` – main notebook with data cleaning, feature engineering, model training, and evaluation
- `ML project.pdf` - written project 

## Notes

This is a **small-sample tabular classification project**, so results are sensitive to preprocessing, feature representation, and the train/test split. A major takeaway is that **careful feature engineering and selection matter at least as much as model complexity**.
Data is not included in this repository due to privacy restrictions.

## Requirements

Typical packages used:
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
