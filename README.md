
# Bahrain Real Estate Rental Price Prediction

**Project 3 – Machine Learning**  
General Assembly | Data Science Bootcamp

## 1. Project Overview

This project aims to predict monthly residential rental prices in Bahrain using machine learning regression techniques.

The project was developed as part of the Bahrain Real Estate Rental Price Prediction Challenge on Kaggle, following a structured machine learning workflow from baseline modeling and exploratory data analysis to model optimization and final prediction.

## 2. Problem Statement

Rental prices in Bahrain vary depending on property size, property type, geographical location, furnishing status, and other property characteristics.

The objective is to develop a regression model that accurately predicts rental prices based on available property features while minimizing Mean Absolute Error (MAE).

## 3. Dataset

The dataset was provided through the Kaggle competition.

| Dataset | Rows | Columns |
|---|---:|---:|
| Training Dataset | 27,763 | 37 |
| Testing Dataset | 6,941 | 36 |
| Sample Submission | 6,941 | 2 |

- Target variable: `rent`
- Property identifier: `Property_id`
- Problem type: Supervised Learning – Regression
- Primary evaluation metric: Mean Absolute Error (MAE)

Competition link:
[Bahrain Real Estate Rental Price Prediction Challenge](https://www.kaggle.com/competitions/bahrain-real-estate-rental-price-prediction-challenge)

The original datasets should be obtained directly from Kaggle.

## 4. Project Workflow

### Stage 1: Baseline Model

- Loaded and explored the original datasets.
- Examined missing values and duplicate records.
- Removed seven columns with more than 70% missing values.
- Applied median imputation to missing numerical values.
- Selected three numerical features.
- Trained a Linear Regression baseline model.
- Evaluated the model using MAE.
- Generated the initial Kaggle submission.

### Stage 2: Exploratory Data Analysis (EDA)

- Analyzed dataset structure and data quality.
- Investigated missing values and duplicate records.
- Examined rental price distributions and skewness.
- Analyzed numerical and categorical features.
- Investigated relationships between property characteristics and rental prices.
- Performed correlation and potential outlier analysis.
- Identified relevant features for model development.

#### Key Findings

- The median rental price was 450 BHD.
- Rental prices exhibited a highly right-skewed distribution.
- Property size had the strongest linear correlation with rent, approximately 0.63.
- Rental prices varied considerably across property types and geographical locations.
- Seven features contained more than 70% missing values.
- No exact duplicate records were identified.
- Potential outliers were retained because they could represent legitimate properties.

### Stage 3: Data Preprocessing and Model Development

Nine numerical and categorical features were selected based on the EDA findings.

#### Numerical Features

- `bedrooms`
- `bathrooms`
- `area_sqm`

#### Categorical Features

- `property_type`
- `governorate`
- `city`
- `area`
- `furnished`
- `include_w_e`

#### Preprocessing Techniques

- Median imputation for numerical features.
- Most frequent imputation for categorical features.
- StandardScaler for numerical feature scaling.
- OneHotEncoder for categorical feature encoding.
- ColumnTransformer to combine preprocessing steps.
- Pipeline to integrate preprocessing and model training.

The training dataset was divided into 80% training and 20% validation data using `random_state=42`.

Five regression models were trained and evaluated using the same validation strategy.

### Stage 4: Hyperparameter Tuning and Final Model

K-Nearest Neighbors (KNN) was selected for hyperparameter tuning because it achieved the lowest validation MAE among the five evaluated models.

GridSearchCV with five-fold cross-validation was used to investigate 28 hyperparameter combinations.

The optimized model was evaluated on the validation set and subsequently retrained using the full training dataset before generating final Kaggle predictions.

## 5. Model Performance

The following results were obtained using the validation dataset.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline Linear Regression | 163.5025 | — | — |
| Linear Regression | 136.9309 | 279.7466 | 0.6172 |
| Ridge Regression | 136.7602 | 279.9256 | 0.6167 |
| Lasso Regression | 140.6869 | 289.9115 | 0.5889 |
| ElasticNet Regression | 164.2692 | 324.9514 | 0.4835 |
| KNN Before Tuning | 116.5150 | 304.5392 | 0.5463 |
| **KNN After Tuning** | **111.9573** | **281.2867** | **0.6130** |

MAE was used as the primary metric because it is the official evaluation metric of the Kaggle competition.

Although other models achieved better results on some secondary metrics, the tuned KNN model achieved the lowest validation MAE and was therefore selected as the final model.

## 6. Hyperparameter Tuning Results

| Hyperparameter | Best Value |
|---|---|
| Number of Neighbors | 11 |
| Weights | Distance |
| Distance Metric | Manhattan (p = 1) |
| Cross-Validation Folds | 5 |
| Best Cross-Validation MAE | 114.7814 |

Hyperparameter tuning reduced the validation MAE from 116.5150 to 111.9573, representing a 3.91% improvement.

## 7. Kaggle Leaderboard Results

| Submission | Public Leaderboard MAE |
|---|---:|
| Initial Baseline Model | 165.20 |
| Final Tuned KNN Model | 110.49 |

- Overall Kaggle MAE improvement: **33.12%**
- Public leaderboard rank at the time of the final submission: **9th**

The final tuned KNN model was retrained on all 27,763 training observations and used to generate rental price predictions for all 6,941 properties in the Kaggle test dataset.

The final submission was validated to ensure the correct dimensions, matching property identifiers, no missing values, and no negative predictions.

## 8. Repository Structure

| Notebook | Description |
|---|---|
| 01_Baseline_Model.ipynb | Initial baseline model and Kaggle submission |
| 02_Exploratory_Data_Analysis.ipynb | Data exploration, visualization, and key findings |
| 03_Data_Preprocessing_and_Model_Development.ipynb | Data preparation, feature selection, and model comparison |
| 04_Hyperparameter_Tuning_and_Final_Model.ipynb | Hyperparameter optimization, final evaluation, and Kaggle predictions |

All notebooks should be executed in numerical order.

## 9. Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Kaggle
- GitHub

## 10. How to Run the Project

1. Clone or download this repository.
2. Download the competition datasets directly from Kaggle.
3. Place `train.csv`, `test.csv`, and `sample_submission.csv` in the working directory used by the notebooks.
4. Install the required Python libraries.
5. Open Jupyter Notebook.
6. Run the four notebooks in numerical order.
7. The final prediction notebook generates `submission_final_knn.csv`.

## 11. Limitations and Future Improvements

Potential areas for future improvement include:

- Exploring additional relevant property features.
- Investigating alternative missing-value treatments.
- Evaluating the impact of potential outliers.
- Exploring feature and target transformations.
- Experimenting with additional hyperparameter combinations.

## 12. Conclusion

This project demonstrates an end-to-end machine learning workflow for predicting rental prices in Bahrain.

Through exploratory data analysis, feature selection, preprocessing pipelines, model comparison, and hyperparameter tuning, the final KNN model achieved a substantial improvement over the initial baseline.

The public Kaggle leaderboard MAE decreased from 165.20 to 110.49, representing an overall improvement of 33.12%.

The results highlight the importance of systematic experimentation, consistent model evaluation, and appropriate data preprocessing in developing effective machine learning models.
