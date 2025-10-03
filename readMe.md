Project Overview

This project is a Streamlit-based web application that predicts median house prices in Boston using various housing features. 
It utilizes a Random Forest Regressor for prediction and SHAP (SHapley Additive exPlanations) for interpretability, allowing
users to understand which features influence the predicted price.

1. Data Loading and Preprocessing

The dataset used is the Boston Housing dataset, loaded from a space-delimited CSV file (housing.csv) without headers. The column 
names are manually assigned to match the known structure of the dataset.

The dataset is read into a pandas DataFrame, and the data is split into:
X: Input features (all columns except 'MEDV')
Y: Target variable ('MEDV'), representing median home value

2. User Interface with Streamlit

The application interface is built using Streamlit, consisting of:

Main Page:
Displays the title and project description
Outputs prediction results
Shows feature importance visualizations

Sidebar:
Contains interactive sliders for users to input feature values
Each slider is initialized with the min, max, and mean values from the dataset
All values are cast to float to ensure type consistency and avoid slider type errors in Streamlit

User input is aggregated into a DataFrame (df) used for prediction.

3. Model Building

A Random Forest Regressor from sklearn.ensemble is trained on the dataset.
This model is chosen for its robustness and ability to handle non-linear feature interactions with minimal tuning.

4. Prediction

The trained model predicts the median house price using the values entered via the sidebar.
The predicted value is displayed on the main page of the app.

5. Model Explainability with SHAP

To provide insights into how each feature contributes to the prediction, SHAP is used. The explainer is initialized 
with the trained model and dataset.

Two types of SHAP summary plots are generated:
A violin plot showing the distribution of SHAP values for each feature
A bar plot showing average feature importance

Since SHAP plots don’t directly integrate with Streamlit, matplotlib subplots are created and rendered using st.pyplot()

Areas for Potential Enhancement

1. Implementing train/test split or cross-validation for model evaluation

2. Allowing selection between different regression models

3. Adding local SHAP explanations for individual predictions

4. Deploying the app on a cloud platform (e.g., Streamlit Cloud, Heroku)

5. Displaying model evaluation metrics (e.g., MAE, RMSE, R²)
