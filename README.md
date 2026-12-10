# Intelligent Crop Recommendation & Yield Prediction System

A data-driven precision agriculture web application built with **Python 3.8**, **Scikit-learn**, **XGBoost**, and **Flask**. The system recommends optimal crops, forecasts expected yield and production, provides agronomic soil/climate diagnostics, generates feature contribution charts, and exports downloadable PDF reports.

---

## Key Features

- **Dual Machine Learning Pipeline (`final_train.py`):**
  - **Crop Classification:** Uses a `RandomForestClassifier` (400 estimators) to predict the most suitable crop from environmental, spatial, and soil parameters.
  - **Yield Forecasting:** Evaluates `RandomForestRegressor`, `GradientBoostingRegressor`, `BaggingRegressor` (with `XGBRegressor`), and a `StackingRegressor` hybrid ensemble on log-transformed yield (`log1p`), automatically selecting and serializing the highest-$R^2$ model.
- **Agronomic Feature Engineering:** Computes domain-specific indicators including `NPK_sum`, `NPK_ratio`, `Rainfall_per_area`, `Temp_Rainfall` interaction, and `Year_trend`.
- **Hybrid Dataset Matching & Advisory Engine (`data.py`):** Matches user inputs against historical agricultural records via exact `(Year, District, Season)` lookup or `StandardScaler` + Euclidean distance similarity, paired with rule-based yield tier diagnostics (Low, Medium, High) and actionable fertilizer/irrigation tips.
- **Interactive Flask Web Dashboard (`app.py`):**
  - User registration, login, session management, and user directory backed by SQLite (`users.db`).
  - Dynamic prediction interface generating visual feature contribution bar charts (`static/shap.png`).
- **Automated PDF Report Export:** Generates downloadable `report.pdf` summaries via **ReportLab** containing input parameters, predicted crop/yield/production, diagnostic recommendations, and embedded charts.

---

## Project Structure

```text
crop-recommendation-and-yield-prediction/
├── app.py                  # Flask web server, routes, chart generation & PDF export
├── data.py                 # Historical dataset matching & agronomic yield analyzer
├── final_train.py          # Data preprocessing, feature engineering & ML training script
├── dataset.csv             # Historical crop, climate, soil (N, P, K), and yield dataset
├── best_crop_model.pkl     # Trained Random Forest crop classification model
├── best_yield_model.pkl    # Best trained regression model for yield prediction
├── label_encoders.pkl      # Saved LabelEncoders for District, Season, and Crop
├── requirements.txt        # Python 3.8 package dependencies
├── templates/              # HTML templates (home, about, login, register, predict, users)
└── static/                 # Generated feature contribution plots (shap.png)