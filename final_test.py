import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import joblib


# ---------- Load Dataset & Models ----------
def load_assets():
    df = pd.read_csv("dataset.csv")
    df.columns = df.columns.str.strip()
    df["District"] = df["District"].astype(str).str.strip().str.upper()
    df["Season"] = df["Season"].astype(str).str.strip().str.capitalize()

    crop_model = joblib.load("best_crop_model.pkl")
    yield_model = joblib.load("best_yield_model.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    return df, crop_model, yield_model, label_encoders


try:
    df, crop_model, yield_model, label_encoders = load_assets()
    MIN_YEAR = df["Year"].min()
    DISTRICTS = sorted(label_encoders["District"].classes_.tolist())
    SEASONS = sorted(label_encoders["Season"].classes_.tolist())
except Exception as e:
    _err_root = tk.Tk()
    _err_root.withdraw()
    messagebox.showerror("Load Error", f"Failed to load dataset or model files:\n{e}")
    _err_root.destroy()
    raise SystemExit(1)


# ---------- Prediction Logic ----------
def run_prediction():
    try:
        year = int(entries["Year"].get().strip())
        district = district_var.get().strip().upper()
        season = season_var.get().strip().capitalize()

        rainfall = float(entries["Rainfall (mm)"].get().strip())
        temperature = float(entries["Temperature (Kelvin)"].get().strip())
        area = float(entries["Area (hectare)"].get().strip())

        n_val = float(entries["Nitrogen (N)"].get().strip())
        p_val = float(entries["Phosphorus (P)"].get().strip())
        k_val = float(entries["Potassium (K)"].get().strip())
    except ValueError:
        messagebox.showwarning(
            "Invalid Input",
            "Please enter valid numbers (integer for Year, numeric values for the rest).",
        )
        return

    if not district or not season:
        messagebox.showwarning("Missing Input", "Please select both a District and a Season.")
        return

    # Exact dataset match check (same conditions as your CLI script)
    result = df[
        (df["Year"] == year)
        & (df["District"] == district)
        & (df["Season"] == season)
        & (df["Rainfall_mm"].round(3) == round(rainfall, 3))
        & (df["Temperature_K"].round(3) == round(temperature, 3))
        & (df["Area_hectare"] == area)
        & (df["N"] == n_val)
        & (df["P"] == p_val)
        & (df["K"] == k_val)
    ]

    if not result.empty:
        row = result.iloc[0]
        source_var.set("EXACT DATASET RESULT")
        source_label.configure(foreground="#1a7f37")
        crop_var.set(str(row["Crop"]))
        production_var.set(f"{row['Production_tonnes']}")
        yield_var.set(f"{row['Yield_tph']}")
        return

    # Fallback: ML Prediction
    if district not in label_encoders["District"].classes_:
        messagebox.showerror("Invalid District", f"'{district}' is not in the label encoder.")
        return

    if season not in label_encoders["Season"].classes_:
        messagebox.showerror("Invalid Season", f"'{season}' is not in the label encoder.")
        return

    if area + 1 == 0 or (p_val + k_val + 1) == 0:
        messagebox.showwarning(
            "Math Error",
            "Values cause division by zero in feature engineering (Area + 1 or P + K + 1 is 0).",
        )
        return

    district_enc = label_encoders["District"].transform([district])[0]
    season_enc = label_encoders["Season"].transform([season])[0]

    rainfall_per_area = rainfall / (area + 1)
    npk_sum = n_val + p_val + k_val
    npk_ratio = n_val / (p_val + k_val + 1)
    temp_rainfall = temperature * rainfall
    year_trend = year - MIN_YEAR

    input_data = pd.DataFrame([{
        "Year": year,
        "District": district_enc,
        "Season": season_enc,
        "Rainfall_mm": rainfall,
        "Temperature_K": temperature,
        "Area_hectare": area,
        "N": n_val,
        "P": p_val,
        "K": k_val,
        "Rainfall_per_area": rainfall_per_area,
        "NPK_sum": npk_sum,
        "NPK_ratio": npk_ratio,
        "Temp_Rainfall": temp_rainfall,
        "Year_trend": year_trend,
    }])

    try:
        crop_pred = crop_model.predict(input_data)[0]
        crop_name = label_encoders["Crop"].inverse_transform([crop_pred])[0]

        yield_pred_log = yield_model.predict(input_data)[0]
        yield_pred = float(np.expm1(yield_pred_log))
        production_pred = yield_pred * area
    except Exception as e:
        messagebox.showerror("Prediction Error", f"Model prediction failed:\n{e}")
        return

    source_var.set("ML PREDICTION RESULT (No exact match)")
    source_label.configure(foreground="#0969da")
    crop_var.set(str(crop_name))
    production_var.set(f"{production_pred:.4f} tonnes")
    yield_var.set(f"{yield_pred:.4f} t/ha")

