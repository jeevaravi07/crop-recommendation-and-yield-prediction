import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import joblib

#  Load Dataset & Models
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

# Prediction Logic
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

def load_sample_row():
    row = df.sample(1).iloc[0]

    mapping = {
        "Year": str(int(row["Year"])),
        "Rainfall (mm)": str(row["Rainfall_mm"]),
        "Temperature (Kelvin)": str(row["Temperature_K"]),
        "Area (hectare)": str(row["Area_hectare"]),
        "Nitrogen (N)": str(row["N"]),
        "Phosphorus (P)": str(row["P"]),
        "Potassium (K)": str(row["K"]),
    }

    for label_text, val in mapping.items():
        entries[label_text].delete(0, tk.END)
        entries[label_text].insert(0, val)

    district_var.set(str(row["District"]))
    season_var.set(str(row["Season"]))
    clear_results()

def clear_results():
    source_var.set("Waiting for input...")
    source_label.configure(foreground="#57606a")
    crop_var.set("-")
    production_var.set("-")
    yield_var.set("-")


def clear_all():
    for entry in entries.values():
        entry.delete(0, tk.END)
    district_var.set("")
    season_var.set("")
    clear_results()


# Build Tkinter GUI
root = tk.Tk()
root.title("Crop & Yield Predictor (Test GUI)")
root.geometry("460x560")
root.resizable(False, False)

main_frame = ttk.Frame(root, padding=20)
main_frame.pack(fill="both", expand=True)

ttk.Label(
    main_frame,
    text="Crop & Yield Prediction",
    font=("Segoe UI", 14, "bold"),
).grid(row=0, column=0, columnspan=2, pady=(0, 15))

# Input fields
input_frame = ttk.LabelFrame(main_frame, text="Input Values", padding=12)
input_frame.grid(row=1, column=0, columnspan=2, sticky="ew")
input_frame.columnconfigure(1, weight=1)

entries = {}
district_var = tk.StringVar()
season_var = tk.StringVar()

field_specs = [
    ("Year", "entry"),
    ("District", "district"),
    ("Season (Kharif/Rabi/Summer)", "season"),
    ("Rainfall (mm)", "entry"),
    ("Temperature (Kelvin)", "entry"),
    ("Area (hectare)", "entry"),
    ("Nitrogen (N)", "entry"),
    ("Phosphorus (P)", "entry"),
    ("Potassium (K)", "entry"),
]

for idx, (label_text, kind) in enumerate(field_specs):
    ttk.Label(input_frame, text=label_text).grid(
        row=idx, column=0, sticky="w", pady=4, padx=(0, 10)
    )
    if kind == "district":
        widget = ttk.Combobox(
            input_frame, textvariable=district_var, values=DISTRICTS, state="readonly"
        )
    elif kind == "season":
        widget = ttk.Combobox(
            input_frame, textvariable=season_var, values=SEASONS, state="readonly"
        )
    else:
        widget = ttk.Entry(input_frame)
        entries[label_text] = widget

    widget.grid(row=idx, column=1, sticky="ew", pady=4)

# Buttons
btn_frame = ttk.Frame(main_frame)
btn_frame.grid(row=2, column=0, columnspan=2, pady=15, sticky="ew")
btn_frame.columnconfigure((0, 1, 2), weight=1)

ttk.Button(btn_frame, text="Predict", command=run_prediction).grid(
    row=0, column=0, padx=4, sticky="ew"
)
ttk.Button(btn_frame, text="Load Sample Row", command=load_sample_row).grid(
    row=0, column=1, padx=4, sticky="ew"
)
ttk.Button(btn_frame, text="Clear", command=clear_all).grid(
    row=0, column=2, padx=4, sticky="ew"
)

# Output section
result_frame = ttk.LabelFrame(main_frame, text="Result", padding=12)
result_frame.grid(row=3, column=0, columnspan=2, sticky="ew")
result_frame.columnconfigure(1, weight=1)

source_var = tk.StringVar(value="Waiting for input...")
crop_var = tk.StringVar(value="-")
production_var = tk.StringVar(value="-")
yield_var = tk.StringVar(value="-")

source_label = ttk.Label(
    result_frame,
    textvariable=source_var,
    font=("Segoe UI", 10, "bold"),
    foreground="#57606a",
)
source_label.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

for row_idx, (title, var) in enumerate(
    [("Crop :", crop_var), ("Production :", production_var), ("Yield :", yield_var)],
    start=1,
):
    ttk.Label(result_frame, text=title, font=("Segoe UI", 10, "bold")).grid(
        row=row_idx, column=0, sticky="w", pady=3, padx=(0, 10)
    )
    ttk.Label(result_frame, textvariable=var, font=("Segoe UI", 10)).grid(
        row=row_idx, column=1, sticky="w", pady=3
    )

root.bind("<Return>", lambda _event: run_prediction())

root.mainloop()
