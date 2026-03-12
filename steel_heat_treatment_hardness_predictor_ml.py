import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# METALLURGY PROJECT:
# Steel Heat-Treatment Hardness Predictor + Alloy Explorer
# ============================================================
# What this project does:
# 1. Builds a metallurgy dataset (synthetic, but realistic in trend)
# 2. Trains a machine-learning model to predict hardness (HV)
# 3. Compares actual vs predicted hardness
# 4. Shows feature importance-like insights using permutation logic
# 5. Lets you test your own alloy and heat-treatment conditions
#
# Libraries used:
# - NumPy
# - Pandas
# - Matplotlib
# - scikit-learn
#
# Idea:
# Predict Vickers hardness of steel from:
# composition + austenitizing temperature + quench medium + tempering
# ============================================================

np.random.seed(42)


def generate_steel_dataset(n=1200):
    """Generate a synthetic but metallurgy-inspired steel dataset."""
    rows = []

    quench_media = ["furnace", "air", "oil", "water", "brine"]
    microstructures = ["annealed", "normalized", "quenched", "quenched_tempered"]

    for _ in range(n):
        carbon = np.round(np.random.uniform(0.08, 1.10), 3)
        mn = np.round(np.random.uniform(0.2, 1.8), 3)
        si = np.round(np.random.uniform(0.05, 1.5), 3)
        cr = np.round(np.random.uniform(0.0, 2.0), 3)
        ni = np.round(np.random.uniform(0.0, 2.5), 3)
        mo = np.round(np.random.uniform(0.0, 0.8), 3)

        austenitize_temp = np.random.randint(780, 960)
        hold_time_min = np.random.randint(15, 121)
        quench = np.random.choice(quench_media, p=[0.12, 0.20, 0.30, 0.28, 0.10])
        temper_temp = np.random.randint(20, 701)  # 20 means near untempered / room condition
        temper_time_min = np.random.randint(0, 181)

        if quench == "furnace":
            cooling_factor = 0.3
            route = "annealed"
        elif quench == "air":
            cooling_factor = 0.55
            route = "normalized"
        elif quench == "oil":
            cooling_factor = 0.82
            route = "quenched_tempered" if temper_temp > 150 else "quenched"
        elif quench == "water":
            cooling_factor = 0.95
            route = "quenched_tempered" if temper_temp > 150 else "quenched"
        else:
            cooling_factor = 1.00
            route = "quenched_tempered" if temper_temp > 150 else "quenched"

        # Metallurgy-inspired hardness model
        # Base hardness influenced by carbon and alloying
        alloy_strength = (
            120
            + 320 * carbon
            + 18 * mn
            + 12 * si
            + 22 * cr
            + 14 * ni
            + 35 * mo
        )

        # Heat treatment effects
        austenite_effect = 0.12 * (austenitize_temp - 780)
        hold_effect = 0.08 * np.sqrt(hold_time_min)
        quench_effect = 220 * cooling_factor * (0.55 + carbon)

        # Tempering reduces hardness but improves toughness in reality
        if temper_temp <= 80:
            temper_softening = 0
        else:
            temper_softening = 0.33 * (temper_temp - 80) + 0.06 * temper_time_min

        # Very high carbon + severe quench can produce very high hardness
        martensite_boost = 75 * cooling_factor * max(carbon - 0.35, 0)

        noise = np.random.normal(0, 18)

        hardness_hv = (
            alloy_strength
            + austenite_effect
            + hold_effect
            + quench_effect
            + martensite_boost
            - temper_softening
            + noise
        )

        hardness_hv = max(95, min(hardness_hv, 920))

        rows.append(
            {
                "C_wt%": carbon,
                "Mn_wt%": mn,
                "Si_wt%": si,
                "Cr_wt%": cr,
                "Ni_wt%": ni,
                "Mo_wt%": mo,
                "Austenitize_T_C": austenitize_temp,
                "Hold_Time_min": hold_time_min,
                "Quench_Medium": quench,
                "Temper_T_C": temper_temp,
                "Temper_Time_min": temper_time_min,
                "Route": route,
                "Hardness_HV": round(hardness_hv, 1),
            }
        )

    return pd.DataFrame(rows)


def train_model(df):
    features = [
        "C_wt%",
        "Mn_wt%",
        "Si_wt%",
        "Cr_wt%",
        "Ni_wt%",
        "Mo_wt%",
        "Austenitize_T_C",
        "Hold_Time_min",
        "Quench_Medium",
        "Temper_T_C",
        "Temper_Time_min",
        "Route",
    ]
    target = "Hardness_HV"

    X = df[features]
    y = df[target]

    numeric_features = [
        "C_wt%",
        "Mn_wt%",
        "Si_wt%",
        "Cr_wt%",
        "Ni_wt%",
        "Mo_wt%",
        "Austenitize_T_C",
        "Hold_Time_min",
        "Temper_T_C",
        "Temper_Time_min",
    ]
    categorical_features = ["Quench_Medium", "Route"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    return model, X_test, y_test, preds, mae, r2


def permutation_importance_simple(model, X, y, n_repeats=3):
    """Simple custom permutation importance for readability."""
    baseline = mean_absolute_error(y, model.predict(X))
    importances = {}

    X_copy = X.copy()

    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            shuffled = X_copy.copy()
            shuffled[col] = np.random.permutation(shuffled[col].values)
            score = mean_absolute_error(y, model.predict(shuffled))
            scores.append(score - baseline)
        importances[col] = np.mean(scores)

    imp_df = pd.DataFrame(
        {"Feature": list(importances.keys()), "Importance": list(importances.values())}
    ).sort_values("Importance", ascending=False)

    return imp_df


def plot_results(y_test, preds, df, imp_df):
    # 1. Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, preds, alpha=0.65)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims)
    plt.xlabel("Actual Hardness (HV)")
    plt.ylabel("Predicted Hardness (HV)")
    plt.title("Actual vs Predicted Hardness")
    plt.tight_layout()
    plt.show()

    # 2. Carbon vs Hardness trend
    plt.figure(figsize=(8, 6))
    plt.scatter(df["C_wt%"], df["Hardness_HV"], alpha=0.35)
    plt.xlabel("Carbon Content (wt%)")
    plt.ylabel("Hardness (HV)")
    plt.title("Carbon Content vs Hardness")
    plt.tight_layout()
    plt.show()

    # 3. Average hardness by quench medium
    quench_avg = df.groupby("Quench_Medium")["Hardness_HV"].mean().sort_values()
    plt.figure(figsize=(8, 6))
    plt.bar(quench_avg.index, quench_avg.values)
    plt.xlabel("Quench Medium")
    plt.ylabel("Average Hardness (HV)")
    plt.title("Average Hardness by Quench Medium")
    plt.tight_layout()
    plt.show()

    # 4. Feature importance
    plt.figure(figsize=(9, 6))
    top_imp = imp_df.head(10).iloc[::-1]
    plt.barh(top_imp["Feature"], top_imp["Importance"])
    plt.xlabel("Increase in MAE after shuffling")
    plt.ylabel("Feature")
    plt.title("Most Important Features for Hardness Prediction")
    plt.tight_layout()
    plt.show()


def predict_custom_sample(model):
    print("\nEnter your own steel/process values for hardness prediction:\n")

    sample = {
        "C_wt%": [float(input("Carbon wt% (example 0.40): "))],
        "Mn_wt%": [float(input("Mn wt% (example 0.80): "))],
        "Si_wt%": [float(input("Si wt% (example 0.30): "))],
        "Cr_wt%": [float(input("Cr wt% (example 1.10): "))],
        "Ni_wt%": [float(input("Ni wt% (example 0.50): "))],
        "Mo_wt%": [float(input("Mo wt% (example 0.20): "))],
        "Austenitize_T_C": [int(input("Austenitizing temperature °C (example 870): "))],
        "Hold_Time_min": [int(input("Hold time in minutes (example 45): "))],
        "Quench_Medium": [input("Quench medium [furnace/air/oil/water/brine]: ").strip().lower()],
        "Temper_T_C": [int(input("Temper temperature °C (example 200): "))],
        "Temper_Time_min": [int(input("Temper time in minutes (example 60): "))],
        "Route": [input("Route [annealed/normalized/quenched/quenched_tempered]: ").strip().lower()],
    }

    sample_df = pd.DataFrame(sample)
    prediction = model.predict(sample_df)[0]

    print(f"\nPredicted Hardness = {prediction:.1f} HV")

    if prediction < 180:
        print("Interpretation: Soft steel / annealed-like behavior")
    elif prediction < 300:
        print("Interpretation: Moderate hardness")
    elif prediction < 500:
        print("Interpretation: Stronger heat-treated steel")
    else:
        print("Interpretation: High-hardness quenched/alloyed steel")


if __name__ == "__main__":
    print("Generating metallurgy dataset...")
    df = generate_steel_dataset(n=1200)

    print("\nFirst 5 rows of dataset:")
    print(df.head())

    print("\nTraining model...")
    model, X_test, y_test, preds, mae, r2 = train_model(df)

    print(f"\nModel Performance:")
    print(f"MAE: {mae:.2f} HV")
    print(f"R^2 Score: {r2:.4f}")

    imp_df = permutation_importance_simple(model, X_test, y_test)

    print("\nTop Important Features:")
    print(imp_df.head(10).to_string(index=False))

    plot_results(y_test, preds, df, imp_df)

    print("\nYou can also save the dataset if you want:")
    save_choice = input("Save dataset to CSV? (y/n): ").strip().lower()
    if save_choice == "y":
        df.to_csv("steel_hardness_dataset.csv", index=False)
        print("Dataset saved as steel_hardness_dataset.csv")

    user_choice = input("\nDo you want to predict hardness for your own alloy? (y/n): ").strip().lower()
    if user_choice == "y":
        predict_custom_sample(model)

    print("\nProject complete.")
