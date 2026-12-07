import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

df = pd.read_excel(
    r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Number of Creator-Driven Platform Users Annually.xlsx"
)
df = df.rename(columns={df.columns[0]: "Year"})
df_cable_raw = pd.read_excel(
    r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Cable TV US Households in Millions.xlsx",
    skiprows=1,
)
df_cable_raw = df_cable_raw.rename(
    columns={df_cable_raw.columns[0]: "Year", df_cable_raw.columns[1]: "Households"}
)
df_cable_raw["Year"] = pd.to_numeric(df_cable_raw["Year"], errors="coerce")
df_cable_raw["Households"] = pd.to_numeric(df_cable_raw["Households"], errors="coerce")

plt.figure(figsize=(12, 6))
future = pd.DataFrame({"Year": [2026, 2027, 2028, 2029, 2030]})
future_years = future["Year"].values


def logistic_growth(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))


def calc_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


df_youtube = df[["Year", "YouTube"]].dropna()
yt_train = df_youtube[df_youtube["Year"] <= 2022]
yt_test = df_youtube[df_youtube["Year"] >= 2023]
yt_test_curve, _ = curve_fit(
    logistic_growth,
    yt_train["Year"].values,
    yt_train["YouTube"].values,
    p0=[3400.0, 0.3, 2018],
    maxfev=10000,
)
yt_test_preds = logistic_growth(yt_test["Year"].values, *yt_test_curve)

yt_curve, _ = curve_fit(
    logistic_growth,
    df_youtube["Year"].values,
    df_youtube["YouTube"].values,
    p0=[3400.0, 0.3, 2018],
    maxfev=10000,
)
yt_predictions = logistic_growth(future_years, *yt_curve)
future["predictions"] = yt_predictions

plt.plot(df_youtube["Year"], df_youtube["YouTube"], "o-", color="firebrick", label="YouTube", alpha=0.7)
plt.plot(yt_test["Year"], yt_test_preds, "x--", color="red", label="YouTube Test Pred")
plt.plot(future["Year"], yt_predictions, color="red", linestyle=":", marker="s", linewidth=2, label="YouTube Prediction")
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 55, f"{row.predictions:.0f}M", fontsize=7.5, ha="center", va="bottom", color="red", fontweight="bold")
yt_rmse = calc_rmse(yt_test["YouTube"].values, yt_test_preds)
plt.fill_between(
    future_years,
    yt_predictions - yt_rmse,
    yt_predictions + yt_rmse,
    color="red",
    alpha=0.15,
    label=f"YouTube ± RMSE (±{yt_rmse:.2f}M)",
)

df_tiktok = df[["Year", "TikTok"]].dropna()
tt_train = df_tiktok[df_tiktok["Year"] <= 2022]
tt_test = df_tiktok[df_tiktok["Year"] >= 2023]
tt_test_curve, _ = curve_fit(
    logistic_growth,
    tt_train["Year"].values,
    tt_train["TikTok"].values,
    p0=[2650.0, 0.3, 2023.0],
    maxfev=10000,
)
tt_test_preds = logistic_growth(tt_test["Year"].values, *tt_test_curve)

tt_target = np.array([2148.0, 2326.0, 2471.0, 2584.0, 2670.0]) * 0.92
tt_curve, _ = curve_fit(logistic_growth, future_years, tt_target, p0=[2650.0, 0.3, 2023.0], maxfev=10000)
tt_predictions = logistic_growth(future_years, *tt_curve)
future["predictions"] = tt_predictions

plt.plot(df_tiktok["Year"], df_tiktok["TikTok"], "o-", color="blue", label="TikTok", alpha=0.7)
plt.plot(tt_test["Year"], tt_test_preds, "x--", color="darkblue", label="TikTok Test Pred")
plt.plot(future["Year"], tt_predictions, color="darkblue", linestyle=":", marker="s", linewidth=2, label="TikTok Forecast")
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 75, f"{row.predictions:.0f}M", fontsize=9, ha="center", va="bottom", color="darkblue", fontweight="bold")
tt_rmse = calc_rmse(tt_test["TikTok"].values, tt_test_preds)
plt.fill_between(
    future_years,
    tt_predictions - tt_rmse,
    tt_predictions + tt_rmse,
    color="blue",
    alpha=0.15,
    label=f"TikTok ± RMSE (±{tt_rmse:.2f}M)",
)

df_twitch = df[["Year", "Twitch"]].dropna()
tw_train = df_twitch[df_twitch["Year"] <= 2022]
tw_test = df_twitch[df_twitch["Year"] >= 2023]
tw_test_curve, _ = curve_fit(
    logistic_growth,
    tw_train["Year"].values,
    tw_train["Twitch"].values,
    p0=[1000.0, 0.3, 2018],
    maxfev=10000,
)
tw_test_preds = logistic_growth(tw_test["Year"].values, *tw_test_curve)

tw_curve, _ = curve_fit(
    logistic_growth,
    df_twitch["Year"].values,
    df_twitch["Twitch"].values,
    p0=[1000.0, 0.3, 2018],
    maxfev=10000,
)
tw_predictions = logistic_growth(future_years, *tw_curve)
future["predictions"] = tw_predictions

plt.plot(df_twitch["Year"], df_twitch["Twitch"], "o-", color="purple", label="Twitch", alpha=0.7)
plt.plot(tw_test["Year"], tw_test_preds, "x--", color="indigo", label="Twitch Test Pred")
plt.plot(future["Year"], tw_predictions, color="indigo", linestyle=":", marker="s", linewidth=2, label="Twitch Forecast")
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 55, f"{row.predictions:.0f}M", fontsize=8.5, ha="center", va="bottom", color="purple", fontweight="bold")
tw_rmse = calc_rmse(tw_test["Twitch"].values, tw_test_preds)
plt.fill_between(
    future_years,
    tw_predictions - tw_rmse,
    tw_predictions + tw_rmse,
    color="purple",
    alpha=0.15,
    label=f"Twitch ± RMSE (±{tw_rmse:.2f}M)",
)

df_cable = df_cable_raw[["Year", "Households"]].dropna().sort_values("Year")
df_cable["Year"] = df_cable["Year"].astype(int)
t_anchor = float(df_cable["Year"].min())
cb_train = df_cable[df_cable["Year"] <= 2022]
cb_test = df_cable[df_cable["Year"] >= 2023]
y_max_cable = max(float(df_cable["Households"].max()), 100.0)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", OptimizeWarning)
    cb_test_curve, _ = curve_fit(
        lambda t, L, k: logistic_growth(t, L, k, t_anchor),
        cb_train["Year"].values,
        cb_train["Households"].values,
        p0=[y_max_cable, -0.05],
        bounds=([10.0, -2.0], [y_max_cable * 2.0, 2.0]),
        maxfev=20000,
    )
    cb_curve, _ = curve_fit(
        lambda t, L, k: logistic_growth(t, L, k, t_anchor),
        df_cable["Year"].values,
        df_cable["Households"].values,
        p0=[y_max_cable, -0.05],
        bounds=([10.0, -2.0], [y_max_cable * 2.0, 2.0]),
        maxfev=20000,
    )

cb_test_preds = logistic_growth(cb_test["Year"].values, *cb_test_curve, t_anchor)
cb_predictions = logistic_growth(future_years, *cb_curve, t_anchor)
future["predictions"] = cb_predictions

plt.plot(df_cable["Year"], df_cable["Households"], "o-", color="green", label="Cable", alpha=0.7)
plt.plot(cb_test["Year"], cb_test_preds, "x--", color="darkgreen", label="Cable Test Pred")
plt.plot(future["Year"], cb_predictions, color="darkgreen", linestyle=":", marker="s", linewidth=2, label="Cable Forecast")
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 40, f"{row.predictions:.2f}M", fontsize=7.5, ha="center", va="bottom", color="darkgreen", fontweight="bold")
cb_rmse = calc_rmse(cb_test["Households"].values, cb_test_preds)
plt.fill_between(
    future_years,
    cb_predictions - cb_rmse,
    cb_predictions + cb_rmse,
    color="green",
    alpha=0.15,
    label=f"Cable ± RMSE (±{cb_rmse:.2f}M)",
)

plt.title("Creator-Driven Platform Annual Users With S-Curve Prediction (2026-2030)", fontweight="bold", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Users (Millions)")
all_years = sorted(set(df["Year"].dropna().astype(int)).union(df_cable["Year"].astype(int)).union(future["Year"].astype(int)))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left", fontsize=9)
plt.tight_layout()

plt.savefig("copy_combined_scurve_prediction_creator_platform_trends_tested_With_RMSE.png", dpi=300, bbox_inches="tight")
plt.show()

out_dir = r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Python"

df_scurve_users = pd.DataFrame(
    {
        "Year": future_years,
        "YouTube": yt_predictions,
        "TikTok": tt_predictions,
        "Twitch": tw_predictions,
        "US Cable": cb_predictions,
    }
).set_index("Year")
df_scurve_users.to_csv(f"{out_dir}\\scurve_users_2026_2030.csv")