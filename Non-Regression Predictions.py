import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def forecast(
    series: pd.Series,
    years: pd.Series,
    cutoff_year: int = 2025,
    yoywindow: int = 3,
    weight_yoy: float = 0.7,
    weight_momentum: float = 0.3,
    damping: float = 0.80,
    max_growth: float | None = None,
    floor_val: float | None = None,
    cap_val: float | None = None,
) -> dict[int, float]:
    yrs = pd.to_numeric(years, errors="coerce")
    vals = pd.to_numeric(series, errors="coerce")

    past = yrs.notna() & vals.notna() & (yrs <= cutoff_year)
    y_past = vals[past].to_numpy()[np.argsort(yrs[past].astype(int).to_numpy())]
    fut_years = sorted(yrs[yrs.notna() & (yrs > cutoff_year)].astype(int).unique())

    yoy = np.diff(y_past) / y_past[:-1] if len(y_past) > 1 else np.array([0.0])
    mom = (
        (y_past[-2:].mean() / y_past[-3:].mean() - 1.0)
        if len(y_past) >= 3
        else (yoy[-1] if len(y_past) >= 2 else 0.0)
    )
    g = weight_yoy * float(yoy[-yoywindow:].mean()) + weight_momentum * float(mom)

    val, preds = float(y_past[-1]), {}
    for yr in fut_years:
        g *= damping
        if max_growth is not None:
            g = min(g, max_growth)
        val = val * (1.0 + g)
        if floor_val is not None:
            val = max(float(floor_val), val)
        if cap_val is not None:
            val = min(float(cap_val), val)
        preds[int(yr)] = val
    return preds

def pastyear_df(df: pd.DataFrame, last_past_year: int) -> pd.DataFrame:
    out = df.copy()
    out["Year"] = pd.to_numeric(out["Year"], errors="coerce")
    out = out[out["Year"].notna()].copy()
    out["Year"] = out["Year"].astype(int)
    return out[out["Year"] <= last_past_year]


df1 = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Predictive Dataset.xlsx", sheet_name="Sheet1")
df2 = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Predictive Dataset.xlsx", sheet_name="Sheet2")
future_years = [2026, 2027, 2028, 2029, 2030]

df_users_past = pastyear_df(df1, last_past_year=min(future_years) - 1)
user_targets = {
    "YouTube": ("YouTube Users (Millions)", None),
    "TikTok": ("TikTok Users(Millions)", None),
    "Twitch": ("Twitch Users(Millions)", None),
    "US Cable": ("US Cable Households (Millions)", None),
}
cutoff_year = min(future_years) - 1


results_users = {
    name: forecast(
        series=df1[col],
        years=df1["Year"],
        cutoff_year=cutoff_year,
        floor_val=fl,
    )
    for name, (col, fl) in user_targets.items()
}
print("2026–2030 Users / Households Forecast (Millions):")
print(pd.DataFrame(results_users).round(2))

df_rev_past = pastyear_df(df2, last_past_year=min(future_years) - 1)
rev_targets = {
    "YouTube": ("YouTube Revenue (Billions)", None, None, None),
    "TikTok": ("TikTok Revenue(Billions)", None, 0.30, None),
    "Twitch": ("Twitch Revenue(Billions)", None, None, None),
    "US Cable": ("US Cable Revenue (Billions)", 10.0, None, None),
}

results_rev = {
    name: forecast(
        series=df2[col],
        years=df2["Year"],
        cutoff_year=cutoff_year,
        floor_val=fl,
        max_growth=mg,
        cap_val=cv,
    )
    for name, (col, fl, mg, cv) in rev_targets.items()
}
print("\n2026–2030 Revenue Forecast ($ Billions):")
print(pd.DataFrame(results_rev).round(2))

colors = {
    "YouTube": "firebrick",
    "TikTok": "blue",
    "Twitch": "purple",
    "US Cable": "green",
}

plt.figure(figsize=(12, 6))
for name, (col, _) in user_targets.items():
    sub = df_users_past[["Year", col]].dropna()
    yrs_hisorical = sub["Year"].to_numpy()
    vals_historical = sub[col].to_numpy()
    fc_vals = [results_users[name][y] for y in future_years]
    c = colors[name]

    plt.plot(yrs_hisorical, vals_historical, "o-", color=c, alpha=0.75, label=name)
    plt.plot(
        np.concatenate([[yrs_hisorical[-1]], future_years]),
        np.concatenate([[vals_historical[-1]], fc_vals]),
        "--s",
        color=c,
        linewidth=2,
        label=f"{name} Forecast",
    )
    for y, v in zip(future_years, fc_vals):
        plt.text(y, v + 35, f"{v:.0f}M", fontsize=8, ha="center", va="bottom", color=c, fontweight="bold")

plt.title("Platform Users & Cable Households With Forecast (2026–2030)", fontweight="bold", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Users (Millions)")
plt.xticks(sorted(set(df_users_past["Year"]).union(future_years)), rotation=45, fontsize=8.5)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left", fontsize=8.5, ncol=2)
plt.tight_layout()
plt.savefig("users_households_forecast.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(12, 6))
for name, (col, fl, mg, cv) in rev_targets.items():
    sub = df_rev_past[["Year", col]].dropna()
    yrs_hisorical = sub["Year"].to_numpy()
    vals_historical = sub[col].to_numpy()
    fc_vals = [results_rev[name][y] for y in future_years]
    c = colors[name]

    plt.plot(yrs_hisorical, vals_historical, "o-", color=c, alpha=0.75, label=name)
    plt.plot(
        np.concatenate([[yrs_hisorical[-1]], future_years]),
        np.concatenate([[vals_historical[-1]], fc_vals]),
        "--s",
        color=c,
        linewidth=2,
        label=f"{name} Forecast",
    )
    for y, v in zip(future_years, fc_vals):
        plt.text(y, v + 1.5, f"${v:.1f}B", fontsize=8, ha="center", va="bottom", color=c, fontweight="bold")

plt.title("Platform & Cable Revenue With Forecast (2026–2030)", fontweight="bold", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Revenue in Billions)")
plt.xticks(sorted(set(df_rev_past["Year"]).union(future_years)), rotation=45, fontsize=8.5)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left", fontsize=8.5, ncol=2)
plt.tight_layout()
plt.savefig("revenue_forecast.png", dpi=300, bbox_inches="tight")
plt.show()

out_dir = r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Python"  # or your preferred folder

df_nonreg_users = pd.DataFrame(results_users).reindex(future_years)
df_nonreg_users.index.name = "Year"
df_nonreg_users.to_csv(f"{out_dir}\\nonreg_users_2026_2030.csv")

df_nonreg_rev = pd.DataFrame(results_rev).reindex(future_years)
df_nonreg_rev.index.name = "Year"
df_nonreg_rev.to_csv(f"{out_dir}\\nonreg_rev_2026_2030.csv")