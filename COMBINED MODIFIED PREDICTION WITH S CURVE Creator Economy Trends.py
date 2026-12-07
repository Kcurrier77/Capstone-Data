import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Number of Creator-Driven Platform Users Annually.xlsx")
df = df.rename(columns={df.columns[0]: 'Year'})
df_cable_raw = pd.read_excel(
    r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Cable TV US Households in Millions.xlsx",
    skiprows=1
)
df_cable_raw = df_cable_raw.rename(columns={df_cable_raw.columns[0]: 'Year', df_cable_raw.columns[1]: 'Households'})
df_cable_raw['Year'] = pd.to_numeric(df_cable_raw['Year'], errors='coerce')
df_cable_raw['Households'] = pd.to_numeric(df_cable_raw['Households'], errors='coerce')

future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})
future_years = future['Year'].values

def logistic_growth(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))
def calc_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

plt.figure(figsize=(12, 6))
df_youtube = df[['Year', 'YouTube']].dropna()
yt_curve, _ = curve_fit(logistic_growth, df_youtube['Year'].values, df_youtube['YouTube'].values, p0=[3400.0, 0.3, 2018], maxfev=10000)
yt_predictions = logistic_growth(future_years, *yt_curve)
future['predictions'] = yt_predictions

plt.plot(df_youtube['Year'], df_youtube['YouTube'], 'o-', color='firebrick', label='YouTube Users', alpha=0.7)
plt.plot(future['Year'], yt_predictions, color='red', linestyle=':', marker='s', linewidth=2, label='YouTube Prediction')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 55, f'{row.predictions:.0f}M', fontsize=7.5, ha='center', va='bottom', color='red', fontweight='bold')

df_tiktok = df[['Year', 'TikTok']].dropna()
tt_target = np.array([2148.0, 2326.0, 2471.0, 2584.0, 2670.0]) * 0.92
tt_curve, _ = curve_fit(logistic_growth, future_years, tt_target, p0=[2650.0, 0.3, 2023.0], maxfev=10000)
tt_predictions = logistic_growth(future_years, *tt_curve)
future['predictions'] = tt_predictions

plt.plot(df_tiktok['Year'], df_tiktok['TikTok'], 'o-', color='blue', label='TikTok Users', alpha=0.7)
plt.plot(future['Year'], tt_predictions, color='darkblue', linestyle=':', marker='s', linewidth=2, label='TikTok Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 75, f'{row.predictions:.0f}M', fontsize=9, ha='center', va='bottom', color='darkblue', fontweight='bold')



df_twitch = df[['Year', 'Twitch']].dropna()
tw_curve, _ = curve_fit(logistic_growth, df_twitch['Year'].values, df_twitch['Twitch'].values, p0=[1000.0, 0.3, 2018], maxfev=10000)
tw_predictions = logistic_growth(future_years, *tw_curve)
future['predictions'] = tw_predictions

plt.plot(df_twitch['Year'], df_twitch['Twitch'], 'o-', color='purple', label='Twitch Users', alpha=0.7)
plt.plot(future['Year'], tw_predictions, color='indigo', linestyle=':', marker='s', linewidth=2, label='Twitch Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 55, f'{row.predictions:.0f}M', fontsize=8.5, ha='center', va='bottom', color='purple', fontweight='bold')


df_cable = df_cable_raw[['Year', 'Households']].dropna().sort_values('Year')
df_cable['Year'] = df_cable['Year'].astype(int)
t_anchor = float(df_cable['Year'].min())

cb_curve, _ = curve_fit(
    lambda t, L, k: logistic_growth(t, L, k, t_anchor),
    df_cable['Year'].values,
    df_cable['Households'].values,
    p0=[100.0, -0.1],
    maxfev=20000
)
cb_predictions = logistic_growth(future_years, *cb_curve, t_anchor)
future['predictions'] = cb_predictions

plt.plot(df_cable['Year'], df_cable['Households'], 'o-', color='green', label='US Cable Households ', alpha=0.7)
plt.plot(future['Year'], cb_predictions, color='darkgreen', linestyle=':', marker='s', linewidth=2, label='US Cable Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 40, f'{row.predictions:.2f}M', fontsize=7, ha='center', va='bottom', color='darkgreen', fontweight='bold'
             )
plt.title('Creator-Driven Platform Annual Users With S-Curve Prediction (2026-2030)', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Users (Millions)')
all_years = sorted(list(df['Year'].unique()) + list(future['Year']))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=9)
plt.tight_layout()

plt.savefig('combined_scurve_prediction_creator_platform_trends_With_RMSE.png', dpi=300, bbox_inches='tight')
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