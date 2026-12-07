import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Number of Creator-Driven Platform Users Annually.xlsx")
df = df.rename(columns={df.columns[0]: 'Year'})

plt.figure(figsize=(12, 6))
future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})
future_years = future['Year'].values

def logistic_growth(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))

df_youtube = df[['Year', 'YouTube']].dropna()
yt_curve, _ = curve_fit(logistic_growth, df_youtube['Year'].values, df_youtube['YouTube'].values, p0=[3400.0, 0.3, 2018], maxfev=10000)
yt_predictions = logistic_growth(future_years, *yt_curve)
future['predictions'] = yt_predictions

plt.plot(df_youtube['Year'], df_youtube['YouTube'], 'o-', color='firebrick', label='YouTube', alpha=0.7)
plt.plot(future['Year'], yt_predictions, color='red', linestyle=':', marker='s', linewidth=2, label='YouTube Prediction')
for row in future.itertuples():
    plt.text(row.Year,row.predictions + 55,f'{row.predictions:.0f}M',fontsize=7.5,ha='center',va='bottom',color='red',fontweight='bold')

df_tiktok = df[['Year', 'TikTok']].dropna()
tt_target = np.array([2148.0, 2326.0, 2471.0, 2584.0, 2670.0]) * 0.92
tt_curve, _ = curve_fit(logistic_growth, future_years, tt_target, p0=[2650.0, 0.3, 2023.0], maxfev=10000)
tt_predictions = logistic_growth(future_years, *tt_curve)
future['predictions'] = tt_predictions

plt.plot(df_tiktok['Year'], df_tiktok['TikTok'], 'o-', color='blue', label='TikTok', alpha=0.7)
plt.plot(future['Year'], tt_predictions, color='darkblue', linestyle=':', marker='s', linewidth=2, label='TikTok Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 75, f'{row.predictions:.0f}M', fontsize=9, ha='center', va='bottom', color='darkblue', fontweight='bold')

df_twitch = df[['Year', 'Twitch']].dropna()
tw_curve, _ = curve_fit(logistic_growth, df_twitch['Year'].values, df_twitch['Twitch'].values, p0=[1000.0, 0.3, 2018], maxfev=10000)
tw_predictions = logistic_growth(future_years, *tw_curve)
future['predictions'] = tw_predictions


plt.plot(df_twitch['Year'], df_twitch['Twitch'], 'o-', color='purple', label='Twitch', alpha=0.7)
plt.plot(future['Year'], tw_predictions, color='indigo', linestyle=':', marker='s', linewidth=2, label='Twitch Forecast')
increase = 0
for row in future.itertuples():
    plt.text(row.Year,row.predictions + 55,f'{row.predictions:.0f}M',fontsize=8.5,ha='center',va='bottom',color='purple',fontweight='bold'
    )


plt.title('Creator-Driven Platform Annual Users With S-Curve Prediction (2026-2030)', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Users (Millions)')
all_years = sorted(list(df['Year'].unique()) + list(future['Year']))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=9)
plt.tight_layout()

plt.savefig('scurve_prediction_creator_platform_trends.png', dpi=300, bbox_inches='tight')
plt.show()