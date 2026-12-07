
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Creator-Driven Platform And Cable Advertising Revenue in Billions.xlsx")
df = df.rename(columns={df.columns[0]: 'Year'})
plt.figure(figsize=(12, 6))
future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})
future_years = future['Year'].values

def logistic_growth(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))

df_youtube = df[['Year', 'YouTube']].dropna()
yt_curve, _ = curve_fit(logistic_growth, df_youtube['Year'].values, df_youtube['YouTube'].values, p0=[60.0, 0.3, 2020])
yt_predictions = logistic_growth(future_years, *yt_curve)
future['predictions'] = yt_predictions

plt.plot(df_youtube['Year'], df_youtube['YouTube'], 'o-', color='firebrick', label='YouTube', alpha=0.7)
plt.plot(future['Year'], yt_predictions, color='red', linestyle=':', marker='s', linewidth=2, label='YouTube Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions - 3, f'${row.predictions:.2f}B', fontsize=9, ha='center', va='top', color='red', fontweight='bold')

df_tiktok = df[['Year', 'TikTok']].dropna()
tt_curve, _ = curve_fit(logistic_growth, df_tiktok['Year'].values, df_tiktok['TikTok'].values, p0=[45.0, 0.4, 2021])
tt_predictions = logistic_growth(future_years, *tt_curve)
future['predictions'] = tt_predictions

plt.plot(df_tiktok['Year'], df_tiktok['TikTok'], 'o-', color='blue', label='TikTok', alpha=0.7)
plt.plot(future['Year'], tt_predictions, color='darkblue', linestyle=':', marker='s', linewidth=2, label='TikTok Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 1, f'${row.predictions:.2f}B', fontsize=9, ha='center', va='bottom', color='darkblue', fontweight='bold')

df_twitch = df[['Year', 'Twitch']].dropna()
tw_curve, _ = curve_fit(logistic_growth, df_twitch['Year'].values, df_twitch['Twitch'].values, p0=[8.0, 0.3, 2020])
tw_predictions = logistic_growth(future_years, *tw_curve)
future['predictions'] = tw_predictions

plt.plot(df_twitch['Year'], df_twitch['Twitch'], 'o-', color='purple', label='Twitch', alpha=0.7)
plt.plot(future['Year'], tw_predictions, color='indigo', linestyle=':', marker='s', linewidth=2, label='Twitch Forecast')
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 0.5, f'${row.predictions:.2f}B', fontsize=9, ha='center', va='bottom', color='indigo', fontweight='bold')

df_cable = df[['Year', 'Cable']].dropna()
cb_model = LinearRegression()
cb_model.fit(df_cable[['Year']], df_cable['Cable'])
cb_predictions = cb_model.predict(future[['Year']])
future['predictions'] = cb_predictions

plt.plot(df_cable['Year'], df_cable['Cable'], 'o-', color='green', label='Cable', alpha=0.7)
plt.plot(future['Year'], cb_predictions, color='darkgreen', linestyle=':', marker='s', linewidth=2, label='Cable Forecast')
increase = 0
for row in future.itertuples():
    plt.text(row.Year, row.predictions + increase, f'${row.predictions:.2f}B', fontsize=9, ha='center', va='bottom', color='darkgreen', fontweight='bold')
    increase=increase+1.5


plt.title('Creator and Cable Revenue With S-Curve Prediction (2026-2030)', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Revenue (Billions)')
all_years = sorted(list(df['Year'].unique()) + list(future['Year']))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper left', fontsize=9)
plt.tight_layout()

plt.savefig('scurve_prediction_revenue_trends.png', dpi=300, bbox_inches='tight')
plt.show()