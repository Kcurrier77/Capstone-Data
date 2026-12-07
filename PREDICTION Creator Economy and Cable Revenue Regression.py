import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Creator-Driven Platform And Cable Advertising Revenue in Billions.xlsx")
df = df.rename(columns={df.columns[0]: 'Year'})

plt.figure(figsize=(12, 6))
future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})

df_youtube = df[['Year', 'YouTube']].dropna()
yt_model = LinearRegression()
yt_model.fit(df_youtube[['Year']], df_youtube['YouTube'])
yt_predictions = yt_model.predict(future[['Year']])
future['predictions'] = yt_predictions
plt.plot(df_youtube['Year'], df_youtube['YouTube'], 'o-', color='firebrick', label='YouTube', alpha=0.7)
plt.plot(future['Year'], yt_predictions, color='red', linestyle=':', marker='s', linewidth=2, label='5-Year Forecast (2026-2030)')
plt.plot(future['Year'], (yt_predictions+(yt_predictions*0.49)), color='red', linestyle='dotted', marker='s', linewidth=0.5)
plt.plot(future['Year'], (yt_predictions-(yt_predictions*0.49)), color='red', linestyle='dotted', marker='s', linewidth=0.5)
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 1, f'{row.predictions:.2f}M', fontsize=9, ha='center', va='bottom', color='red', fontweight='bold')


df_tiktok = df[['Year', 'TikTok']].dropna()
tt_model = LinearRegression()
tt_model.fit(df_tiktok[['Year']], df_tiktok['TikTok'])
tt_predictions = tt_model.predict(future[['Year']])
future['predictions'] = tt_predictions
plt.plot(df_tiktok['Year'], df_tiktok['TikTok'], 'o-', color='blue', label='TikTok', alpha=0.7)
plt.plot(future['Year'], tt_predictions, color='darkblue', linestyle=':', marker='s', linewidth=2, label='5-Year Forecast (2026-2030)')
plt.plot(future['Year'], (tt_predictions+(tt_predictions*1.04)), color='darkblue', linestyle='dotted', marker='s', linewidth=0.5)
plt.plot(future['Year'], (tt_predictions-(tt_predictions*1.04)), color='darkblue', linestyle='dotted', marker='s', linewidth=0.5)
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 1, f'{row.predictions:.2f}M', fontsize=9, ha='center', va='bottom', color='darkblue', fontweight='bold')


df_twitch = df[['Year', 'Twitch']].dropna()
tw_model = LinearRegression()
tw_model.fit(df_twitch[['Year']], df_twitch['Twitch'])
tw_predictions = tw_model.predict(future[['Year']])
future['predictions'] = tw_predictions
plt.plot(df_twitch['Year'], df_twitch['Twitch'], 'o-', color='purple', label='Twitch', alpha=0.7)
plt.plot(future['Year'], tw_predictions, color='indigo', linestyle=':', marker='s', linewidth=2, label='5-Year Forecast (2026-2030)')
plt.plot(future['Year'], (tw_predictions+(tw_predictions*1.5)), color='indigo', linestyle='dotted', marker='s', linewidth=0.5)
plt.plot(future['Year'], (tw_predictions-(tw_predictions*1.5)), color='indigo', linestyle='dotted', marker='s', linewidth=0.5)
for row in future.itertuples():
    plt.text(row.Year, row.predictions + 1, f'{row.predictions:.2f}M', fontsize=9, ha='center', va='bottom',color='indigo', fontweight='bold')

df_cable = df[['Year', 'Cable']].dropna()
cb_model = LinearRegression()
cb_model.fit(df_cable[['Year']], df_cable['Cable'])
cb_predictions = cb_model.predict(future[['Year']])
future['predictions'] = cb_predictions

plt.plot(df_cable['Year'], df_cable['Cable'], 'o-', color='green', label='Cable', alpha=0.7)
plt.plot(future['Year'], cb_predictions, color='darkgreen', linestyle=':', marker='s', linewidth=2, label='5-Year Forecast (2026-2030)')
plt.plot(future['Year'], (cb_predictions+(cb_predictions*3)), color='darkgreen', linestyle='dotted', marker='s', linewidth=0.5)
plt.plot(future['Year'], (cb_predictions-(cb_predictions*3)), color='darkgreen', linestyle='dotted', marker='s', linewidth=0.5)
increase=0
for row in future.itertuples():
    increase = increase+1.5
    plt.text(row.Year, row.predictions + increase, f'{row.predictions:.2f}M', fontsize=9, ha='center', va='bottom',color='darkgreen', fontweight='bold')

plt.title('Creator and Cable Annual Advertising Revenue With Predictions', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Revenue (Billions)')
all_years = sorted(list(df['Year'].unique()) + list(future['Year']))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()

plt.savefig('1_prediction_creator_platform_revenue_trends.png', dpi=300, bbox_inches='tight')
plt.show()