import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Buisness of Apps\Creator-Driven Platform And Cable Advertising Revenue in Billions.xlsx")
df = df.rename(columns={df.columns[0]: 'Year'})

plt.figure(figsize=(12, 6))

df_youtube = df[['Year', 'YouTube']].dropna()
yt_trend = LinearRegression().fit(df_youtube[['Year']].values, df_youtube['YouTube']).predict(df_youtube[['Year']].values)
plt.plot(df_youtube['Year'], df_youtube['YouTube'], 'o-', color='firebrick', label='YouTube', alpha=0.7)
plt.plot(df_youtube['Year'], yt_trend, '--', color='firebrick', linewidth=2.5, label='YouTube Growth Trend')

df_tiktok = df[['Year', 'TikTok']].dropna()
tt_trend = LinearRegression().fit(df_tiktok[['Year']].values, df_tiktok['TikTok']).predict(df_tiktok[['Year']].values)
plt.plot(df_tiktok['Year'], df_tiktok['TikTok'], 'o-', color='blue', label='TikTok', alpha=0.7)
plt.plot(df_tiktok['Year'], tt_trend, '--', color='blue', linewidth=2.5, label='TikTok Growth Trend')

df_twitch = df[['Year', 'Twitch']].dropna()
tw_trend = LinearRegression().fit(df_twitch[['Year']].values, df_twitch['Twitch']).predict(df_twitch[['Year']].values)
plt.plot(df_twitch['Year'], df_twitch['Twitch'], 'o-', color='purple', label='Twitch', alpha=0.7)
plt.plot(df_twitch['Year'], tw_trend, '--', color='purple', linewidth=2.5, label='Twitch Growth Trend')

df_cable = df[['Year', 'Cable']].dropna()
tw_trend = LinearRegression().fit(df_cable[['Year']].values, df_cable['Cable']).predict(df_cable[['Year']].values)
plt.plot(df_cable['Year'], df_cable['Cable'], 'o-', color='green', label='Cable', alpha=0.7)
plt.plot(df_cable['Year'], tw_trend, '--', color='green', linewidth=2.5, label='Cable Growth Trend')

plt.title('Creator and Cable Annual Advertising Revenue With Linear Trends', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Revenue (Billions)')
plt.xticks(df['Year'], rotation=45, fontsize=8)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()

plt.savefig('creator_platform_revenue_trends.png', dpi=300, bbox_inches='tight')
plt.show()