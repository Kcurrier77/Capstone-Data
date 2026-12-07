import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Neilson Streaming Percentages.xlsx")
df = df.rename(columns={df.columns[0]: 'Date'})
df['Time'] = range(len(df))
X = np.arange(len(df)).reshape(-1, 1)
y_youtube = df['Youtube'] * 100

model = LinearRegression()
model.fit(X, y_youtube)
df['Youtube_Growth_Trend'] = model.predict(X)

plt.figure(figsize=(14, 7))

platform_cols = [c for c in df.columns if c not in ['Date', 'Time', 'Youtube_Growth_Trend']]
for platform in platform_cols:
    line_color = 'red' if platform == 'Youtube' else None
    plt.plot(df['Date'], df[platform] * 100, label=platform, alpha=0.7, color=line_color)
plt.plot(df['Date'], df['Youtube_Growth_Trend'], color='darkred', linestyle='--', linewidth=3,label='YouTube Trend ')
plt.title('Streaming Platforms Share', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Share of TV Viewing (%)')
plt.xticks(rotation=45, fontsize=8)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')

plt.savefig('youtube_trends.png', dpi=300, bbox_inches='tight')
plt.show()