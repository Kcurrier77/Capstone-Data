import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


internet_df = pd.read_csv(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Internet Statistics\home_broadband_use_data_2026-10-19.csv")
internet_df['% U.S. adults With Home Broadband'] = (
    internet_df['% U.S. adults With Home Broadband']
    .astype(str)
    .str.replace('%', '', regex=False)
    .astype(float)
)
internet_df.columns = ['Year', '% U.S. adults With Home Broadband']
internet_df['Year'] = internet_df['Year'].astype(int)
internet_df['% U.S. adults With Home Broadband'] = internet_df['% U.S. adults With Home Broadband'].astype(float)

cable_df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Cable TV US Households in Millions.xlsx")
cable_df = cable_df.rename(columns={cable_df.columns[0]: 'Year'})
cable_df['Year'] = cable_df['Year'].astype(int)

merged_df = pd.merge(cable_df, internet_df, on='Year')
plt.figure(figsize=(12, 6))

df_cable = merged_df[['% U.S. adults With Home Broadband', 'Cable TV US Households in Millions']].dropna()
cable_x = df_cable[['% U.S. adults With Home Broadband']]
cable_y = df_cable['Cable TV US Households in Millions']
cable_model = LinearRegression()
cable_model.fit(cable_x, cable_y)
cable_prediction = cable_model.predict(cable_x)
plt.scatter(cable_x, cable_y, color='blue', alpha=0.7, s=40, label='Cable TV US Households in Millions')
plt.plot(cable_x, cable_prediction, color='red', linestyle='--', linewidth=2, label='Cable Regression')

plt.title('Cable TV US Households Users by US Broadband Households (2005–2025)', fontsize=14, fontweight='bold')
plt.xlabel('% U.S. adults With Home Broadband', fontsize=11)
plt.ylabel('Cable TV US Households in Millions', fontsize=11)

plt.grid(True, linestyle=':', alpha=0.6, zorder=1)
plt.legend(loc='upper left', fontsize=10)
plt.tight_layout()

plt.savefig('cable_tv_household_users_by_us_Broadband.png', dpi=300, bbox_inches='tight')
plt.show()