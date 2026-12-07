import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_excel(r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Cable TV US Households in Millions.xlsx", skiprows=1)
df = df.rename(columns={df.columns[0]: 'Year'})

df = df.rename(columns={df.columns[0]: 'Year', df.columns[1]: 'Households'})
df['Year'] = df['Year'].astype(int)
df['Households'] = pd.to_numeric(df['Households'], errors='coerce')

df = df.dropna(subset=['Year', 'Households'])
train_df = df[df['Year'] >= 2010]

x_train = train_df[['Year']]
y_train = train_df['Households']

model = LinearRegression()
model.fit(x_train, y_train)
future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})
predictions = model.predict(future[['Year']])
future['predictions'] = predictions
plt.figure(figsize=(12, 5))
plt.plot(df['Year'], df['Households'], color='blue', marker='o', linewidth=2, label='Cable TV Households')
plt.plot(future['Year'], predictions, color='red', linestyle=':', marker='s', linewidth=2, label='5-Year Forecast (2026-2030)')
for row in future.itertuples():
    plt.text(
        row.Year, row.predictions + 1,
        f'{row.predictions:.2f}M',
        fontsize=10, ha='left', va='bottom',
        color='red', fontweight='bold'
    )

plt.title('Cable TV US Households Over Time (Millions)')
plt.xlabel('Year')
plt.ylabel('Households (Millions)')
plt.legend()
plt.grid(True)


plt.savefig('prediction_cable_tv_households_linear_regression.png', dpi=300, bbox_inches='tight')

plt.show()