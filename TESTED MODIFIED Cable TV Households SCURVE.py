import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

df = pd.read_excel(
    r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Datasets\Neilson\Cable TV US Households in Millions.xlsx",
    skiprows=1
)
df = df.rename(columns={df.columns[0]: 'Year', df.columns[1]: 'Households'})
df['Year'] = df['Year'].astype(int)
df['Households'] = pd.to_numeric(df['Households'], errors='coerce')


def log_regression(t, a, b, t0):
    # Shifted natural log so t - t0 + 1 > 0
    x = np.maximum(t - t0 + 1.0, 1e-6)
    return a + b * np.log(x)


def calc_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


future = pd.DataFrame({'Year': [2026, 2027, 2028, 2029, 2030]})
future_years = future['Year'].values

df_cable = df[['Year', 'Households']].dropna().sort_values('Year')
t_anchor = float(df_cable['Year'].min())

cb_train = df_cable[df_cable['Year'] <= 2022]
cb_test = df_cable[df_cable['Year'] >= 2023]
cb_test_params, _ = curve_fit(
    lambda t, a, b: log_regression(t, a, b, t_anchor),
    cb_train['Year'].values,
    cb_train['Households'].values,
    p0=[100.0, -5.0],
    maxfev=20000
)
cb_test_preds = log_regression(cb_test['Year'].values, *cb_test_params, t_anchor)
cb_rmse = calc_rmse(cb_test['Households'].values, cb_test_preds)
cb_full_params, _ = curve_fit(
    lambda t, a, b: log_regression(t, a, b, t_anchor),
    df_cable['Year'].values,
    df_cable['Households'].values,
    p0=[100.0, -5.0],
    maxfev=20000
)
cb_predictions = log_regression(future_years, *cb_full_params, t_anchor)
future['predictions'] = cb_predictions

plt.figure(figsize=(12, 6))
plt.plot(df_cable['Year'], df_cable['Households'], 'o-', color='green', label='Cable Households', alpha=0.8)
plt.plot(cb_test['Year'], cb_test_preds, 'x--', color='darkgreen', label='Test Pred (Log)')
plt.plot(future['Year'], cb_predictions, color='darkgreen', linestyle=':', marker='s', linewidth=2, label='2026–2030 Forecast (Log)')

for row in future.itertuples():
    plt.text(
        row.Year,
        row.predictions + 1.2,
        f'{row.predictions:.2f}M',
        fontsize=9,
        ha='center',
        va='bottom',
        color='darkgreen',
        fontweight='bold'
    )

plt.fill_between(
    future_years,
    cb_predictions - cb_rmse,
    cb_predictions + cb_rmse,
    color='green',
    alpha=0.15,
    label=f'±1 RMSE (±{cb_rmse:.2f}M)'
)

plt.title('Cable TV US Households Logarithmic Regression Forecast (2026–2030)', fontweight='bold', fontsize=14)
plt.xlabel('Year')
plt.ylabel('Households (Millions)')
all_years = sorted(list(df_cable['Year'].unique()) + list(future['Year']))
plt.xticks(all_years, rotation=45, fontsize=9)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='best', fontsize=9)
plt.tight_layout()

plt.savefig('prediction_cable_tv_households_scurve.png', dpi=300, bbox_inches='tight')

plt.show()