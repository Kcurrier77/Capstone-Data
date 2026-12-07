import numpy as np
import pandas as pd


def calc_rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


out_dir = r"C:\Users\sandg\Documents\HOMEWORK\Capstone\Python"

norecursion_users = pd.read_csv(f"{out_dir}\\nonreg_users_2026_2030.csv", index_col="Year").sort_index()
scurve_users = pd.read_csv(f"{out_dir}\\scurve_users_2026_2030.csv", index_col="Year").sort_index()

norecursion_revenue = pd.read_csv(f"{out_dir}\\nonreg_rev_2026_2030.csv", index_col="Year").sort_index()
scurve_revenue = pd.read_csv(f"{out_dir}\\scurve_rev_2026_2030.csv", index_col="Year").sort_index()

common_u_cols = [c for c in norecursion_users.columns if c in scurve_users.columns]
common_u_idx = norecursion_users.index.intersection(scurve_users.index)
users_summary = pd.DataFrame(
    [
        {
            "Platform": col,
            "RMSE (Millions)": round(calc_rmse(norecursion_users.loc[common_u_idx, col], scurve_users.loc[common_u_idx, col]), 2),
            "NonReg_2030": round(norecursion_users.loc[common_u_idx[-1], col], 2),
            "SCurve_2030": round(scurve_users.loc[common_u_idx[-1], col], 2),
        }
        for col in common_u_cols
    ]
)
common_r_cols = [c for c in norecursion_revenue.columns if c in scurve_revenue.columns]
common_r_idx = norecursion_revenue.index.intersection(scurve_revenue.index)

rev_summary = pd.DataFrame(
    [
        {
            "Platform": col,
            "RMSE ($ Billions)": round(calc_rmse(norecursion_revenue.loc[common_r_idx, col], scurve_revenue.loc[common_r_idx, col]), 2),
            "NonReg_2030": round(norecursion_revenue.loc[common_r_idx[-1], col], 2),
            "SCurve_2030": round(scurve_revenue.loc[common_r_idx[-1], col], 2),
        }
        for col in common_r_cols
    ]
)
print("Users / Households RMSE (Non-Regression vs. S-Curve):")
print(users_summary.to_string(index=False))

print("\nRevenue RMSE (Non-Regression vs. S-Curve):")
print(rev_summary.to_string(index=False))

excel_output = f"{out_dir}\\rmse_comparison_2026_2030.xlsx"

with pd.ExcelWriter(excel_output, engine="openpyxl") as writer:
    users_summary.to_excel(writer, sheet_name="Users_RMSE", index=False)
    rev_summary.to_excel(writer, sheet_name="Revenue_RMSE", index=False)
