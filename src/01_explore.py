"""Step 1: understand the data. Saves summary tables and EDA figures."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import DATA_PATH, RESULTS

RESULTS.mkdir(exist_ok=True)
df = pd.read_csv(DATA_PATH)

summary = {
    "rows": len(df),
    "columns": df.shape[1],
    "missing_values": int(df.isna().sum().sum()),
    "attrition_rate": round((df["Attrition"] == "Yes").mean(), 4),
    "constant_columns": ", ".join(c for c in df.columns if df[c].nunique() == 1),
}
pd.Series(summary).to_csv(RESULTS / "data_summary.csv", header=["value"])
print(pd.Series(summary))

# Attrition rate by key categorical / ordinal features
df["Left"] = (df["Attrition"] == "Yes").astype(int)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), ["OverTime", "JobSatisfaction", "WorkLifeBalance", "MaritalStatus"]):
    df.groupby(col)["Left"].mean().plot.bar(ax=ax, color="#1f7a63")
    ax.set_title(f"Attrition rate by {col}")
    ax.set_ylabel("Share who left")
plt.tight_layout()
plt.savefig(RESULTS / "eda_attrition_rates.png", dpi=150)
plt.close()

# Numeric distributions split by attrition
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["MonthlyIncome", "YearsAtCompany", "Age"]):
    sns.kdeplot(data=df, x=col, hue="Attrition", common_norm=False, fill=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(RESULTS / "eda_numeric_distributions.png", dpi=150)
plt.close()
print("EDA figures saved to results/")
