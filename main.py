import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("student_performance_dataset.csv")

# Clean column names
df.columns = df.columns.str.strip().str.title()

# Remove duplicate rows
df = df.drop_duplicates()

# Replace common missing symbols with NaN
df.replace(["?", "NA", "N/A", "null", ""], np.nan, inplace=True)

# Separate numerical and categorical columns
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

# Fill missing numerical values with median
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with mode
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Handle outliers using IQR (capping extreme values)
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)

# Optional: Round numerical columns to 2 decimal places
df[num_cols] = df[num_cols].round(2)

# Save cleaned dataset
df.to_csv("student_performance_cleaned.csv", index=False)

print("Data cleaning completed successfully.")
print("Cleaned file saved as student_performance_cleaned.csv")
print(df.head())
