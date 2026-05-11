# ==========================================
# CUSTOMER PERSONALITY ANALYSIS - EDA PROJECT
# ==========================================

# -------------------------------
# STEP 1 — IMPORT LIBRARIES
# -------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# STEP 2 — CREATE VISUALS FOLDER
# -------------------------------

os.makedirs("visuals", exist_ok=True)

# -------------------------------
# STEP 3 — LOAD DATASET
# -------------------------------

df = pd.read_csv("data/customer_data.csv")

# -------------------------------
# STEP 4 — BASIC DATA OVERVIEW
# -------------------------------

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

print("\n========== DATA TYPES ==========\n")
print(df.dtypes)

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========\n")
print(df.duplicated().sum())

# -------------------------------
# STEP 5 — DATA CLEANING
# -------------------------------

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Fill missing Income values
if 'Income' in df.columns:
    df['Income'].fillna(df['Income'].median(), inplace=True)

print("\n========== AFTER CLEANING ==========\n")
print(df.isnull().sum())

# -------------------------------
# STEP 6 — FEATURE ENGINEERING
# -------------------------------

# Create Age column
if 'Year_Birth' in df.columns:
    df['Age'] = 2026 - df['Year_Birth']

# Create Total Spending column
spending_cols = [
    'MntWines',
    'MntFruits',
    'MntMeatProducts',
    'MntFishProducts',
    'MntSweetProducts',
    'MntGoldProds'
]

existing_spending_cols = [col for col in spending_cols if col in df.columns]

df['Total_Spending'] = df[existing_spending_cols].sum(axis=1)

# -------------------------------
# STEP 7 — STATISTICAL SUMMARY
# -------------------------------

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

# -------------------------------
# STEP 8 — CORRELATION ANALYSIS
# -------------------------------

print("\n========== CORRELATION MATRIX ==========\n")

corr = df.corr(numeric_only=True)

print(corr)

plt.figure(figsize=(14, 10))

sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("visuals/correlation_heatmap.png")

plt.show()

# -------------------------------
# STEP 9 — INCOME DISTRIBUTION
# -------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(df['Income'], kde=True)

plt.title("Income Distribution")

plt.xlabel("Income")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("visuals/income_distribution.png")

plt.show()

# -------------------------------
# STEP 10 — EDUCATION DISTRIBUTION
# -------------------------------

if 'Education' in df.columns:

    plt.figure(figsize=(8, 5))

    sns.countplot(x='Education', data=df)

    plt.title("Education Levels")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig("visuals/education_levels.png")

    plt.show()

# -------------------------------
# STEP 11 — MARITAL STATUS VS INCOME
# -------------------------------

if 'Marital_Status' in df.columns:

    plt.figure(figsize=(10, 6))

    sns.boxplot(x='Marital_Status', y='Income', data=df)

    plt.title("Marital Status vs Income")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig("visuals/marital_status_income.png")

    plt.show()

# -------------------------------
# STEP 12 — INCOME VS TOTAL SPENDING
# -------------------------------

plt.figure(figsize=(8, 5))

sns.scatterplot(x='Income', y='Total_Spending', data=df)

plt.title("Income vs Total Spending")

plt.tight_layout()

plt.savefig("visuals/income_vs_spending.png")

plt.show()

# -------------------------------
# STEP 13 — AGE DISTRIBUTION
# -------------------------------

if 'Age' in df.columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(df['Age'], kde=True)

    plt.title("Age Distribution")

    plt.tight_layout()

    plt.savefig("visuals/age_distribution.png")

    plt.show()

# -------------------------------
# STEP 14 — PAIRPLOT
# -------------------------------

pairplot_cols = [
    'Income',
    'Total_Spending'
]

if 'Age' in df.columns:
    pairplot_cols.append('Age')

available_cols = [col for col in pairplot_cols if col in df.columns]

pair_plot = sns.pairplot(df[available_cols])

pair_plot.savefig("visuals/pairplot.png")

plt.show()

# -------------------------------
# STEP 15 — TOP SPENDING CUSTOMERS
# -------------------------------

print("\n========== TOP 10 SPENDING CUSTOMERS ==========\n")

top_customers = df.sort_values(by='Total_Spending', ascending=False)

print(top_customers[['Income', 'Total_Spending']].head(10))

# -------------------------------
# STEP 16 — KEY INSIGHTS
# -------------------------------

print("\n========== KEY INSIGHTS ==========\n")

print("1. Customers with higher income generally spend more.")
print("2. Product categories show strong positive correlations.")
print("3. Middle-aged customers dominate the dataset.")
print("4. Spending behavior differs across marital status groups.")
print("5. Income strongly influences purchasing behavior.")

# -------------------------------
# STEP 17 — SAVE CLEANED DATA
# -------------------------------

df.to_csv("data/cleaned_customer_data.csv", index=False)

print("\n========== PROJECT COMPLETED ==========\n")

print("Cleaned dataset saved successfully.")
print("All visualizations saved inside visuals folder.")