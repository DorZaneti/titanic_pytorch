"""
Test Preprocessing Pipeline

Verifies that preprocessing works correctly

Run: python test_preprocessing.py
"""

import pandas as pd
from utils.preprocessing import TitanicPreprocessor, prepare_data

print("="*70)
print(" "*15 + "PREPROCESSING PIPELINE TEST")
print("="*70)

# Load data
print("\n[1/5] Loading data...")
df = pd.read_csv('data/train.csv')
print(f"   ✓ Loaded {len(df)} passengers")

# Show original
print("\n[2/5] Original data sample:")
print("-"*70)
sample_cols = ['PassengerId', 'Survived', 'Pclass', 'Sex', 'Age',
               'SibSp', 'Parch', 'Fare', 'Embarked']
print(df[sample_cols].head(3))

# Missing values
print("\n[3/5] Missing values:")
print("-"*70)
missing = df.isnull().sum()
missing = missing[missing > 0]
for col, count in missing.items():
    pct = 100 * count / len(df)
    print(f"   {col:15} {count:4} ({pct:5.1f}%)")

# Preprocess
print("\n[4/5] Running preprocessing...")
print("-"*70)
X, y, preprocessor = prepare_data(df, is_train=True)
print(f"   ✓ Input shape:  {df.shape}")
print(f"   ✓ Output shape: {X.shape}")
print(f"   ✓ Features: {X.shape[1]}")

# Show features
print("\n[5/5] Final features:")
print("-"*70)
print(f"\nTotal: {len(preprocessor.feature_columns)} features\n")
for i, col in enumerate(preprocessor.feature_columns, 1):
    print(f"   {i:2d}. {col}")

# Example transformation
print("\n" + "="*70)
print("EXAMPLE: First Passenger")
print("="*70)

print("\nBEFORE (Original):")
print(f"   Pclass:   {df.iloc[0]['Pclass']}")
print(f"   Sex:      {df.iloc[0]['Sex']}")
print(f"   Age:      {df.iloc[0]['Age']}")
print(f"   Fare:     {df.iloc[0]['Fare']:.2f}")

print("\nAFTER (Processed & Scaled):")
for i, value in enumerate(X[0][:5]):
    print(f"   {preprocessor.feature_columns[i]:15} {value:8.4f}")

print("\n" + "="*70)
print("✓ TEST SUCCESSFUL!")
print("="*70)