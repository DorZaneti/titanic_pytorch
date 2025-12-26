"""
Exploratory Data Analysis

Statistical analysis of the Titanic dataset
"""

import pandas as pd

print("="*70)
print(" "*20 + "TITANIC DATASET")
print(" "*15 + "Exploratory Data Analysis")
print("="*70)

# Load data
print("\n📂 Loading data...")
df = pd.read_csv('data/train.csv')
print(f"   ✓ Loaded {len(df)} passengers")

# Basic info
print("\n" + "="*70)
print("📊 DATASET OVERVIEW")
print("="*70)
print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")

# First rows
print("\n" + "="*70)
print("👥 FIRST 5 PASSENGERS")
print("="*70)
print(df.head())

# Missing values
print("\n" + "="*70)
print("❓ MISSING VALUES")
print("="*70)
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    print("\nColumns with missing data:")
    for col, count in missing.items():
        percent = 100 * count / len(df)
        print(f"  {col:15} {count:4} missing ({percent:5.1f}%)")
else:
    print("  ✓ No missing values!")

# Survival statistics
print("\n" + "="*70)
print("🚢 SURVIVAL STATISTICS")
print("="*70)

survived_count = df['Survived'].sum()
died_count = len(df) - survived_count
survival_rate = df['Survived'].mean()

print(f"\nSurvived: {survived_count} passengers ({survival_rate:.1%})")
print(f"Died:     {died_count} passengers ({1-survival_rate:.1%})")

# By gender
print("\n" + "="*70)
print("👨‍👩 SURVIVAL BY GENDER")
print("="*70)

gender_stats = df.groupby('Sex')['Survived'].agg(['sum', 'count', 'mean'])
gender_stats.columns = ['Survived', 'Total', 'Rate']
gender_stats['Rate'] = gender_stats['Rate'].apply(lambda x: f"{x:.1%}")
print(gender_stats)

# By class
print("\n" + "="*70)
print("🎫 SURVIVAL BY CLASS")
print("="*70)

class_stats = df.groupby('Pclass')['Survived'].agg(['sum', 'count', 'mean'])
class_stats.columns = ['Survived', 'Total', 'Rate']
class_stats['Rate'] = class_stats['Rate'].apply(lambda x: f"{x:.1%}")
print(class_stats)

# Key insights
print("\n" + "="*70)
print("💡 KEY INSIGHTS")
print("="*70)

female_survival = df[df['Sex']=='female']['Survived'].mean()
male_survival = df[df['Sex']=='male']['Survived'].mean()
class1_survival = df[df['Pclass']==1]['Survived'].mean()
class3_survival = df[df['Pclass']==3]['Survived'].mean()

print(f"\n1. Women: {female_survival:.1%} survival rate")
print(f"   Men: {male_survival:.1%} survival rate")
print(f"   → Women were {female_survival/male_survival:.1f}x more likely to survive")

print(f"\n2. 1st class: {class1_survival:.1%} survival rate")
print(f"   3rd class: {class3_survival:.1%} survival rate")
print(f"   → 1st class was {class1_survival/class3_survival:.1f}x more likely to survive")

print("\n" + "="*70)
print("✓ EXPLORATION COMPLETE!")
print("="*70)