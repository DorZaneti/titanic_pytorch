

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style('whitegrid')

print("="*70)
print(" "*20 + "TITANIC DATASET")
print(" "*20 + "Visualizations")
print("="*70)

# Load data
print("\n📂 Loading data...")
df = pd.read_csv('data/train.csv')
print(f"   ✓ Loaded {len(df)} passengers")

# Create plots
print("\n📊 Creating visualizations...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Titanic Dataset - Visual Analysis',
             fontsize=16, fontweight='bold', y=0.995)

# 1. Survival by Gender
print("   → Plot 1: Survival by Gender")
sns.countplot(data=df, x='Sex', hue='Survived', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Survival by Gender', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Gender')
axes[0, 0].set_ylabel('Count')
axes[0, 0].legend(['Died', 'Survived'], title='Outcome')

# 2. Survival by Class
print("   → Plot 2: Survival by Class")
sns.countplot(data=df, x='Pclass', hue='Survived', ax=axes[0, 1], palette='Set1')
axes[0, 1].set_title('Survival by Class', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Passenger Class')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(['Died', 'Survived'], title='Outcome')

# 3. Age Distribution
print("   → Plot 3: Age Distribution")
died = df[df['Survived']==0]['Age'].dropna()
survived = df[df['Survived']==1]['Age'].dropna()

axes[1, 0].hist([died, survived], bins=30, alpha=0.6,
                label=['Died', 'Survived'],
                color=['red', 'green'],
                edgecolor='black')
axes[1, 0].set_title('Age Distribution', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Age (years)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# 4. Survival Rate
print("   → Plot 4: Survival Rate by Class and Gender")
survival_rate = df.groupby(['Pclass', 'Sex'])['Survived'].mean().unstack()
survival_rate.plot(kind='bar', ax=axes[1, 1], color=['coral', 'steelblue'])
axes[1, 1].set_title('Survival Rate', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Passenger Class')
axes[1, 1].set_ylabel('Survival Rate')
axes[1, 1].set_xticklabels(['1st', '2nd', '3rd'], rotation=0)
axes[1, 1].legend(['Female', 'Male'])

plt.tight_layout()

# Save
output_file = 'data_visualizations.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: {output_file}")

# Show
print("\n📊 Displaying plots...")
print("   (Close the window to continue)")
plt.show()

print("\n" + "="*70)
print("✓ VISUALIZATION COMPLETE!")
print("="*70)