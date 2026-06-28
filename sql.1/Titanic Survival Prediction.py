#1. Passengers belonging from which Gender survived the most?
#2. Passengers belonging from which PClass survived the most and the least?
#3. The highest number of passengers belong to which Age?
#4. The highest number of passengers belong to which Gender?
#5. Is SibSp correlated/associated with the Survived feature?
#6. Is Parch correlated/associated with the Survived feature?
#7. Is the feature Fare having normal distribution/spread of data?
#8. Check the age group of the majority of people belonging to PClass=1
#9. Check the correlation of all the features with the target variable 'Survived.'

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load the Titanic dataset (supports both common filenames)
import os

# Resolve dataset path reliably (works regardless of current working directory)
base_dir = os.path.dirname(os.path.abspath(__file__))

csv_candidates = [
    os.path.join(base_dir, 'titanic.csv'),
    os.path.join(base_dir, 'Titanic Dataset.csv'),
    os.path.join(os.getcwd(), 'titanic.csv'),
    os.path.join(os.getcwd(), 'Titanic Dataset.csv'),
]

data = None
for c in csv_candidates:
    if os.path.exists(c):
        data = pd.read_csv(c)
        break

if data is None:
    raise FileNotFoundError(
        "Could not find Titanic dataset. Looked for: " + ", ".join(csv_candidates)
    )


# -----------------------------
# Basic cleanup / column harmonization
# -----------------------------
# Standardize expected column names
# (Some versions use Pclass; your question text says PClass.)
if 'PClass' in data.columns and 'Pclass' not in data.columns:
    data = data.rename(columns={'PClass': 'Pclass'})

# Convert key columns to numeric where possible
for col in ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

# Gender and Survived should be usable as-is
# Drop rows missing target for correlation-based answers
data_surv = data.dropna(subset=['Survived']).copy()

sns.set_style('whitegrid')

# -----------------------------
# Helper: age binning
# -----------------------------
AGE_BINS = [-np.inf, 0, 5, 12, 18, 30, 45, 60, np.inf]
AGE_LABELS = ['Unknown_or_0', '0-5', '6-12', '13-18', '19-30', '31-45', '46-60', '60+']

if 'Age' in data_surv.columns:
    data_surv['AgeGroup'] = pd.cut(data_surv['Age'], bins=AGE_BINS, labels=AGE_LABELS)
else:
    data_surv['AgeGroup'] = np.nan

# =============================
# #1 Gender: which survived the most?
# =============================
gender_survivors = (
    data_surv.groupby('Gender', dropna=False)['Survived']
    .agg(Survivors='sum', Total='count')
    .assign(SurvivalRate=lambda d: d['Survivors'] / d['Total'])
    .sort_values(['Survivors', 'SurvivalRate'], ascending=False)
)

best_gender = gender_survivors.index[0]
print("#1 Gender survived the most:")
print(gender_survivors)
print(f"=> Best: {best_gender} (Survivors={gender_survivors.loc[best_gender, 'Survivors']}, SurvivalRate={gender_survivors.loc[best_gender, 'SurvivalRate']:.3f})")

plt.figure(figsize=(8, 4))
sns.barplot(data=gender_survivors.reset_index(), x='Gender', y='Survivors', palette='viridis')
plt.title('Survivors by Gender')
plt.tight_layout()
plt.show()

# =============================
# #2 Pclass: survived the most and the least
# =============================
pclass_survivors = (
    data_surv.groupby('Pclass', dropna=False)['Survived']
    .agg(Survivors='sum', Total='count')
    .assign(SurvivalRate=lambda d: d['Survivors'] / d['Total'])
    .sort_values('Survivors', ascending=False)
)

most_pclass = pclass_survivors.index[0]
least_pclass = pclass_survivors.index[-1]
print("\n#2 Pclass survived the most and the least (by survivor count):")
print(pclass_survivors)
print(f"=> Most survivors: Pclass={most_pclass} | Least survivors: Pclass={least_pclass}")

plt.figure(figsize=(7, 4))
sns.barplot(data=pclass_survivors.reset_index(), x='Pclass', y='Survivors', palette='mako')
plt.title('Survivors by Pclass')
plt.tight_layout()
plt.show()

# =============================
# #3 Age: highest number of passengers belong to which Age?
# =============================
# Mode (most frequent exact age). Also show age-bin mode for robustness.
age_counts = data_surv['Age'].value_counts(dropna=True).sort_values(ascending=False)
most_age_exact = age_counts.index[0] if len(age_counts) else None

age_group_counts = data_surv['AgeGroup'].value_counts(dropna=True).sort_values(ascending=False)
most_age_group = age_group_counts.index[0] if len(age_group_counts) else None

print("\n#3 Age with the highest number of passengers:")
print(f"Most frequent exact Age (mode): {most_age_exact} (count={age_counts.iloc[0] if len(age_counts) else 'n/a'})")
print(f"Most frequent AgeGroup bin: {most_age_group} (count={age_group_counts.iloc[0] if len(age_group_counts) else 'n/a'})")

plt.figure(figsize=(9, 4))
# Use bins for a clearer plot
sns.histplot(data=data_surv, x='Age', bins=20, kde=False, color='#4c72b0')
plt.title('Age distribution (binned)')
plt.tight_layout()
plt.show()

# =============================
# #4 Gender: highest number of passengers belong to which Gender?
# =============================
gender_counts = data_surv['Gender'].value_counts(dropna=False)
best_gender_count = gender_counts.index[0]

print("\n#4 Gender with the highest passenger count:")
print(gender_counts)
print(f"=> {best_gender_count} has the most passengers (count={gender_counts.iloc[0]})")

plt.figure(figsize=(6, 4))
sns.countplot(data=data_surv, x='Gender', order=gender_counts.index, palette='Set2')
plt.title('Passenger count by Gender')
plt.tight_layout()
plt.show()

# =============================
# #5 SibSp correlated/associated with Survived?
# =============================
if data_surv['SibSp'].notna().any():
    sib_corr = data_surv['SibSp'].corr(data_surv['Survived'])
    print("\n#5 Correlation: SibSp vs Survived")
    print(f"Pearson correlation = {sib_corr:.4f}")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=data_surv, x='Survived', y='SibSp', palette='Blues')
    plt.title('SibSp by Survived (boxplot)')
    plt.tight_layout()
    plt.show()

# =============================
# #6 Parch correlated/associated with Survived?
# =============================
if data_surv['Parch'].notna().any():
    parch_corr = data_surv['Parch'].corr(data_surv['Survived'])
    print("\n#6 Correlation: Parch vs Survived")
    print(f"Pearson correlation = {parch_corr:.4f}")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=data_surv, x='Survived', y='Parch', palette='Greens')
    plt.title('Parch by Survived (boxplot)')
    plt.tight_layout()
    plt.show()

# =============================
# #7 Fare normal distribution/spread?
# =============================
if data_surv['Fare'].notna().any():
    fare_skew = data_surv['Fare'].skew()
    fare_kurt = data_surv['Fare'].kurt()

    print("\n#7 Fare distribution / normality cues")
    print(f"Skewness = {fare_skew:.4f} | Kurtosis = {fare_kurt:.4f}")

    plt.figure(figsize=(9, 4))
    sns.histplot(data=data_surv, x='Fare', bins=30, kde=True, color='#dd8452')
    plt.title('Fare distribution (hist + KDE)')
    plt.tight_layout()
    plt.show()

    # Q-Q plot (normality check)
    import scipy.stats as stats
    plt.figure(figsize=(6, 6))
    stats.probplot(data_surv['Fare'].dropna(), dist='norm', plot=plt)
    plt.title('Fare Q-Q plot vs Normal')
    plt.tight_layout()
    plt.show()

# =============================
# #8 Age group of majority people belonging to PClass=1
# =============================
if 'Pclass' in data_surv.columns:
    p1 = data_surv[data_surv['Pclass'] == 1].copy()
    p1_age_group_counts = p1['AgeGroup'].value_counts(dropna=True).sort_values(ascending=False)
    majority_age_group = p1_age_group_counts.index[0] if len(p1_age_group_counts) else None

    print("\n#8 Majority AgeGroup within Pclass=1:")
    print(p1_age_group_counts)
    print(f"=> {majority_age_group} is the majority age group (count={p1_age_group_counts.iloc[0] if len(p1_age_group_counts) else 'n/a'})")

    plt.figure(figsize=(8, 4))
    sns.countplot(data=p1, x='AgeGroup', order=p1_age_group_counts.index, palette='rocket')
    plt.title('AgeGroup distribution for Pclass=1')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.show()

# =============================
# #9 Correlation of all features with Survived
# =============================
print("\n#9 Correlation of features with Survived (numeric features):")

numeric_cols = data_surv.select_dtypes(include=[np.number]).columns.tolist()
# Ensure Survived exists
if 'Survived' in numeric_cols:
    numeric_cols = [c for c in numeric_cols if c != 'Survived'] + ['Survived']

corr = data_surv[numeric_cols].corr(numeric_only=True)
if 'Survived' in corr.columns:
    corr_with_survived = corr['Survived'].drop('Survived').sort_values(ascending=False)
    print(corr_with_survived)

    plt.figure(figsize=(8, 4))
    sns.barplot(x=corr_with_survived.index.astype(str), y=corr_with_survived.values, palette='coolwarm')
    plt.title('Correlation with Survived')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
else:
    print("Survived correlation unavailable (check dataset columns).")

