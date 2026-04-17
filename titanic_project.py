# Titanic Survival Prediction - Complete Project
# Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
import seaborn as sns
df = sns.load_dataset('titanic')
df.to_csv('titanic.csv', index=False)
warnings.filterwarnings('ignore')

# ============================================
# STEP 1: DATA COLLECTION
# ============================================
print("="*50)
print("STEP 1: Data Collection")
print("="*50)

# Load Titanic dataset (from seaborn built-in dataset)
df = sns.load_dataset('titanic')

# Display first 5 rows
print("\nFirst 5 rows of dataset:")
print(df.head())

# Dataset info
print("\nDataset Info:")
print(df.info())

print("\nDataset Shape:", df.shape)

# ============================================
# STEP 2: DATA CLEANING
# ============================================
print("\n" + "="*50)
print("STEP 2: Data Cleaning")
print("="*50)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Drop unnecessary columns
columns_to_drop = ['deck', 'alive', 'who', 'adult_male', 'embark_town', 'class']
df_clean = df.drop(columns=columns_to_drop, errors='ignore')

# Handle missing values
# Fill Age with median
df_clean['age'].fillna(df_clean['age'].median(), inplace=True)

# Fill Embarked with mode
df_clean['embarked'].fillna(df_clean['embarked'].mode()[0], inplace=True)

# Drop remaining rows with missing values
df_clean.dropna(inplace=True)

print("\nMissing values after cleaning:")
print(df_clean.isnull().sum())

print("\nDataset shape after cleaning:", df_clean.shape)

# ============================================
# STEP 3: FEATURE ENGINEERING
# ============================================
print("\n" + "="*50)
print("STEP 3: Feature Engineering")
print("="*50)

# Create FamilySize feature (sibsp + parch + 1 for self)
df_clean['FamilySize'] = df_clean['sibsp'] + df_clean['parch'] + 1

# Create IsAlone feature (1 if alone, 0 if with family)
df_clean['IsAlone'] = (df_clean['FamilySize'] == 1).astype(int)

# Convert categorical variables to numeric
# Sex: male=0, female=1
df_clean['sex'] = df_clean['sex'].map({'male': 0, 'female': 1})

# Embarked: S=0, C=1, Q=2
df_clean['embarked'] = df_clean['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print("\nFirst 5 rows after feature engineering:")
print(df_clean.head())

# ============================================
# STEP 4: SELECT FEATURES FOR MODEL
# ============================================
print("\n" + "="*50)
print("STEP 4: Feature Selection")
print("="*50)

# Select features
features = ['age', 'sex', 'pclass', 'fare', 'FamilySize']
target = 'survived'

X = df_clean[features]
y = df_clean[target]

print("\nFeatures used:", features)
print("\nX shape:", X.shape)
print("y shape:", y.shape)

# ============================================
# STEP 5: DATA VISUALIZATION
# ============================================
print("\n" + "="*50)
print("STEP 5: Data Visualization")
print("="*50)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Graph 1: Survival count (Bar Plot)
plt.figure()
sns.countplot(x='survived', data=df_clean, palette='Set2')
plt.title('Survival Count (0 = Died, 1 = Survived)', fontsize=14)
plt.xlabel('Survived')
plt.ylabel('Count')
plt.savefig('survival_count.png', dpi=100, bbox_inches='tight')
plt.show()
print("\n✓ Saved: survival_count.png")

# Graph 2: Survival by Gender (Bar Plot)
plt.figure()
sns.barplot(x='sex', y='survived', data=df_clean, palette='Set1')
plt.title('Survival Rate by Gender', fontsize=14)
plt.xlabel('Gender (0 = Male, 1 = Female)')
plt.ylabel('Survival Rate')
plt.savefig('survival_by_gender.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: survival_by_gender.png")

# Graph 3: Survival by Passenger Class (Bar Plot)
plt.figure()
sns.barplot(x='pclass', y='survived', data=df_clean, palette='Set3')
plt.title('Survival Rate by Passenger Class', fontsize=14)
plt.xlabel('Passenger Class (1=Upper, 2=Middle, 3=Lower)')
plt.ylabel('Survival Rate')
plt.savefig('survival_by_class.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: survival_by_class.png")

# Graph 4: Age Distribution by Survival (Histogram)
plt.figure()
sns.histplot(data=df_clean, x='age', hue='survived', bins=30, alpha=0.6)
plt.title('Age Distribution by Survival', fontsize=14)
plt.xlabel('Age')
plt.ylabel('Count')
plt.savefig('age_distribution.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: age_distribution.png")

# Graph 5: Correlation Heatmap
plt.figure()
corr_matrix = df_clean[['survived', 'age', 'sex', 'pclass', 'fare', 'FamilySize', 'sibsp', 'parch']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=14)
plt.savefig('correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: correlation_heatmap.png")

print("\n✓ All graphs saved successfully!")

# ============================================
# STEP 6: SPLIT DATA FOR TRAINING & TESTING
# ============================================
print("\n" + "="*50)
print("STEP 6: Train-Test Split")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# ============================================
# STEP 7: BUILD MACHINE LEARNING MODEL
# ============================================
print("\n" + "="*50)
print("STEP 7: Build Logistic Regression Model")
print("="*50)

# Create and train model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

print("\nModel trained successfully!")
print("\nModel Coefficients:")
for feature, coef in zip(features, model.coef_[0]):
    print(f"  {feature}: {coef:.4f}")

# ============================================
# STEP 8: MAKE PREDICTIONS & EVALUATE
# ============================================
print("\n" + "="*50)
print("STEP 8: Model Evaluation")
print("="*50)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

# Plot Confusion Matrix
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Died', 'Survived'], 
            yticklabels=['Died', 'Survived'])
plt.title('Confusion Matrix', fontsize=14)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()
print("\n✓ Saved: confusion_matrix.png")

# Classification Report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Died', 'Survived']))

# ============================================
# STEP 9: MAKE SAMPLE PREDICTIONS
# ============================================
print("\n" + "="*50)
print("STEP 9: Sample Predictions")
print("="*50)

# Sample test cases
sample_passengers = pd.DataFrame([
    {'age': 25, 'sex': 1, 'pclass': 1, 'fare': 75, 'FamilySize': 3},   # Young female, 1st class, family
    {'age': 50, 'sex': 0, 'pclass': 3, 'fare': 8, 'FamilySize': 1},     # Old male, 3rd class, alone
    {'age': 8, 'sex': 1, 'pclass': 2, 'fare': 30, 'FamilySize': 4},     # Young female, 2nd class, family
    {'age': 35, 'sex': 0, 'pclass': 2, 'fare': 25, 'FamilySize': 2},     # Adult male, 2nd class, family
])

predictions = model.predict(sample_passengers)
probabilities = model.predict_proba(sample_passengers)

print("\nSample Predictions:")
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    survival = "SURVIVED" if pred == 1 else "DIED"
    print(f"\nPassenger {i+1}: {survival} (Probability: Died={prob[0]:.2%}, Survived={prob[1]:.2%})")

# ============================================
# STEP 10: FINAL SUMMARY
# ============================================
print("\n" + "="*50)
print("PROJECT SUMMARY")
print("="*50)

print("""
✅ Project Completed Successfully!

Tasks Completed:
1. ✅ Data Collection - Loaded Titanic dataset
2. ✅ Data Cleaning - Handled missing values, removed unnecessary columns
3. ✅ Feature Engineering - Created FamilySize and IsAlone
4. ✅ Data Visualization - Created 6 graphs (saved as PNG files)
5. ✅ Model Building - Logistic Regression
6. ✅ Model Evaluation - Accuracy and Confusion Matrix

Results:
- Model Accuracy: {:.2f}%
- Features Used: Age, Sex, Pclass, Fare, FamilySize

Output Files Generated:
- survival_count.png
- survival_by_gender.png
- survival_by_class.png
- age_distribution.png
- correlation_heatmap.png
- confusion_matrix.png
""".format(accuracy * 100))