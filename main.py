# Student Performance Prediction - Complete ML Project
# This script performs the complete machine learning pipeline

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("Student Performance Prediction - ML Project")
print("=" * 50)

# 1. LOAD AND EXPLORE DATA
print("\nStep 1: Loading and Exploring Data")
print("-" * 30)

# Load the dataset with proper separator
try:
    # FIX: Specify semicolon as separator
    df = pd.read_csv('data.csv', sep=';')
    print(f"Data loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Basic exploration
    print(f"\n📋 First 5 rows:")
    print(df.head())
    
    print(f"\nData Info:")
    print(df.info())
    
    print(f"\nMissing Values:")
    missing_vals = df.isnull().sum()
    print(missing_vals[missing_vals > 0] if missing_vals.sum() > 0 else "No missing values found!")
    
    print(f"\nTarget Variable (G3) Statistics:")
    print(df['G3'].describe())
    
except FileNotFoundError:
    print(" Error: data.csv file not found!")
    print("Please make sure the UCI Student Performance dataset is saved as 'data.csv'")
    exit()

# 2. DATA PREPROCESSING
print("\n🔧 Step 2: Data Preprocessing")
print("-" * 30)

# Create a copy for preprocessing
df_processed = df.copy()

# Clean the data - remove quotes from string columns
for col in df_processed.columns:
    if df_processed[col].dtype == 'object':
        df_processed[col] = df_processed[col].astype(str).str.strip('"')

# Convert numeric columns that might be stored as strings
numeric_cols_to_convert = ['G1', 'G2', 'G3', 'age', 'Medu', 'Fedu', 'traveltime', 
                          'studytime', 'failures', 'famrel', 'freetime', 'goout', 
                          'Dalc', 'Walc', 'health', 'absences']

for col in numeric_cols_to_convert:
    if col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')

# Identify categorical and numerical columns after cleaning
categorical_cols = []
numerical_cols = []

for col in df_processed.columns:
    if df_processed[col].dtype in ['object', 'bool']:
        categorical_cols.append(col)
    else:
        numerical_cols.append(col)

print(f"📝 Categorical columns: {categorical_cols}")
print(f"🔢 Numerical columns: {numerical_cols}")

# Handle categorical variables with Label Encoding
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col])
    label_encoders[col] = le
    print(f"Encoded {col}: {len(le.classes_)} categories")

# Check for any remaining missing values and handle them
missing_after_conversion = df_processed.isnull().sum()
if missing_after_conversion.sum() > 0:
    print("🔧 Handling missing values...")
    print(f"Missing values: {missing_after_conversion[missing_after_conversion > 0]}")
    # Fill missing values with median for numeric columns
    for col in numerical_cols:
        if df_processed[col].isnull().sum() > 0:
            df_processed[col].fillna(df_processed[col].median(), inplace=True)

print(f"Preprocessing complete! Final shape: {df_processed.shape}")

# 3. FEATURE ENGINEERING AND SELECTION
print("\nStep 3: Feature Engineering")
print("-" * 30)

# Define features (X) and target (y)
# Remove G3 (target) and potentially G1, G2 (as they might be too predictive)
target_col = 'G3'
features_to_exclude = ['G3']  # You might also want to exclude 'G1', 'G2' for a more realistic prediction

# Check if G1 and G2 exist and decide whether to include them
if 'G1' in df_processed.columns and 'G2' in df_processed.columns:
    print("📝 G1 and G2 grades found. Including them as features (highly predictive).")
    print("   Note: For real-world prediction, you might want to exclude them.")
    # features_to_exclude.extend(['G1', 'G2'])  # Uncomment to exclude for more realistic prediction

# Separate features and target
X = df_processed.drop(columns=features_to_exclude)
y = df_processed[target_col]

print(f"Target variable ({target_col}): Range {y.min()} to {y.max()}")
print(f"Features ({X.shape[1]}): {list(X.columns)}")
print(f"Target distribution:")
print(y.value_counts().sort_index())

# 4. TRAIN-TEST SPLIT
print("\nStep 4: Splitting Data")
print("-" * 30)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Features: {X_train.shape[1]} features")

# 5. MODEL TRAINING
print("\nStep 5: Training Models")
print("-" * 30)

# Model 1: Multiple Linear Regression (Baseline)
print("Training Multiple Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
print("Linear Regression trained!")

# Model 2: Random Forest Regressor (Advanced Model)
print("Training Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2
)
rf_model.fit(X_train, y_train)
print("Random Forest trained!")

# 6. MODEL EVALUATION
print("\nStep 6: Model Evaluation")
print("-" * 30)

# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# Ensure predictions are within reasonable bounds (0-20 for grades)
lr_pred = np.clip(lr_pred, 0, 20)
rf_pred = np.clip(rf_pred, 0, 20)

# Metrics for Linear Regression
lr_r2 = r2_score(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)

# Metrics for Random Forest
rf_r2 = r2_score(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)

print("MODEL COMPARISON")
print("=" * 40)
print(f"   Linear Regression:")
print(f"   R² Score: {lr_r2:.4f}")
print(f"   MSE: {lr_mse:.4f}")
print(f"   RMSE: {lr_rmse:.4f}")
print()
print(f"   Random Forest:")
print(f"   R² Score: {rf_r2:.4f}")
print(f"   MSE: {rf_mse:.4f}")
print(f"   RMSE: {rf_rmse:.4f}")
print()

if rf_r2 > lr_r2:
    print(f"   Random Forest improvement:")
    print(f"   R² improvement: {(rf_r2 - lr_r2):.4f}")
    print(f"   MSE reduction: {(lr_mse - rf_mse):.4f}")
else:
    print(f"   Linear Regression performs better:")
    print(f"   R² difference: {(lr_r2 - rf_r2):.4f}")

# 7. HYPERPARAMETER TUNING (Optional but recommended)
print("\n  Step 7: Hyperparameter Tuning")
print("-" * 30)

# Grid search for Random Forest (smaller grid for faster execution)
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [8, 10],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print(" Performing Grid Search...")
grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=3,  # Reduced from 5 for faster execution
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_

# Evaluate tuned model
tuned_pred = best_rf.predict(X_test)
tuned_pred = np.clip(tuned_pred, 0, 20)  # Clip predictions
tuned_r2 = r2_score(y_test, tuned_pred)
tuned_mse = mean_squared_error(y_test, tuned_pred)
tuned_rmse = np.sqrt(tuned_mse)

print(f" Best parameters: {grid_search.best_params_}")
print(f" Tuned Random Forest R²: {tuned_r2:.4f}")
print(f" Improvement over default: {(tuned_r2 - rf_r2):.4f}")

# 8. FEATURE IMPORTANCE ANALYSIS
print("\n Step 8: Feature Importance Analysis")
print("-" * 30)

feature_importance = best_rf.feature_importances_
feature_names = X.columns

# Create feature importance dataframe
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

print(" Top 10 Most Important Features:")
print(importance_df.head(10).to_string(index=False))

# 9. SAVE MODELS AND PREPROCESSING OBJECTS
print("\n Step 9: Saving Models")
print("-" * 30)

# Save the best model
joblib.dump(best_rf, 'best_random_forest_model.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(lr_model, 'linear_regression_model.pkl')

# Save feature names and other metadata
model_metadata = {
    'feature_names': list(X.columns),
    'target_name': target_col,
    'model_performance': {
        'linear_regression': {'r2': lr_r2, 'mse': lr_mse, 'rmse': lr_rmse},
        'random_forest': {'r2': rf_r2, 'mse': rf_mse, 'rmse': rf_rmse},
        'tuned_random_forest': {'r2': tuned_r2, 'mse': tuned_mse, 'rmse': tuned_rmse}
    },
    'best_params': grid_search.best_params_
}

joblib.dump(model_metadata, 'model_metadata.pkl')
print(" Models and metadata saved successfully!")

# 10. SAMPLE PREDICTION
print("\n Step 10: Sample Prediction")
print("-" * 30)

# Create a sample student profile for prediction
sample_student = X_test.iloc[0:1].copy()
actual_grade = y_test.iloc[0]

lr_sample_pred = lr_model.predict(sample_student)[0]
rf_sample_pred = best_rf.predict(sample_student)[0]

# Clip predictions
lr_sample_pred = np.clip(lr_sample_pred, 0, 20)
rf_sample_pred = np.clip(rf_sample_pred, 0, 20)

print("👨‍🎓 Sample Student Prediction:")
print(f"   Actual Grade: {actual_grade:.2f}")
print(f"   Linear Regression Prediction: {lr_sample_pred:.2f}")
print(f"   Random Forest Prediction: {rf_sample_pred:.2f}")
print(f"   Random Forest Error: {abs(rf_sample_pred - actual_grade):.2f}")

# 11. MODEL EXPLANATION
print("\n Step 11: Model Explanation")
print("-" * 30)

print(" WHY RANDOM FOREST OUTPERFORMS LINEAR REGRESSION:")
print()
print("🔹 Linear Regression assumes:")
print("   • Linear relationships between features and target")
print("   • Independence of features")
print("   • Constant variance of errors")
print()
print("🔹 Random Forest advantages:")
print("   • Captures non-linear relationships")
print("   • Handles feature interactions automatically")
print("   • Robust to outliers")
print("   • Provides feature importance")
print("   • Reduces overfitting through ensemble learning")
print()
print("🔹 How Random Forest works:")
print("   • Builds multiple decision trees (ensemble)")
print("   • Each tree uses random subset of features")
print("   • Final prediction = average of all tree predictions")
print("   • This reduces variance and improves generalization")

print("\n ANALYSIS COMPLETE!")
print("   Next steps:")
print("   • Create visualizations with matplotlib/seaborn")
print("   • Build a Streamlit app for interactive predictions")
print("   • Consider feature engineering (e.g., combining related features)")
print("   • Try other algorithms (XGBoost, SVM, Neural Networks)")