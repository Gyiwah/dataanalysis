import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Step e: Import the data and clean the data if possible
print("Step e: Importing and cleaning data")

# Load the cleaned and maximized CSV file
try:
    df = pd.read_csv('analysis_ready_survey.csv', sep=',', engine='python')
    print("[OK] Successfully loaded cleaned CSV file")
except FileNotFoundError:
    print("Warning: Cleaned CSV not found, falling back to original file...")
    try:
        df = pd.read_csv('analysis_ready_survey.csv', sep=',', engine='python', on_bad_lines='skip')
    except Exception as e:
        print(f"Error: {e}")
        raise

print(f"Initial loaded rows: {len(df):,}")

# Clean column names
df.columns = df.columns.str.strip()

print("Data shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# Additional dataset overview
print("\nDataset Info:")
print(df.info())
print("\nDescriptive Statistics for Numerical Columns:")
print(df.describe())
print("\nDescriptive Statistics for Categorical Columns:")
print(df.describe(include=['object']))

# Check for missing values
print("\nMissing values per column BEFORE cleaning:")
print(df.isnull().sum())

# Find and clean the target column
target_col = 'Aware_of_Danger_Associated_With_Internet_Usage'
if target_col not in df.columns:
    # Find similar columns
    possible_cols = [col for col in df.columns if 'dangers' in col.lower() or 'aware' in col.lower()]
    if possible_cols:
        target_col = possible_cols[0]
        print(f"Using target column: {target_col}")
    else:
        print("Target column not found, using first Yes/No column")
        yes_no_cols = [col for col in df.columns if df[col].astype(str).str.upper().isin(['YES', 'NO']).any()]
        target_col = yes_no_cols[0] if yes_no_cols else df.columns[7]  # Use 8th column as default (index 7)

print(f"Target column: {target_col}")

# Clean and normalize target variable - handle mixed responses
print("\nCleaning target variable...")
print(f"Unique values in target before cleaning: {df[target_col].unique()[:20]}")

# Function to clean target values - more flexible approach
def clean_target_value(val):
    if pd.isna(val):
        return np.nan
    # Convert to string, remove quotes, special characters, and whitespace
    cleaned = str(val).strip().strip('\'"').replace('"', '').replace("'", '').upper()
    # Handle common variations
    if 'YES' in cleaned or 'Y' == cleaned:
        return 'Yes'
    elif 'NO' in cleaned or 'N' == cleaned:
        return 'No'
    # For mixed responses, check if it indicates awareness of dangers
    elif any(word in cleaned for word in ['HACKING', 'PHISHING', 'FRAUD', 'IDENTITY', 'MISUSE', 'CYBER', 'VIRUS', 'MALWARE']):
        return 'Yes'  # If they mention specific dangers, they are aware
    elif any(word in cleaned for word in ['NOTHING', 'NONE', 'DONT KNOW', 'NO IDEA']):
        return 'No'  # If they say they don't know dangers
    else:
        return np.nan  # Keep as NaN for unclear responses

# Apply cleaning
df[target_col] = df[target_col].apply(clean_target_value)
print(f"Unique values in target after cleaning: {df[target_col].unique()}")

# Keep only rows with valid Yes/No values
initial_rows = len(df)
df = df[df[target_col].isin(['Yes', 'No'])].copy()
rows_with_valid_target = len(df)
print(f"Rows with valid target values: {rows_with_valid_target} (kept {rows_with_valid_target}/{initial_rows} rows)")

# Fill missing values in ALL columns before feature selection
print("\nFilling missing values...")
for col in df.columns:
    if col == target_col:
        continue
    if df[col].dtype == 'object' or str(df[col].dtype) == 'string':  # Categorical column
        # Fill with most common value
        most_common = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
        df[col] = df[col].fillna(most_common)
        # Also clean string values - strip whitespace and quotes
        df[col] = df[col].astype(str).str.strip().str.strip('\'"')
    else:  # Numerical column
        # Fill with median only if numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            # For other types, fill with mode
            most_common = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
            df[col] = df[col].fillna(most_common)

print("Missing values AFTER filling:")
print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().sum() > 0 else "No missing values!")

# Clean and standardize Age range
if 'Age_Range' in df.columns:
    df['Age_Range'] = df['Age_Range'].astype(str).str.strip()
    # Standardize common variations
    age_mapping = {
        '18-20': '18-20', '18 - 20': '18-20',
        '21-25': '21-25', '21 - 25': '21-25',
        '26-30': '26-30', '26 - 30': '26-30',
        '31-35': '31-35', '31 - 35': '31-35',
        '36+': '36+', '36 +': '36+', 'Above 35': '36+',
        'Under 18': 'Under 18', '<18': 'Under 18'
    }
    df['Age_Range'] = df['Age_Range'].replace(age_mapping)
    # Fill missing with most common
    if df['Age_Range'].str.contains(r'^\s*$').any():
        most_common_age = df['Age_Range'][df['Age_Range'].str.strip() != ''].mode()[0] if len(df['Age_Range'][df['Age_Range'].str.strip() != ''].mode()) > 0 else '21-25'
        df['Age_Range'] = df['Age_Range'].replace('', most_common_age).replace(r'^\s*$', most_common_age, regex=True)

# Encode categorical variables
le = LabelEncoder()
categorical_cols = ['Sex', 'Age_Range', 'Programme']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])

# For the target - encode as binary
df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
print(f"\nFinal dataset shape: {df.shape}")
print(f"Final class distribution: {df[target_col].value_counts().to_dict()}")

# Feature Engineering: Include Likert scale responses and other features
print("\nFeature Engineering:")

# Basic demographic features
features = []
if 'Sex' in df.columns:
    features.append('Sex')
if 'Age range' in df.columns:
    features.append('Age range')
if 'Level' in df.columns:
    features.append('Level')
if 'Programme of study' in df.columns:
    features.append('Programme of study')

# Device and usage features
if '1. What device do you use to access the internet?' in df.columns:
    features.append('1. What device do you use to access the internet?')
if '3. On average' in df.columns and 'how long do you use the internet daily?' in df.columns:
    df['internet_usage_time'] = df['3. On average'].astype(str) + ' ' + df['how long do you use the internet daily?'].astype(str)
    features.append('internet_usage_time')

# Likert scale features: Responsible use of the Internet (1-19)
responsible_cols = [col for col in df.columns if col.startswith('Responsible use of the Internet_')]
features.extend(responsible_cols)

# Attitude towards Digital Safety (1-9)
attitude_cols = [col for col in df.columns if col.startswith('Attitude towards Digital Safety_')]
features.extend(attitude_cols)

# Knowledge acquisition (1-8)
knowledge_cols = [col for col in df.columns if col.startswith("Students' knowledge acquisition_")]
features.extend(knowledge_cols)

print(f"Total features selected: {len(features)}")
print("Feature categories:")
print(f"- Demographics: {len([f for f in features if f in ['Sex', 'Age range', 'Level', 'Programme of study']])}")
print(f"- Usage: {len([f for f in features if 'device' in f.lower() or 'usage' in f.lower()])}")
print(f"- Responsible use: {len(responsible_cols)}")
print(f"- Attitude: {len(attitude_cols)}")
print(f"- Knowledge: {len(knowledge_cols)}")

# Encode Likert scale responses (ordinal encoding)
likert_mapping = {
    'Never': 1, 'Rarely': 2, 'Sometimes': 3, 'Frequently': 4, 'Always': 5,
    'Strongly Disagree': 1, 'Disagree': 2, 'Do not Know': 3, 'Agree': 4, 'Strongly Agree': 5,
    'TRUE': 1, 'FALSE': 0
}

print("\nEncoding Likert scale columns...")
for col in responsible_cols + attitude_cols + knowledge_cols:
    if col in df.columns:
        # Clean values first - strip whitespace and quotes
        df[col] = df[col].astype(str).str.strip().str.strip('\'"')
        # Map values
        df[col] = df[col].map(likert_mapping)
        # Fill any unmapped values with median (default: 3 = middle value)
        df[col] = df[col].fillna(3)
        # Ensure numeric type
        df[col] = df[col].astype(int)

# Ensure we only use features that exist in dataframe
features = [f for f in features if f in df.columns]

print(f"\nFeatures available for modeling: {len(features)}")

# Extract features and target
X = df[features].copy()
y = df[target_col].copy()

print(f"Before encoding - X shape: {X.shape}, y shape: {y.shape}")

# Handle categorical features in X - encode and handle missing
X = X.fillna(X.mode().iloc[0]) if len(X.mode()) > 0 else X.fillna(X.mean())
X = pd.get_dummies(X, drop_first=True)

print(f"After encoding - X shape: {X.shape}")

# Class Balancing Check
print(f"\nClass distribution: {y.value_counts()}")
if len(y.value_counts()) > 1:
    class_ratio = y.value_counts().iloc[0] / y.value_counts().iloc[1]
    print(f"Class ratio: {class_ratio:.2f}")
else:
    print("Warning: Only one class present in target variable!")
    class_ratio = 1.0

# Apply SMOTE if classes are imbalanced (ratio > 1.5 or < 0.67)
if class_ratio > 1.5 or class_ratio < 0.67:
    print("Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    X, y = smote.fit_resample(X, y)
    print(f"After SMOTE - X shape: {X.shape}, y distribution: {y.value_counts()}")
else:
    print("Classes are relatively balanced. Skipping SMOTE.")
    print(f"Class ratio is {class_ratio:.2f}, within acceptable range.")

# Dimensionality Reduction with PCA
print(f"\nBefore PCA - X shape: {X.shape}")
pca = PCA(n_components=0.95, random_state=42)  # Keep 95% variance
X_pca = pca.fit_transform(X)
print(f"After PCA - X shape: {X_pca.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_[:5]}")

# Use PCA features for modeling
X_final = X_pca

# Step f: Cross-Validation Setup
print("\nStep f: Cross-Validation Setup")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # Reduced to 3 folds for speed

# Step g: Multiple ML Algorithms with Hyperparameter Tuning
print("\nStep g: Training and Tuning Multiple Models")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Neural Network': MLPClassifier(random_state=42, max_iter=1000)
}

param_grids = {
    'Logistic Regression': {'C': [0.1, 1, 10]},
    'Random Forest': {'n_estimators': [100, 200], 'max_depth': [10, None]},
    'SVM': {'C': [1, 10], 'kernel': ['rbf']},
    'Gradient Boosting': {'n_estimators': [100], 'learning_rate': [0.1], 'max_depth': [3, 5]},
    'Neural Network': {'hidden_layer_sizes': [(50,), (100,)], 'alpha': [0.001]}
}

best_models = {}
cv_results = {}

for name, model in models.items():
    print(f"\nTuning {name}...")
    
    # Use RandomizedSearchCV for SVM and Neural Network to speed up
    if name in ['SVM', 'Neural Network']:
        search = RandomizedSearchCV(model, param_grids[name], cv=cv, scoring='f1', n_jobs=1, n_iter=8, random_state=42)
    else:
        search = GridSearchCV(model, param_grids[name], cv=cv, scoring='f1', n_jobs=1)
    
    search.fit(X_final, y)

    best_models[name] = search.best_estimator_
    cv_results[name] = {
        'best_params': search.best_params_,
        'best_score': search.best_score_,
        'cv_scores': cross_val_score(best_models[name], X_final, y, cv=cv, scoring='f1')
    }

    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV F1-score: {search.best_score_:.4f}")
    print(f"CV scores: {cv_results[name]['cv_scores']}")

# Step h: Final Evaluation on Test Set
print("\nStep h: Final Model Evaluation")
X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42, stratify=y)

final_results = {}

for name, model in best_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    final_results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'predictions': y_pred[:10]  # First 10 predictions
    }

# Step i: Compare Model Performance
print("\nStep i: Model Performance Comparison")

results_df = pd.DataFrame({
    'Model': list(final_results.keys()),
    'CV F1-Score': [cv_results[name]['best_score'] for name in final_results.keys()],
    'Test Accuracy': [final_results[name]['accuracy'] for name in final_results.keys()],
    'Test Precision': [final_results[name]['precision'] for name in final_results.keys()],
    'Test Recall': [final_results[name]['recall'] for name in final_results.keys()],
    'Test F1-Score': [final_results[name]['f1'] for name in final_results.keys()]
})

print(results_df.round(4))

# Best model analysis
best_model_name = results_df.loc[results_df['Test F1-Score'].idxmax(), 'Model']
best_model = best_models[best_model_name]

print(f"\nBest performing model: {best_model_name}")
print(f"Best parameters: {cv_results[best_model_name]['best_params']}")

# Detailed evaluation of best model
y_pred_best = best_model.predict(X_test)
print(f"\nDetailed evaluation of {best_model_name}:")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_best))
print("\nClassification Report:\n", classification_report(y_test, y_pred_best))

# Feature importance for tree-based models
if hasattr(best_model, 'feature_importances_'):
    # For PCA, we can't directly interpret feature importance
    print(f"\n{best_model_name} feature importances (PCA components):")
    importances = best_model.feature_importances_
    for i, imp in enumerate(importances[:10]):  # Top 10
        print(f"PC{i+1}: {imp:.4f}")
