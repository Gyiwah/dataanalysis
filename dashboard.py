import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from io import BytesIO, StringIO
from datetime import datetime
from scipy import stats
import textwrap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Internet Safety Awareness Dashboard",
    page_icon="🛡️",  # Icon will be shown in browser tab
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
    :root {
        --primary: var(--primary-color, #0066cc);
        --primary-dark: var(--primary-color, #004499);
        --secondary: var(--secondary-color, #00cc99);
        --success: var(--success-color, #28a745);
        --warning: var(--warning-color, #ffc107);
        --danger: var(--error-color, #dc3545);
        --light: var(--background-color, #f8f9fa);
        --dark: var(--text-color, #1a1a1a);

        /* Theme tokens (use Streamlit's theme) */
        --bg-0: var(--background-color, #f5f7fa);
        --bg-1: var(--secondary-background-color, #c3cfe2);
        --surface: var(--secondary-background-color, #ffffff);
        --surface-2: var(--background-color, #f8fafc);
        --text: var(--text-color, #1a1a1a);
        --muted: var(--text-color, #555);
        --border: color-mix(in srgb, var(--text-color), transparent 90%);
        --shadow: rgba(0,0,0,0.08);
    }
    
    /* Avoid global CSS resets; they can break Streamlit layout/widgets */
    
    /* Main Container (Streamlit app background) */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, var(--bg-0) 0%, var(--bg-1) 100%);
        min-height: 100vh;
    }

    /* Keep content readable over gradient */
    [data-testid="stAppViewContainer"] .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    
    /* Header Styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Cards */
    .metric-card {
        background: var(--surface);
        padding: 1.5rem;
        border-radius: 1rem;
        border-left: 0.4rem solid var(--primary);
        box-shadow: 0 4px 15px rgba(0, 102, 204, 0.1);
        transition: all 0.3s ease;
        margin: 0.5rem 0;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(0, 102, 204, 0.2);
    }
    
    /* Section Headers */
    h2 {
        color: var(--primary-dark);
        padding: 1rem 0;
        border-bottom: 2px solid var(--secondary);
        margin-bottom: 1.5rem;
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    h3 {
        color: var(--primary);
        margin: 1.5rem 0 1rem 0;
        font-size: 1.3rem;
        font-weight: 600;
    }
    
    /* Success Metric */
    .success-metric {
        color: var(--success);
        font-weight: bold;
        font-size: 1.1rem;
    }
    
    /* Warning Metric */
    .warning-metric {
        color: var(--warning);
        font-weight: bold;
        font-size: 1.1rem;
    }
    
    /* Icon styling */
    i {
        margin-right: 0.5rem;
        color: var(--primary);
    }
    
    /* Sidebar */
    section[data-testid="sidebar"] {
        background: linear-gradient(180deg, var(--surface-2) 0%, rgba(0, 102, 204, 0.06) 100%);
        border-right: 3px solid var(--primary);
    }
    
    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, var(--secondary-background-color) 0%, var(--background-color) 100%);
        border-left: 4px solid var(--primary);
        padding: 1.5rem;
        border-radius: 0.8rem;
        margin: 1rem 0;
    }
    
    /* Dataframe Styling */
    .dataframe {
        border-collapse: collapse !important;
        font-size: 0.95rem;
    }
    
    .dataframe thead th {
        background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
        color: white;
        padding: 1rem !important;
        font-weight: 600;
    }
    
    .dataframe tbody td {
        padding: 0.8rem !important;
        border-bottom: 1px solid #e0e0e0;
    }
    
    .dataframe tbody tr:hover {
        background-color: #f5f5f5 !important;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--secondary), transparent);
        margin: 2rem 0;
    }
    
    /* Buttons (scope to Streamlit buttons only) */
    .stButton > button,
    .stDownloadButton > button,
    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
        color: white;
        border: none;
        padding: 0.8rem 1.5rem;
        border-radius: 0.5rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 10px rgba(0, 102, 204, 0.2);
    }
    
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(0, 102, 204, 0.3);
    }
    
    /* Input Fields */
    input, select, textarea {
        border: 2px solid #e0e0e0 !important;
        border-radius: 0.5rem !important;
        padding: 0.8rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease;
    }
    
    input:focus, select:focus, textarea:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 10px rgba(0, 102, 204, 0.2) !important;
    }
    
    /* Metrics Display */
    [data-testid="metric-container"] {
        background: var(--surface);
        border-radius: 1rem;
        box-shadow: 0 4px 15px var(--shadow);
        padding: 1.5rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="metric-container"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(0, 102, 204, 0.15);
    }
    
    /* Spinner */
    .stSpinner {
        color: var(--primary);
    }
    
    /* Success Box */
    [data-testid="message-success"] {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 4px solid var(--success);
        border-radius: 0.8rem;
        padding: 1rem;
    }
    
    /* Error Box */
    [data-testid="message-error"] {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 4px solid var(--danger);
        border-radius: 0.8rem;
        padding: 1rem;
    }
    
    /* Warning Box */
    [data-testid="message-warning"] {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-left: 4px solid var(--warning);
        border-radius: 0.8rem;
        padding: 1rem;
    }
    
    /* Info Box */
    [data-testid="message-info"] {
        background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
        border-left: 4px solid #0c5460;
        border-radius: 0.8rem;
        padding: 1rem;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--secondary-background-color);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, var(--primary), var(--primary-dark));
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--primary-dark);
    }
    
    /* Text Styling */
    p {
        line-height: 1.6;
        color: var(--text);
    }

    /* Footer recommendations list (scoped) */
    .footer-recs {
        background: var(--surface);
        padding: 1.5rem;
        border-radius: 0.8rem;
        line-height: 1.8;
    }

    .footer-recs ul {
        margin: 0;
        padding-left: 1.25rem; /* ensure bullets/text aren't flush-left */
        color: var(--text);
        font-size: 0.95rem;
        list-style-position: outside;
    }

    .footer-recs li {
        margin: 0.45rem 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, var(--background-color) 0%, var(--secondary-background-color) 100%);
        border-top: 2px solid var(--secondary);
        margin-top: 3rem;
    }
    
    /* Chart Container */
    .chart-container {
        background: var(--surface);
        border-radius: 1rem;
        padding: 1.5rem;
        box-shadow: 0 4px 15px var(--shadow);
        margin: 1rem 0;
    }
    
    /* Metric Display */
    .metric-display {
        background: linear-gradient(135deg, var(--secondary-background-color) 0%, var(--background-color) 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
        border-left: 4px solid var(--primary);
    }
    
    /* Mobile Responsiveness */
    @media (max-width: 768px) {
        .main-header {
            font-size: 1.8rem;
            padding: 1rem 0.5rem;
        }
        
        h2 {
            font-size: 1.4rem;
            padding: 0.8rem 0;
        }
        
        h3 {
            font-size: 1.1rem;
            margin: 1rem 0 0.8rem 0;
        }
        
        [data-testid="metric-container"] {
            padding: 1rem;
            margin: 0.5rem 0;
        }
        
        .metric-card {
            padding: 1rem;
            margin: 0.3rem 0;
        }
        
        .chart-container {
            padding: 1rem;
            margin: 0.5rem 0;
        }
        
        section[data-testid="sidebar"] {
            width: 100% !important;
        }
        
        button {
            padding: 0.6rem 1rem;
            font-size: 0.9rem;
        }
    }
    
    @media (max-width: 480px) {
        .main-header {
            font-size: 1.4rem;
        }
        
        h2 {
            font-size: 1.2rem;
        }
        
        h3 {
            font-size: 1rem;
        }
        
        div[style*="display: flex"] {
            flex-direction: column !important;
        }
        
        div[style*="display: grid"] {
            grid-template-columns: 1fr !important;
        }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_process_data():
    """Load and preprocess the survey data"""
    try:
        # Load dataset (prefer prepared file, fallback to raw responses)
        candidates = [
            "survey_3553_responses.csv",
            "analysis_ready_survey.csv",
        ]
        df = None
        last_err = None
        for path in candidates:
            try:
                df = pd.read_csv(path, engine="python")
                break
            except FileNotFoundError as e:
                last_err = e
            except Exception:
                # Some CSVs contain bad lines; skip if needed
                try:
                    df = pd.read_csv(path, engine="python", on_bad_lines="skip")
                    break
                except Exception as e:
                    last_err = e
        if df is None:
            raise last_err if last_err is not None else FileNotFoundError(
                "No survey CSV found (expected one of: analysis_ready_survey.csv, survey_3553_responses.csv)"
            )

        # Strip whitespace from column names
        df.columns = df.columns.str.strip()

        # Normalize common column-name variants in the raw file into stable names used downstream
        rename_map = {}
        for c in df.columns:
            c_norm = str(c).strip()
            c_low = c_norm.lower()
            if c_low == "age range":
                rename_map[c] = "Age range"
            elif c_low == "age_range":
                rename_map[c] = "Age range"
            elif c_low == "programme of study":
                rename_map[c] = "Programme of study"
            elif c_low == "programme":
                rename_map[c] = "Programme of study"
            elif c_low.startswith("1. what device do you use to access the internet"):
                rename_map[c] = "Device_Use"
            elif c_low == "device_use":
                rename_map[c] = "Device_Use"
            elif c_low.startswith("3. on average") and "daily" in c_low:
                rename_map[c] = "Daily_Internet_Use_Duration"
            elif ("how long" in c_low) and ("internet" in c_low) and ("daily" in c_low):
                # Raw CSV header can get split around commas; catch the "how long ... daily" fragment.
                rename_map[c] = "Daily_Internet_Use_Duration"
            elif c_low in {"daily_usage_time", "daily_usage_time_"}:
                rename_map[c] = "Daily_Internet_Use_Duration"
            elif c_low.startswith("2. what do you use the internet for"):
                rename_map[c] = "Internet_Use_For"
            elif c_low == "internet_use_for":
                rename_map[c] = "Internet_Use_For"
            elif c_low in {"students_source_of_information", "students' source of information", "students' source of information"}:
                rename_map[c] = "Students_Source_of_Information"
            elif c_low == "aware_of_danger_associated_with_internet_usage":
                rename_map[c] = "Aware_of_Danger_Associated_With_Internet_Usage"
            elif c_low == "aware_responsible_use_of_internet":
                rename_map[c] = "Aware_Responsible_Use_of_Internet"
        if rename_map:
            df = df.rename(columns=rename_map)

        # Find the target column
        possible_cols = [
            col
            for col in df.columns
            if ("aware" in col.lower())
            and (("danger" in col.lower()) or ("dangers" in col.lower()) or ("risk" in col.lower()))
        ]
        if possible_cols:
            target_col = possible_cols[0]
        else:
            yes_no_cols = [col for col in df.columns if df[col].astype(str).str.strip().isin(['Yes', 'No']).any()]
            target_col = yes_no_cols[0] if yes_no_cols else df.columns[7]  # Use 8th column as default

        # Normalize target values and keep only valid Yes/No rows
        def clean_target_value(val):
            if pd.isna(val):
                return np.nan
            cleaned = str(val).strip().strip('\'"').replace('"', '').replace("'", '').upper()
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

        df[target_col] = df[target_col].apply(clean_target_value)
        df = df[df[target_col].isin(['Yes', 'No'])].copy()

        # Clean and standardize Age range
        if 'Age range' in df.columns:
            df['Age range'] = df['Age range'].astype(str).str.strip()
            # Standardize common variations
            age_mapping = {
                '18-20': '18-20', '18 - 20': '18-20',
                '21-25': '21-25', '21 - 25': '21-25',
                '26-30': '26-30', '26 - 30': '26-30',
                '31-35': '31-35', '31 - 35': '31-35',
                '36+': '36+', '36 +': '36+', 'Above 35': '36+',
                'Under 18': 'Under 18', '<18': 'Under 18'
            }
            df['Age range'] = df['Age range'].replace(age_mapping)
            # Fill missing with most common
            if df['Age range'].str.contains(r'^\s*$').any():
                non_blank = df['Age range'][df['Age range'].str.strip() != ""]
                most_common_age = non_blank.mode()[0] if len(non_blank.mode()) > 0 else '21-25'
                df['Age range'] = df['Age range'].replace('', most_common_age).replace(r'^\s*$', most_common_age, regex=True)

        # Encode target variable
        df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})

        # Feature Engineering
        features = []
        if 'Sex' in df.columns:
            features.append('Sex')
        if 'Age range' in df.columns:
            features.append('Age range')
        if 'Level' in df.columns:
            features.append('Level')
        if 'Programme of study' in df.columns:
            features.append('Programme of study')
        if 'Device_Use' in df.columns:
            features.append('Device_Use')

        # Likert scale features
        responsible_cols = [col for col in df.columns if col.lower().startswith('responsible use of the internet_')]
        attitude_cols = [col for col in df.columns if col.lower().startswith('attitude towards digital safety_')]
        knowledge_cols = [col for col in df.columns if col.lower().startswith("students' knowledge acquisition_")]

        features.extend(responsible_cols + attitude_cols + knowledge_cols)

        # Encode Likert scale responses
        likert_mapping = {
            'Never': 1, 'Rarely': 2, 'Sometimes': 3, 'Frequently': 4, 'Always': 5,
            'Strongly Disagree': 1, 'Disagree': 2, 'Do not Know': 3, 'Agree': 4, 'Strongly Agree': 5,
            'TRUE': 1, 'FALSE': 0
        }

        for col in responsible_cols + attitude_cols + knowledge_cols:
            if col in df.columns:
                # Strip whitespace, normalize casing for robust mapping
                cleaned = df[col].astype(str).str.strip()
                cleaned = cleaned.replace({"True": "TRUE", "False": "FALSE"})
                df[col] = cleaned.map(likert_mapping).fillna(3)

        # Prepare features and target
        X = df[features]
        y = df[target_col]

        # Handle categorical features
        X = pd.get_dummies(X, drop_first=True)

        return X, y, df, target_col, features

    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None, None, None

@st.cache_data
def run_ml_analysis(X, y):
    """Run the complete ML analysis pipeline"""
    try:
        # Class balancing check
        class_dist = y.value_counts()
        class_ratio = class_dist[0] / class_dist[1] if len(class_dist) > 1 else 1.0

        # Apply SMOTE if needed
        if class_ratio > 1.5 or class_ratio < 0.67:
            smote = SMOTE(random_state=42)
            X, y = smote.fit_resample(X, y)

        # PCA
        pca = PCA(n_components=0.95, random_state=42)
        X_pca = pca.fit_transform(X)

        # Cross-validation setup
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        # Models and parameters - simplified for dashboard
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
        }

        param_grids = {
            'Logistic Regression': {'C': [0.1, 1]},
            'Random Forest': {'max_depth': [10, None]},
            'Gradient Boosting': {'learning_rate': [0.1], 'max_depth': [3]}
        }

        # Train and tune models
        best_models = {}
        cv_results = {}

        for name, model in models.items():
            search = GridSearchCV(model, param_grids[name], cv=cv, scoring='f1', n_jobs=1)
            search.fit(X_pca, y)

            best_models[name] = search.best_estimator_
            cv_results[name] = {
                'best_params': search.best_params_,
                'best_score': search.best_score_,
                'cv_scores': cross_val_score(best_models[name], X_pca, y, cv=cv, scoring='f1')
            }

        # Final evaluation (keep split for downstream UI/plots)
        X_train, X_test, y_train, y_test = train_test_split(
            X_pca, y, test_size=0.2, random_state=42, stratify=y
        )

        final_results = {}
        for name, model in best_models.items():
            model.fit(X_train, y_train)
            # Store probabilities when available (enables threshold tuning in UI)
            y_pred_proba = None
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                # Map scores to [0,1] for consistent threshold semantics
                y_pred_proba = 1.0 / (1.0 + np.exp(-scores))

            y_pred = (y_pred_proba >= 0.5).astype(int) if y_pred_proba is not None else model.predict(X_test)

            final_results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'predictions': y_pred,
                'pred_proba': y_pred_proba,
                'y_test': y_test
            }

        return final_results, cv_results, best_models, pca, X_pca, y, X_test, y_test

    except Exception as e:
        st.error(f"Error in ML analysis: {str(e)}")
        return None, None, None, None, None, None, None, None

@st.cache_data
def export_to_csv(df):
    """Export dataframe to CSV"""
    return df.to_csv(index=False).encode('utf-8')

@st.cache_data
def export_to_excel(df):
    """Export dataframe to Excel"""
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    output.seek(0)
    return output.getvalue()

def generate_statistical_summary(X, y, df, target_col):
    """Generate statistical summary of data"""
    try:
        summary = {
            'Total Samples': len(df),
            'Positive Class': (y == 1).sum(),
            'Negative Class': (y == 0).sum(),
            'Features': X.shape[1],
            'Class Balance Ratio': f"{(y == 1).sum() / (y == 0).sum():.2f}" if (y == 0).sum() > 0 else "N/A",
            'Missing Values': df.isnull().sum().sum(),
            'Data Type': 'Tabular'
        }
        return summary
    except Exception as e:
        st.error(f"Error generating summary: {str(e)}")
        return {}

def plot_roc_curve(y_test, y_pred_proba, model_name):
    """Plot ROC curve for binary classification"""
    try:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='#0066cc', lw=3, label=f'ROC Curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.set_title(f'{model_name} - ROC Curve', fontweight='bold', fontsize=13)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting ROC curve: {str(e)}")
        return None

def plot_learning_curves(X_train, y_train, X_test, y_test, model):
    """Plot learning curves"""
    try:
        train_sizes = [int(x) for x in np.linspace(0.1, 1.0, 5) * len(X_train)]
        train_scores = []
        test_scores = []
        
        for train_size in train_sizes:
            model.fit(X_train[:train_size], y_train[:train_size])
            train_scores.append(model.score(X_train[:train_size], y_train[:train_size]))
            test_scores.append(model.score(X_test, y_test))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(train_sizes, train_scores, 'o-', linewidth=2, markersize=8, color='#0066cc', label='Training Score')
        ax.plot(train_sizes, test_scores, 'o-', linewidth=2, markersize=8, color='#ff6b6b', label='Validation Score')
        ax.set_xlabel('Training Set Size', fontweight='bold')
        ax.set_ylabel('Score (Accuracy)', fontweight='bold')
        ax.set_title('Learning Curves', fontweight='bold', fontsize=13)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting learning curves: {str(e)}")
        return None

def main():
    # Title and overview
    st.markdown('<h1 class="main-header"><i class="fas fa-shield-alt"></i> Internet Safety Awareness Dashboard</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div style='background: white; padding: 1.5rem; border-radius: 1rem; box-shadow: 0 4px 15px rgba(0,0,0,0.08); margin-bottom: 2rem;'>
        <h3 style='color: #0066cc; margin-bottom: 1rem;'><i class='fas fa-chart-line'></i> Advanced Machine Learning Analysis</h3>
        <p style='color: #555; line-height: 1.8;'>
            This dashboard presents a comprehensive analysis of survey data about students' internet usage patterns
            and their awareness of online safety risks. The analysis includes advanced ML techniques to predict
            whether students are aware of internet dangers.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    st.sidebar.markdown("""
    <div style='text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #0066cc, #004499); border-radius: 1rem; margin-bottom: 1.5rem;'>
        <h2 style='color: white; margin: 0;'><i class='fas fa-chart-bar'></i> Analysis Controls</h2>
    </div>
    """, unsafe_allow_html=True)
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis View",
        ["Overview", "Data Analysis & Discussion", "Model Performance", "Feature Analysis", "Detailed Metrics"]
    )



    # Load data
    with st.spinner("Loading and processing data..."):
        X, y, df, target_col, features = load_and_process_data()

    if X is None:
        st.error("Failed to load data. Please check if the survey file exists.")
        return

    # Run ML analysis
    with st.spinner("Running machine learning analysis..."):
        final_results, cv_results, best_models, pca, X_pca, y_processed, X_test, y_test = run_ml_analysis(X, y)

    if final_results is None:
        st.error("Failed to run ML analysis.")
        return

    # Compute summary metrics for the full dashboard
    best_model_name = max(final_results.keys(), key=lambda x: final_results[x]['f1'])
    best_model_score = final_results[best_model_name]['f1']
    best_model_accuracy = final_results[best_model_name]['accuracy']
    best_model_precision = final_results[best_model_name]['precision']
    best_model_recall = final_results[best_model_name]['recall']
    explained_variance = float(np.sum(pca.explained_variance_ratio_)) if pca is not None else 0.0
    feature_count = X.shape[1]

    # Overview Section
    if analysis_type == "Overview":
        st.markdown("<h2><i class='fas fa-chart-line'></i> Dataset Overview</h2>", unsafe_allow_html=True)
        
        # Data Export Options
        export_col1, export_col2, export_col3 = st.columns([1, 1, 2])
        with export_col1:
            csv_data = export_to_csv(df)
            st.download_button(
                label="Download CSV",
                data=csv_data,
                file_name=f"survey_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        with export_col2:
            try:
                excel_data = export_to_excel(df)
                st.download_button(
                    label="Download Excel",
                    data=excel_data,
                    file_name=f"survey_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.ms-excel"
                )
            except:
                st.info("Excel export requires openpyxl")
        with export_col3:
            st.markdown("*Export data for further analysis*", help="Download dataset in your preferred format")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class='metric-display'>
                <div style='font-size: 2rem; color: var(--primary); font-weight: bold;'><i class='fas fa-chart-bar'></i></div>
                <div style='color: var(--muted); font-size: 0.9rem; margin-top: 0.5rem;'>Total Responses</div>
                <div style='font-size: 1.8rem; color: var(--primary); font-weight: bold; margin-top: 0.5rem;'>{len(df):,}</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #f3e5f5, #e1bee7); padding: 1.5rem; border-radius: 1rem; text-align: center; border-left: 4px solid #7b1fa2;'>
                <div style='font-size: 2rem; color: #7b1fa2; font-weight: bold;'><i class='fas fa-cogs'></i></div>
                <div style='color: #666; font-size: 0.9rem; margin-top: 0.5rem;'>Features Used</div>
                <div style='font-size: 1.8rem; color: #7b1fa2; font-weight: bold; margin-top: 0.5rem;'>{len(features)}</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            aware_count = (df[target_col] == 1).sum()
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #e8f5e9, #c8e6c9); padding: 1.5rem; border-radius: 1rem; text-align: center; border-left: 4px solid #28a745;'>
                <div style='font-size: 2rem; color: #28a745; font-weight: bold;'><i class='fas fa-check-circle'></i></div>
                <div style='color: #666; font-size: 0.9rem; margin-top: 0.5rem;'>Aware Students</div>
                <div style='font-size: 1.8rem; color: #28a745; font-weight: bold; margin-top: 0.5rem;'>{aware_count:,}</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            unaware_count = (df[target_col] == 0).sum()
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #ffebee, #ffcdd2); padding: 1.5rem; border-radius: 1rem; text-align: center; border-left: 4px solid #dc3545;'>
                <div style='font-size: 2rem; color: #dc3545; font-weight: bold;'><i class='fas fa-times-circle'></i></div>
                <div style='color: #666; font-size: 0.9rem; margin-top: 0.5rem;'>Unaware Students</div>
                <div style='font-size: 1.8rem; color: #dc3545; font-weight: bold; margin-top: 0.5rem;'>{unaware_count:,}</div>
            </div>
            """, unsafe_allow_html=True)

        # Class distribution with Plotly
        st.markdown("<h3><i class='fas fa-bullseye'></i> Target Variable Distribution</h3>", unsafe_allow_html=True)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        
        # Create interactive bar chart
        counts = df[target_col].value_counts().reindex([0, 1]).fillna(0)
        labels = ['Not Aware', 'Aware']
        colors = ['#ff6b6b', '#4ecdc4']
        
        fig = go.Figure(data=[
            go.Bar(
                x=labels,
                y=counts.values,
                marker_color=colors,
                text=(counts.values / counts.values.sum()) if counts.values.sum() else counts.values,
                textposition='auto',
                hovertemplate='<b>%{x}</b><br>Count: %{y}<br>Percentage: %{text:.1%}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title='Internet Danger Awareness Distribution',
            xaxis_title='Awareness Level',
            yaxis_title='Number of Students',
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Statistical Summary
        st.markdown("<h3><i class='fas fa-bar-chart'></i> Statistical Summary</h3>", unsafe_allow_html=True)
        stats_summary = generate_statistical_summary(X, y, df, target_col)
        
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        with summary_col1:
            st.markdown(f"""
            <div class='metric-display' style='padding: 1rem;'>
                <div style='color: var(--muted); font-size: 0.85rem;'>Positive Cases</div>
                <div style='color: var(--primary); font-size: 1.5rem; font-weight: bold;'>{stats_summary.get('Positive Class', 0)}</div>
                <div style='color: #999; font-size: 0.8rem;'>{(int(stats_summary.get('Positive Class', 0))/len(df)*100 if len(df) > 0 else 0):.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with summary_col2:
            st.markdown(f"""
            <div class='metric-display' style='padding: 1rem; border-left-color: #7b1fa2;'>
                <div style='color: var(--muted); font-size: 0.85rem;'>Negative Cases</div>
                <div style='color: #7b1fa2; font-size: 1.5rem; font-weight: bold;'>{stats_summary.get('Negative Class', 0)}</div>
                <div style='color: var(--muted); font-size: 0.8rem;'>{(int(stats_summary.get('Negative Class', 0))/len(df)*100 if len(df) > 0 else 0):.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with summary_col3:
            st.markdown(f"""
            <div class='metric-display' style='padding: 1rem; border-left-color: #28a745;'>
                <div style='color: var(--muted); font-size: 0.85rem;'>Balance Ratio</div>
                <div style='color: #28a745; font-size: 1.5rem; font-weight: bold;'>{stats_summary.get('Class Balance Ratio', 'N/A')}</div>
                <div style='color: var(--muted); font-size: 0.8rem;'>Positive:Negative</div>
            </div>
            """, unsafe_allow_html=True)

        # Feature categories with interactive Plotly
        st.markdown("<h3><i class='fas fa-search'></i> Feature Categories</h3>", unsafe_allow_html=True)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        
        categories = {
            'Demographics': len([f for f in features if f in ['Sex', 'Age range', 'Level', 'Programme of study']]),
            'Usage Patterns': len([f for f in features if 'device' in f.lower() or 'internet' in f.lower()]),
            'Responsible Use': len([f for f in features if f.lower().startswith('responsible use of the internet_')]),
            'Digital Safety Attitude': len([f for f in features if f.lower().startswith('attitude towards digital safety_')]),
            'Knowledge Acquisition': len([f for f in features if f.lower().startswith("students' knowledge acquisition_")]),
        }
        
        fig = px.pie(
            values=list(categories.values()),
            names=list(categories.keys()),
            title='Feature Distribution by Category',
            color_discrete_sequence=px.colors.qualitative.Set3,
            hole=0.3
        )
        
        fig.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Features: %{value}<br>Percentage: %{percent}<extra></extra>'
        )
        
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Data Analysis & Discussion Section
    elif analysis_type == "Data Analysis & Discussion":
        st.markdown("<h2><i class='fas fa-microscope'></i> Data Analysis & Discussion</h2>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class='info-box'>
                <p style='margin: 0;'>
                    This section translates the dataset and model outputs into <strong>human-readable findings</strong>:
                    what patterns show up in the survey, what they might mean, and what to do next.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab1, tab2, tab3 = st.tabs(["Data analysis", "Model insights", "Discussion"])

        with tab1:
            st.markdown("<h3><i class='fas fa-database'></i> Dataset overview</h3>", unsafe_allow_html=True)

            # --- Data quality / high-level metrics ---
            total_rows = int(len(df))
            total_cells = int(df.shape[0] * df.shape[1]) if df.shape[0] and df.shape[1] else 0
            missing_cells = int(df.isna().sum().sum())
            completeness = (1 - (missing_cells / total_cells)) * 100 if total_cells else 0.0
            aware_rate = float((df[target_col] == 1).mean()) if total_rows else 0.0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Valid responses", f"{total_rows:,}")
            with m2:
                st.metric("Columns", f"{df.shape[1]:,}")
            with m3:
                st.metric("Data completeness", f"{completeness:.1f}%")
            with m4:
                st.metric("Awareness rate", f"{aware_rate:.1%}")

            st.caption(f"Target column: `{target_col}` (1 = Aware, 0 = Not aware)")

            # --- Preview / schema ---
            st.markdown("<h4><i class='fas fa-table'></i> Preview</h4>", unsafe_allow_html=True)
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            st.dataframe(df.head(15), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<h4><i class='fas fa-check-circle'></i> Data quality breakdown</h4>", unsafe_allow_html=True)
            quality_df = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Data type": df.dtypes.astype(str),
                    "Non-null": df.notna().sum(),
                    "Null %": (df.isna().sum() / max(1, len(df)) * 100).round(1),
                    "Unique": df.nunique(dropna=True),
                }
            ).sort_values(["Null %", "Unique"], ascending=[False, False])
            st.dataframe(quality_df, use_container_width=True)

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown("<h3><i class='fas fa-users'></i> Awareness patterns</h3>", unsafe_allow_html=True)

            # --- Awareness distribution ---
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                counts = df[target_col].value_counts().reindex([0, 1]).fillna(0)
                fig = px.pie(
                    values=counts.values,
                    names=["Not Aware", "Aware"],
                    title="Overall awareness distribution",
                    color_discrete_sequence=["#ff6b6b", "#4ecdc4"],
                    hole=0.35,
                )
                fig.update_traces(hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>")
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c2:
                st.markdown(
                    f"""
                    <div style='background: white; padding: 1.25rem; border-radius: 0.8rem; border-left: 4px solid #0066cc;'>
                        <div style='font-weight: 700; color: #0066cc; margin-bottom: 0.4rem;'>Interpretation</div>
                        <div style='color: #444; line-height: 1.8;'>
                            Out of <strong>{total_rows:,}</strong> responses, the estimated awareness rate is
                            <strong>{aware_rate:.1%}</strong>.
                            Use group breakdowns below to identify where awareness campaigns can have the biggest impact.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # --- Group breakdowns ---
            breakdown_cols = [c for c in ["Sex", "Age range", "Level", "Programme of study"] if c in df.columns]
            if breakdown_cols:
                st.markdown("<h4><i class='fas fa-layer-group'></i> Awareness by group</h4>", unsafe_allow_html=True)
                group_col = st.selectbox("Group by", breakdown_cols, index=0)

                grp = (
                    df.groupby(group_col, dropna=False)[target_col]
                    .agg(Responses="count", Aware_rate="mean")
                    .reset_index()
                    .sort_values("Responses", ascending=False)
                )
                grp["Aware_rate_pct"] = (grp["Aware_rate"] * 100).round(1)

                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                fig = px.bar(
                    grp.head(20),
                    x=group_col,
                    y="Aware_rate",
                    color="Aware_rate",
                    text=grp.head(20)["Aware_rate_pct"].astype(str) + "%",
                    title=f"Awareness rate by {group_col} (top groups)",
                    color_continuous_scale="Blues",
                )
                fig.update_traces(
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Aware rate: %{y:.1%}<br>Responses: %{customdata}<extra></extra>",
                    customdata=grp.head(20)["Responses"],
                )
                fig.update_layout(yaxis_tickformat=".0%", height=520, showlegend=False)
                fig.update_xaxes(tickangle=35)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(grp.assign(Aware_rate=(grp["Aware_rate"] * 100).round(1).astype(str) + "%"), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # --- Device / duration / purposes / sources ---
            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown("<h3><i class='fas fa-wifi'></i> Internet access and usage</h3>", unsafe_allow_html=True)

            usage_c1, usage_c2 = st.columns(2)

            with usage_c1:
                if "Device_Use" in df.columns:
                    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                    dev = df["Device_Use"].astype(str).str.strip()
                    dev = dev.replace({"": np.nan, "nan": np.nan, "None": np.nan})
                    dev_counts = dev.value_counts(dropna=True).head(12)
                    fig = px.bar(
                        x=dev_counts.index,
                        y=dev_counts.values,
                        title="Top devices used to access the internet",
                        labels={"x": "Device", "y": "Responses"},
                        color=dev_counts.values,
                        color_continuous_scale="Greens",
                    )
                    fig.update_traces(hovertemplate="<b>%{x}</b><br>Responses: %{y}<extra></extra>")
                    fig.update_layout(height=450, showlegend=False)
                    fig.update_xaxes(tickangle=35)
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Device column not found in this dataset load.")

            with usage_c2:
                if "Daily_Internet_Use_Duration" in df.columns:
                    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                    dur = df["Daily_Internet_Use_Duration"].astype(str).str.strip()
                    dur = dur.replace({"": np.nan, "nan": np.nan, "None": np.nan})
                    dur_counts = dur.value_counts(dropna=True).head(12)
                    fig = px.bar(
                        x=dur_counts.index,
                        y=dur_counts.values,
                        title="Daily internet usage time (self-reported)",
                        labels={"x": "Daily usage time", "y": "Responses"},
                        color=dur_counts.values,
                        color_continuous_scale="Blues",
                    )
                    fig.update_traces(hovertemplate="<b>%{x}</b><br>Responses: %{y}<extra></extra>")
                    fig.update_layout(height=450, showlegend=False)
                    fig.update_xaxes(tickangle=35)
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Daily usage time column not found in this dataset load.")

            # --- Awareness vs device / daily usage time ---
            st.markdown("<h4><i class='fas fa-balance-scale'></i> Awareness vs access & time</h4>", unsafe_allow_html=True)
            view_kind = st.radio(
                "View type",
                ["Stacked bar (aware vs not aware)", "Heatmap (aware rate %)"],
                horizontal=True,
                key="aware_vs_view",
            )

            av_c1, av_c2 = st.columns(2)

            def _aware_label(v):
                return "Aware" if int(v) == 1 else "Not Aware"

            with av_c1:
                if "Device_Use" in df.columns:
                    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                    tmp = df[["Device_Use", target_col]].copy()
                    tmp["Device_Use"] = tmp["Device_Use"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
                    tmp = tmp.dropna(subset=["Device_Use"])
                    top_devices = tmp["Device_Use"].value_counts().head(10).index
                    tmp = tmp[tmp["Device_Use"].isin(top_devices)]

                    if view_kind.startswith("Stacked bar"):
                        # Filter out any rows with NaN in target_col to prevent plotly grouping errors
                        tmp = tmp.dropna(subset=[target_col])
                        ctab = (
                            tmp.groupby(["Device_Use", target_col])
                            .size()
                            .reset_index(name="Count")
                        )
                        ctab["Awareness"] = ctab[target_col].apply(_aware_label)
                        fig = px.bar(
                            ctab,
                            x="Device_Use",
                            y="Count",
                            color="Awareness",
                            title="Awareness vs device (top 10 devices)",
                            barmode="stack",
                            color_discrete_map={"Aware": "#4ecdc4", "Not Aware": "#ff6b6b"},
                        )
                        fig.update_traces(hovertemplate="<b>%{x}</b><br>%{legendgroup}: %{y}<extra></extra>")
                        fig.update_layout(height=480)
                        fig.update_xaxes(tickangle=35)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        pivot = (
                            tmp.groupby("Device_Use")[target_col]
                            .agg(Responses="count", Aware_rate="mean")
                            .sort_values("Responses", ascending=False)
                            .head(10)
                        )
                        fig = px.imshow(
                            pivot[["Aware_rate"]].T,
                            text_auto=".1%",
                            aspect="auto",
                            color_continuous_scale="Blues",
                            title="Awareness rate (%) by device (top 10)",
                        )
                        fig.update_traces(
                            hovertemplate="<b>%{x}</b><br>Aware rate: %{z:.1%}<extra></extra>"
                        )
                        fig.update_layout(height=260, xaxis_title="Device", yaxis_title="")
                        st.plotly_chart(fig, use_container_width=True)

                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Device column not found for awareness comparison.")

            with av_c2:
                if "Daily_Internet_Use_Duration" in df.columns:
                    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                    tmp = df[["Daily_Internet_Use_Duration", target_col]].copy()
                    tmp["Daily_Internet_Use_Duration"] = (
                        tmp["Daily_Internet_Use_Duration"]
                        .astype(str)
                        .str.strip()
                        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                    )
                    tmp = tmp.dropna(subset=["Daily_Internet_Use_Duration"])

                    # Keep top categories to avoid unreadable charts
                    top_dur = tmp["Daily_Internet_Use_Duration"].value_counts().head(10).index
                    tmp = tmp[tmp["Daily_Internet_Use_Duration"].isin(top_dur)]

                    if view_kind.startswith("Stacked bar"):
                        # Filter out any rows with NaN in target_col to prevent plotly grouping errors
                        tmp = tmp.dropna(subset=[target_col])
                        ctab = (
                            tmp.groupby(["Daily_Internet_Use_Duration", target_col])
                            .size()
                            .reset_index(name="Count")
                        )
                        ctab["Awareness"] = ctab[target_col].apply(_aware_label)
                        fig = px.bar(
                            ctab,
                            x="Daily_Internet_Use_Duration",
                            y="Count",
                            color="Awareness",
                            title="Awareness vs daily usage time (top categories)",
                            barmode="stack",
                            color_discrete_map={"Aware": "#4ecdc4", "Not Aware": "#ff6b6b"},
                        )
                        fig.update_traces(hovertemplate="<b>%{x}</b><br>%{legendgroup}: %{y}<extra></extra>")
                        fig.update_layout(height=480)
                        fig.update_xaxes(tickangle=35)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        pivot = (
                            tmp.groupby("Daily_Internet_Use_Duration")[target_col]
                            .agg(Responses="count", Aware_rate="mean")
                            .sort_values("Responses", ascending=False)
                            .head(10)
                        )
                        fig = px.imshow(
                            pivot[["Aware_rate"]].T,
                            text_auto=".1%",
                            aspect="auto",
                            color_continuous_scale="Blues",
                            title="Awareness rate (%) by daily usage time (top 10)",
                        )
                        fig.update_traces(
                            hovertemplate="<b>%{x}</b><br>Aware rate: %{z:.1%}<extra></extra>"
                        )
                        fig.update_layout(height=260, xaxis_title="Daily usage time", yaxis_title="")
                        st.plotly_chart(fig, use_container_width=True)

                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Daily usage time column not found for awareness comparison.")

            if "Internet_Use_For" in df.columns:
                st.markdown("<h4><i class='fas fa-list'></i> What students use the internet for</h4>", unsafe_allow_html=True)
                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)

                raw = df["Internet_Use_For"].astype(str).str.replace("\n", " ").str.strip()
                raw = raw.replace({"": np.nan, "nan": np.nan, "None": np.nan})
                parts = (
                    raw.dropna()
                    .str.split(r"[;,/]| and |&|\|", regex=True)
                    .explode()
                    .astype(str)
                    .str.strip()
                )
                parts = parts[parts.ne("") & parts.ne("nan")].str.replace(r"\s+", " ", regex=True)
                top = parts.value_counts().head(15)

                if len(top) > 0:
                    fig = px.bar(
                        x=top.values[::-1],
                        y=top.index[::-1],
                        orientation="h",
                        title="Most common stated internet uses (tokenized)",
                        labels={"x": "Mentions", "y": "Use"},
                        color=top.values[::-1],
                        color_continuous_scale="Teal",
                    )
                    fig.update_traces(hovertemplate="<b>%{y}</b><br>Mentions: %{x}<extra></extra>")
                    fig.update_layout(height=520, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Could not extract usage categories from `Internet_Use_For`.")
                st.markdown("</div>", unsafe_allow_html=True)

            if "Students_Source_of_Information" in df.columns:
                st.markdown("<h4><i class='fas fa-info-circle'></i> Students' source of information</h4>", unsafe_allow_html=True)
                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                src = df["Students_Source_of_Information"].astype(str).str.strip()
                src = src.replace({"": np.nan, "nan": np.nan, "None": np.nan})
                src_counts = src.value_counts(dropna=True).head(12)
                fig = px.bar(
                    x=src_counts.index,
                    y=src_counts.values,
                    title="Top sources of information",
                    labels={"x": "Source", "y": "Responses"},
                    color=src_counts.values,
                    color_continuous_scale="Purples",
                )
                fig.update_traces(hovertemplate="<b>%{x}</b><br>Responses: %{y}<extra></extra>")
                fig.update_layout(height=460, showlegend=False)
                fig.update_xaxes(tickangle=35)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

        with tab2:
            st.markdown("<h3><i class='fas fa-robot'></i> What the model learned (interpretable signals)</h3>", unsafe_allow_html=True)

            best_model_name = max(final_results.keys(), key=lambda x: final_results[x]["f1"])
            st.markdown(
                f"""
                <div style='background: white; padding: 1.25rem; border-radius: 0.8rem; border-left: 4px solid #0066cc;'>
                    <div style='font-weight: 700; color: #0066cc; margin-bottom: 0.25rem;'>Best model on this run</div>
                    <div style='font-size: 1.1rem;'><strong>{best_model_name}</strong> (Test F1 = {final_results[best_model_name]["f1"]:.3f})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show strongest PCA loadings to describe "what drives PC1/PC2..."
            st.markdown("<h3><i class='fas fa-project-diagram'></i> PCA component drivers</h3>", unsafe_allow_html=True)
            try:
                comps = pca.components_
                feat_names = list(X.columns)

                comp_idx = st.selectbox(
                    "Select PCA component",
                    list(range(1, min(6, comps.shape[0]) + 1)),
                    index=0,
                    help="Shows original feature contributions to the selected PCA component.",
                )
                weights = pd.Series(comps[comp_idx - 1], index=feat_names)
                top = (
                    pd.concat([weights.abs().sort_values(ascending=False).head(12), weights], axis=1)
                    .iloc[:12, :]
                )
                top.columns = ["|loading| (ranked)", "loading (signed)"]
                top["Feature"] = top.index
                top = top[["Feature", "loading (signed)", "|loading| (ranked)"]]

                st.dataframe(top.reset_index(drop=True), use_container_width=True)

                st.caption(
                    "Interpretation tip: higher absolute loadings contribute more to the component; the sign only indicates direction."
                )
            except Exception as e:
                st.info(f"PCA loading details not available: {str(e)}")

        with tab3:
            st.markdown("<h3><i class='fas fa-comments'></i> Discussion</h3>", unsafe_allow_html=True)

            # Build well-structured, data-driven key findings (min n to avoid tiny groups)
            MIN_N = 20
            findings = []

            # 1) Overall rate
            try:
                findings.append(
                    (
                        "Overall awareness",
                        f"Awareness rate is <strong>{aware_rate:.1%}</strong> across <strong>{total_rows:,}</strong> responses.",
                    )
                )
            except Exception:
                pass

            # 2) Group extremes
            group_candidates = [c for c in ["Sex", "Age range", "Level", "Programme of study"] if c in df.columns]
            selected_group = None
            if group_candidates:
                selected_group = st.selectbox(
                    "Grouping used for highlights",
                    group_candidates,
                    index=0,
                    key="discussion_group",
                    help="Highlights only groups with at least 20 responses.",
                )
                g = (
                    df.groupby(selected_group, dropna=False)[target_col]
                    .agg(Responses="count", Aware_rate="mean")
                    .reset_index()
                )
                g = g[g["Responses"] >= MIN_N].copy()
                if len(g) >= 2:
                    hi = g.sort_values("Aware_rate", ascending=False).iloc[0]
                    lo = g.sort_values("Aware_rate", ascending=True).iloc[0]
                    findings.append(
                        (
                            f"Highest vs lowest ({selected_group})",
                            f"Highest: <strong>{hi[selected_group]}</strong> ({hi['Aware_rate']:.1%}, n={int(hi['Responses']):,}). "
                            f"Lowest: <strong>{lo[selected_group]}</strong> ({lo['Aware_rate']:.1%}, n={int(lo['Responses']):,}).",
                        )
                    )

            # 3) Device highlight
            if "Device_Use" in df.columns:
                d = df[["Device_Use", target_col]].copy()
                d["Device_Use"] = d["Device_Use"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
                d = d.dropna(subset=["Device_Use"])
                dev = (
                    d.groupby("Device_Use")[target_col]
                    .agg(Responses="count", Aware_rate="mean")
                    .reset_index()
                )
                dev = dev[dev["Responses"] >= MIN_N].copy()
                if len(dev) >= 2:
                    lo = dev.sort_values("Aware_rate", ascending=True).iloc[0]
                    findings.append(
                        (
                            "Device segment (lowest awareness)",
                            f"Lowest awareness device group is <strong>{lo['Device_Use']}</strong> "
                            f"({lo['Aware_rate']:.1%}, n={int(lo['Responses']):,}).",
                        )
                    )

            # 4) Daily usage time highlight
            if "Daily_Internet_Use_Duration" in df.columns:
                t = df[["Daily_Internet_Use_Duration", target_col]].copy()
                t["Daily_Internet_Use_Duration"] = (
                    t["Daily_Internet_Use_Duration"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
                )
                t = t.dropna(subset=["Daily_Internet_Use_Duration"])
                dur = (
                    t.groupby("Daily_Internet_Use_Duration")[target_col]
                    .agg(Responses="count", Aware_rate="mean")
                    .reset_index()
                )
                dur = dur[dur["Responses"] >= MIN_N].copy()
                if len(dur) >= 2:
                    lo = dur.sort_values("Aware_rate", ascending=True).iloc[0]
                    findings.append(
                        (
                            "Daily usage time (lowest awareness)",
                            f"Lowest awareness time group is <strong>{lo['Daily_Internet_Use_Duration']}</strong> "
                            f"({lo['Aware_rate']:.1%}, n={int(lo['Responses']):,}).",
                        )
                    )

            # Render nicely
            items_html = "".join(
                [
                    f"<li><strong>{title}:</strong> {body}</li>"
                    for title, body in findings
                ]
            )
            if not items_html:
                items_html = "<li><strong>No highlights yet:</strong> run the Data analysis tab to compute group summaries.</li>"

            st.markdown(
                f"""
                <div style='background: white; padding: 1.5rem; border-radius: 0.8rem; border-left: 4px solid #7b1fa2;'>
                    <h4 style='margin-top: 0; margin-bottom: 0.5rem;'>Key findings (from your data)</h4>
                    <div style='color: #666; font-size: 0.9rem; margin-bottom: 0.9rem;'>
                        Highlights are generated from your dataset and only include segments with at least <strong>{MIN_N}</strong> responses.
                    </div>
                    <ul style='margin: 0; padding-left: 1.25rem; line-height: 1.9;'>
                        {items_html}
                        <li><strong>How to use this:</strong> focus training and messaging on the lowest-awareness segments first.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div style='background: white; padding: 1.5rem; border-radius: 0.8rem; border-left: 4px solid #7b1fa2;'>
                    <h4 style='margin-top: 0;'>What these results suggest</h4>
                    <ul style='margin: 0; padding-left: 1.25rem; line-height: 1.8;'>
                        <li><strong>Awareness is measurable</strong>: the survey contains consistent signals that predict whether a student reports being aware of online dangers.</li>
                        <li><strong>Attitudes and habits matter</strong>: items related to safe behavior and digital-safety mindset tend to cluster together (captured via PCA).</li>
                        <li><strong>Group differences may exist</strong>: demographic/academic groups can show different awareness rates; treat these as prompts for targeted outreach, not as labels.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div style='background: white; padding: 1.5rem; border-radius: 0.8rem; border-left: 4px solid #ffc107; margin-top: 1rem;'>
                    <h4 style='margin-top: 0;'>Limitations</h4>
                    <ul style='margin: 0; padding-left: 1.25rem; line-height: 1.8;'>
                        <li><strong>Self-reported label</strong>: “aware” is based on responses, which can be biased by confidence or social desirability.</li>
                        <li><strong>PCA reduces interpretability</strong>: performance can improve, but it becomes harder to map decisions back to exact questions.</li>
                        <li><strong>SMOTE changes class distribution</strong>: good for training, but metrics may differ from real-world prevalence.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div style='background: white; padding: 1.5rem; border-radius: 0.8rem; border-left: 4px solid #28a745; margin-top: 1rem;'>
                    <h4 style='margin-top: 0;'>Recommended next steps</h4>
                    <ol style='margin: 0; padding-left: 1.25rem; line-height: 1.8;'>
                        <li><strong>Targeted training</strong>: focus awareness sessions on groups with lower observed awareness rates.</li>
                        <li><strong>Survey refinement</strong>: add items on password hygiene, phishing recognition, privacy settings, and incident reporting.</li>
                        <li><strong>Track change over time</strong>: repeat the survey periodically and compare awareness shifts after interventions.</li>
                    </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Model Performance Section
    elif analysis_type == "Model Performance":
        st.markdown("<h2><i class='fas fa-robot'></i> Model Performance Comparison</h2>", unsafe_allow_html=True)

        # Create results dataframe
        results_df = pd.DataFrame({
            'Model': list(final_results.keys()),
            'CV F1-Score': [cv_results[name]['best_score'] for name in final_results.keys()],
            'Test Accuracy': [final_results[name]['accuracy'] for name in final_results.keys()],
            'Test Precision': [final_results[name]['precision'] for name in final_results.keys()],
            'Test Recall': [final_results[name]['recall'] for name in final_results.keys()],
            'Test F1-Score': [final_results[name]['f1'] for name in final_results.keys()]
        })

        # Best model
        best_model_name = results_df.loc[results_df['Test F1-Score'].idxmax(), 'Model']
        best_score = results_df['Test F1-Score'].max()

        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%); padding: 1.5rem; border-left: 4px solid #28a745; border-radius: 0.8rem; margin: 1.5rem 0;'>
            <div style='color: #155724; font-size: 1.1rem;'><i class='fas fa-trophy' style='color: #ffc107;'></i> <b>Best Performing Model</b></div>
            <div style='color: #155724; font-size: 1.6rem; font-weight: bold; margin-top: 0.5rem;'>{best_model_name}</div>
            <div style='color: #155724; font-size: 0.95rem; margin-top: 0.5rem;'>F1-Score: <b>{best_score:.3f}</b></div>
        </div>
        """, unsafe_allow_html=True)

        # Performance table
        st.markdown("<h3><i class='fas fa-chart-bar'></i> Model Performance Metrics</h3>", unsafe_allow_html=True)
        st.dataframe(results_df.round(4).style.highlight_max(axis=0))

        # Performance visualization
        st.markdown("<h3><i class='fas fa-chart-line'></i> Performance Comparison</h3>", unsafe_allow_html=True)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)

        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=0.995)
        fig.patch.set_facecolor('white')

        # F1 Scores
        bars1 = axes[0, 0].bar(results_df['Model'], results_df['Test F1-Score'], color='#0066cc', edgecolor='white', linewidth=2)
        axes[0, 0].set_title('Test F1-Score', fontweight='bold', fontsize=12)
        axes[0, 0].set_ylabel('F1-Score', fontweight='bold')
        axes[0, 0].grid(axis='y', alpha=0.3, linestyle='--')
        axes[0, 0].set_axisbelow(True)
        plt.setp(axes[0, 0].get_xticklabels(), rotation=45, ha='right')
        for bar in bars1:
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        # Accuracy
        bars2 = axes[0, 1].bar(results_df['Model'], results_df['Test Accuracy'], color='#00cc99', edgecolor='white', linewidth=2)
        axes[0, 1].set_title('Test Accuracy', fontweight='bold', fontsize=12)
        axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
        axes[0, 1].grid(axis='y', alpha=0.3, linestyle='--')
        axes[0, 1].set_axisbelow(True)
        plt.setp(axes[0, 1].get_xticklabels(), rotation=45, ha='right')
        for bar in bars2:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        # Precision vs Recall
        x = np.arange(len(results_df['Model']))
        width = 0.35
        bars3 = axes[1, 0].bar(x - width/2, results_df['Test Precision'], width, label='Precision', color='#2ca02c', edgecolor='white', linewidth=1.5)
        bars4 = axes[1, 0].bar(x + width/2, results_df['Test Recall'], width, label='Recall', color='#d62728', edgecolor='white', linewidth=1.5)
        axes[1, 0].set_title('Precision vs Recall', fontweight='bold', fontsize=12)
        axes[1, 0].set_ylabel('Score', fontweight='bold')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(results_df['Model'], rotation=45, ha='right')
        axes[1, 0].legend(loc='upper right', framealpha=0.9)
        axes[1, 0].grid(axis='y', alpha=0.3, linestyle='--')
        axes[1, 0].set_axisbelow(True)

        # CV Scores
        cv_scores = [cv_results[name]['cv_scores'] for name in results_df['Model']]
        bp = axes[1, 1].boxplot(cv_scores, labels=results_df['Model'], patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('#0066cc')
            patch.set_alpha(0.7)
        for whisker in bp['whiskers']:
            whisker.set(color='#0066cc', linewidth=1.5)
        for cap in bp['caps']:
            cap.set(color='#0066cc', linewidth=1.5)
        axes[1, 1].set_title('Cross-Validation F1 Scores', fontweight='bold', fontsize=12)
        axes[1, 1].set_ylabel('F1-Score', fontweight='bold')
        plt.setp(axes[1, 1].get_xticklabels(), rotation=45, ha='right')
        axes[1, 1].grid(axis='y', alpha=0.3, linestyle='--')
        axes[1, 1].set_axisbelow(True)

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Advanced Analytics - ROC Curves
        st.markdown("<h3><i class='fas fa-chart-area'></i> Advanced Analytics - ROC Curves</h3>", unsafe_allow_html=True)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        
        roc_col1, roc_col2 = st.columns(2)
        
        with roc_col1:
            try:
                best_model = best_models[best_model_name]
                if hasattr(best_model, 'predict_proba'):
                    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
                else:
                    scores = best_model.decision_function(X_test)
                    y_pred_proba = 1.0 / (1.0 + np.exp(-scores))
                roc_fig = plot_roc_curve(y_test, y_pred_proba, best_model_name)
                if roc_fig:
                    st.pyplot(roc_fig)
            except Exception as e:
                st.info(f"ROC curve not available: {str(e)}")
        
        with roc_col2:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #f0f5fa, #e8f0f7); padding: 1.5rem; border-radius: 0.8rem; border-left: 4px solid #0066cc;'>
                <h4 style='color: #0066cc; margin-top: 0;'>ROC-AUC Analysis</h4>
                <p style='color: #555; line-height: 1.8; font-size: 0.9rem;'>
                    The ROC curve plots the True Positive Rate against the False Positive Rate at different classification thresholds.
                    <br><br>
                    <strong>AUC (Area Under Curve):</strong> Measures model's ability to distinguish between classes.
                    <br>
                    • 0.90-1.0: Excellent<br>
                    • 0.80-0.90: Good<br>
                    • 0.70-0.80: Fair<br>
                    • 0.50-0.70: Poor
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Feature Analysis Section
    elif analysis_type == "Feature Analysis":
        st.markdown("<h2><i class='fas fa-search'></i> Feature Analysis & PCA</h2>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<h3><i class='fas fa-chart-bar'></i> PCA Results</h3>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class='chart-container'>
                <div style='display: flex; align-items: center; margin-bottom: 1rem;'>
                    <div style='background: linear-gradient(135deg, var(--secondary-background-color), var(--background-color)); width: 50px; height: 50px; border-radius: 0.5rem; display: flex; align-items: center; justify-content: center; color: var(--primary); font-size: 1.5rem; margin-right: 1rem;'><i class='fas fa-layer-group'></i></div>
                    <div>
                        <div style='color: var(--muted); font-size: 0.9rem;'>Original Features</div>
                        <div style='color: var(--primary); font-size: 1.6rem; font-weight: bold;'>{X.shape[1]}</div>
                    </div>
                </div>
                <div style='display: flex; align-items: center; margin-bottom: 1rem;'>
                    <div style='background: linear-gradient(135deg, #f3e5f5, #e1bee7); width: 50px; height: 50px; border-radius: 0.5rem; display: flex; align-items: center; justify-content: center; color: #7b1fa2; font-size: 1.5rem; margin-right: 1rem;'><i class='fas fa-compress'></i></div>
                    <div>
                        <div style='color: #666; font-size: 0.9rem;'>PCA Components</div>
                        <div style='color: #7b1fa2; font-size: 1.6rem; font-weight: bold;'>{X_pca.shape[1]}</div>
                    </div>
                </div>
                <div style='display: flex; align-items: center;'>
                    <div style='background: linear-gradient(135deg, #e8f5e9, #c8e6c9); width: 50px; height: 50px; border-radius: 0.5rem; display: flex; align-items: center; justify-content: center; color: #28a745; font-size: 1.5rem; margin-right: 1rem;'><i class='fas fa-percentage'></i></div>
                    <div>
                        <div style='color: #666; font-size: 0.9rem;'>Variance Explained</div>
                        <div style='color: #28a745; font-size: 1.6rem; font-weight: bold;'>{pca.explained_variance_ratio_.sum():.1%}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("<h3><i class='fas fa-sync'></i> Dimensionality Reduction</h3>", unsafe_allow_html=True)
            original_features = X.shape[1]
            pca_components = X_pca.shape[1]
            variance_explained = pca.explained_variance_ratio_.sum()
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%); border-left: 4px solid #0c5460; padding: 1.5rem; border-radius: 0.8rem;'>
                <p style='color: #0c5460; font-weight: 600; line-height: 1.8;'>
                    <i class='fas fa-rocket' style='color: #0c5460; margin-right: 0.5rem;'></i>
                    PCA successfully reduced <strong>{original_features} features</strong> to <strong>{pca_components} principal components</strong> while retaining <strong>{variance_explained:.1%}</strong> of variance.
                </p>
                <p style='color: #0c5460; font-size: 0.9rem; margin-top: 1rem;'>
                    This significant dimensionality reduction improves model efficiency and reduces overfitting risk.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # PCA explained variance
        st.markdown("<h3><i class='fas fa-chart-line'></i> PCA Explained Variance</h3>", unsafe_allow_html=True)
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        ax.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'o-', linewidth=3, markersize=8, color='#0066cc')
        ax.axhline(y=0.95, color='#d62728', linestyle='--', linewidth=2, label='95% variance threshold')
        ax.set_xlabel('Number of Components', fontweight='bold')
        ax.set_ylabel('Cumulative Explained Variance', fontweight='bold')
        ax.set_title('PCA Explained Variance Ratio', fontweight='bold', fontsize=13)
        ax.legend(loc='lower right', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

        # Feature importance for best model
        best_model_name = max(final_results.keys(), key=lambda x: final_results[x]['f1'])
        best_model = best_models[best_model_name]

        if hasattr(best_model, 'feature_importances_'):
            st.markdown(f"<h3><i class='fas fa-bullseye'></i> {best_model_name} Feature Importance</h3>", unsafe_allow_html=True)
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)

            # Since we're using PCA, we show component importance
            importance_df = pd.DataFrame({
                'Component': [f'PC{i+1}' for i in range(len(best_model.feature_importances_))],
                'Importance': best_model.feature_importances_
            }).sort_values('Importance', ascending=False)

            fig, ax = plt.subplots(figsize=(11, 6))
            bars = ax.bar(importance_df['Component'][:10], importance_df['Importance'][:10], color='#0066cc', edgecolor='white', linewidth=2)
            ax.set_title(f'{best_model_name} - Top 10 PCA Component Importance', fontweight='bold', fontsize=13, pad=15)
            ax.set_ylabel('Importance Score', fontweight='bold')
            plt.xticks(rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

    # Detailed Metrics Section
    elif analysis_type == "Detailed Metrics":
        st.markdown("<h2><i class='fas fa-clipboard'></i> Detailed Model Metrics</h2>", unsafe_allow_html=True)

        # Interactive Controls
        st.markdown("<h3><i class='fas fa-sliders-h'></i> Interactive Controls</h3>", unsafe_allow_html=True)
        control_col1, control_col2 = st.columns(2)
        
        with control_col1:
            threshold = st.slider("Classification Threshold", 0.0, 1.0, 0.5, 0.05, help="Adjust the probability threshold for classification")
        
        with control_col2:
            st.info(f"Current Threshold: **{threshold:.2f}**")

        # Model selector
        selected_model = st.selectbox(
            "Select Model for Detailed Analysis",
            list(final_results.keys())
        )

        if selected_model:
            model_results = final_results[selected_model]
            cv_result = cv_results[selected_model]

            # Apply threshold (when probabilities are available)
            y_true = model_results["y_test"]
            if model_results.get("pred_proba") is not None:
                y_pred = (model_results["pred_proba"] >= threshold).astype(int)
            else:
                y_pred = model_results["predictions"]

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class='metric-display'>
                    <div style='color: #666; font-size: 0.9rem;'>Test Accuracy</div>
                    <div style='font-size: 2rem; color: #0066cc; font-weight: bold; margin-top: 0.5rem;'>{acc:.3f}</div>
                    <div style='color: #666; font-size: 0.85rem; margin-top: 0.8rem;'>Test Precision</div>
                    <div style='font-size: 1.5rem; color: #0066cc; font-weight: bold;'>{prec:.3f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #f3e5f5, #e1bee7); padding: 1.5rem; border-radius: 1rem; text-align: center; border-left: 4px solid #7b1fa2;'>
                    <div style='color: #666; font-size: 0.9rem;'>Test Recall</div>
                    <div style='font-size: 2rem; color: #7b1fa2; font-weight: bold; margin-top: 0.5rem;'>{rec:.3f}</div>
                    <div style='color: #666; font-size: 0.85rem; margin-top: 0.8rem;'>Test F1-Score</div>
                    <div style='font-size: 1.5rem; color: #7b1fa2; font-weight: bold;'>{f1:.3f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #e8f5e9, #c8e6c9); padding: 1.5rem; border-radius: 1rem; text-align: center; border-left: 4px solid #28a745;'>
                    <div style='color: #666; font-size: 0.9rem;'>CV F1-Score</div>
                    <div style='font-size: 2rem; color: #28a745; font-weight: bold; margin-top: 0.5rem;'>{cv_result['best_score']:.3f}</div>
                    <div style='color: #666; font-size: 0.85rem; margin-top: 0.8rem;'>CV Std Dev</div>
                    <div style='font-size: 1.5rem; color: #28a745; font-weight: bold;'>{np.std(cv_result['cv_scores']):.3f}</div>
                </div>
                """, unsafe_allow_html=True)

            # Best parameters
            st.markdown("<h3><i class='fas fa-cog'></i> Best Hyperparameters</h3>", unsafe_allow_html=True)
            params_df = pd.DataFrame(list(cv_result['best_params'].items()),
                                   columns=['Parameter', 'Value'])
            st.table(params_df)

            # Confusion Matrix
            st.markdown("<h3><i class='fas fa-list-ol'></i> Confusion Matrix</h3>", unsafe_allow_html=True)
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            cm = confusion_matrix(y_true, y_pred)

            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', ax=ax, cbar_kws={'label': 'Count'},
                       xticklabels=['Not Aware', 'Aware'],
                       yticklabels=['Not Aware', 'Aware'],
                       linewidths=2, linecolor='white')
            ax.set_title(f'{selected_model} - Confusion Matrix', fontweight='bold', fontsize=13, pad=15)
            ax.set_ylabel('True Label', fontweight='bold')
            ax.set_xlabel('Predicted Label', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

            # Classification Report
            st.markdown("<h3><i class='fas fa-file-alt'></i> Classification Report</h3>", unsafe_allow_html=True)
            report = classification_report(y_true, y_pred,
                                        target_names=['Not Aware', 'Aware'], output_dict=True)

            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(3).style.background_gradient(cmap='Blues', axis=0))
            
            # Export Report
            try:
                report_csv = export_to_csv(report_df)
                st.download_button(
                    label="Export report as CSV",
                    data=report_csv,
                    file_name=f"classification_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            except:
                st.info("Report export not available")

    # Footer
    footer_html = textwrap.dedent(f"""
    <div style='margin-top: 3rem; padding: 2rem; background: linear-gradient(135deg, var(--background-color) 0%, var(--secondary-background-color) 100%); border-top: 2px solid var(--secondary); border-radius: 1rem;'>
      <h3 style='color: var(--primary); margin-bottom: 1rem;'><i class='fas fa-graduation-cap'></i> Key Insights</h3>
      <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1.5rem;'>
        <div style='background: var(--secondary-background-color); padding: 1rem; border-left: 4px solid var(--primary); border-radius: 0.5rem; color: var(--text);'><strong><i class='fas fa-trophy'></i> Best Model</strong><br/>{best_model_name} with F1 = {best_model_score:.3f}</div>
        <div style='background: var(--secondary-background-color); padding: 1rem; border-left: 4px solid var(--secondary); border-radius: 0.5rem; color: var(--text);'><strong><i class='fas fa-chart-pie'></i> PCA Efficiency</strong><br/>{feature_count} features reduced to {X_pca.shape[1]} components ({explained_variance:.1%} variance retained)</div>
        <div style='background: var(--secondary-background-color); padding: 1rem; border-left: 4px solid #7b1fa2; border-radius: 0.5rem; color: var(--text);'><strong><i class='fas fa-cogs'></i> Model Quality</strong><br/>Top model precision {best_model_precision:.3f}, recall {best_model_recall:.3f}</div>
        <div style='background: var(--secondary-background-color); padding: 1rem; border-left: 4px solid var(--warning); border-radius: 0.5rem; color: var(--text);'><strong><i class='fas fa-sync-alt'></i> Cross-validation</strong><br/>Stable model metrics using stratified CV</div>
      </div>

      <h3 style='color: var(--primary); margin-bottom: 1rem; margin-top: 1.5rem;'><i class='fas fa-shield-alt'></i> Recommendations</h3>
      <div class='footer-recs'>
        <ul>
          <li><strong><i class='fas fa-graduation-cap'></i> Educational Focus:</strong> Target students with lower awareness rates for internet safety training.</li>
          <li><strong><i class='fas fa-clipboard-list'></i> Survey Enhancement:</strong> Add specific questions about phishing, password hygiene, and privacy settings.</li>
          <li><strong><i class='fas fa-bullseye'></i> Targeted Outreach:</strong> Use awareness patterns to support groups with lower safety understanding.</li>
          <li><strong><i class='fas fa-chart-line'></i> Monitoring:</strong> Repeat the survey periodically to track changes after interventions.</li>
        </ul>
      </div>
    </div>
    """).strip()
    st.markdown(footer_html, unsafe_allow_html=True)

if __name__ == "__main__":
    main()