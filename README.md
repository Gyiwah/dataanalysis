# Internet Safety Awareness Dashboard

## Overview
This interactive dashboard provides a comprehensive analysis of student internet usage survey data using advanced machine learning techniques to predict awareness of internet dangers.

## Features

### 📊 Dataset Overview
- Total responses and demographic breakdown
- Target variable distribution (internet danger awareness)
- Feature categories analysis

### 🤖 Model Performance Comparison
- Performance metrics for multiple ML algorithms:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- Cross-validation results
- Interactive performance visualizations

### 🔍 Feature Analysis & PCA
- Principal Component Analysis results
- Dimensionality reduction insights
- Feature importance visualization

### 📋 Detailed Model Metrics
- Confusion matrices
- Classification reports
- Hyperparameter details
- Individual model deep-dive

## Technical Implementation

### Data Processing Pipeline
- **Data Loading**: CSV parsing with error handling for malformed lines
- **Data Cleaning**: Automatic filtering of corrupted target values (only Yes/No responses retained)
- **Feature Engineering**: Demographics, usage patterns, Likert scale mapping (1-5 scale)
- **Categorical Encoding**: One-hot encoding for categorical variables
- **Target Variable**: Binary classification (1=Aware of dangers, 0=Not aware)

### Machine Learning Pipeline
- **Data Preprocessing**: Categorical encoding, Likert scale mapping
- **Feature Engineering**: Demographics, usage patterns, attitude surveys
- **Class Balancing**: SMOTE applied when needed
- **Dimensionality Reduction**: PCA (95% variance retention)
- **Model Training**: GridSearchCV hyperparameter tuning
- **Cross-Validation**: 3-fold stratified CV
- **Evaluation**: Accuracy, Precision, Recall, F1-Score

### Key Technologies
- **Streamlit**: Interactive web dashboard
- **Scikit-learn**: ML algorithms and preprocessing
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Data visualization
- **Imbalanced-learn**: SMOTE for class balancing

## Usage

### Running the Dashboard
```bash
# Activate virtual environment
.\.venv\Scripts\activate

# Install dependencies (first time only)
pip install -r requirements.txt

# Run the dashboard
streamlit run dashboard.py
```

### Accessing the Dashboard
- **Local URL**: http://localhost:8502
- **Network URL**: Available on local network
- **External URL**: Accessible from external networks

### Navigation
Use the sidebar to switch between different analysis views:
- **Overview**: Dataset summary and key metrics
- **Model Performance**: Compare all ML models
- **Feature Analysis**: PCA and feature importance
- **Detailed Metrics**: Deep-dive into individual models

## Key Insights

### Best Performing Model
- **Gradient Boosting** achieved the highest F1-score (73%)
- Optimized hyperparameters: learning_rate=0.1, max_depth=3, n_estimators=100

### Data Insights
- Dataset expanded from 553 to 3,553 responses using synthetic data generation
- Data cleaning: Filtered to 402 valid responses with proper Yes/No target values
- PCA reduced 58 features to 1 component while retaining 99.9% variance
- Balanced class distribution after SMOTE application

### Feature Categories
- **Demographics**: Age, gender, education level
- **Usage Patterns**: Device types, internet usage frequency
- **Responsible Use**: 19 Likert scale questions
- **Digital Safety Attitude**: 9 attitude assessment questions
- **Knowledge Acquisition**: 8 knowledge-based questions

## Recommendations

1. **Educational Focus**: Target students with lower awareness scores
2. **Survey Enhancement**: Add more specific cybersecurity questions
3. **Intervention Programs**: Use model predictions for targeted training
4. **Regular Monitoring**: Implement periodic awareness assessments

## Files Structure
```
├── survey_1000_responses_expanded.csv  # Expanded dataset (3,553 responses)
├── analysis.py                          # Main ML analysis script
├── dashboard.py                         # Interactive Streamlit dashboard
├── requirements.txt                     # Python dependencies
└── README.md                           # This documentation
```

## Requirements
- Python 3.8+
- Virtual environment with required packages
- Survey data file in CSV format

## Future Enhancements
- Real-time model retraining
- Additional ML algorithms (SVM, Neural Networks)
- Interactive feature selection
- Model deployment capabilities
- Advanced visualization options