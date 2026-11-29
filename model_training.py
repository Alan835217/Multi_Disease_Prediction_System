"""Reusable supervised-learning utilities for Clinica ML Studio."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

FRIENDLY_TARGETS = {
    'Breast cancer': {'B': 'Benign', 'M': 'Malignant'},
    'Diabetes': {0: 'No diabetes', 1: 'Diabetes'},
    'Heart disease': {0: 'No heart disease', 1: 'Heart disease'},
    'Kidney disease': {'ckd': 'Chronic kidney disease', 'notckd': 'No chronic kidney disease'},
    'Thyroid cancer recurrence': {'No': 'No recurrence', 'Yes': 'Recurrence'},
}


def friendly_target(study, target_series):
    """Normalize a dataset target and replace opaque codes with readable labels."""
    target = target_series.copy()
    if study in ('Kidney disease', 'Thyroid cancer recurrence'):
        target = target.astype(str).str.strip()
    if study == 'Kidney disease':
        target = target.str.replace(r'\.', '', regex=True)
    return target.replace(FRIENDLY_TARGETS[study])


def numeric_feature_bounds(X):
    """Observed numeric limits used to keep prediction-form inputs in-scope."""
    bounds = {}
    for column in X.select_dtypes(include='number').columns:
        values = pd.to_numeric(X[column], errors='coerce').dropna()
        if not values.empty:
            bounds[column] = (float(values.min()), float(values.max()))
    return bounds


def numeric_input_config(series):
    """Return Streamlit number_input args with one consistent numeric type."""
    numeric = pd.to_numeric(series, errors='coerce').dropna()
    if numeric.empty:
        return None
    low, high = float(numeric.min()), float(numeric.max())
    median = float(numeric.median())
    if pd.api.types.is_integer_dtype(series):
        return {
            'min_value': int(low), 'max_value': int(high),
            'value': int(round(median)), 'step': 1, 'format': '%d',
        }
    return {
        'min_value': low, 'max_value': high,
        'value': min(max(median, low), high),
        'step': max((high - low) / 100, 0.01), 'format': '%.4f',
    }


def validate_record(values, X, study):
    """Reject non-finite/out-of-range numeric inputs and known missing-value codes."""
    problems = []
    bounds = numeric_feature_bounds(X)
    for column in X.columns:
        observed = X[column].dropna()
        if column not in bounds:
            allowed = set(observed.astype(str).unique())
            if str(values.get(column, '')) not in allowed:
                problems.append(f'{column}: choose one of the dataset’s listed categories.')
        elif observed.nunique() <= 12:
            allowed = set(observed.tolist())
            if values.get(column) not in allowed:
                problems.append(f'{column}: choose one of the dataset’s observed coded values.')
    for column, (low, high) in bounds.items():
        try:
            value = float(values[column])
        except (KeyError, TypeError, ValueError):
            problems.append(f'{column}: enter a numeric value between {low:g} and {high:g}.')
            continue
        if not np.isfinite(value):
            problems.append(f'{column}: the value must be finite.')
        elif value < low or value > high:
            problems.append(f'{column}: {value:g} is outside this dataset’s observed range ({low:g}–{high:g}).')
    if study == 'Diabetes':
        # In this classic dataset, zero in these measurements denotes missing data.
        for column in ('Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'):
            if column in values and float(values[column]) == 0:
                problems.append(f'{column}: zero represents a missing measurement in this dataset; enter a valid measurement instead.')
    return problems


MODELS = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'K-Nearest Neighbours': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=250, class_weight='balanced', random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=250, class_weight='balanced', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Support Vector Machine': SVC(probability=True, class_weight='balanced', random_state=42),
    'Gaussian Naive Bayes': GaussianNB(),
}

def make_pipeline(X, model):
    """Build preprocessing + estimator as one leakage-conscious sklearn Pipeline."""
    cats = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    nums = [c for c in X.columns if c not in cats]
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    # GaussianNB requires dense matrices; keep sparse one-hot output for other estimators.
    dense_output = isinstance(model, GaussianNB)
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=not dense_output))])
    prep = ColumnTransformer([('num', numeric, nums), ('cat', categorical, cats)])
    return Pipeline([('prep', prep), ('model', model)])

def fit_evaluate(df, target, test_size=0.2, seed=42, selected=None):
    """Fit selected classifiers; return holdout scores, pipelines and predictions."""
    clean = df.copy().dropna(subset=[target])
    clean[target] = clean[target].astype(str).str.strip()
    X, y = clean.drop(columns=[target]), clean[target]
    X = X.drop(columns=[c for c in X.columns
                        if X[c].nunique(dropna=True) > max(1000, len(X) * .95)], errors='ignore')
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    stratify = y_encoded if pd.Series(y_encoded).value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=seed, stratify=stratify)
    rows, fitted, predictions, errors = [], {}, {}, {}
    for name in (selected or MODELS.keys()):
        pipeline = make_pipeline(X_train, MODELS[name])
        try:
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            prob = pipeline.predict_proba(X_test) if hasattr(pipeline, 'predict_proba') else None
            auc = np.nan
            if prob is not None:
                try:
                    auc = (roc_auc_score(y_test, prob[:, 1]) if len(encoder.classes_) == 2 else
                           roc_auc_score(y_test, prob, multi_class='ovr', average='weighted',
                                         labels=np.arange(len(encoder.classes_))))
                except ValueError:
                    pass
            rows.append({'Algorithm': name, 'Accuracy': accuracy_score(y_test, pred),
                         'Precision': precision_score(y_test, pred, average='weighted', zero_division=0),
                         'Recall': recall_score(y_test, pred, average='weighted', zero_division=0),
                         'F1-score': f1_score(y_test, pred, average='weighted', zero_division=0),
                         'ROC-AUC': auc})
            fitted[name], predictions[name] = pipeline, (pred, prob)
        except Exception as exc:
            errors[name] = str(exc)
    return (X, X_train, X_test, y_test, encoder, pd.DataFrame(rows),
            fitted, predictions, errors)
