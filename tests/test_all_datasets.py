from pathlib import Path
import pandas as pd
import pytest
from model_training import (MODELS, fit_evaluate, friendly_target, numeric_feature_bounds,
                            numeric_input_config, validate_record)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    ('Breast cancer', 'breast-cancer.csv', 'diagnosis'),
    ('Diabetes', 'diabetes.csv', 'Outcome'),
    ('Heart disease', 'heart.csv', 'target'),
    ('Kidney disease', 'kidney_disease.csv', 'classification'),
    ('Thyroid cancer recurrence', 'thyroid.csv', 'Recurred'),
]


@pytest.mark.parametrize('study,filename,target', DATASETS)
def test_all_classifiers_train_for_each_disease(study, filename, target):
    df = pd.read_csv(ROOT / 'data' / filename).drop(columns=['id'], errors='ignore')
    df[target] = friendly_target(study, df[target])
    X = df.drop(columns=[target])
    values = {}
    for column, series in X.items():
        if pd.api.types.is_numeric_dtype(series):
            values[column] = float(series.median())
            if pd.api.types.is_integer_dtype(series):
                values[column] = round(values[column])
        else:
            values[column] = str(series.dropna().mode().iloc[0])
    assert validate_record(values, X, study) == []

    _, _, _, y_test, encoder, scores, fitted, predictions, errors = fit_evaluate(
        df, target, test_size=0.2, seed=42, selected=list(MODELS)
    )
    assert not errors, f'{study}: {errors}'
    assert len(scores) == len(MODELS)
    assert set(fitted) == set(MODELS)
    assert set(predictions) == set(MODELS)
    assert len(y_test) > 0
    assert len(encoder.classes_) >= 2
    assert scores[['Accuracy', 'Precision', 'Recall', 'F1-score']].notna().all().all()

    # Confirm UI constraints match dataset extrema for all numerical features.
    bounds = numeric_feature_bounds(X)
    for feature, series in X.select_dtypes(include='number').items():
        if series.nunique(dropna=True) > 12:
            config = numeric_input_config(series)
            types = {type(config[key]) for key in ('min_value', 'max_value', 'value', 'step')}
            assert len(types) == 1, (study, feature, config)
            assert config['min_value'] <= config['value'] <= config['max_value']
    for feature, (low, high) in bounds.items():
        for invalid in (low - max(1.0, abs(low) * 0.01), high + max(1.0, abs(high) * 0.01)):
            candidate = dict(values)
            candidate[feature] = invalid
            issues = validate_record(candidate, X, study)
            assert any(feature in message and 'outside' in message for message in issues), (
                study, feature, invalid, issues
            )
