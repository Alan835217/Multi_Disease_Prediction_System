from pathlib import Path
import pandas as pd
from model_training import friendly_target, numeric_feature_bounds, validate_record

ROOT = Path(__file__).resolve().parents[1]


def dataset(filename, target, study):
    frame = pd.read_csv(ROOT / 'data' / filename).drop(columns=['id'], errors='ignore')
    frame[target] = friendly_target(study, frame[target])
    return frame, target


def test_targets_use_human_readable_classes_for_all_datasets():
    specs = [
        ('breast-cancer.csv', 'diagnosis', 'Breast cancer', {'Benign', 'Malignant'}),
        ('diabetes.csv', 'Outcome', 'Diabetes', {'No diabetes', 'Diabetes'}),
        ('heart.csv', 'target', 'Heart disease', {'No heart disease', 'Heart disease'}),
        ('kidney_disease.csv', 'classification', 'Kidney disease',
         {'Chronic kidney disease', 'No chronic kidney disease'}),
        ('thyroid.csv', 'Recurred', 'Thyroid cancer recurrence',
         {'No recurrence', 'Recurrence'}),
    ]
    for filename, target, study, expected in specs:
        frame, _ = dataset(filename, target, study)
        assert set(frame[target].dropna().unique()) == expected


def test_heart_target_encoding_is_preserved_and_explicit():
    raw = pd.read_csv(ROOT / 'data' / 'heart.csv')['target']
    labeled = friendly_target('Heart disease', raw)
    assert (labeled[raw == 0] == 'No heart disease').all()
    assert (labeled[raw == 1] == 'Heart disease').all()


def test_prediction_validation_rejects_out_of_scope_and_missing_codes():
    frame, target = dataset('diabetes.csv', 'Outcome', 'Diabetes')
    X = frame.drop(columns=[target])
    values = {column: (series.median() if pd.api.types.is_numeric_dtype(series)
                       else series.mode().iloc[0]) for column, series in X.items()}
    assert validate_record(values, X, 'Diabetes') == []

    bounds = numeric_feature_bounds(X)
    values['Age'] = 9_999_999
    assert any('Age' in issue and 'outside' in issue
               for issue in validate_record(values, X, 'Diabetes'))

    values['Age'] = bounds['Age'][0]
    values['Glucose'] = 0
    assert any('Glucose' in issue and 'missing measurement' in issue
               for issue in validate_record(values, X, 'Diabetes'))


def test_low_cardinality_numeric_values_must_be_observed_codes():
    X = pd.DataFrame({'sex': [0, 1, 0, 1], 'age': [20, 30, 40, 50]})
    values = {'sex': 0.5, 'age': 35}
    problems = validate_record(values, X, 'Heart disease')
    assert any('sex' in issue and 'coded values' in issue for issue in problems)
