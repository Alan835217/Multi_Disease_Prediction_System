import pandas as pd
from model_training import MODELS, fit_evaluate


def test_classifier_suite_runs_with_mixed_features():
    df = pd.DataFrame({
        "age": list(range(40)),
        "marker": [float(i % 7) if i % 9 else None for i in range(40)],
        "group": ["A" if i % 2 else "B" for i in range(40)],
        "outcome": ["Disease" if i % 3 else "No disease" for i in range(40)],
    })
    result = fit_evaluate(df, "outcome", test_size=0.25, seed=17)
    _, _, _, y_test, encoder, scores, fitted, predictions, errors = result
    assert set(encoder.classes_) == {"Disease", "No disease"}
    assert len(scores) == len(MODELS)
    assert set(fitted) == set(MODELS)
    assert set(predictions) == set(MODELS)
    assert not errors
    assert len(y_test) == 10
    assert scores["F1-score"].between(0, 1).all()


def test_outcome_names_are_readable():
    diabetes = pd.Series([0, 1]).replace({0: "No diabetes", 1: "Diabetes"})
    heart = pd.Series([0, 1]).replace({0: "No heart disease", 1: "Heart disease"})
    assert diabetes.tolist() == ["No diabetes", "Diabetes"]
    assert heart.tolist() == ["No heart disease", "Heart disease"]
