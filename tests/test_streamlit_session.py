from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app.py'


def test_prediction_is_summarized_and_exportable_for_current_session():
    app = AppTest.from_file(str(APP)).run(timeout=45)
    app.radio[0].set_value('Predict').run(timeout=60)
    app.button[0].click().run(timeout=60)
    assert not app.exception
    assert any('added to this session' in message.value for message in app.success)

    history = app.session_state['prediction_history']
    assert len(history) == 1
    assert set(history[0]) == {
        'Recorded at', 'Study', 'Model', 'Predicted class',
        'Top-class probability (uncalibrated)',
    }

    app.radio[0].set_value('Session summary').run(timeout=45)
    assert not app.exception
    assert any(metric.label == 'Predictions in this session' and metric.value == '1'
               for metric in app.metric)
    assert {button.label for button in app.get('download_button')} >= {
        'Download session summary (CSV)', 'Download session summary (JSON)'
    }
