from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from model_training import (MODELS, fit_evaluate, friendly_target,
                            numeric_feature_bounds, numeric_input_config, validate_record)

ROOT = Path(__file__).parent
DATA = ROOT / 'data'
DATASETS = {
 'Breast cancer': ('breast-cancer.csv','diagnosis','Tumour diagnosis'),
 'Diabetes': ('diabetes.csv','Outcome','Diabetes outcome'),
 'Heart disease': ('heart.csv','target','Heart disease'),
 'Kidney disease': ('kidney_disease.csv','classification','CKD classification'),
 'Thyroid cancer recurrence': ('thyroid.csv','Recurred','Recurrence')
}
st.set_page_config(page_title='Clinica • ML Studio',page_icon='🩺',layout='wide',initial_sidebar_state='expanded')
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history=[]
st.markdown('''<style>
:root{--ink:#eef5ff;--muted:#a9bbcf;--teal:#43c6bd;--line:#2c4055}
html,body,[class*="css"]{font-family:system-ui,sans-serif;color:var(--ink)}
.stApp{background:#0b1420}.block-container{padding-top:1.4rem;max-width:1440px}
[data-testid="stSidebar"]{background:#111f30;color:#f1f6fb}[data-testid="stSidebar"] *{color:#eaf2f8}
[data-testid="stSidebar"] .stRadio label{padding:7px 0}
.hero{background:linear-gradient(115deg,#152b43,#164454 72%,#087f8c);border:1px solid #31546a;border-radius:22px;padding:32px 36px;color:white;margin:0 0 22px;box-shadow:0 12px 32px #0005}
.hero h1{font:800 32px system-ui,sans-serif;margin:5px 0 8px;color:white}.hero p{color:#d3e7ef;margin:0;font-size:15px}.eyebrow{font-size:11px;letter-spacing:2px;text-transform:uppercase;font-weight:700;color:#94dbd5}
.kpi{background:#142235;border:1px solid var(--line);border-radius:16px;padding:17px 19px;box-shadow:0 5px 18px #0002}.kpi small{color:#afc1d4;font-weight:600}.kpi strong{display:block;font:700 24px system-ui,sans-serif;margin-top:7px;color:#f4f8fc}
.panel{background:#142235;border:1px solid var(--line);border-radius:16px;padding:20px 22px;margin-bottom:16px}.subtle{color:var(--muted)}
div[data-testid="stMetric"]{background:#142235;border:1px solid var(--line);padding:14px 16px;border-radius:14px;color:#eef5ff}
div[data-testid="stMetric"] label,div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#eef5ff}
[data-testid="stDataFrame"], [data-testid="stTable"]{background:#142235}
input,textarea{color:#eef5ff!important}
.stButton>button[kind="primary"]{background:#087f8c;border:0;border-radius:10px;font-weight:700;color:white}
hr{border-color:var(--line)}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load_data(name):
    file,target,_=DATASETS[name]
    df=pd.read_csv(DATA/file)
    df=df.drop(columns=['id'],errors='ignore')
    df[target]=friendly_target(name,df[target])
    return df,target

with st.sidebar:
    st.markdown('## 🩺 Clinica')
    st.caption('MULTI-DISEASE ML STUDIO')
    page=st.radio('NAVIGATION',['Overview','Model comparison','Predict','Session summary','Dataset explorer','About & limitations'],label_visibility='collapsed')
    st.divider()
    disease=st.selectbox('Choose dataset',list(DATASETS))
    st.caption('Select a dataset to train and evaluate models for that target.')
    st.divider(); st.caption('Educational research prototype • Not a medical device')

df,target=load_data(disease)
target_label=DATASETS[disease][2]
with st.sidebar:
    test_pct=st.slider('Test set (%)',15,35,20,5)
    seed=st.number_input('Random seed',0,9999,42)
    model_names=list(MODELS)
    chosen=st.multiselect('Algorithms to compare',model_names,default=['Logistic Regression','Decision Tree','Random Forest','Gradient Boosting','Support Vector Machine'])

st.markdown(f'''<div class="hero"><div class="eyebrow">MULTI-DISEASE PREDICTION • ML RESEARCH WORKBENCH</div><h1>Clinical insights, responsibly explored.</h1><p>Train, compare and inspect supervised learning models using the supplied {disease.lower()} dataset.</p></div>''',unsafe_allow_html=True)
if disease=='Heart disease':
    st.info('Heart target convention: this supplied 303-row Cleveland-style CSV uses target 1 for the positive heart-disease class and target 0 for no heart disease; the app preserves that encoding. A model’s response to a particular feature combination does not establish the target definition. Verify the original dataset documentation if your copy came from another source.')
if page=='Overview':
    c1,c2,c3,c4=st.columns(4)
    for col,label,val in [(c1,'Selected dataset',disease),(c2,'Records',f'{len(df):,}'),(c3,'Input features',f'{df.shape[1]-1}'),(c4,'Target classes',str(df[target].nunique()))]:
        col.markdown(f'<div class="kpi"><small>{label}</small><strong>{val}</strong></div>',unsafe_allow_html=True)
    st.write('')
    left,right=st.columns([1.15,1])
    with left:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.subheader('Project at a glance')
        st.write('An interactive machine-learning workbench for five independent health datasets. Each dataset is handled as a separate supervised classification task, with preprocessing learned inside a leakage-safe pipeline.')
        st.markdown('**Workflow**  1. Choose a condition  ·  2. Compare algorithms  ·  3. Inspect errors and class metrics  ·  4. Try a feature-based estimate')
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.subheader('Target balance')
        counts=df[target].astype(str).value_counts().rename_axis('Class').reset_index(name='Records')
        st.dataframe(counts,use_container_width=True,hide_index=True)
        st.caption(f'Target: **{target_label}** (`{target}`) • Missing target values: {df[target].isna().sum()}')
        st.markdown('</div>',unsafe_allow_html=True)
    st.subheader('Available studies')
    cols=st.columns(5)
    for col,(name,(_,coltarget,_)) in zip(cols,DATASETS.items()):
        d,_=load_data(name); col.markdown(f'<div class="kpi"><small>STUDY</small><strong style="font-size:16px">{name}</strong><span class="subtle">{len(d):,} rows · target {coltarget}</span></div>',unsafe_allow_html=True)
elif page=='Model comparison':
    st.subheader('Benchmark supervised classifiers')
    st.write(f'Holdout evaluation for **{disease}** using target **{target}**. Preprocessing is fitted only on the training split; choose algorithms in the sidebar.')
    if not chosen: st.info('Select at least one algorithm in the sidebar.'); st.stop()
    with st.spinner('Training models and evaluating holdout performance…'):
        X,Xtr,Xte,yte,enc,scores,fitted,preds,errors=fit_evaluate(df,target,test_pct/100,int(seed),chosen)
    if errors:
        for model_name, error_text in errors.items(): st.warning(f'{model_name} could not be trained: {error_text}')
    if scores.empty: st.error('No selected model completed training.'); st.stop()
    scores=scores.sort_values('F1-score',ascending=False).reset_index(drop=True)
    m1,m2,m3=st.columns(3); m1.metric('Top model by weighted F1',scores.iloc[0]['Algorithm']); m2.metric('Weighted F1',f"{scores.iloc[0]['F1-score']:.3f}"); m3.metric('Holdout records',len(yte))
    st.subheader('Side-by-side scorecard')
    st.dataframe(scores.style.format({c:'{:.3f}' for c in scores.columns if c not in ('Algorithm',)}).background_gradient(subset=['F1-score','Accuracy'],cmap='GnBu'),use_container_width=True,hide_index=True)
    st.download_button('Download comparison CSV',scores.to_csv(index=False).encode(),f'{disease.lower().replace(" ","_")}_model_comparison.csv','text/csv')
    st.subheader('Metric comparison')
    chart=scores.set_index('Algorithm')[['Accuracy','Precision','Recall','F1-score','ROC-AUC']].sort_values('F1-score')
    st.bar_chart(chart,height=340)
    pick=st.selectbox('Inspect model diagnostics',scores['Algorithm'].tolist(),index=0)
    pred,prob=preds[pick]
    a,b=st.columns(2)
    with a:
        st.markdown('#### Confusion matrix')
        fig,ax=plt.subplots(figsize=(6,4)); sns.heatmap(confusion_matrix(yte,pred,labels=np.arange(len(enc.classes_))),annot=True,fmt='d',cmap='GnBu',xticklabels=enc.classes_,yticklabels=enc.classes_,ax=ax); ax.set_xlabel('Predicted');ax.set_ylabel('Actual');fig.tight_layout();st.pyplot(fig);plt.close(fig)
    with b:
        st.markdown('#### Per-class report')
        report=classification_report(yte,pred,labels=np.arange(len(enc.classes_)),target_names=[str(x) for x in enc.classes_],output_dict=True,zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3),use_container_width=True)
    st.caption('Scores depend on the selected holdout split and dataset quality. They are not clinical validation results.')
elif page=='Predict':
    st.subheader('Explore a single-record model estimate')
    st.warning('For education and software demonstration only. This output is not a diagnosis, screening result, or substitute for a qualified clinician.')
    if not chosen: st.info('Choose at least one algorithm in the sidebar.'); st.stop()
    with st.spinner('Training models on the selected training split…'):
        X,Xtr,Xte,yte,enc,scores,fitted,preds,errors=fit_evaluate(df,target,test_pct/100,int(seed),chosen)
    if errors:
        for model_name, error_text in errors.items(): st.warning(f'{model_name} could not be trained: {error_text}')
    if not fitted: st.error('Models could not be trained.'); st.stop()
    option=st.selectbox('Prediction model',scores.sort_values('F1-score',ascending=False)['Algorithm'].tolist())
    pipe=fitted[option]
    st.caption('Inputs are restricted to values seen in the selected dataset. For numeric fields, the displayed bounds are dataset limits; low-cardinality coded fields are dropdowns.')
    if disease=='Diabetes':
        st.info('In this dataset, zero in Glucose, BloodPressure, SkinThickness, Insulin, or BMI represents a missing measurement. The form rejects zero for these fields.')
    bounds=numeric_feature_bounds(X)
    with st.form('prediction_form'):
        vals={}; cols=st.columns(3)
        for i,col in enumerate(X.columns):
            series=X[col]; widget=cols[i%3]
            if pd.api.types.is_numeric_dtype(series):
                clean_values=series.dropna()
                unique=sorted(clean_values.unique().tolist())
                unique=[v.item() if hasattr(v,'item') else v for v in unique]
                if len(unique)<=12:
                    vals[col]=widget.selectbox(f'{col} · coded value',unique,key='pred_'+col)
                else:
                    low,high=bounds[col]
                    input_args=numeric_input_config(series)
                    vals[col]=widget.number_input(
                        f'{col} ({low:g}–{high:g})', **input_args, key='pred_'+col
                    )
            else:
                options=sorted(series.dropna().astype(str).unique().tolist())
                if not options: options=['Unknown']
                vals[col]=widget.selectbox(col,options,key='pred_'+col)
        submit=st.form_submit_button('Generate educational estimate',type='primary')
    if submit:
        input_issues=validate_record(vals,X,disease)
        if input_issues:
            st.error('Please correct the input values before generating an estimate.')
            for issue in input_issues: st.write(f'- {issue}')
        else:
            row=pd.DataFrame([vals],columns=X.columns); prediction=pipe.predict(row)[0]; label=str(enc.inverse_transform([prediction])[0])
            probabilities=pipe.predict_proba(row)[0] if hasattr(pipe,'predict_proba') else None
            confidence=float(probabilities[prediction]) if probabilities is not None else None
            st.markdown(f'### Model output: **{label}**')
            if probabilities is not None:
                probdf=pd.DataFrame({'Class':enc.classes_.astype(str),'Model probability':probabilities}).sort_values('Model probability',ascending=False)
                st.dataframe(probdf.style.format({'Model probability':'{:.1%}'}),hide_index=True,use_container_width=True)
                st.bar_chart(probdf.set_index('Class'))
            # Save only a prediction summary (no entered feature values) in this Streamlit session's memory.
            st.session_state.prediction_history.append({
                'Recorded at':datetime.now().astimezone().isoformat(timespec='seconds'),
                'Study':disease,
                'Model':option,
                'Predicted class':label,
                'Top-class probability (uncalibrated)':confidence,
            })
            st.success('Prediction summary added to this session. Open Session summary to review or download it.')
            st.caption(f'Model: {option} • This is an uncalibrated model output, not a clinical risk estimate.')
elif page=='Session summary':
    st.subheader('Prediction session summary')
    st.caption('This page records the model outputs from this Streamlit session only. It does not save the feature values you entered or write the history to disk.')
    history=st.session_state.prediction_history
    if not history:
        st.info('No predictions have been recorded in this session yet. Make a prediction from the Predict page to see it here.')
    else:
        history_df=pd.DataFrame(history)
        m1,m2,m3=st.columns(3)
        m1.metric('Predictions in this session',len(history_df))
        m2.metric('Studies tested',history_df['Study'].nunique())
        m3.metric('Models used',history_df['Model'].nunique())
        st.dataframe(history_df.iloc[::-1],use_container_width=True,hide_index=True)
        st.download_button('Download session summary (CSV)',history_df.to_csv(index=False).encode('utf-8'),file_name='clinica_prediction_session.csv',mime='text/csv')
        st.download_button('Download session summary (JSON)',history_df.to_json(orient='records',indent=2).encode('utf-8'),file_name='clinica_prediction_session.json',mime='application/json')
        if st.button('Clear this session history'):
            st.session_state.prediction_history=[]
            st.rerun()
        st.warning('These are model outputs, not verified diagnoses. The displayed probabilities are uncalibrated estimates.')
elif page=='Dataset explorer':
    st.subheader('Dataset explorer')
    st.write(f'**{len(df):,} rows × {df.shape[1]} columns** • target column: `{target}`')
    q1,q2,q3=st.columns(3); q1.metric('Duplicate rows',int(df.duplicated().sum()));q2.metric('Missing cells',int(df.isna().sum().sum()));q3.metric('Features with missing values',int((df.isna().sum()>0).sum()))
    with st.expander('Preview records',expanded=True): st.dataframe(df.head(100),use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown('#### Missingness by feature'); miss=(df.isna().mean()*100).sort_values(ascending=False); st.bar_chart(miss[miss>0],height=300)
    with c2:
        st.markdown('#### Feature types'); st.dataframe(pd.DataFrame({'dtype':df.dtypes.astype(str),'missing':df.isna().sum(),'unique':df.nunique(dropna=True)}),use_container_width=True)
    st.download_button('Download selected dataset CSV',df.to_csv(index=False).encode(),DATASETS[disease][0],'text/csv')
else:
    st.subheader('About this project')
    st.markdown('''### What is included
- Five supplied, independent disease datasets with dataset-specific outcome labels.
- Eight supervised classification approaches: Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, SVM and Gaussian Naive Bayes.
- Imputation, numeric scaling and categorical one-hot encoding inside sklearn pipelines; holdout split with optional stratification.
- Weighted accuracy, precision, recall, F1 and ROC-AUC where calculable; confusion matrix and per-class report.
- Exploratory data view and a form to run a selected fitted model on user-entered feature values.

### Important limitations
This application is a **portfolio/education demonstration**, not a validated clinical system or medical device. The source datasets may be small, old, biased, synthetic/processed, or collected under conditions unlike real-world care. Holdout metrics are not evidence of clinical utility, fairness, calibration, or external validity. A user-entered record may be out of distribution, and probabilities are not calibrated individual risks. Do not use outputs to diagnose, treat, triage, or make care decisions. Seek qualified medical advice. Feature values entered in the form are not added to history or written to disk; the selected study, model, predicted class, and uncalibrated probability are kept in Streamlit session memory for the session summary. You can clear this history from that page.''')
    st.markdown('### Reproducibility & methodology')
    st.write('A configurable random seed is used for the train/test split and applicable models. Any imputation, encoding, and scaling is trained on the training split through a Pipeline to reduce preprocessing leakage. Model selection based on this same test set can still overfit the benchmark; robust research requires cross-validation, a locked final test cohort, external validation, subgroup analysis, and clinical governance.')
    st.markdown('### Dataset target definitions')
    st.dataframe(pd.DataFrame([{'Study':k,'Target column':v[1],'Target meaning':v[2]} for k,v in DATASETS.items()]),hide_index=True,use_container_width=True)
    st.markdown('### Project source files')
    st.markdown('The ML implementation is in **`model_training.py`**; the Streamlit interface is in **`app.py`**. A guided, runnable notebook is included at **`notebooks/multi_disease_model_comparison.ipynb`**. See `PROJECT_GUIDE.md` for a quick file map.')
    with st.expander('View the model training implementation'):
        st.code((ROOT / 'model_training.py').read_text(), language='python')
st.divider(); st.caption('CLINICA ML STUDIO · Research & learning only · Not intended for clinical use')
