"""Lung Cancer Detection System — Streamlit app (educational demo)."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import BASE, CT_CLASSES, CLINICAL_LEVELS, DISCLAIMER, load_metrics, preprocess_ct_image, top_k

st.set_page_config(page_title="Lung Cancer Detection System", layout="wide")
st.title("🫁 Lung Cancer Detection System")
st.warning(DISCLAIMER)
metrics = load_metrics()
tab1, tab2, tab3 = st.tabs(["📊 Dataset exploration", "🧮 Clinical risk models", "🩻 CT-scan classifier"])

def show_chart(name, caption):
    for ext in ("png", "svg"):
        p = BASE / "outputs" / f"{name}.{ext}"
        if p.exists():
            st.image(str(p), caption=caption); return
    st.info(f"Chart {name} not found — run the training scripts to regenerate outputs.")

with tab1:
    st.header("Clinical dataset exploration")
    st.write("1,000 patient records, 23 clinical/lifestyle features, target Level "
             "(Low 303 / Medium 332 / High 365). Only 152 rows are unique — "
             "see the leakage discussion in the README before trusting naive scores.")
    c1, c2 = st.columns(2)
    with c1: show_chart("target_distribution", "Target distribution")
    with c2: show_chart("correlation_with_target", "Feature correlation with Level")
    show_chart("correlation_heatmap", "Correlation heatmap")
    p = BASE / "outputs" / "feature_vs_target_summary.csv"
    if p.exists(): st.dataframe(pd.read_csv(p), use_container_width=True)
    st.header("CT dataset")
    st.write("IQ-OTH/NCCD: 1,097 CT images (benign 120, malignant 561, normal 416); "
             "1,054 after exact-duplicate removal. Image-level split — slices from "
             "the same patient may cross splits, so accuracy is likely optimistic.")

with tab2:
    st.header("Algorithm comparison (honest evaluation)")
    st.write("Naive 80/20 split: all models score 100% — but 184/200 test rows are exact "
             "duplicates of training rows. Headline below is grouped cross-validation "
             "by duplicate pattern, which prevents that leakage.")
    rows = [
        {"Model": "Logistic Regression", "Grouped-CV accuracy": 0.952, "Grouped-CV F1-macro": 0.950},
        {"Model": "Random Forest", "Grouped-CV accuracy": 0.942, "Grouped-CV F1-macro": 0.942},
        {"Model": "SVM (RBF)", "Grouped-CV accuracy": 0.933, "Grouped-CV F1-macro": 0.932},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1: show_chart("feature_importance", "Random Forest feature importance")
    with c2: show_chart("logreg_coefficients", "Logistic Regression coefficients")
    st.subheader("Risk-level prediction")
    schema_p = BASE / "outputs" / "feature_schema.json"
    model_p = BASE / "models" / "logistic_regression.joblib"
    if not model_p.exists() or not schema_p.exists():
        st.info("ML model not found in models/. Run `python src/train_ml.py` to train it. "
                "No prediction is shown without a real model.")
    else:
        schema = json.loads(schema_p.read_text())
        values = {}
        cols = st.columns(3)
        for i, f in enumerate(schema["features"]):
            with cols[i % 3]:
                if f.get("type") == "categorical":
                    values[f["name"]] = st.selectbox(f["label"], f["categories"],
                        index=f["categories"].index(f["default"]) if f.get("default") in f["categories"] else 0)
                else:
                    values[f["name"]] = st.slider(f["label"], int(f["min"]), int(f["max"]), int(f["default"]))
        if st.button("Predict risk level"):
            import joblib
            model = joblib.load(model_p)
            X = pd.DataFrame([values])[schema["feature_order"]]
            proba = model.predict_proba(X)[0]
            for label, p in top_k(proba, CLINICAL_LEVELS):
                st.write(f"**{label}**: {p:.1%}"); st.progress(float(p))
            st.caption(DISCLAIMER)

with tab3:
    st.header("CT-scan classification (benign / malignant / normal)")
    st.write("MobileNetV2 transfer learning; held-out test accuracy 96.86% (n=159, "
             "image-level split — see limitations).")
    show_chart("confusion_matrix_ct", "CT confusion matrix (test set)")
    model_p = BASE / "models" / "cnn_model.keras"
    uploaded = st.file_uploader("Upload a CT slice (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if not model_p.exists():
        st.info("CNN model not found in models/. It is included in the project zip; "
                "or retrain with `python src/train_cnn.py`. No prediction without a real model.")
    elif uploaded is not None:
        from tensorflow import keras
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded scan", width=320)
        model = keras.models.load_model(model_p)
        proba = model.predict(preprocess_ct_image(img), verbose=0)[0]
        for label, p in top_k(proba, CT_CLASSES):
            st.write(f"**{label}**: {p:.1%}"); st.progress(float(p))
        st.caption(DISCLAIMER)
