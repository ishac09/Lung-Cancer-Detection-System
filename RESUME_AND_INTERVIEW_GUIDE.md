# Resume & Interview Guide — Lung Cancer Detection System

## Resume entry (paste-ready, real numbers)

**Lung Cancer Detection System — Healthcare AI** | Python, TensorFlow, Keras, scikit-learn, Streamlit
GitHub: https://github.com/ishac09/Lung-Cancer-Detection-System

- Built a CNN CT-scan classifier (benign/malignant/normal) using MobileNetV2
  transfer learning on 1,054 deduplicated IQ-OTH/NCCD images, with augmentation,
  class weights, and early stopping; achieved **96.86% held-out test accuracy**
  (macro F1 0.943, n=159).
- Trained Logistic Regression, SVM, and Random Forest risk models on 1,000
  patient records with 23 clinical/lifestyle features (correlation analysis,
  pipeline preprocessing, CV hyperparameter tuning); detected exact-duplicate
  leakage (only 152 unique rows) and reported honest grouped-CV accuracy —
  **Logistic Regression 95.2%, Random Forest 94.2%, SVM 93.3%** — instead of the
  inflated 100% naive-split score.
- Delivered an interactive Streamlit app with dataset exploration, algorithm
  comparison, a risk-prediction form, and CNN scan upload with confidence scores;
  wrote a paper-style technical report (REPORT.md) documenting methods and limitations.

**Do not claim:** 98% CNN / 95% LR / 97% SVM from any template, or a "published
research paper" — REPORT.md is an unpublished technical report. If you later
submit/publish it, update the bullet then.

## 60-second pitch
"Two models, one app. For CT scans I used MobileNetV2 transfer learning on about
a thousand deduplicated IQ-OTH/NCCD images and got 96.9% on a held-out test set,
with the caveat that the split is image-level, not patient-level. For clinical
records I compared Logistic Regression, SVM, and Random Forest — and found the
dataset is mostly exact duplicates, so the naive 100% score is leakage; grouped
cross-validation gives an honest 95% for Logistic Regression. Both are served in
Streamlit with exploration, comparison, and prediction tabs."

## Interview Q&A
- **Why transfer learning?** ~1k images is too few to train a deep CNN from
  scratch; frozen ImageNet features + a small trained head generalises better
  and trains in minutes on CPU. Trade-off: features aren't lung-specific;
  fine-tuning the last blocks is the next step.
- **Why is CT accuracy maybe optimistic?** Slices from the same patient can be
  in train and test (no patient IDs in the dataset). Patient-level splitting
  and external validation are needed before any clinical claim.
- **What leakage did you find in the clinical data?** 848/1,000 rows are exact
  duplicates; 184/200 naive test rows appear in train → 100% scores. Fix:
  group CV by duplicate pattern / deduplicate before splitting.
- **LR vs SVM vs RF?** LR won grouped CV (95.2%), is smallest and interpretable
  (coefficients); SVM close behind but needs scaling and gives less direct
  interpretation; RF captures interactions and gives feature importance.
- **Class imbalance?** CT benign is only 120/1,097 → class weights, stratified
  splits, per-class/macro metrics instead of accuracy alone.
- **Why precision/recall/F1, not just accuracy?** Missing a malignant case
  (false negative) is far costlier than a false alarm; malignant recall was 98.8%.
- **Medical AI limitations?** No clinical validation, single-region data,
  synthetic-looking clinical data, symptom features = severity not future risk,
  no calibration/fairness analysis. Demo only, with disclaimers in the app.
- **Preprocessing leakage?** Scaling/encoding inside sklearn Pipelines fit on
  train folds only; tuning by CV on train; test touched once.

## Before interviews — checklist
- [ ] Unzip project, `pip install -r requirements.txt`, `streamlit run app.py`
- [ ] Upload a CT image in tab 3; try the risk form in tab 2 with extreme values
- [ ] Re-run `python src/train_ml.py` once yourself; skim `src/train_cnn.py`
- [ ] Be able to explain: transfer learning, duplicate leakage, grouped CV,
      patient-level split, macro vs weighted F1
