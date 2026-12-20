# 🫁 Lung Cancer Detection System

Healthcare AI project combining a **CT-scan image classifier** (CNN, TensorFlow/Keras)
with **clinical/lifestyle risk models** (scikit-learn), served in one **Streamlit** app.

![Workflow](assets/workflow.svg)

> ⚠️ **Medical disclaimer:** educational/research demo only. This is not a medical
> device, not clinically validated, and must not be used for diagnosis or treatment
> decisions. Consult qualified clinicians for any health concern.

## Results (real, held-out evaluation)

### A. CT-scan classifier — benign / malignant / normal
- Dataset: IQ-OTH/NCCD, 1,097 images → 1,054 after exact-duplicate removal;
  stratified 70/15/15 split (train 737 / val 158 / **test 159**), seed 42.
- Model: MobileNetV2 transfer learning (frozen ImageNet backbone, trained head,
  augmentation, class weights, early stopping; best epoch 23).
- **Test accuracy 96.86%**; macro precision/recall/F1 0.942/0.943/0.943;
  weighted 0.969/0.969/0.969.
- Per class F1: benign 0.875 (n=16), malignant 0.994 (n=82), normal 0.959 (n=61).
- Confusion matrix: `[[14,0,2],[0,81,1],[2,0,59]]` (benign, malignant, normal).

![CT confusion matrix](outputs/confusion_matrix_ct.svg)
![CT training history](outputs/training_history_ct.svg)

**Limitation:** image-level split — the dataset provides no patient IDs, and slices
from the same patient may appear in both train and test, so 96.86% is likely
optimistic versus truly unseen patients. Single-region dataset (110 cases).

### B. Clinical risk models — Level Low / Medium / High
- Dataset: 1,000 records, 23 features (Age, Gender, Air Pollution, Alcohol use,
  Smoking, Genetic Risk, symptoms, …), target Level (Low 303 / Medium 332 / High 365).
- Models: Logistic Regression, SVM (RBF), Random Forest — preprocessing in
  sklearn Pipelines, hyperparameters tuned by 5-fold CV on the training set only.

**⚠️ Leakage finding (important):** only **152 of the 1,000 rows are unique**
(848 exact duplicates). In a naive stratified 80/20 split, 184 of 200 test rows
have an exact twin in training, and every model scores a meaningless 100%.
The honest headline is **grouped cross-validation by exact duplicate pattern**
(no pattern appears in both train and validation):

| Model | Grouped-CV accuracy | Grouped-CV F1-macro |
|---|---|---|
| Logistic Regression | **95.2%** | **0.950** |
| Random Forest | 94.2% | 0.942 |
| SVM (RBF) | 93.3% | 0.932 |

Even deduplicated, the data is near-separable and clinically odd (e.g. Balanced
Diet correlates +0.71 with Level; Age only +0.06), suggesting synthetic/rule-generated
data. Symptom features mean the models classify current severity, not future risk.
Full details: `outputs/metrics.json`.

![Correlation heatmap](outputs/correlation_heatmap.svg)
![Feature importance](outputs/feature_importance.svg)

## Datasets & provenance
- CT: IQ-OTH/NCCD, Mendeley Data DOI 10.17632/bhmdr45bh2.4 (**CC BY 4.0**);
  downloaded from the author's GitHub repo (see `data/README.md`). Not redistributed here.
- Clinical: public Hugging Face mirror `edcelbogs/lung-cancer-classification`
  of the Kaggle "Cancer Patient Data Sets" (no license stated → raw data not included;
  `src/train_ml.py` re-downloads it).

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```
Tabs: dataset exploration · algorithm comparison + risk prediction form ·
CT-scan upload prediction. Model files live in `models/` (included in the
project zip; binaries are gitignored, so a fresh clone must retrain or copy them in).

## Reproduce training
```bash
python src/train_ml.py    # downloads clinical data, trains LR/SVM/RF, writes outputs/ + models/
python src/train_cnn.py   # expects CT data under data/ct/extracted/ (see data/README.md)
```

## Project structure
```
app.py                        Streamlit app (3 tabs)
src/common.py                 shared constants + preprocessing
src/train_cnn.py              CT CNN training + evaluation
src/train_ml.py               clinical EDA + LR/SVM/RF + honest grouped evaluation
notebooks/                    EDA + ML walkthrough notebook
outputs/                      metrics.json, reports, charts (PNG+SVG)
models/                       cnn_model.keras + *.joblib (in zip, gitignored)
REPORT.md                     paper-style technical report (not a publication)
RESUME_AND_INTERVIEW_GUIDE.md resume bullets + interview Q&A
```

## Limitations
Small single-region CT dataset; image-level (not patient-level) split; frozen
backbone, no fine-tuning; clinical dataset heavily duplicated and probably
synthetic; no external/clinical validation. Research demo only.
