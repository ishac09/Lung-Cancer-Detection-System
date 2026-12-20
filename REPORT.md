# Lung Cancer Detection System: CT-Scan Classification and Clinical Risk Modelling

*Technical report — prepared as a project write-up. This document has not been
peer-reviewed or published; do not cite it as a published research paper.*

## Abstract
We built a two-component educational system for lung-cancer-related prediction:
(1) a convolutional neural network classifying lung CT slices as benign,
malignant, or normal, and (2) machine-learning models predicting a three-level
clinical severity label (Low/Medium/High) from 23 clinical and lifestyle
features. Using MobileNetV2 transfer learning on the IQ-OTH/NCCD CT dataset
(1,054 deduplicated images), the CNN reached 96.86% accuracy on a held-out
test set of 159 images (image-level split). On the 1,000-record clinical
dataset, Logistic Regression, SVM, and Random Forest all scored 100% under a
naive split; we show this is an artefact of exact-duplicate leakage (only 152
unique rows) and report grouped cross-validation instead: 95.2% (LR), 94.2%
(RF), and 93.3% (SVM) accuracy. Both components are served in a Streamlit app.

## 1. Introduction
Lung cancer is a leading cause of cancer mortality, and early detection
improves outcomes. Deep learning on CT imaging and ML on clinical risk factors
are complementary decision-support directions. This project implements both,
with emphasis on honest evaluation.

## 2. Data
**CT images.** IQ-OTH/NCCD (Mendeley Data, DOI 10.17632/bhmdr45bh2.4, CC BY 4.0):
1,097 slices (benign 120, malignant 561, normal 416) from 110 cases collected
in Iraq (2019). Exact duplicates (43) were removed before splitting, leaving
1,054 images, split stratified 70/15/15 (737/158/159), seed 42.

**Clinical records.** 1,000 records × 23 features with target Level
(Low 303, Medium 332, High 365), via a public mirror of the Kaggle "Cancer
Patient Data Sets". Only 152 rows are unique; the target correlates most
strongly with Obesity (0.83), Coughing of Blood (0.78), and Alcohol Use (0.72).

## 3. Methods
**CNN.** MobileNetV2 (ImageNet weights, frozen) → global average pooling →
Dense(128, ReLU, L2) → Dropout(0.4) → softmax(3). Inputs 224×224 with in-model
rescaling. Head trained on cached embeddings with 3 augmented copies per
training image (flips, ±12° rotation, zoom, brightness/contrast), balanced
class weights, Adam (lr 5e-4), early stopping on validation loss (best epoch 23).

**Clinical ML.** Stratified 80/20 split; Pipeline preprocessing (Gender
one-hot, standard scaling); Logistic Regression, SVM (RBF, probability
estimates), Random Forest (300 trees); hyperparameters tuned by 5-fold CV
(Grid/Randomized search, F1-macro) on training data only. Because of duplicate
leakage, we additionally evaluated with StratifiedGroupKFold grouped by exact
feature pattern, and on a deduplicated split.

## 4. Results
**CT (test n=159):** accuracy 96.86%; macro P/R/F1 0.942/0.943/0.943; per-class
F1 benign 0.875, malignant 0.994, normal 0.959. Errors concentrate between
benign and normal; malignant recall is 98.8%.

**Clinical:** naive split 100% for all models (leakage artefact; 184/200 test
rows duplicated in train). Grouped CV accuracy: LR 95.2% (F1-macro 0.950),
RF 94.2% (0.942), SVM 93.3% (0.932). Deduplicated test (n=31): LR/RF 100%,
SVM 93.5%.

## 5. Limitations
Image-level CT split may leak patient identity across splits (no patient IDs
available), inflating accuracy; benign test n=16 gives wide uncertainty.
Clinical data appear synthetic/rule-generated, include symptom features (so
the task is severity classification, not risk prediction), and lack a stated
license. No external or clinical validation was performed. The system is an
educational demo, not a diagnostic tool.

## 6. Conclusion
Transfer learning gives strong CT classification from ~1k images, and simple
models perform well on the clinical data once duplicate leakage is controlled.
The main contribution of this project is methodological honesty: deduplication,
grouped evaluation, and clearly stated limitations.

## References
- IQ-OTH/NCCD dataset, Mendeley Data, DOI 10.17632/bhmdr45bh2.4 (CC BY 4.0).
- Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
- Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 2011.
