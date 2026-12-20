# Data

Datasets are not redistributed in this repository.

## CT scans — IQ-OTH/NCCD
Benign/malignant/normal lung CT slices. Canonical source: Mendeley Data,
DOI 10.17632/bhmdr45bh2.4, CC BY 4.0. This run downloaded the identical
dataset from the author's GitHub repo
(github.com/hamdalla93/The-IQ-OTHNCCD-lung-cancer-dataset) because the
Mendeley file download was blocked from the training environment.
1,097 images found (benign 120, malignant 561, normal 416).
Expected layout for `src/train_cnn.py`: `data/ct/extracted/<dataset>/` with
class folders (Benign cases / Malignant cases / Normal cases).

## Clinical records — Cancer Patient Data Sets
1,000 records, 23 features, target Level (Low/Medium/High). Downloaded by
`src/train_ml.py` from the public Hugging Face mirror
`edcelbogs/lung-cancer-classification` (no license stated on the mirror, so
raw data is not included here). Only 152 of the 1,000 rows are unique — see
the leakage discussion in the main README.
