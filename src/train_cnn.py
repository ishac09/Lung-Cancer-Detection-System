#!/usr/bin/env python3
"""Train CT-scan CNN (MobileNetV2 transfer learning) on IQ-OTH/NCCD.

Memory-careful: frozen backbone is run once (batch 16) to cache 1280-d
embeddings for original + augmented training images; only the small head
is trained on embeddings. The saved model is end-to-end image->prediction.
"""
import os, json, hashlib, random, csv, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance

SEED = 42
random.seed(SEED); np.random.seed(SEED)
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"; OUT.mkdir(exist_ok=True)
MODELS = BASE / "models"; MODELS.mkdir(exist_ok=True)
DATA_ROOT = next((BASE / "data/ct/extracted").glob("*"))
FOLDER_TO_CLASS = {"Bengin cases": "benign", "Malignant cases": "malignant",
                   "Normal cases": "normal"}
CLASSES = ["benign", "malignant", "normal"]
IMG = 224
BATCH = 16
N_AUG = 3          # augmented copies per training image (train split only)
MAX_EPOCHS = 60

# ---------- 1. inventory, validity, exact-duplicate removal (pre-split) ----------
records, seen, dupes = [], {}, 0
raw_counts = {}
for folder, cls in FOLDER_TO_CLASS.items():
    files = sorted((DATA_ROOT / folder).glob("*"))
    raw_counts[cls] = len(files)
    for f in files:
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in seen:
            dupes += 1
            continue
        seen[h] = str(f)
        with Image.open(f) as im:
            im.verify()
        records.append({"path": str(f), "label": CLASSES.index(cls),
                        "class": cls, "md5": h})
print("raw", raw_counts, "unique", len(records), "dupes removed", dupes, flush=True)
dedup_counts = {c: sum(r["class"] == c for r in records) for c in CLASSES}
print("dedup", dedup_counts, flush=True)

# ---------- 2. stratified 70/15/15 split, seed 42 ----------
from sklearn.model_selection import train_test_split
idx = np.arange(len(records)); y_all = np.array([r["label"] for r in records])
tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=SEED,
                                   stratify=y_all)
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, random_state=SEED,
                                  stratify=y_all[tmp_idx])
splits = {"train": tr_idx, "val": va_idx, "test": te_idx}
for name, ii in splits.items():
    print(name, len(ii), {CLASSES[k]: int((y_all[ii] == k).sum()) for k in range(3)}, flush=True)

# ---------- 3. frozen MobileNetV2 embedding extraction ----------
import tensorflow as tf
tf.random.set_seed(SEED)
try:
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
except Exception as e:
    print("thread config:", e)
backbone = tf.keras.applications.MobileNetV2(
    input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
backbone.trainable = False
gap = tf.keras.layers.GlobalAveragePooling2D()

def load_img(path):
    with Image.open(path) as im:
        return im.convert("RGB").resize((IMG, IMG), Image.BILINEAR)

def augment(im, rng):
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    im = im.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR,
                   fillcolor=(0, 0, 0))
    # zoom via centre crop (0.88-1.0) then resize back
    frac = rng.uniform(0.88, 1.0)
    w, h = im.size; cw, ch = int(w * frac), int(h * frac)
    x0 = rng.randint(0, w - cw); y0 = rng.randint(0, h - ch)
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((IMG, IMG), Image.BILINEAR)
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.9, 1.1))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.9, 1.1))
    return im

def embed(items):
    """items: list of PIL images -> (n,1280) float32 embeddings, batch 16."""
    out = []
    for i in range(0, len(items), BATCH):
        batch = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                          for im in items[i:i + BATCH]])
        feats = backbone(batch, training=False)
        out.append(gap(feats).numpy().astype(np.float32))
    return np.concatenate(out)

t0 = time.time()
emb = {}
for name in ("val", "test"):
    imgs = [load_img(records[i]["path"]) for i in splits[name]]
    emb[name] = embed(imgs); del imgs
    print(name, "embeddings", emb[name].shape, f"{time.time()-t0:.0f}s", flush=True)

# train: original + N_AUG augmented copies, processed in chunks to bound RAM
rng = random.Random(SEED)
train_embs, train_labels = [], []
tr = splits["train"]
for start in range(0, len(tr), 64):
    chunk = tr[start:start + 64]
    imgs, labels = [], []
    for i in chunk:
        base = load_img(records[i]["path"])
        imgs.append(base); labels.append(records[i]["label"])
        for _ in range(N_AUG):
            imgs.append(augment(base.copy(), rng)); labels.append(records[i]["label"])
    train_embs.append(embed(imgs)); train_labels.extend(labels)
    del imgs
    print(f"train chunk {start+len(chunk)}/{len(tr)} {time.time()-t0:.0f}s", flush=True)
X_tr = np.concatenate(train_embs); y_tr = np.array(train_labels)
del train_embs
X_va, y_va = emb["val"], y_all[va_idx]
X_te, y_te = emb["test"], y_all[te_idx]
print("X_tr", X_tr.shape, "X_va", X_va.shape, "X_te", X_te.shape, flush=True)

# ---------- 4. train head on embeddings ----------
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight("balanced", classes=np.arange(3),
                          y=y_all[tr_idx])  # from original train counts
class_weight = {int(k): float(v) for k, v in enumerate(cw)}
print("class_weight", class_weight, flush=True)

def build_head():
    inp = tf.keras.Input(shape=(1280,), name="embedding")
    x = tf.keras.layers.Dense(128, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                              name="head_dense")(inp)
    x = tf.keras.layers.Dropout(0.4, name="head_dropout")(x)
    out = tf.keras.layers.Dense(3, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inp, out, name="head")

head = build_head()
head.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
             loss="sparse_categorical_crossentropy", metrics=["accuracy"])
es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                      restore_best_weights=True)
hist = head.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=MAX_EPOCHS,
                batch_size=32, class_weight=class_weight, callbacks=[es],
                verbose=2)
epochs_run = len(hist.history["loss"])
print("epochs_run", epochs_run, flush=True)

# ---------- 5. assemble + save end-to-end model ----------
inp = tf.keras.Input(shape=(IMG, IMG, 3), name="ct_image")
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(inp)
x = backbone(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
x = tf.keras.layers.Dense(128, activation="relu", name="head_dense")(x)
x = tf.keras.layers.Dropout(0.4, name="head_dropout")(x)
out = tf.keras.layers.Dense(3, activation="softmax", name="predictions")(x)
model = tf.keras.Model(inp, out, name="lung_ct_mobilenetv2")
model.get_layer("head_dense").set_weights(head.get_layer("head_dense").get_weights())
model.get_layer("predictions").set_weights(head.get_layer("predictions").get_weights())
model.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model_path = MODELS / "cnn_model.keras"
model.save(model_path)
print("saved", model_path, model_path.stat().st_size, flush=True)

# ---------- 6. held-out test evaluation (head on cached test embeddings;
#              identical weights/preprocessing to saved end-to-end model) ----
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
probs = head.predict(X_te, batch_size=32, verbose=0)
y_pred = probs.argmax(axis=1)
acc = float(accuracy_score(y_te, y_pred))
report = classification_report(y_te, y_pred, target_names=CLASSES,
                               output_dict=True, zero_division=0)
cm = confusion_matrix(y_te, y_pred, labels=[0, 1, 2])
print("TEST accuracy", acc)
print(classification_report(y_te, y_pred, target_names=CLASSES, zero_division=0))
print(cm)

# classification report CSV
with open(OUT / "classification_report_ct.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "precision", "recall", "f1_score", "support"])
    for c in CLASSES + ["macro avg", "weighted avg"]:
        r = report[c]
        w.writerow([c, round(r["precision"], 4), round(r["recall"], 4),
                    round(r["f1-score"], 4), int(r["support"])])

# ---------- 7. plots ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.5, 4.8))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"CT confusion matrix (test n={len(y_te)}, acc={acc:.3f})")
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix_ct.png", dpi=200)
fig.savefig(OUT / "confusion_matrix_ct.svg")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
ep = range(1, epochs_run + 1)
axes[0].plot(ep, hist.history["loss"], label="train")
axes[0].plot(ep, hist.history["val_loss"], label="val")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()
axes[0].set_title("Loss")
axes[1].plot(ep, hist.history["accuracy"], label="train")
axes[1].plot(ep, hist.history["val_accuracy"], label="val")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend()
axes[1].set_title("Accuracy")
fig.tight_layout()
fig.savefig(OUT / "training_history_ct.png", dpi=200)
fig.savefig(OUT / "training_history_ct.svg")
plt.close(fig)

# ---------- 8. metrics JSON + held-out sample paths ----------
def per_class(key):
    return {c: float(report[c][key]) for c in CLASSES}
test_samples = []
for pos, i in enumerate(te_idx[:12]):
    test_samples.append({
        "path": records[i]["path"],
        "relative_path": str(Path(records[i]["path"]).relative_to(BASE)),
        "true_label": CLASSES[int(y_te[pos])],
        "pred_label": CLASSES[int(y_pred[pos])],
        "probabilities": {CLASSES[k]: float(probs[pos][k]) for k in range(3)},
    })
# full test predictions CSV for verification
with open(OUT / "test_predictions_ct.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "true_label", "pred_label",
                "p_benign", "p_malignant", "p_normal"])
    for pos, i in enumerate(te_idx):
        w.writerow([records[i]["path"], CLASSES[int(y_te[pos])],
                    CLASSES[int(y_pred[pos])]] +
                   [round(float(probs[pos][k]), 6) for k in range(3)])

metrics = {
    "task": "Lung CT classification (benign / malignant / normal)",
    "classes": CLASSES,
    "dataset": {
        "name": "IQ-OTH/NCCD lung cancer dataset",
        "source_used": "Author's public GitHub repo archive: "
                       "https://github.com/hamdalla93/The-IQ-OTHNCCD-lung-cancer-dataset "
                       "(codeload zip of main branch, downloaded without credentials)",
        "canonical_source": "Mendeley Data, DOI 10.17632/bhmdr45bh2.4 "
                            "(alyasriy & AL-Huseiny, 2023); Mendeley metadata API "
                            "was reachable and lists this GitHub repo as a related "
                            "link, but the Mendeley file download returned a "
                            "Cloudflare 403 challenge from this VM, so the author's "
                            "GitHub copy was used instead",
        "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International) "
                   "per Mendeley Data record data_licence",
        "described_total_images": 1190,
        "actual_image_files": int(sum(raw_counts.values())),
        "raw_counts_per_class": raw_counts,
        "exact_duplicates_removed_md5": int(dupes),
        "dedup_counts_per_class": dedup_counts,
        "unique_images_used": len(records),
        "note": "Dataset description says 1190 images / 110 cases; the distributed "
                "folders contain 1097 image files (120 benign, 561 malignant, "
                "416 normal). All images verified readable RGB JPEGs, mostly 512x512.",
    },
    "split": {
        "method": "stratified image-level split after MD5 dedup, seed 42, 70/15/15",
        "counts": {name: {"total": int(len(ii)),
                          **{CLASSES[k]: int((y_all[ii] == k).sum())
                             for k in range(3)}}
                   for name, ii in splits.items()},
    },
    "config": {
        "backbone": "MobileNetV2 ImageNet, frozen (include_top=False)",
        "input_size": [IMG, IMG, 3],
        "preprocessing": "resize 224x224 bilinear, rescale x/127.5-1 (in-model)",
        "head": "GlobalAveragePooling -> Dense(128, relu, L2 1e-4) -> "
                "Dropout(0.4) -> Dense(3, softmax)",
        "training": "head trained on cached frozen-backbone embeddings",
        "augmentation": f"{N_AUG} augmented copies per training image "
                        "(h-flip, rotation +-12deg, centre-crop zoom 0.88-1.0, "
                        "brightness/contrast +-10%); val/test unaugmented",
        "optimizer": "Adam lr=5e-4", "loss": "sparse categorical crossentropy",
        "batch_size_head": 32, "batch_size_embedding_extraction": BATCH,
        "max_epochs": MAX_EPOCHS, "epochs_run": int(epochs_run),
        "early_stopping": "monitor val_loss, patience 8, restore best weights",
        "class_weight_balanced": class_weight,
        "seed": SEED,
    },
    "test_metrics": {
        "n_test": int(len(y_te)),
        "accuracy": acc,
        "precision_per_class": per_class("precision"),
        "recall_per_class": per_class("recall"),
        "f1_per_class": per_class("f1-score"),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "support_per_class": {c: int(report[c]["support"]) for c in CLASSES},
    },
    "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
    "model_file": "cnn_model.keras",
    "model_size_bytes": int(model_path.stat().st_size),
    "held_out_test_samples": test_samples,
    "limitations": [
        "Image-level (not patient-level) split: slices from the same patient "
        "may appear in train/val/test, so test metrics are likely optimistic "
        "relative to unseen patients. Patient IDs are not provided.",
        "Small, single-region dataset (110 cases, Iraq, fall 2019); benign "
        "class is small after dedup.",
        "Research/demo model only - not a medical device, not for diagnosis.",
    ],
}
with open(OUT / "ct_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics["test_metrics"], indent=2))
print("DONE", f"{time.time()-t0:.0f}s")
