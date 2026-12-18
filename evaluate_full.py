import os, re
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, roc_auc_score, log_loss,
    matthews_corrcoef, cohen_kappa_score
)

# ===== CONFIGURATION =====
BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
RUN_TAG = "full_eval_1"          # har run pe badal dena

MODEL_PATH = os.path.join(BASE_DIR, "training_artifacts", "final_model_consolidated.keras")
TRAIN_CSV       = os.path.join(BASE_DIR, "train_consolidated.csv")
EVAL_CSV        = os.path.join(BASE_DIR, "val_consolidated.csv")
CLASS_LIST_FILE = os.path.join(BASE_DIR, "class_list_consolidated.txt")
BATCH_SIZE = 16

for p in [MODEL_PATH, TRAIN_CSV, EVAL_CSV, CLASS_LIST_FILE]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Ye file nahi mili: {p}")

# ===== CLASSES =====
with open(CLASS_LIST_FILE, "r", encoding="utf-8") as f:
    class_names = [l.strip() for l in f if l.strip()]
class_to_idx = {n: i for i, n in enumerate(class_names)}
num_classes = len(class_names)
print(f"{num_classes} classes: {class_names}")

# ===== MODEL =====
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = tuple(model.input_shape[1:3])
print("Image size (model se):", IMG_SIZE)

preprocess_input = tf.keras.applications.efficientnet.preprocess_input

def load_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = preprocess_input(tf.cast(img, tf.float32))
    return img, label

def get_predictions(csv_path):
    df = pd.read_csv(csv_path)
    df["label_idx"] = df["Disease_label"].map(class_to_idx)
    if df["label_idx"].isnull().any():
        bad = df[df["label_idx"].isnull()]["Disease_label"].unique()
        raise ValueError(f"{csv_path} mein unknown labels: {bad}")
    ds = tf.data.Dataset.from_tensor_slices((df["filepath"].values, df["label_idx"].values))
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)   # no shuffle, no augmentation
    probs = model.predict(ds, verbose=1)
    return df, df["label_idx"].values, probs

def metrics_from(y_t, probs):
    y_p = probs.argmax(1)
    onehot = np.eye(num_classes)[y_t]
    p, r, f1, _ = precision_recall_fscore_support(y_t, y_p, average="macro", zero_division=0)
    return {
        "samples": len(y_t),
        "accuracy": accuracy_score(y_t, y_p),
        "precision_macro": p, "recall_macro": r, "f1_macro": f1,
        "f1_weighted": precision_recall_fscore_support(y_t, y_p, average="weighted", zero_division=0)[2],
        "roc_auc_ovr": roc_auc_score(onehot, probs, multi_class="ovr"),
        "log_loss": log_loss(y_t, probs, labels=list(range(num_classes))),
        "kappa": cohen_kappa_score(y_t, y_p),
        "mcc": matthews_corrcoef(y_t, y_p),
    }

# ===== TRAIN + TEST PREDICTIONS =====
print("\n--- Train set ---")
train_df, y_train, p_train = get_predictions(TRAIN_CSV)
print("\n--- Test/Val set ---")
test_df, y_true, y_probs = get_predictions(EVAL_CSV)
y_pred = y_probs.argmax(1)
y_conf = y_probs.max(1)

# ===== SUMMARY TABLE =====
summary = pd.DataFrame({"train": metrics_from(y_train, p_train),
                        "test":  metrics_from(y_true, y_probs)})
summary["gap (train-test)"] = summary["train"] - summary["test"]
print("\n" + "=" * 60 + "\nTRAIN vs TEST SUMMARY\n" + "=" * 60)
print(summary.round(4))
summary.round(4).to_csv(os.path.join(BASE_DIR, f"train_test_summary_{RUN_TAG}.csv"))

# ===== BIAS / VARIANCE =====
bias = 1 - summary.loc["accuracy", "train"]
var  = summary.loc["accuracy", "train"] - summary.loc["accuracy", "test"]
if bias > 0.15 and var < 0.10:      verdict = "High bias (underfitting)"
elif bias <= 0.15 and var >= 0.10:  verdict = "High variance (overfitting)"
elif bias > 0.15 and var >= 0.10:   verdict = "Dono high"
else:                               verdict = "Good fit"
print(f"\nBias (train error)        : {bias:.3f}")
print(f"Variance (train-test gap) : {var:.3f}")
print("Verdict:", verdict)

# ===== CLASSIFICATION REPORT (TEST) =====
report = classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0)
print("\nClassification Report (Test):\n", report)
report_path = os.path.join(BASE_DIR, f"evaluation_report_{RUN_TAG}.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"Run tag: {RUN_TAG}\n")
    f.write(f"Overall Accuracy: {summary.loc['accuracy','test']*100:.2f}%\n")
    f.write(f"Train Accuracy: {summary.loc['accuracy','train']*100:.2f}%\n")
    f.write(f"Bias: {bias:.3f} | Variance: {var:.3f} | Verdict: {verdict}\n\n")
    f.write(report)

# ===== CONFUSION MATRICES =====
for norm, fmt, suffix in [(None, "d", ""), ("true", ".2f", "_norm")]:
    cm = confusion_matrix(y_true, y_pred, normalize=norm)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(f"Confusion Matrix{suffix} [{RUN_TAG}]")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, f"confusion_matrix{suffix}_{RUN_TAG}.png"), dpi=150)
    plt.close()

# ===== CONFIDENCE-BASED REFERRAL =====
print("\n" + "=" * 60 + "\nCONFIDENCE-BASED REFERRAL BREAKDOWN\n" + "=" * 60)
lines = []
for t in [0.5, 0.6, 0.7, 0.8]:
    m = y_conf >= t
    if m.sum() == 0:
        line = f"Threshold {t:.1f}: koi prediction nahi"
    else:
        line = (f"Threshold {t:.1f} | Coverage: {m.mean()*100:5.1f}% ({m.sum()}/{len(y_true)}) "
                f"| Accuracy within coverage: {accuracy_score(y_true[m], y_pred[m])*100:.2f}%")
    print(line); lines.append(line)
with open(report_path, "a", encoding="utf-8") as f:
    f.write("\n\nConfidence-Based Referral Breakdown:\n" + "\n".join(lines))

# ===== PER-SAMPLE PREDICTIONS =====
out = test_df.copy()
out["predicted_label"] = [class_names[i] for i in y_pred]
out["confidence"] = y_conf
out["correct"] = (y_true == y_pred)
out.to_csv(os.path.join(BASE_DIR, f"evaluation_predictions_{RUN_TAG}.csv"), index=False)

print(f"\nDone. Saare outputs yahan save hue: {BASE_DIR}")


from scipy.optimize import minimize_scalar
from scipy.special import softmax

def nll(T, logp, y):
    q = softmax(logp / T, axis=1)
    return -np.mean(np.log(q[np.arange(len(y)), y] + 1e-12))

def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total

logp = np.log(y_probs + 1e-12)
rng = np.random.RandomState(42)
idx = rng.permutation(len(y_true))
a, b = idx[: len(idx)//2], idx[len(idx)//2:]

T = minimize_scalar(lambda t: nll(t, logp[a], y_true[a]),
                    bounds=(0.5, 5.0), method="bounded").x
cal_b = softmax(logp[b] / T, axis=1)

print(f"Temperature T = {T:.3f}  (T > 1 matlab model overconfident tha)")
print(f"ECE      before: {ece(y_probs[b], y_true[b]):.4f} | after: {ece(cal_b, y_true[b]):.4f}")
print(f"Log loss before: {log_loss(y_true[b], y_probs[b], labels=list(range(num_classes))):.4f} "
      f"| after: {log_loss(y_true[b], cal_b, labels=list(range(num_classes))):.4f}")



# ===== CALIBRATED REFERRAL ANALYSIS (half-b) =====
yb, pb = y_true[b], cal_b
pred_b, conf_b = pb.argmax(1), pb.max(1)
margin = conf_b - np.sort(pb, axis=1)[:, -2]       # top1 - top2

print("\nCalibrated confidence thresholds (half-b):")
for t in [0.4, 0.5, 0.6, 0.7, 0.8]:
    m = conf_b >= t
    if m.any():
        print(f"conf>={t}: coverage {m.mean()*100:5.1f}% | acc {accuracy_score(yb[m], pred_b[m])*100:.1f}%")

print("\nMargin rule (top1 - top2):")
for g in [0.1, 0.2, 0.3, 0.4, 0.5]:
    m = margin >= g
    if m.any():
        print(f"margin>={g}: coverage {m.mean()*100:5.1f}% | acc {accuracy_score(yb[m], pred_b[m])*100:.1f}%")

# ===== RELIABILITY DIAGRAM =====
def reliability(probs, y, ax, title, bins=10):
    conf, pred = probs.max(1), probs.argmax(1); ok = pred == y
    edges = np.linspace(0, 1, bins + 1); xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append(ok[m].mean())
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(xs, ys, "o-"); ax.set_title(title)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
reliability(y_probs[b], y_true[b], axs[0], "Before calibration")
reliability(cal_b, y_true[b], axs[1], f"After (T={T:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, f"reliability_{RUN_TAG}.png"), dpi=150)
plt.close()