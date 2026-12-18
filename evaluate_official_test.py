import os, glob
import numpy as np, pandas as pd, tensorflow as tf
import matplotlib.pyplot as plt, seaborn as sns
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
    log_loss, matthews_corrcoef, cohen_kappa_score, confusion_matrix, classification_report)

BASE_DIR   = r"C:\Users\VICTUS\Videos\Final_year_project"
MODEL_PATH = os.path.join(BASE_DIR, "training_artifacts", "final_model_consolidated.keras")
CLASS_FILE = os.path.join(BASE_DIR, "class_list_consolidated.txt")
MAPPING_CSV = os.path.join(BASE_DIR, "raw_to_consolidated_mapping.csv")  # check_official_test.py ne banayi
TEMPERATURE = 1.663
RUN_TAG, BATCH_SIZE = "official_test_baseline", 16

key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()
def find(pat):
    h = [p for p in glob.glob(os.path.join(BASE_DIR, "**", pat), recursive=True) if "venv" not in p]
    return h[0] if h else None

class_names = [l.strip() for l in open(CLASS_FILE, encoding="utf-8") if l.strip()]
cidx = {c: i for i, c in enumerate(class_names)}; K = len(class_names)
mp = pd.read_csv(MAPPING_CSV)
raw2cons = dict(zip(mp["Disease_label"], mp["cons"]))

test = pd.read_csv(find("test_split*.csv"), usecols=["Image_name", "Subject_ID", "Disease_label"])
test["cons"] = test["Disease_label"].map(raw2cons)
test = test.dropna(subset=["cons"]).copy()
test["key"] = test["Image_name"].map(key)

tr = pd.read_csv(os.path.join(BASE_DIR, "train_consolidated.csv"))
img_index = {}
for d in {os.path.dirname(p) for p in tr["filepath"]}:
    if os.path.isdir(d):
        for f in os.listdir(d):
            img_index[key(f)] = os.path.join(d, f)
test["filepath"] = test["key"].map(img_index)
print("Official test (9-class):", len(test), "| image file nahi mili:", test["filepath"].isna().sum())
test = test.dropna(subset=["filepath"]).reset_index(drop=True)

model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = tuple(model.input_shape[1:3])
prep = tf.keras.applications.efficientnet.preprocess_input
def load(path, label):
    img = tf.image.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    return prep(tf.cast(tf.image.resize(img, IMG_SIZE), tf.float32)), label

y_true = test["cons"].map(cidx).values
ds = (tf.data.Dataset.from_tensor_slices((test["filepath"].values, y_true))
      .map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
probs = model.predict(ds, verbose=1)
cal = softmax(np.log(probs + 1e-12) / TEMPERATURE, axis=1)

def ece(p, y, bins=10):
    conf, ok = p.max(1), p.argmax(1) == y
    e = np.linspace(0, 1, bins + 1); t = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): t += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return t

def summarize(p):
    yp = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, yp, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, yp), "precision_macro": pr, "recall_macro": rc,
            "f1_macro": f1, "roc_auc_ovr": roc_auc_score(np.eye(K)[y_true], p, multi_class="ovr"),
            "log_loss": log_loss(y_true, p, labels=list(range(K))),
            "mcc": matthews_corrcoef(y_true, yp), "kappa": cohen_kappa_score(y_true, yp), "ece": ece(p, y_true)}

old_val = {"accuracy": 0.7637, "precision_macro": 0.7422, "recall_macro": 0.6985, "f1_macro": 0.7098,
           "roc_auc_ovr": 0.9405, "log_loss": 0.9130, "mcc": 0.6896, "kappa": 0.6888}
tbl = pd.DataFrame({"old_val(leaky)": old_val, "official_test": summarize(probs),
                    "official_test+T": summarize(cal)})
print("\n", tbl.round(4))

yp = probs.argmax(1)
rep = classification_report(y_true, yp, target_names=class_names, digits=3, zero_division=0)
print("\n", rep)

# patient-level bootstrap 95% CI
rng = np.random.RandomState(0)
groups = test.groupby("Subject_ID").indices; gids = list(groups)
accs, f1s = [], []
for _ in range(1000):
    idx = np.concatenate([groups[gids[i]] for i in rng.choice(len(gids), len(gids))])
    accs.append(accuracy_score(y_true[idx], yp[idx]))
    f1s.append(precision_recall_fscore_support(y_true[idx], yp[idx], average="macro", zero_division=0)[2])
ci = lambda a: f"{np.percentile(a, 2.5):.3f} - {np.percentile(a, 97.5):.3f}"
print(f"\n95% CI (patient bootstrap): accuracy {ci(accs)} | macro-F1 {ci(f1s)}")

cm = confusion_matrix(y_true, yp, normalize="true")
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Official test: normalized confusion matrix")
plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, f"confusion_matrix_norm_{RUN_TAG}.png"), dpi=150); plt.close()

print("\nCalibrated confidence thresholds:")
cf, cp = cal.max(1), cal.argmax(1)
for t in [0.5, 0.6, 0.7, 0.8]:
    m = cf >= t
    if m.any():
        print(f"conf>={t}: coverage {m.mean()*100:5.1f}% | acc {accuracy_score(y_true[m], cp[m])*100:.1f}%")

out = test.copy()
out["pred"] = [class_names[i] for i in yp]; out["conf_cal"] = cf
out.to_csv(os.path.join(BASE_DIR, f"predictions_{RUN_TAG}.csv"), index=False)
with open(os.path.join(BASE_DIR, f"report_{RUN_TAG}.txt"), "w", encoding="utf-8") as f:
    f.write(tbl.round(4).to_string() + "\n\n" + rep + f"\n95% CI accuracy {ci(accs)} | macro-F1 {ci(f1s)}\n")
print("\nSaved outputs in", BASE_DIR)