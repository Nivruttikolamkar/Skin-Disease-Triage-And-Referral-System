import os, glob
import numpy as np, pandas as pd, tensorflow as tf
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score, log_loss,
                             matthews_corrcoef, recall_score, f1_score)

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
SPLIT_DIR = os.path.join(BASE_DIR, "split_v2")
RUN_TAG, BATCH = "v2_compare", 16

MODELS = {   # name: (model path, fixed temperature ya None = val_base pe fit hoga)
    "old_baseline": (os.path.join(BASE_DIR, "training_artifacts", "final_model_consolidated.keras"), 1.663),
    "new_baseline": (os.path.join(BASE_DIR, "training_artifacts_v2", "baseline_seed42", "final_model.keras"), None),
    "expanded":     (os.path.join(BASE_DIR, "training_artifacts_v2", "expanded_seed42", "final_model.keras"), None),
}

key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()
def find(pat):
    h = [p for p in glob.glob(os.path.join(BASE_DIR, "**", pat), recursive=True) if "venv" not in p]
    return h[0] if h else None

class_names = [l.strip() for l in open(os.path.join(BASE_DIR, "class_list_consolidated.txt"), encoding="utf-8") if l.strip()]
cidx = {c: i for i, c in enumerate(class_names)}; K = len(class_names)

# ---------- official test ----------
mp = pd.read_csv(os.path.join(BASE_DIR, "raw_to_consolidated_mapping.csv"))
raw2cons = dict(zip(mp["Disease_label"], mp["cons"]))
EXTRA = {
    "Psoriasis": ["Chronic plaque psoriasis", "Guttate Psoriasis", "Psoriasis Vulgaris",
                  "Palmar psoriasis", "Inverse psoriasis", "Pustular psoriasis"],
    "Eczema & Dermatitis": ["Infected Eczema", "Atopic Dermatitis", "Allergic Contact Dermatitis",
                  "Ear Eczema", "Disseminated Eczema", "Dry Discoid Eczema",
                  "Crusted eczematous dermatitis", "Contact Dermatitis with secondary infection",
                  "Chronic eczema with secondary infection"],
}
exp_map = dict(raw2cons)
for c, labs in EXTRA.items():
    for l in labs:
        exp_map[l] = c

tes = pd.read_csv(find("test_split*.csv"), usecols=["Image_name", "Subject_ID", "Disease_label"])
tes["key"] = tes["Image_name"].map(key)
tes["cons"] = tes["Disease_label"].map(exp_map)
tes["in_base"] = tes["Disease_label"].isin(raw2cons.keys())
tes = tes.dropna(subset=["cons"]).drop_duplicates("key").reset_index(drop=True)

old = pd.read_csv(os.path.join(BASE_DIR, "train_consolidated.csv"))
img_index = {}
for d in {os.path.dirname(p) for p in old["filepath"]}:
    if os.path.isdir(d):
        for f in os.listdir(d):
            img_index[key(f)] = os.path.join(d, f)
tes["filepath"] = tes["key"].map(img_index)
tes = tes.dropna(subset=["filepath"]).reset_index(drop=True)

def readable(p):
    try:
        img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        return img.shape[0] > 0 and img.shape[1] > 0
    except Exception:
        return False

ok = tes["filepath"].map(readable)
print("Unreadable test images dropped:", int((~ok).sum()))
tes = tes[ok].reset_index(drop=True)
tes["Subject_ID"] = tes["Subject_ID"].fillna(pd.Series("solo_" + tes.index.astype(str), index=tes.index))
y_test = tes["cons"].map(cidx).values
print(f"Official test: view A = {int(tes['in_base'].sum())} images | view B = {len(tes)} images")

val = pd.read_csv(os.path.join(SPLIT_DIR, "val_base.csv"))
y_val = val["Disease_label"].map(cidx).values

def predict(model, paths, size):
    prep = tf.keras.applications.efficientnet.preprocess_input
    def load(p):
        img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        return prep(tf.cast(tf.image.resize(img, size), tf.float32))
    ds = (tf.data.Dataset.from_tensor_slices(np.array(paths)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(BATCH).prefetch(tf.data.AUTOTUNE))
    return model.predict(ds, verbose=0)

probs, temps = {}, {}
for name, (path, T) in MODELS.items():
    if not os.path.exists(path):
        print("SKIP (file nahi mili):", name, "->", path); continue
    print("Loading", name, "...")
    m = tf.keras.models.load_model(path)
    size = tuple(m.input_shape[1:3])
    p_test = predict(m, tes["filepath"].values, size)
    if T is None:
        p_val = predict(m, val["filepath"].values, size)
        logp = np.log(p_val + 1e-12)
        nll = lambda t: -np.mean(np.log(softmax(logp / t, axis=1)[np.arange(len(y_val)), y_val] + 1e-12))
        T = float(minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded").x)
        print(f"  honest val accuracy {np.mean(p_val.argmax(1) == y_val):.4f} | fitted T = {T:.3f}")
    probs[name], temps[name] = p_test, T
    del m; tf.keras.backend.clear_session()

def calib(p, T): return softmax(np.log(p + 1e-12) / T, axis=1)
def ece(p, y, bins=10):
    conf, ok_ = p.max(1), p.argmax(1) == y
    e = np.linspace(0, 1, bins + 1); t = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        mk = (conf > lo) & (conf <= hi)
        if mk.any(): t += mk.mean() * abs(ok_[mk].mean() - conf[mk].mean())
    return t

views = {"A_base_mapping": tes["in_base"].values, "B_expanded_mapping": np.ones(len(tes), bool)}
rng = np.random.RandomState(0)
lines = []
for vname, mask in views.items():
    sub = tes[mask].reset_index(drop=True); y = y_test[mask]
    rows, recalls, preds = {}, {}, {}
    for n in probs:
        p = probs[n][mask]; pc = calib(p, temps[n]); yp = p.argmax(1); preds[n] = yp
        _, _, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
        rows[n] = {"accuracy": (yp == y).mean(), "macro_f1": f1, "mcc": matthews_corrcoef(y, yp),
                   "roc_auc": roc_auc_score(np.eye(K)[y], p, multi_class="ovr"),
                   "logloss_raw": log_loss(y, p, labels=list(range(K))),
                   "logloss_cal": log_loss(y, pc, labels=list(range(K))),
                   "ece_raw": ece(p, y), "ece_cal": ece(pc, y)}
        recalls[n] = recall_score(y, yp, labels=list(range(K)), average=None, zero_division=0)
    tbl = pd.DataFrame(rows).round(4)
    rec = pd.DataFrame(recalls, index=class_names).round(3)
    sup = pd.Series(np.bincount(y, minlength=K), index=class_names, name="n")
    out = [f"\n===== VIEW {vname} ({len(sub)} images) =====", tbl.to_string(),
           "\nPer-class recall:", pd.concat([rec, sup], axis=1).to_string()]

    groups = sub.groupby("Subject_ID").indices; gids = list(groups)
    acc = {n: [] for n in probs}; f1s = {n: [] for n in probs}
    for _ in range(1000):
        idx = np.concatenate([groups[gids[i]] for i in rng.randint(0, len(gids), len(gids))])
        for n in probs:
            acc[n].append((preds[n][idx] == y[idx]).mean())
            f1s[n].append(f1_score(y[idx], preds[n][idx], average="macro", zero_division=0))
    ci = lambda a: f"{np.percentile(a, 2.5):.3f} to {np.percentile(a, 97.5):.3f}"
    out.append("\n95% CI (patient bootstrap):")
    for n in probs:
        out.append(f"  {n:<13} accuracy {ci(acc[n])} | macro-F1 {ci(f1s[n])}")
    out.append("\nPaired differences (full-sample diff, bootstrap CI):")
    for a, b in [("new_baseline", "old_baseline"), ("expanded", "new_baseline")]:
        if a in probs and b in probs:
            da = np.array(acc[a]) - np.array(acc[b]); df_ = np.array(f1s[a]) - np.array(f1s[b])
            out.append(f"  {a} - {b}: accuracy {rows[a]['accuracy'] - rows[b]['accuracy']:+.3f} (CI {ci(da)}) | "
                       f"macro-F1 {rows[a]['macro_f1'] - rows[b]['macro_f1']:+.3f} (CI {ci(df_)})")
    tbl.to_csv(os.path.join(BASE_DIR, f"{RUN_TAG}_{vname}_metrics.csv"))
    rec.to_csv(os.path.join(BASE_DIR, f"{RUN_TAG}_{vname}_recall.csv"))
    print("\n".join(out)); lines += out

with open(os.path.join(BASE_DIR, f"{RUN_TAG}_report.txt"), "w", encoding="utf-8") as f:
    f.write("Temperatures: " + str({k: round(v, 3) for k, v in temps.items()}) + "\n" + "\n".join(lines))
print("\nSaved:", os.path.join(BASE_DIR, f"{RUN_TAG}_report.txt"))