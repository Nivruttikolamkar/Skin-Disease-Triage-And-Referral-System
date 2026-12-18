import os
import pandas as pd

BASE_DIR  = r"C:\Users\VICTUS\Videos\Final_year_project"
META_CSV  = os.path.join(BASE_DIR, "Metadata", "Skin_Metadata-1.csv")
TRAIN_CSV = os.path.join(BASE_DIR, "train_consolidated.csv")
VAL_CSV   = os.path.join(BASE_DIR, "val_consolidated.csv")
CLASS_TXT = os.path.join(BASE_DIR, "class_list_consolidated.txt")

# Genital candidiasis jodna hai ya nahi (pehle guide se pooch le). True karne par class ka naam badal jayega.
USE_GENITAL_CANDIDA = False
NEW_CANDIDAL_NAME = "Candidal Infection"

LABELS = {
    "Psoriasis": ["Psoriasis", "Chronic plaque psoriasis", "Guttate Psoriasis", "Psoriasis Vulgaris",
                  "Palmar psoriasis", "Inverse psoriasis", "Pustular psoriasis"],
    "Eczema & Dermatitis": ["Eczema", "Contact Dermatitis", "Infected Eczema", "Atopic Dermatitis",
                  "Allergic Contact Dermatitis", "Ear Eczema", "Disseminated Eczema",
                  "Dry Discoid Eczema", "Crusted eczematous dermatitis",
                  "Contact Dermatitis with secondary infection",
                  "Chronic eczema with secondary infection"],
    "Candidal Intertrigo": ["Candidal Intertrigo"],
}
if USE_GENITAL_CANDIDA:
    LABELS["Candidal Intertrigo"] += ["Candidal Balanoposthitis", "Candidal Vulvovaginitis"]

key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()

meta = pd.read_csv(META_CSV)
meta["key"] = meta["Image_name"].map(key)
meta = meta.drop_duplicates("key")
train = pd.read_csv(TRAIN_CSV)
val = pd.read_csv(VAL_CSV)
train["key"] = train["filepath"].map(key)
val["key"] = val["filepath"].map(key)
print("Train columns:", [c for c in train.columns if c != "key"])

subj_of = meta.set_index("key")["Subject_ID"]
train_subj = set(subj_of.reindex(train["key"]).dropna())
val_subj = set(subj_of.reindex(val["key"]).dropna())
print("Existing train/val common patients:", len(train_subj & val_subj))

# image folder(s) existing filepaths se
img_index = {}
for d in {os.path.dirname(p) for p in pd.concat([train, val])["filepath"]}:
    if os.path.isdir(d):
        for f in os.listdir(d):
            img_index[key(f)] = os.path.join(d, f)
used = set(train["key"]) | set(val["key"])

new_parts = []
print(f"\n{'Class':<22}{'Raw label':<44}{'avail':>6}{'leak':>6}{'nofile':>7}{'added':>6}")
for cls, labels in LABELS.items():
    for lab in labels:
        c = meta[(meta["Disease_label"] == lab) & (~meta["key"].isin(used))]
        leak = c["Subject_ID"].isin(val_subj)
        nofile = ~c["key"].isin(img_index)
        ok = c[~leak & ~nofile]
        if len(ok):
            new_parts.append(pd.DataFrame({"filepath": ok["key"].map(img_index), "Disease_label": cls}))
        print(f"{cls:<22}{lab:<44}{len(c):>6}{int(leak.sum()):>6}{int((nofile & ~leak).sum()):>7}{len(ok):>6}")

new_df = pd.concat(new_parts, ignore_index=True) if new_parts else pd.DataFrame(columns=["filepath", "Disease_label"])
train_exp = pd.concat([train.drop(columns="key"), new_df], ignore_index=True)
val_out = val.drop(columns="key")

with open(CLASS_TXT, encoding="utf-8") as f:
    class_names = [l.strip() for l in f if l.strip()]
val_path = VAL_CSV
if USE_GENITAL_CANDIDA:
    ren = {"Candidal Intertrigo": NEW_CANDIDAL_NAME}
    train_exp["Disease_label"] = train_exp["Disease_label"].replace(ren)
    val_out["Disease_label"] = val_out["Disease_label"].replace(ren)
    class_names = [ren.get(c, c) for c in class_names]
    val_path = os.path.join(BASE_DIR, "val_expanded.csv")
    val_out.to_csv(val_path, index=False)

train_exp.to_csv(os.path.join(BASE_DIR, "train_expanded.csv"), index=False)
with open(os.path.join(BASE_DIR, "class_list_expanded.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(class_names) + "\n")

print("\nClass distribution:")
print(pd.DataFrame({
    "train_before": train["Disease_label"].value_counts(),
    "train_after": train_exp["Disease_label"].value_counts(),
    "val (unchanged)": val_out["Disease_label"].value_counts(),
}).fillna(0).astype(int))
print("\nSaved: train_expanded.csv, class_list_expanded.txt | val file:", val_path)