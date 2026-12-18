import os, glob
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
OUT_DIR = os.path.join(BASE_DIR, "split_v2")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42

key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()
def find(pat):
    h = [p for p in glob.glob(os.path.join(BASE_DIR, "**", pat), recursive=True) if "venv" not in p]
    return h[0] if h else None

EXTRA = {
    "Psoriasis": ["Chronic plaque psoriasis", "Guttate Psoriasis", "Psoriasis Vulgaris",
                  "Palmar psoriasis", "Inverse psoriasis", "Pustular psoriasis"],
    "Eczema & Dermatitis": ["Infected Eczema", "Atopic Dermatitis", "Allergic Contact Dermatitis",
                  "Ear Eczema", "Disseminated Eczema", "Dry Discoid Eczema",
                  "Crusted eczematous dermatitis", "Contact Dermatitis with secondary infection",
                  "Chronic eczema with secondary infection"],
}
extra_map = {lab: cls for cls, labs in EXTRA.items() for lab in labs}

class_names = [l.strip() for l in open(os.path.join(BASE_DIR, "class_list_consolidated.txt"), encoding="utf-8") if l.strip()]
cidx = {c: i for i, c in enumerate(class_names)}

mp = pd.read_csv(os.path.join(BASE_DIR, "raw_to_consolidated_mapping.csv"))
raw2cons = dict(zip(mp["Disease_label"], mp["cons"]))

# sirf OFFICIAL TRAIN split
trs = pd.read_csv(find("train_split*.csv"), usecols=["Image_name", "Subject_ID", "Disease_label"])
trs["key"] = trs["Image_name"].map(key)
trs = trs.drop_duplicates("key")
trs["cons"] = trs["Disease_label"].map(raw2cons)
trs["is_extra"] = False
ex = trs["cons"].isna() & trs["Disease_label"].isin(extra_map)
trs.loc[ex, "cons"] = trs.loc[ex, "Disease_label"].map(extra_map)
trs.loc[ex, "is_extra"] = True
pool = trs.dropna(subset=["cons"]).reset_index(drop=True)
pool["Subject_ID"] = pool["Subject_ID"].fillna(pd.Series("solo_" + pool.index.astype(str), index=pool.index))

# image files dhoondho (purane CSV ke folders se)
old = pd.read_csv(os.path.join(BASE_DIR, "train_consolidated.csv"))
img_index = {}
for d in {os.path.dirname(p) for p in old["filepath"]}:
    if os.path.isdir(d):
        for f in os.listdir(d):
            img_index[key(f)] = os.path.join(d, f)
pool["filepath"] = pool["key"].map(img_index)
print("Image file nahi mili:", pool["filepath"].isna().sum())
pool = pool.dropna(subset=["filepath"]).reset_index(drop=True)
print("Pool: base images =", (~pool["is_extra"]).sum(), "| extra subtype images =", pool["is_extra"].sum())

# patient-grouped, class-stratified split (~80/20)
y = pool["cons"].map(cidx).values
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr_idx, va_idx = next(sgkf.split(pool, y, groups=pool["Subject_ID"]))
train_all, val_all = pool.iloc[tr_idx], pool.iloc[va_idx]

# safety checks
assert not (set(train_all["Subject_ID"]) & set(val_all["Subject_ID"])), "Train/val mein patient common hai!"
tes = pd.read_csv(find("test_split*.csv"), usecols=["Subject_ID"])
assert not (set(pool["Subject_ID"]) & set(tes["Subject_ID"])), "Official test ka patient pool mein aa gaya!"
print("Patient overlap train/val: 0 | pool/official test: 0  (OK)")

train_base = train_all[~train_all["is_extra"]]
val_base = val_all[~val_all["is_extra"]]

def save(df, name):
    out = pd.DataFrame({"filepath": df["filepath"], "Disease_label": df["cons"],
                        "Raw_label": df["Disease_label"], "Subject_ID": df["Subject_ID"]})
    out.to_csv(os.path.join(OUT_DIR, name), index=False)

save(train_base, "train_baseline.csv")
save(train_all, "train_expanded.csv")
save(val_base, "val_base.csv")       # dono runs isi val se monitor honge
save(val_all, "val_expanded.csv")    # extra reporting ke liye

print("\nClass distribution:")
print(pd.DataFrame({
    "train_baseline": train_base["cons"].value_counts(),
    "train_expanded": train_all["cons"].value_counts(),
    "val_base": val_base["cons"].value_counts(),
    "val_expanded": val_all["cons"].value_counts(),
}).fillna(0).astype(int))
print("\nSaved in:", OUT_DIR)