import os, glob
import pandas as pd

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()

def find(pattern):
    hits = [p for p in glob.glob(os.path.join(BASE_DIR, "**", pattern), recursive=True)
            if "venv" not in p]
    return hits[0] if hits else None

meta = pd.read_csv(find("Skin_Metadata*.csv"))
meta["key"] = meta["Image_name"].map(key)
subj = meta.drop_duplicates("key").set_index("key")["Subject_ID"]

train = pd.read_csv(os.path.join(BASE_DIR, "train_consolidated.csv"))
val   = pd.read_csv(os.path.join(BASE_DIR, "val_consolidated.csv"))
exp   = pd.read_csv(os.path.join(BASE_DIR, "train_expanded.csv"))
for d in (train, val, exp):
    d["key"] = d["filepath"].map(key)

# 1) Patient overlap: train vs val
tr_subj = set(train["key"].map(subj).dropna())
v = val["key"].map(subj)
print(f"Val images jinke patient train mein bhi hain: {v.isin(tr_subj).sum()}/{len(val)} "
      f"({v.isin(tr_subj).mean()*100:.1f}%)")
print(f"Val patients: {v.nunique()} | inme se train mein bhi: {len(set(v.dropna()) & tr_subj)}")

# 2) Official split files
tp, sp = find("test_split*.csv"), find("train_split*.csv")
print("\ntest_split file :", tp)
print("train_split file:", sp)
if tp:
    t = pd.read_csv(tp)
    print("test_split columns:", t.columns.tolist())
    col = next((c for c in ["Image_name", "filepath", "image", "Image", "image_name"]
                if c in t.columns), None)
    if col is None:
        print("Image column nahi mila, upar wale columns bhej de.")
    else:
        off = set(t[col].map(key))
        print("Official test images:", len(off))
        print("  train_consolidated mein:", train["key"].isin(off).sum(),
              "| val_consolidated mein:", val["key"].isin(off).sum())
        new = exp[~exp["key"].isin(set(train["key"]))]
        hit = new[new["key"].isin(off)]
        print(f"\ntrain_expanded mein nayi {len(new)} images; inme se {len(hit)} OFFICIAL TEST ki hain:")
        print(hit.groupby("Disease_label").size())
        te_subj = set(t[col].map(key).map(subj).dropna())
        print("\nOfficial test patients jo train/val mein bhi hain:",
              len(te_subj & (tr_subj | set(v.dropna()))))