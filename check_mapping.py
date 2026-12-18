import os
import pandas as pd

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
meta = pd.read_csv(os.path.join(BASE_DIR, "Metadata", "Skin_Metadata-1.csv"))

frames = []
for name in ["train_consolidated.csv", "val_consolidated.csv"]:
    d = pd.read_csv(os.path.join(BASE_DIR, name))
    d["split"] = name.split("_")[0]
    frames.append(d)
cons = pd.concat(frames, ignore_index=True)

key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()
meta["key"] = meta["Image_name"].map(key)
cons["key"] = cons["filepath"].map(key)

m = cons.merge(meta[["key", "Disease_label", "Subject_ID"]], on="key",
               how="left", suffixes=("_cons", "_raw"))
print("Unmatched images:", m["Disease_label_raw"].isna().sum())

for c in ["Psoriasis", "Eczema & Dermatitis", "Candidal Intertrigo"]:
    print(f"\n=== {c} ===")
    print(m[m["Disease_label_cons"] == c]
          .groupby(["Disease_label_raw", "split"]).size().unstack(fill_value=0))