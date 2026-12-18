import os, glob
import pandas as pd

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
key = lambda s: os.path.splitext(os.path.basename(str(s)))[0].lower()

def find(pattern):
    hits = [p for p in glob.glob(os.path.join(BASE_DIR, "**", pattern), recursive=True)
            if "venv" not in p]
    return hits[0] if hits else None

cols = ["Image_name", "Subject_ID", "Disease_label"]
meta = pd.read_csv(find("Skin_Metadata*.csv"), usecols=cols)
trs  = pd.read_csv(find("train_split*.csv"), usecols=cols)
tes  = pd.read_csv(find("test_split*.csv"), usecols=cols)
for d in (meta, trs, tes):
    d["key"] = d["Image_name"].map(key)

# 1) Kya official split patient-wise alag hai?
tr_p, te_p = set(trs["Subject_ID"]), set(tes["Subject_ID"])
print("Official train: images", len(trs), "| patients", len(tr_p))
print("Official test : images", len(tes), "| patients", len(te_p))
print("Patients dono mein:", len(tr_p & te_p))
print("Official test images jinke patient official train mein bhi hain:",
      tes["Subject_ID"].isin(tr_p).sum(), "/", len(tes))

# 2) Raw label -> consolidated class mapping (tere train/val se nikalta hai)
parts = []
for name in ["train_consolidated.csv", "val_consolidated.csv"]:
    d = pd.read_csv(os.path.join(BASE_DIR, name))
    d["key"] = d["filepath"].map(key)
    parts.append(d[["key", "Disease_label"]].rename(columns={"Disease_label": "cons"}))
cons = pd.concat(parts).merge(meta[["key", "Disease_label"]].drop_duplicates("key"),
                              on="key", how="left")
mapping = (cons.groupby(["cons", "Disease_label"]).size().reset_index(name="n"))
print("\nRaw -> consolidated mapping:")
print(mapping.to_string(index=False))
mapping.to_csv(os.path.join(BASE_DIR, "raw_to_consolidated_mapping.csv"), index=False)
raw2cons = dict(zip(mapping["Disease_label"], mapping["cons"]))

# 3) Official test mein har class ki kitni images (current vs expanded mapping)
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
out = pd.DataFrame({
    "test_current_mapping": tes["Disease_label"].map(raw2cons).value_counts(),
    "test_expanded_mapping": tes["Disease_label"].map(exp_map).value_counts(),
}).fillna(0).astype(int)
print("\nOfficial test images per class:")
print(out)