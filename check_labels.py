import os, glob
import pandas as pd

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"

# Skin_Metadata.csv khud dhoondho (venv ke andar nahi)
matches = [p for p in glob.glob(os.path.join(BASE_DIR, "**", "Metadata/Skin_Metadata-1.csv"), recursive=True)
           if "venv" not in p]
if not matches:
    raise FileNotFoundError("Skin_Metadata.csv project folder mein nahi mili. Path manually daal.")
CSV_PATH = matches[0]
print("Using:", CSV_PATH)

df = pd.read_csv(CSV_PATH)
print("Columns:", list(df.columns))
counts = df["Disease_label"].value_counts()
print("\nTotal labels:", len(counts), "| Total images:", len(df))

# 1) Keyword wale related labels
for kw in ["psoria", "eczema", "dermatitis", "candid", "intertrigo", "pityriasis", "seborrh", "lichen"]:
    print(f"\n--- {kw} ---")
    sub = counts[counts.index.str.contains(kw, case=False)]
    print(sub if len(sub) else "(koi label nahi mila)")

# 2) Poori list file mein save (copy-paste ke liye)
out = os.path.join(BASE_DIR, "all_labels_count.txt")
counts.to_string(open(out, "w", encoding="utf-8"))
print("\nPoori label list yahan save hui:", out)