import os, shutil
import pandas as pd
import tensorflow as tf

SPLIT_DIR = r"C:\Users\VICTUS\Videos\Final_year_project\split_v2"
FILES = ["train_baseline.csv", "train_expanded.csv", "val_base.csv", "val_expanded.csv"]

backup = os.path.join(SPLIT_DIR, "backup_before_clean")
os.makedirs(backup, exist_ok=True)

dfs = {f: pd.read_csv(os.path.join(SPLIT_DIR, f)) for f in FILES}
paths = sorted(set(p for d in dfs.values() for p in d["filepath"]))
print("Total unique images to check:", len(paths))

bad = {}
for i, p in enumerate(paths, 1):
    try:
        img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        if img.shape[0] == 0 or img.shape[1] == 0:
            raise ValueError("empty image")
    except Exception as e:
        bad[p] = str(e).splitlines()[0][:120]
    if i % 500 == 0:
        print(f"  checked {i}/{len(paths)}")

print("\nBad images:", len(bad))
for p, e in bad.items():
    print(" ", p, "|", e)

if bad:
    for f, d in dfs.items():
        shutil.copy(os.path.join(SPLIT_DIR, f), os.path.join(backup, f))
        d2 = d[~d["filepath"].isin(bad)]
        d2.to_csv(os.path.join(SPLIT_DIR, f), index=False)
        print(f"{f}: {len(d)} -> {len(d2)} | removed:",
              d[d["filepath"].isin(bad)]["Disease_label"].value_counts().to_dict())
else:
    print("Koi corrupt image nahi mili.")