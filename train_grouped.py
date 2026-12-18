import os, argparse
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from model import build_model, IMG_SIZE

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=["baseline", "expanded"])
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

BASE_DIR = r"C:\Users\VICTUS\Videos\Final_year_project"
SPLIT_DIR = os.path.join(BASE_DIR, "split_v2")
TRAIN_CSV = os.path.join(SPLIT_DIR, f"train_{args.run}.csv")
VAL_CSV = os.path.join(SPLIT_DIR, "val_base.csv")          # dono runs ke liye same val
CLASS_LIST_FILE = os.path.join(BASE_DIR, "class_list_consolidated.txt")
OUT_DIR = os.path.join(BASE_DIR, "training_artifacts_v2", f"{args.run}_seed{args.seed}")
os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(args.seed)

BATCH_SIZE, STAGE1_EPOCHS, STAGE2_EPOCHS = 16, 12, 20

train_df, val_df = pd.read_csv(TRAIN_CSV), pd.read_csv(VAL_CSV)
class_names = [l.strip() for l in open(CLASS_LIST_FILE, encoding="utf-8") if l.strip()]
num_classes = len(class_names)
class_to_idx = {n: i for i, n in enumerate(class_names)}
train_df["label_idx"] = train_df["Disease_label"].map(class_to_idx)
val_df["label_idx"] = val_df["Disease_label"].map(class_to_idx)
print(f"Run: {args.run} | train {len(train_df)} | val {len(val_df)} | classes {num_classes}")

cw = compute_class_weight("balanced", classes=np.unique(train_df["label_idx"]), y=train_df["label_idx"].values)
class_weight_dict = dict(enumerate(cw ** 0.5))

preprocess_input = tf.keras.applications.efficientnet.preprocess_input

def load_and_preprocess(filepath, label, is_training=False):
    img = tf.io.read_file(filepath)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.cast(tf.image.resize(img, IMG_SIZE), tf.float32)
    if is_training:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return preprocess_input(img), label

def create_dataset(df, is_training=False):
    ds = tf.data.Dataset.from_tensor_slices((df["filepath"].values, df["label_idx"].values))
    if is_training:
        ds = ds.shuffle(len(df), reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: load_and_preprocess(x, y, is_training), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds = create_dataset(train_df, True), create_dataset(val_df, False)

model = build_model(num_classes=num_classes)
if isinstance(model, tuple):
    model, _ = model

def save_history(h, name):
    pd.DataFrame(h.history).to_csv(os.path.join(OUT_DIR, name), index=False)

print("\n=== STAGE 1: head training ===")
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS, class_weight=class_weight_dict, verbose=2,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "stage1_best.keras"),
            save_best_only=True, monitor="val_accuracy", mode="max", verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)])
save_history(h1, "history_stage1.csv")

print("\n=== STAGE 2: fine-tuning top 60 layers ===")
base_model = next(l for l in model.layers if "efficientnet" in l.name.lower())
base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE2_EPOCHS, class_weight=class_weight_dict, verbose=2,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "stage2_best.keras"),
            save_best_only=True, monitor="val_accuracy", mode="max", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)])
save_history(h2, "history_stage2.csv")

final_path = os.path.join(OUT_DIR, "final_model.keras")
model.save(final_path)
print("Done. Saved:", final_path)