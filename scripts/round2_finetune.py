################################################################################
# KODE-net Round 2 Training
# kodenet: round2_finetune.py
# Praxis Research - SEAS8588
# Christian A. Kenyeres
# christian.kenyeres@gwu.edu
# G48489694
# Copyright (c) 2025-2026 Christian A. Kenyeres. All Rights Reserved.
################################################################################

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --- Config you used in Round 1 (must match) ---
INPUT_SHAPE = (224, 224, 3)          # whatever you trained with
DIR_WEIGHTS = r"E:\models\kodenet_backbone.h5"  # or a TF checkpoint prefix/dir
NUM_CLASSES_TARGET = 2               # <- your task (e.g., OA vs Normal)
HEAD_ACTIVATION = "sigmoid"          # "sigmoid" for multi-label / binary; "softmax" for single-label multi-class
BASE_LR_FT = 5e-6

# --- Your factory functions from Round 1 ---
from kodenet import get_kodenet_model, attach_head  # adjust import to your project

# 1) Rebuild the SAME backbone graph (same layer names & shapes)
_, base = get_kodenet_model()   # ignore any head the factory returns
# Important for subclassed/custom models: build variables before load_weights
_ = base(tf.zeros([1, *INPUT_SHAPE]))

# 2) Load the backbone weights you saved in Round 1
# If you saved to an .h5 filename => use that exact path.
# If you saved to a prefix/dir (TF checkpoint), pass the same prefix/dir here.
base.load_weights(DIR_WEIGHTS)  # add by_name=True, skip_mismatch=True if you ever change layer names

# 3) (Optional) Freeze most of the backbone first, then selectively unfreeze top layers
# Keep BatchNorm frozen; unfreeze top ~N non-BN layers for stability
for L in base.layers:
    L.trainable = False
BN = layers.BatchNormalization
to_unfreeze, cnt = 50, 0  # tune this for your compute/backbone depth
for L in reversed(base.layers):
    if isinstance(L, BN):
        continue
    L.trainable = True
    cnt += 1
    if cnt >= to_unfreeze:
        break
print(f"Unfroze {cnt} non-BN layers at the top of the backbone")

# 4) Attach a NEW head for your target task
model_ft = attach_head(base,
                       num_classes=NUM_CLASSES_TARGET,
                       activation=HEAD_ACTIVATION,
                       name="ortho_head")
model_ft._name = "kodenet_ortho_finetune"

# 5) Compile for fine-tuning (choose loss to match your labels)
if HEAD_ACTIVATION == "softmax":
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.1, from_logits=False)
else:
    # sigmoid/multi-label or binary
    loss = keras.losses.BinaryCrossentropy(from_logits=False)

# AdamW if available; otherwise Adam
opt = keras.optimizers.AdamW(learning_rate=BASE_LR_FT, weight_decay=1e-4) \
      if hasattr(keras.optimizers, "AdamW") else keras.optimizers.Adam(learning_rate=BASE_LR_FT)

metrics = ["accuracy"]
# For multi-class softmax, you can add Top-5:
# metrics += [keras.metrics.TopKCategoricalAccuracy(k=5)]

model_ft.compile(optimizer=opt, loss=loss, metrics=metrics)

# 6) Train on your target dataset
# IMPORTANT: make sure your dataset label format matches the chosen loss/activation
#   - softmax + CategoricalCrossentropy => one-hot labels
#   - softmax + SparseCategoricalCrossentropy => integer labels (and Dense(..., softmax))
#   - sigmoid + BinaryCrossentropy => multi-label or binary targets

callbacks = [
    keras.callbacks.ModelCheckpoint("kodenet_ortho_ft.keras", save_best_only=True, monitor="val_accuracy"),
    keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=1, min_lr=1e-6),
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
]

history = model_ft.fit(ds_target_train,
                       validation_data=ds_target_val,
                       epochs=10,
                       callbacks=callbacks)
