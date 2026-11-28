# CS5720 Home Assignment 3 - Part II, Q2: Transfer learning, freeze vs fine-tune
# Shailesh Dhar Dwivedi (700767923)
#
# Here I take MobileNetV2 pretrained on ImageNet and adapt it to classify 5 kinds
# of flowers, in two different ways:
#   Experiment A (feature extraction): the whole pretrained network is frozen and
#                only a new classifier on top is trained.
#   Experiment B (fine-tuning): the last convolutional block of the network is
#                unfrozen as well, so it gets trained together with the new classifier.
# Both use the same data, optimizer, learning rate and number of epochs. For each
# one I record the trainable parameters, training time, validation accuracy and
# training loss, then compare them in a table and a plot.
#
# Why MobileNetV2: the assignment allows any standard pretrained CNN, and
# MobileNetV2 is much lighter than ResNet50 or VGG16, so both experiments can be
# trained on a laptop CPU in a reasonable time.

import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = (160, 160)  # smaller than the usual 224x224 to speed up training on CPU
BATCH_SIZE = 32
EPOCHS = 5             # same number of epochs for both experiments
LEARNING_RATE = 1e-4   # same learning rate for both, so the only difference is which layers train
SEED = 123

os.makedirs("outputs", exist_ok=True)
tf.random.set_seed(SEED)

# ---- Load the dataset ----
# TensorFlow's flowers dataset: about 3,700 photos in 5 classes (daisy, dandelion,
# roses, sunflowers, tulips), one folder per class. It's downloaded and unpacked
# the first time the script runs (around 220 MB).
archive = tf.keras.utils.get_file(
    "flower_photos",
    origin="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",
    untar=True)
# Depending on the Keras version the folder can end up one level deeper, so I
# look for the "daisy" folder and use its parent as the dataset folder.
data_dir = next(Path(archive).rglob("daisy")).parent
print("Dataset folder:", data_dir)

# image_dataset_from_directory uses the folder names as the labels. 80% of the
# images are used for training and 20% for validation. The same seed on both
# calls makes sure the two splits don't overlap.
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE)
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE)
class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# prefetch loads the next batch while the current one is training
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)


def build_model(fine_tune):
    # Load MobileNetV2 with weights learned on ImageNet (1.2 million images,
    # 1000 classes). include_top=False drops its original 1000-class classifier,
    # because I'm going to replace it with my own 5-class one.
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")

    if not fine_tune:
        # Experiment A: freeze the entire pretrained network, so none of its weights change
        base.trainable = False
    else:
        # Experiment B: freeze everything except the last convolutional block.
        # In MobileNetV2 that's "block_16" plus the final 1x1 conv ("Conv_1") after it.
        # The loop goes through the layers in order and switches to trainable
        # once it reaches the first layer of block_16.
        base.trainable = True
        unfreeze = False
        for layer in base.layers:
            if layer.name.startswith("block_16"):
                unfreeze = True
            layer.trainable = unfreeze

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    # MobileNetV2 expects pixel values scaled to [-1, 1], which is how it was trained
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    # training=False keeps the BatchNorm layers using their ImageNet statistics,
    # even for unfrozen layers. Otherwise the small batches here would mess up
    # those statistics and hurt the pretrained features.
    x = base(x, training=False)
    # New classifier ("replace the final classification layer"):
    # average each feature map down to one number, add dropout to limit
    # overfitting, then a softmax layer with one output per flower class.
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss="sparse_categorical_crossentropy",  # labels are integers 0-4
                  metrics=["accuracy"])
    return model


def count_trainable(model):
    # Add up the size of every weight tensor that the optimizer is allowed to update
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


results = {}
for name, fine_tune in [("Frozen Feature Extractor", False), ("Fine-Tuned Network", True)]:
    print(f"\n========== {name} ==========")
    # Each experiment starts from a fresh copy of the pretrained network, so
    # Experiment B doesn't reuse anything Experiment A learned
    model = build_model(fine_tune)

    # a. Number of trainable parameters
    trainable = count_trainable(model)
    print(f"Trainable parameters: {trainable:,} (total {model.count_params():,})")

    # b. and c. Train for the same number of epochs and time the training
    start = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2)
    train_time = time.perf_counter() - start

    # d. Final validation accuracy
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Training time: {train_time:.1f} s, validation accuracy: {val_acc:.4f}")

    results[name] = {"trainable": trainable, "time": train_time, "acc": val_acc,
                     "loss": history.history["loss"],
                     "val_acc": history.history["val_accuracy"]}

# ---- e. Plot the training loss (and validation accuracy) for both experiments ----
epochs_range = range(1, EPOCHS + 1)
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
for name, r in results.items():
    ax_loss.plot(epochs_range, r["loss"], marker="o", label=name)
    ax_acc.plot(epochs_range, r["val_acc"], marker="o", label=name)
ax_loss.set_title("Training loss")
ax_loss.set_ylabel("Loss")
ax_acc.set_title("Validation accuracy")
ax_acc.set_ylabel("Accuracy")
for ax in (ax_loss, ax_acc):
    ax.set_xlabel("Epoch")
    ax.set_xticks(list(epochs_range))
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("MobileNetV2 on flowers: frozen vs fine-tuned")
fig.tight_layout()
fig.savefig(os.path.join("outputs", "q2_training_loss.png"), dpi=120)
print("\nSaved plot to outputs/q2_training_loss.png")

# ---- f. Comparison table ----
# Printed as a Markdown table so it can be pasted straight into the README.
# It's also saved to a file along with the loss for each epoch.
lines = ["| Method | Trainable Parameters | Training Time | Accuracy |",
         "|---|---|---|---|"]
for name, r in results.items():
    lines.append(f"| {name} | {r['trainable']:,} | {r['time']:.1f} s | {r['acc'] * 100:.2f}% |")
table = "\n".join(lines)
print("\n" + table)

with open(os.path.join("outputs", "q2_results.md"), "w") as f:
    f.write(table + "\n\nTraining loss per epoch:\n")
    for name, r in results.items():
        f.write(f"- {name}: " + ", ".join(f"{v:.4f}" for v in r["loss"]) + "\n")
    f.write("\nValidation accuracy per epoch:\n")
    for name, r in results.items():
        f.write(f"- {name}: " + ", ".join(f"{v:.4f}" for v in r["val_acc"]) + "\n")
print("Saved results to outputs/q2_results.md")
