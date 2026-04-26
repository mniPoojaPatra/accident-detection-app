# train.py
import os
import argparse
import math
import random
import shutil

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

try:
    # optional: used only when class weight computation requested
    from sklearn.utils.class_weight import compute_class_weight
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

# Config
IMG_H = 250
IMG_W = 250
BATCH_SIZE = 16
SEED = 42


def build_model(input_shape=(IMG_H, IMG_W, 3), num_classes=2):
    """Small CNN for binary classification (1 output, sigmoid)."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inp)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    if num_classes == 2:
        out = layers.Dense(1, activation='sigmoid')(x)    # binary
        loss = 'binary_crossentropy'
        metrics = ['accuracy']
    else:
        out = layers.Dense(num_classes, activation='softmax')(x)
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']
    model = models.Model(inp, out)
    model.compile(optimizer='adam', loss=loss, metrics=metrics)
    return model


def ensure_structure(dataset_dir, train_ratio=0.85):
    """
    If dataset/ contains class folders directly (e.g. 'Accident', 'NonAccident'),
    and train/val are missing, split into dataset/train/... and dataset/val/...
    """
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        return

    # find class folders (top-level)
    classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    # if names include train/val already, do nothing
    if 'train' in classes or 'val' in classes:
        return

    print("No train/val found; creating splits inside dataset/")
    for c in classes:
        class_path = os.path.join(dataset_dir, c)
        imgs = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        random.seed(SEED)
        random.shuffle(imgs)
        cut = int(len(imgs) * train_ratio)
        train_imgs = imgs[:cut]
        val_imgs = imgs[cut:]
        train_dest = os.path.join(dataset_dir, 'train', c)
        val_dest = os.path.join(dataset_dir, 'val', c)
        os.makedirs(train_dest, exist_ok=True)
        os.makedirs(val_dest, exist_ok=True)
        for f in train_imgs:
            shutil.copy(os.path.join(class_path, f), os.path.join(train_dest, f))
        for f in val_imgs:
            shutil.copy(os.path.join(class_path, f), os.path.join(val_dest, f))


def compute_weights_if_requested(train_flow, use_class_weights):
    if not use_class_weights:
        return None
    if not _HAS_SKLEARN:
        print("scikit-learn not installed; skipping class_weight. Install with `pip install scikit-learn` to enable.")
        return None
    y = train_flow.classes  # numeric labels
    classes = np.unique(y)
    cw = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
    return class_weight


def main(args):
    dataset_dir = args.dataset
    out_model = args.output
    epochs = args.epochs
    batch = args.batch_size
    use_class_weights = args.class_weights
    save_format = args.save_format.lower()

    ensure_structure(dataset_dir)

    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise SystemExit(f"Expected dataset/train and dataset/val directories under '{dataset_dir}'")

    # Data generators (train augmentation + val rescale)
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        horizontal_flip=True,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.05,
        height_shift_range=0.05,
        fill_mode='nearest'
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_flow = train_gen.flow_from_directory(
        train_dir,
        target_size=(IMG_H, IMG_W),
        batch_size=batch,
        class_mode='binary',
        shuffle=True,
        seed=SEED
    )
    val_flow = val_gen.flow_from_directory(
        val_dir,
        target_size=(IMG_H, IMG_W),
        batch_size=batch,
        class_mode='binary',
        shuffle=False
    )

    print("Train samples:", train_flow.samples, "Val samples:", val_flow.samples)
    print("Class indices (train):", train_flow.class_indices)

    # build model
    model = build_model(num_classes=2)
    model.summary()

    os.makedirs(os.path.dirname(out_model) or ".", exist_ok=True)

    cb_list = [
        callbacks.ModelCheckpoint(out_model, monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]

    # correctly compute steps (use ceil to avoid running out of data)
    steps_per_epoch = max(1, math.ceil(train_flow.samples / batch))
    validation_steps = max(1, math.ceil(val_flow.samples / batch))
    print("steps_per_epoch =", steps_per_epoch, "validation_steps =", validation_steps)

    class_weight = compute_weights_if_requested(train_flow, use_class_weights)
    if class_weight:
        print("Using class weights:", class_weight)

    history = model.fit(
        train_flow,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_flow,
        validation_steps=validation_steps,
        callbacks=cb_list,
        class_weight=class_weight
    )

    # save final model in requested format
    if save_format == 'keras' or out_model.endswith('.keras'):
        save_path = out_model if out_model.endswith('.keras') else out_model.rsplit('.', 1)[0] + '.keras'
        model.save(save_path)
        print("Saved model to", save_path)
    else:
        # default to h5
        save_path = out_model if out_model.endswith('.h5') else out_model.rsplit('.', 1)[0] + '.h5'
        model.save(save_path)
        print("Saved model to", save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset", help="path to dataset folder")
    parser.add_argument("--output", type=str, default="model/model.h5", help="where to save model (extension .h5 or .keras)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--class_weights", action='store_true', help="compute balanced class weights from training set")
    parser.add_argument("--save_format", type=str, default="h5", choices=['h5', 'keras'], help="model save format")
    args = parser.parse_args()
    main(args)
