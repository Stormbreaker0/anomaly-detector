"""Reproducible comparison of an unsupervised AutoEncoder and supervised U-Net.

MVTec Pill has only healthy images in train/good and annotated defects in test.
This script therefore creates a deterministic, category-stratified 60/20/20
train/validation/test split from the annotated defect images. The final test
subset is shared by both models. This protocol is distinct from the official
MVTec test protocol and must be described as such in any report.
"""
from pathlib import Path
import json
import random

import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

from lib.models import AutoEncoder, UNetSegmenter
from lib.variables import IMG_HEIGHT, IMG_WIDTH, SEED

ROOT = Path("data/pill")
CATEGORIES = [
    "color", "combined", "contamination", "crack",
    "faulty_imprint", "pill_type", "scratch",
]
BATCH_SIZE = 8
EPOCHS = 100


def split_records(records, seed):
    records = list(records)
    random.Random(seed).shuffle(records)
    n = len(records)
    n_test = max(1, round(n * 0.2))
    n_val = max(1, round(n * 0.2))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    boundary_train = n - n_val - n_test
    boundary_val = n - n_test
    return records[:boundary_train], records[boundary_train:boundary_val], records[boundary_val:]


def load_rgb(path):
    image = Image.open(path).convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_mask(path):
    image = Image.open(path).convert("L")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.NEAREST)
    return (np.asarray(image) > 0).astype(np.float32)[..., None]


def load_records(records):
    images = np.stack([load_rgb(row[0]) for row in records])
    masks = np.stack([load_mask(row[1]) for row in records])
    return images, masks


def dice_bce(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    axes = (1, 2, 3)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    dice = (2.0 * intersection + 1.0) / (
        tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes) + 1.0
    )
    return bce + 1.0 - tf.reduce_mean(dice)


def autoencoder_loss(y_true, y_pred):
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    ssim_loss = tf.reduce_mean(
        1.0 - tf.image.ssim(y_true, y_pred, max_val=1.0)
    )
    return 0.8 * l1 + 0.2 * ssim_loss


def choose_dice_threshold(masks, scores):
    truth = masks.reshape(-1).astype(bool)
    values = scores.reshape(-1)
    candidates = np.unique(np.concatenate([
        np.linspace(0.01, 0.99, 99),
        np.quantile(values, np.linspace(0.5, 0.999, 101)),
    ]))
    dice_values = []
    for threshold in candidates:
        predicted = values >= threshold
        dice_values.append(
            2 * np.logical_and(predicted, truth).sum()
            / (predicted.sum() + truth.sum() + 1e-8)
        )
    return float(candidates[int(np.argmax(dice_values))])


def image_scores_from_maps(error_maps, spec):
    flat = np.asarray(error_maps).reshape(len(error_maps), -1)
    if spec["kind"] == "max":
        return flat.max(axis=1)
    if spec["kind"] == "topk":
        k = max(1, int(np.ceil(spec["fraction"] * flat.shape[1])))
        return np.partition(flat, -k, axis=1)[:, -k:].mean(axis=1)
    if spec["kind"] == "percentile":
        return np.percentile(flat, spec["percentile"], axis=1)
    raise ValueError("Unknown image score: {}".format(spec))


def augment_pair(image, mask):
    flip_lr = tf.random.uniform([]) < 0.5
    flip_ud = tf.random.uniform([]) < 0.5
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    image = tf.cond(flip_lr, lambda: tf.image.flip_left_right(image), lambda: image)
    mask = tf.cond(flip_lr, lambda: tf.image.flip_left_right(mask), lambda: mask)
    image = tf.cond(flip_ud, lambda: tf.image.flip_up_down(image), lambda: image)
    mask = tf.cond(flip_ud, lambda: tf.image.flip_up_down(mask), lambda: mask)
    return tf.image.rot90(image, k), tf.image.rot90(mask, k)


def augment_autoencoder_pair(image, target):
    flip_lr = tf.random.uniform([]) < 0.5
    flip_ud = tf.random.uniform([]) < 0.5
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    image = tf.cond(flip_lr, lambda: tf.image.flip_left_right(image), lambda: image)
    target = tf.cond(flip_lr, lambda: tf.image.flip_left_right(target), lambda: target)
    image = tf.cond(flip_ud, lambda: tf.image.flip_up_down(image), lambda: image)
    target = tf.cond(flip_ud, lambda: tf.image.flip_up_down(target), lambda: target)
    return tf.image.rot90(image, k), tf.image.rot90(target, k)


def evaluate(name, maps, y_test, image_labels, threshold,
             image_threshold, image_scores=None):
    if image_scores is None:
        image_scores = maps.max(axis=(1, 2, 3))
    image_pred = image_scores >= image_threshold
    image_cm = confusion_matrix(image_labels, image_pred.astype(np.int32), labels=[0, 1])
    image_metrics = {
        "accuracy": float(accuracy_score(image_labels, image_pred)),
        "precision": float(precision_score(image_labels, image_pred, zero_division=0)),
        "recall": float(recall_score(image_labels, image_pred, zero_division=0)),
        "f1": float(f1_score(image_labels, image_pred, zero_division=0)),
        "confusion_matrix": image_cm.tolist(),
        "threshold": float(image_threshold),
    }

    pred = (maps >= threshold).reshape(-1).astype(np.int32)
    truth = y_test.astype(bool)
    truth = truth.reshape(-1).astype(np.int32)
    pixel_cm = confusion_matrix(truth, pred, labels=[0, 1])
    pixel_metrics = {
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
        "f1_dice": float(f1_score(truth, pred, zero_division=0)),
        "iou": float(pixel_cm[1, 1] / (
            pixel_cm[1, 1] + pixel_cm[0, 1] + pixel_cm[1, 0] + 1e-8
        )),
        "confusion_matrix": pixel_cm.tolist(),
        "threshold": float(threshold),
    }
    print(
        "{}: IMAGE accuracy={:.3f}, precision={:.3f}, recall={:.3f}, F1={:.3f}; "
        "PIXEL precision={:.3f}, recall={:.3f}, F1/Dice={:.3f}, IoU={:.3f}".format(
            name, image_metrics["accuracy"], image_metrics["precision"],
            image_metrics["recall"], image_metrics["f1"],
            pixel_metrics["precision"], pixel_metrics["recall"],
            pixel_metrics["f1_dice"], pixel_metrics["iou"],
        )
    )
    return {"image": image_metrics, "pixel": pixel_metrics}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    splits = {"train": [], "val": [], "test": []}
    for index, category in enumerate(CATEGORIES):
        image_dir = ROOT / "test" / category
        records = [
            (path, ROOT / "ground_truth" / category / (path.stem + "_mask.png"), category)
            for path in sorted(image_dir.glob("*.png"))
        ]
        if not records or not all(row[1].exists() for row in records):
            raise FileNotFoundError("Immagine o maschera mancante per " + category)
        parts = split_records(records, SEED + index)
        for key, part in zip(("train", "val", "test"), parts):
            splits[key].extend(part)
        print("{}: train={} val={} test={}".format(category, *(len(p) for p in parts)))

    good_paths = sorted((ROOT / "train" / "good").glob("*.png"))
    good_train, good_val, _ = split_records(good_paths, SEED)
    good_test = sorted((ROOT / "test" / "good").glob("*.png"))
    x_train_good = np.stack([load_rgb(p) for p in good_train])
    x_val_good = np.stack([load_rgb(p) for p in good_val])
    x_test_good = np.stack([load_rgb(p) for p in good_test])
    x_train_def, y_train_def = load_records(splits["train"])
    x_val_def, y_val_def = load_records(splits["val"])
    x_test_def, y_test_def = load_records(splits["test"])

    # AutoEncoder: only healthy training images are used for gradient updates.
    ae = AutoEncoder(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    ae.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=autoencoder_loss,
    )
    ae_train_ds = tf.data.Dataset.from_tensor_slices((x_train_good, x_train_good))
    ae_train_ds = ae_train_ds.shuffle(
        len(x_train_good), seed=SEED, reshuffle_each_iteration=True
    )
    ae_train_ds = ae_train_ds.map(
        augment_autoencoder_pair, num_parallel_calls=tf.data.AUTOTUNE
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    ae.fit(
        ae_train_ds,
        validation_data=(x_val_good, x_val_good),
        epochs=EPOCHS,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=15, restore_best_weights=True
            ),
        ],
    )

    def raw_ae_maps(images):
        reconstruction = ae.predict(images, batch_size=BATCH_SIZE, verbose=0)
        return np.mean(np.abs(images - reconstruction), axis=-1, keepdims=True)

    # Subtract reconstruction errors that recur at the same locations on healthy
    # validation images (for example pill contours and normal print texture).
    ae_error_floor = np.quantile(raw_ae_maps(x_val_good), 0.99, axis=0)

    def ae_maps(images):
        corrected = np.maximum(raw_ae_maps(images) - ae_error_floor, 0.0)
        return np.stack([
            cv2.GaussianBlur(error_map[..., 0], (5, 5), 0)[..., None]
            for error_map in corrected
        ])

    # U-Net: real defect masks plus healthy images with empty masks.
    x_train_unet = np.concatenate([x_train_good, x_train_def])
    y_train_unet = np.concatenate([
        np.zeros((*x_train_good.shape[:3], 1), np.float32), y_train_def
    ])
    x_val_unet = np.concatenate([x_val_good, x_val_def])
    y_val_unet = np.concatenate([
        np.zeros((*x_val_good.shape[:3], 1), np.float32), y_val_def
    ])
    unet = UNetSegmenter((IMG_HEIGHT, IMG_WIDTH, 3), base_filters=16)
    unet.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=dice_bce)
    train_ds = tf.data.Dataset.from_tensor_slices((x_train_unet, y_train_unet))
    train_ds = train_ds.shuffle(
        len(x_train_unet), seed=SEED, reshuffle_each_iteration=True
    )
    train_ds = train_ds.map(augment_pair, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    unet.fit(
        train_ds,
        validation_data=(x_val_unet, y_val_unet),
        epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=25, restore_best_weights=True
        )],
    )

    # One held-out test set for both methods.
    x_test = np.concatenate([x_test_good, x_test_def])
    y_test = np.concatenate([
        np.zeros((*x_test_good.shape[:3], 1), np.float32), y_test_def
    ])
    image_labels = np.concatenate([
        np.zeros(len(x_test_good), dtype=np.int32),
        np.ones(len(x_test_def), dtype=np.int32),
    ])
    val_ae_maps = np.concatenate([ae_maps(x_val_good), ae_maps(x_val_def)])
    val_ae_masks = np.concatenate([
        np.zeros((*x_val_good.shape[:3], 1), np.float32), y_val_def
    ])
    val_image_labels = np.concatenate([
        np.zeros(len(x_val_good), np.int32), np.ones(len(x_val_def), np.int32)
    ])
    score_candidates = [
        {"name": "max", "kind": "max"},
        {"name": "top_0.1pct_mean", "kind": "topk", "fraction": 0.001},
        {"name": "top_0.5pct_mean", "kind": "topk", "fraction": 0.005},
        {"name": "top_1pct_mean", "kind": "topk", "fraction": 0.01},
        {"name": "top_2pct_mean", "kind": "topk", "fraction": 0.02},
        {"name": "p99", "kind": "percentile", "percentile": 99.0},
        {"name": "p99.5", "kind": "percentile", "percentile": 99.5},
        {"name": "p99.9", "kind": "percentile", "percentile": 99.9},
    ]
    val_ae_good_maps = val_ae_maps[:len(x_val_good)]
    score_validation_f1 = {}
    score_validation_thresholds = {}
    for spec in score_candidates:
        validation_scores = image_scores_from_maps(val_ae_maps, spec)
        candidates = np.unique(np.quantile(
            validation_scores, np.linspace(0.0, 1.0, 201)
        ))
        f1_values = [
            f1_score(val_image_labels, validation_scores >= threshold, zero_division=0)
            for threshold in candidates
        ]
        best_index = int(np.argmax(f1_values))
        score_validation_f1[spec["name"]] = float(f1_values[best_index])
        score_validation_thresholds[spec["name"]] = float(candidates[best_index])
    selected_image_score = max(
        score_candidates, key=lambda spec: score_validation_f1[spec["name"]]
    )
    threshold_ae_image = score_validation_thresholds[selected_image_score["name"]]
    print("F1 image validation per score:", score_validation_f1)
    print("Score immagine AE selezionato:", selected_image_score["name"])
    val_unet_maps = unet.predict(x_val_unet, batch_size=BATCH_SIZE, verbose=0)
    threshold_ae = choose_dice_threshold(val_ae_masks, val_ae_maps)
    threshold_unet = choose_dice_threshold(y_val_unet, val_unet_maps)
    val_unet_image_scores = val_unet_maps.max(axis=(1, 2, 3))
    unet_image_candidates = np.unique(np.quantile(
        val_unet_image_scores, np.linspace(0.0, 1.0, 201)
    ))
    unet_image_f1 = [
        f1_score(val_image_labels, val_unet_image_scores >= threshold, zero_division=0)
        for threshold in unet_image_candidates
    ]
    threshold_unet_image = float(
        unet_image_candidates[int(np.argmax(unet_image_f1))]
    )
    test_ae_maps = ae_maps(x_test)
    test_unet_maps = unet.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

    results = {
        "AutoEncoder": evaluate(
            "AutoEncoder", test_ae_maps, y_test, image_labels, threshold_ae,
            threshold_ae_image,
            image_scores=image_scores_from_maps(test_ae_maps, selected_image_score),
        ),
        "U-Net": evaluate(
            "U-Net", test_unet_maps, y_test, image_labels, threshold_unet,
            threshold_unet_image,
        ),
    }
    Path("saved_models").mkdir(exist_ok=True)
    ae.save("saved_models/ae_comparison.keras")
    np.save("saved_models/ae_comparison_error_floor.npy", ae_error_floor)
    unet.save("saved_models/unet_supervised_pill.keras")
    with open("saved_models/comparison_results.json", "w", encoding="utf-8") as file:
        json.dump({
            "protocol": "category-stratified 60/20/20 defect split; shared held-out test",
            "seed": SEED,
            "image_size": [IMG_HEIGHT, IMG_WIDTH],
            "ae_normal_error_floor_percentile": 99,
            "image_threshold_selection": "maximum validation F1",
            "ae_image_score": selected_image_score,
            "ae_validation_image_f1_by_score": score_validation_f1,
            "results": results,
        }, file, indent=2)
if __name__ == "__main__":
    main()
