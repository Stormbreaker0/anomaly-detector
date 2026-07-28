import tensorflow as tf
from lib.variables import *

# Carichiamo solo le pillole sane per il training dell'Autoencoder
train_ds = tf.keras.utils.image_dataset_from_directory(
    PATH_SANE,
    label_mode=None,          # Nessuna etichetta (Apprendimento Non Supervisionato)
    image_size=(IMG_HEIGHT, IMG_WIDTH),  # Resize images
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42,
    validation_split=0.2,     # Separiamo il 20% per il validation set interno
    subset="training"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    PATH_SANE,
    label_mode=None,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False,
    validation_split=0.2,
    subset="validation"
)