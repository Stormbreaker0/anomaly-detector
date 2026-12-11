import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from lib.variables import *


import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="anomaly")
class AutoEncoder(tf.keras.Model):

    def __init__(self, input_shape=(256, 256, 3), latent_channels=16, **kwargs):
        super().__init__(**kwargs)
        self.input_image_shape = tuple(input_shape)
        self.latent_channels = latent_channels

        def enc_block(filters):
            # Conv -> BN -> ReLU -> downsample by 2
            return [
                layers.Conv2D(filters, (3, 3), padding="same"),
                layers.BatchNormalization(),
                layers.ReLU(),
                layers.MaxPooling2D((2, 2), padding="same"),
            ]

        def dec_block(filters):
            # Upsample by 2 -> BN -> ReLU
            return [
                layers.Conv2DTranspose(
                    filters, (3, 3), strides=2, padding="same"
                ),
                layers.BatchNormalization(),
                layers.ReLU(),
            ]

        # Example with 256x256 input: 256 -> 128 -> 64 -> 32 -> 16
        self.encoder = tf.keras.Sequential(
            [
                layers.Input(shape=input_shape, name="Immagine_Input"),
                *enc_block(32),   # 1/2
                *enc_block(64),   # 1/4
                *enc_block(128),  # 1/8
                *enc_block(256),  # 1/16
                # Bottleneck: 1x1 conv squeezes channels (linear, no activation)
                layers.Conv2D(
                    latent_channels, (1, 1), padding="same", name="Spazio_Latente"
                ),
            ],
            name="Encoder",
        )

        # Example with 256x256 input: 16 -> 32 -> 64 -> 128 -> 256
        self.decoder = tf.keras.Sequential(
            [
                # Expand channels back before upsampling
                layers.Conv2D(256, (1, 1), padding="same", activation="relu"),
                *dec_block(256),  # x2
                *dec_block(128),  # x4
                *dec_block(64),   # x8
                *dec_block(32),   # x16 -> back to input resolution
                # Output head: RGB reconstruction in [0, 1]
                layers.Conv2D(
                    3,
                    (3, 3),
                    activation="sigmoid",
                    padding="same",
                    name="Immagine_Ricostruita",
                ),
            ],
            name="Decoder",
        )

    def build(self, input_shape):
        if self.built:
            return
        if isinstance(input_shape, tf.TensorShape):
            input_shape = tuple(input_shape.as_list())
        else:
            input_shape = tuple(input_shape)
        internal_shape = input_shape[1:] if len(input_shape) == 4 else input_shape
        # A forward pass builds both encoder and decoder variables
        dummy = tf.zeros((1,) + tuple(internal_shape), dtype=tf.float32)
        self.call(dummy, training=False)
        super().build(input_shape)

    def call(self, x, training=False):
        latent = self.encoder(x, training=training)
        return self.decoder(latent, training=training)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "input_shape": self.input_image_shape,
                "latent_channels": self.latent_channels,
            }
        )
        return config

    def get_build_config(self):
        return {"input_shape": (None,) + self.input_image_shape}

    def build_from_config(self, config):
        self.build(config["input_shape"])


@tf.keras.utils.register_keras_serializable(package="PillAnomaly")
class UNetSegmenter(tf.keras.Model):
    """U-Net that predicts a binary defect probability map."""

    def __init__(self, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), base_filters=32, **kwargs):
        super().__init__(**kwargs)
        self.input_image_shape = tuple(input_shape)
        self.base_filters = base_filters
        inputs = layers.Input(shape=self.input_image_shape, name="image")

        def conv_block(x, filters, name):
            x = layers.Conv2D(
                filters, 3, padding="same", activation="relu",
                name=f"{name}_conv1",
            )(x)
            x = layers.BatchNormalization(name=f"{name}_bn1")(x)
            x = layers.Conv2D(
                filters, 3, padding="same", activation="relu",
                name=f"{name}_conv2",
            )(x)
            return layers.BatchNormalization(name=f"{name}_bn2")(x)

        e1 = conv_block(inputs, base_filters, "enc1")
        e2 = conv_block(layers.MaxPooling2D()(e1), base_filters * 2, "enc2")
        e3 = conv_block(layers.MaxPooling2D()(e2), base_filters * 4, "enc3")
        e4 = conv_block(layers.MaxPooling2D()(e3), base_filters * 8, "enc4")
        bottleneck = conv_block(
            layers.MaxPooling2D()(e4), base_filters * 16, "bottleneck"
        )

        x = layers.UpSampling2D(interpolation="bilinear")(bottleneck)
        x = conv_block(layers.Concatenate()([x, e4]), base_filters * 8, "dec4")
        x = layers.UpSampling2D(interpolation="bilinear")(x)
        x = conv_block(layers.Concatenate()([x, e3]), base_filters * 4, "dec3")
        x = layers.UpSampling2D(interpolation="bilinear")(x)
        x = conv_block(layers.Concatenate()([x, e2]), base_filters * 2, "dec2")
        x = layers.UpSampling2D(interpolation="bilinear")(x)
        x = conv_block(layers.Concatenate()([x, e1]), base_filters, "dec1")
        outputs = layers.Conv2D(
            1, 1, activation="sigmoid", name="defect_probability"
        )(x)
        self.network = tf.keras.Model(inputs, outputs, name="unet")

    def call(self, inputs, training=False):
        return self.network(inputs, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_shape": self.input_image_shape,
            "base_filters": self.base_filters,
        })
        return config


def build_unet_segmenter(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), base_filters=32):
    """Convenience factory retained for existing training code."""
    return UNetSegmenter(input_shape=input_shape, base_filters=base_filters)
