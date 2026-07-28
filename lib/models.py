import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from lib.variables import *


class AutoEncoder(tf.keras.Model):

    def __init__(self, input_shape=(256, 256, 3), **kwargs):
        super(AutoEncoder, self).__init__(**kwargs)

        self.encoder = tf.keras.Sequential(
            [
                layers.Input(shape=input_shape, name="Immagine_Input"),
                # 256x256 -> 128x128
                layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2), padding="same"),
                # 128x128 -> 64x64
                layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2), padding="same"),
                # 64x64 -> 32x32
                layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2), padding="same"),
                # 32x32 -> 16x16
                layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D(
                    (2, 2), padding="same", name="Spazio_Latente"
                ),
            ],
            name="Encoder",
        )

        self.decoder = tf.keras.Sequential(
            [
                # 16x16 -> 32x32
                layers.Conv2DTranspose(
                    256, (3, 3), strides=2, activation="relu", padding="same"
                ),
                # 32x32 -> 64x64
                layers.Conv2DTranspose(
                    128, (3, 3), strides=2, activation="relu", padding="same"
                ),
                # 64x64 -> 128x128
                layers.Conv2DTranspose(
                    64, (3, 3), strides=2, activation="relu", padding="same"
                ),
                # 128x128 -> 256x256
                layers.Conv2DTranspose(
                    32, (3, 3), strides=2, activation="relu", padding="same"
                ),
                # Output head: ricostruzione finale a 3 canali RGB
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
        if isinstance(input_shape, tf.TensorShape):
            internal_shape = input_shape[1:]
        else:
            internal_shape = (
                input_shape[1:] if len(input_shape) == 4 else input_shape
            )
 
        self.encoder.build((None,) + internal_shape)
        encoder_output_shape = self.encoder.compute_output_shape(
            (None,) + internal_shape
        )
        self.decoder.build(encoder_output_shape)
 
        super().build(input_shape)

    def call(self, x, training=False):
        latent = self.encoder(x, training=training)
        reconstructed = self.decoder(latent, training=training)
        return reconstructed


class VariationalAutoEncoder(tf.keras.Model):
    def __init__(self, input_shape=(256, 256, 3), latent_channels=32, kl_weight=1e-5, **kwargs):
        super().__init__(**kwargs)
        self._init_input_shape = input_shape
        self.latent_channels = latent_channels
        self.kl_weight = kl_weight

        self.encoder_backbone = tf.keras.Sequential([
            layers.Input(shape=input_shape, name="Immagine_Input"),

            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),  # 128x128

            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),  # 64x64

            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),  # 32x32

            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),  # 16x16
        ], name="Encoder_Backbone")

        self.mu_head = layers.Conv2D(latent_channels, (1, 1), padding='same', name="mu")
        self.logvar_head = layers.Conv2D(latent_channels, (1, 1), padding='same', name="logvar")

        # Consiglio: Aggiungi un layer Conv2D prima di trasporre per processare il codice 'z'
        self.decoder = tf.keras.Sequential([
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.Conv2DTranspose(256, (3, 3), strides=2, activation='relu', padding='same'),  # 32x32
            layers.Conv2DTranspose(128, (3, 3), strides=2, activation='relu', padding='same'),  # 64x64
            layers.Conv2DTranspose(64, (3, 3), strides=2, activation='relu', padding='same'),   # 128x128
            layers.Conv2DTranspose(32, (3, 3), strides=2, activation='relu', padding='same'),   # 256x256

            layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same', name="Immagine_Ricostruita")
        ], name="Decoder")

    def build(self, input_shape):
        if isinstance(input_shape, tf.TensorShape):
            internal_shape = input_shape[1:]
        else:
            internal_shape = input_shape[1:] if len(input_shape) == 4 else input_shape

        self.encoder_backbone.build((None,) + internal_shape)
        backbone_out_shape = self.encoder_backbone.compute_output_shape((None,) + internal_shape)

        self.mu_head.build(backbone_out_shape)
        self.logvar_head.build(backbone_out_shape)

        latent_shape = backbone_out_shape[:-1] + (self.latent_channels,)
        self.decoder.build(latent_shape)

        super().build(input_shape)

    def encode(self, x):
        features = self.encoder_backbone(x)
        mu = self.mu_head(features)
        logvar = self.logvar_head(features)
        # Clip del logvar per stabilità numerica (evita esplosione dell'esponenziale)
        logvar = tf.clip_by_value(logvar, -10.0, 10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * logvar) * eps

    def call(self, x, training=False):
        mu, logvar = self.encode(x)
        
        z = self.reparameterize(mu, logvar) if training else mu
        reconstruction = self.decoder(z)

        if training:
            # Calcolo corretto della KL scalato sulla dimensione totale delle feature latenti
            kl_elementwise = 1 + logvar - tf.square(mu) - tf.exp(logvar)
            # Media spaziale e sui canali per allineare l'ordine di grandezza alla MSE/BCE di Keras
            kl_loss = -0.5 * tf.reduce_mean(kl_elementwise)
            
            self.add_loss(self.kl_weight * kl_loss)

        return reconstruction


class ReconstructiveSubNetwork(tf.keras.Model):
    """
    Subnetwork ricostruttiva di DRAEM (Zavrtanik et al., ICCV 2021).

    Autoencoder plain SENZA skip connection: riceve l'immagine aumentata
    (con anomalia sintetica) e deve restituire la versione sana.
    L'assenza di skip impedisce il leak-through dell'anomalia verso
    l'output (stessa motivazione dell'AutoEncoder baseline).
    Decoder con UpSampling2D bilineare + Conv2D (niente Conv2DTranspose,
    evita artefatti a scacchiera), come in UNetAutoEncoderUpsampling.
    """

    def __init__(self, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), **kwargs):
        super().__init__(**kwargs)
        self._init_input_shape = input_shape

        self.encoder = tf.keras.Sequential([
            layers.Input(shape=input_shape, name="Immagine_Aumentata"),

            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),   # 256x256 -> 128x128

            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),   # 128x128 -> 64x64

            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),   # 64x64 -> 32x32

            layers.Conv2D(256, (3, 3), activation='relu', padding='same', name="Spazio_Latente"),
        ], name="Reconstructive_Encoder")

        self.decoder = tf.keras.Sequential([
            layers.UpSampling2D((2, 2), interpolation='bilinear'),  # 32x32 -> 64x64
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),

            layers.UpSampling2D((2, 2), interpolation='bilinear'),  # 64x64 -> 128x128
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),

            layers.UpSampling2D((2, 2), interpolation='bilinear'),  # 128x128 -> 256x256
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),

            layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same', name="Immagine_Ricostruita"),
        ], name="Reconstructive_Decoder")

    def call(self, x, training=False):
        x = self.encoder(x, training=training)
        x = self.decoder(x, training=training)
        return x

    def build(self, input_shape):
        dummy = tf.zeros([1, *input_shape[1:]])
        self.call(dummy)
        super().build(input_shape)


class DiscriminativeSubNetwork(tf.keras.Model):
    """
    Subnetwork discriminativa di DRAEM: U-Net CON skip connection.

    Input a 6 canali — concat(immagine aumentata, ricostruzione) — e
    output maschera di segmentazione dell'anomalia a 1 canale (sigmoid).
    Qui le skip connection sono desiderabili: il compito è di
    segmentazione (dove differiscono input e ricostruzione?), non di
    ricostruzione, quindi il leak-through non è un problema.
    Topologia clonata da UNetAutoEncoderUpsampling (upsampling bilineare,
    niente BatchNorm).
    """

    def __init__(self, input_shape=(IMG_HEIGHT, IMG_WIDTH, 6), **kwargs):
        super().__init__(**kwargs)
        self._init_input_shape = input_shape

        # =========================
        # ENCODER
        # =========================
        self.enc1_conv = layers.Conv2D(32, 3, padding='same', use_bias=False)
        self.enc1_act = layers.Activation('relu')
        self.enc1_pool = layers.MaxPooling2D(2)

        self.enc2_conv = layers.Conv2D(64, 3, padding='same', use_bias=False)
        self.enc2_act = layers.Activation('relu')
        self.enc2_pool = layers.MaxPooling2D(2)

        self.enc3_conv = layers.Conv2D(128, 3, padding='same', use_bias=False)
        self.enc3_act = layers.Activation('relu')
        self.enc3_pool = layers.MaxPooling2D(2)

        # =========================
        # BOTTLENECK
        # =========================
        self.bottleneck_conv = layers.Conv2D(256, 3, padding='same', use_bias=False)
        self.bottleneck_act = layers.Activation('relu')

        # =========================
        # DECODER (UPSAMPLING + CONV)
        # =========================
        self.up3 = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')
        self.dec3_conv1 = layers.Conv2D(128, 3, padding='same', use_bias=False)
        self.dec3_act1 = layers.Activation('relu')
        self.dec3_conv2 = layers.Conv2D(128, 3, padding='same', use_bias=False)
        self.dec3_act2 = layers.Activation('relu')

        self.up2 = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')
        self.dec2_conv1 = layers.Conv2D(64, 3, padding='same', use_bias=False)
        self.dec2_act1 = layers.Activation('relu')
        self.dec2_conv2 = layers.Conv2D(64, 3, padding='same', use_bias=False)
        self.dec2_act2 = layers.Activation('relu')

        self.up1 = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')
        self.dec1_conv1 = layers.Conv2D(32, 3, padding='same', use_bias=False)
        self.dec1_act1 = layers.Activation('relu')
        self.dec1_conv2 = layers.Conv2D(32, 3, padding='same', use_bias=False)
        self.dec1_act2 = layers.Activation('relu')

        # =========================
        # OUTPUT: maschera anomalia a 1 canale
        # =========================
        self.out_conv = layers.Conv2D(1, 3, padding='same', activation='sigmoid')

        self.concat = layers.Concatenate()

    def call(self, x, training=False):

        # ========= ENCODER =========
        s1 = self.enc1_conv(x)
        s1 = self.enc1_act(s1)
        x = self.enc1_pool(s1)

        s2 = self.enc2_conv(x)
        s2 = self.enc2_act(s2)
        x = self.enc2_pool(s2)

        s3 = self.enc3_conv(x)
        s3 = self.enc3_act(s3)
        x = self.enc3_pool(s3)

        # ========= BOTTLENECK =========
        x = self.bottleneck_conv(x)
        x = self.bottleneck_act(x)

        # ========= DECODER =========
        x = self.up3(x)
        x = self.concat([x, s3])
        x = self.dec3_conv1(x)
        x = self.dec3_act1(x)
        x = self.dec3_conv2(x)
        x = self.dec3_act2(x)

        x = self.up2(x)
        x = self.concat([x, s2])
        x = self.dec2_conv1(x)
        x = self.dec2_act1(x)
        x = self.dec2_conv2(x)
        x = self.dec2_act2(x)

        x = self.up1(x)
        x = self.concat([x, s1])
        x = self.dec1_conv1(x)
        x = self.dec1_act1(x)
        x = self.dec1_conv2(x)
        x = self.dec1_act2(x)

        return self.out_conv(x)

    def build(self, input_shape):
        dummy = tf.zeros([1, *input_shape[1:]])
        self.call(dummy)
        super().build(input_shape)

class DRAEM(tf.keras.Model):
    """
    DRAEM — "DRÆM: A discriminatively trained reconstruction embedding
    for surface anomaly detection" (Zavrtanik et al., ICCV 2021).

    Due subnetwork addestrate CONGIUNTAMENTE su anomalie simulate
    (maschera Perlin + texture self-supervised, vedi
    utils.make_draem_dataset):

      1. ReconstructiveSubNetwork — autoencoder SENZA skip: riporta
         l'immagine aumentata alla versione sana.
      2. DiscriminativeSubNetwork — U-Net CON skip, input 6 canali
         concat(aumentata, ricostruzione): predice la maschera
         dell'anomalia.

    Loss combinata (train_step custom):
        L2(originale, ricostruzione)
        + ssim_weight * (1 - SSIM(originale, ricostruzione))
        + focal_weight * focal_loss(maschera_vera, maschera_predetta)

    Uso con fit() standard (come gli altri modelli del file): il dataset
    deve produrre (augmented, (original, mask)) — utils.make_draem_dataset.
    Inference: `recon, mask = model(x)`; la anomaly map è `mask`
    (lo score immagine viene da utils.calculate_anomaly_map_scores,
    NON dall'errore di ricostruzione).
    """

    def __init__(self, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                 ssim_weight=1.0, focal_weight=1.0, focal_gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self._init_input_shape = input_shape
        h, w, c = input_shape

        self.reconstructive = ReconstructiveSubNetwork(input_shape=input_shape)
        self.discriminative = DiscriminativeSubNetwork(input_shape=(h, w, c * 2))

        self.ssim_weight = ssim_weight
        self.focal_weight = focal_weight
        self.focal_gamma = focal_gamma
        self.concat = layers.Concatenate()

        # Tracker separati: plot_training_history li vede come metriche
        # normali nella history di fit().
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.l2_tracker = tf.keras.metrics.Mean(name="l2_loss")
        self.ssim_tracker = tf.keras.metrics.Mean(name="ssim_loss")
        self.focal_tracker = tf.keras.metrics.Mean(name="focal_loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.l2_tracker,
                self.ssim_tracker, self.focal_tracker]

    def call(self, x, training=False):
        recon = self.reconstructive(x, training=training)
        mask = self.discriminative(self.concat([x, recon]), training=training)
        return recon, mask

    def _focal_loss(self, y_true, y_pred):
        # Focal loss binaria (Lin et al. 2017): downpesa i pixel facili
        # (lo sfondo sano, che domina) e concentra il gradiente
        # sui pixel anomali, rari e difficili.
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        return tf.reduce_mean(-tf.pow(1.0 - pt, self.focal_gamma) * tf.math.log(pt))

    def _compute_losses(self, augmented, original, true_mask, training):
        recon, pred_mask = self(augmented, training=training)
        l2 = tf.reduce_mean(tf.square(original - recon))
        ssim = tf.reduce_mean(1.0 - tf.image.ssim(original, recon, max_val=1.0))
        focal = self._focal_loss(true_mask, pred_mask)
        total = l2 + self.ssim_weight * ssim + self.focal_weight * focal
        return total, l2, ssim, focal

    def _update_trackers(self, total, l2, ssim, focal):
        self.loss_tracker.update_state(total)
        self.l2_tracker.update_state(l2)
        self.ssim_tracker.update_state(ssim)
        self.focal_tracker.update_state(focal)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        augmented, (original, true_mask) = data
        with tf.GradientTape() as tape:
            total, l2, ssim, focal = self._compute_losses(
                augmented, original, true_mask, training=True)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return self._update_trackers(total, l2, ssim, focal)

    def test_step(self, data):
        augmented, (original, true_mask) = data
        total, l2, ssim, focal = self._compute_losses(
            augmented, original, true_mask, training=False)
        return self._update_trackers(total, l2, ssim, focal)

    def build(self, input_shape):
        dummy = tf.zeros([1, *input_shape[1:]])
        self.call(dummy)
        super().build(input_shape)