"""
Rilevatore di anomalie basato su feature embedding pre-addestrate, ispirato a
PaDiM (Defard et al., 2020) e PatchCore (Roth et al., 2022).

A differenza dei tre autoencoder in lib/models.py, qui non c'e' alcun
training per backpropagation: una CNN pre-addestrata su ImageNet (MobileNetV2)
viene usata solo per estrarre feature locali (patch-level) dalle pillole
sane. Si costruisce una "memory bank" di riferimento con quelle feature
(sottocampionata in stile coreset per restare leggera), e a inferenza si
misura la distanza di ogni patch di test dal suo vicino piu' prossimo nella
banca: piu' la distanza e' alta, piu' quella zona e' probabilmente anomala.

Nessuna epoca di training backprop -> e' l'opzione piu' efficiente in tempo
di calcolo tra i modelli confrontati in questo progetto (il costo e' tutto
nel singolo forward pass di estrazione feature).
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import applications
from sklearn.neighbors import NearestNeighbors


class PatchCoreLite:
    """
    Parametri
    ---------
    input_shape : (H, W, C) - deve combaciare con le immagini normalizzate [0,1]
    layer_names : livelli intermedi di MobileNetV2 da cui estrarre le feature.
                  Default: due profondita' diverse (32x32 e 16x16 a partire da
                  input 256x256), in linea con la scelta "livelli medi" di
                  PaDiM/PatchCore (i livelli troppo superficiali sono troppo
                  generici, quelli troppo profondi troppo specifici di ImageNet).
    coreset_size : numero massimo di vettori patch tenuti nella memory bank
                   (sottocampionamento casuale invece del greedy k-center
                   dell'articolo originale, per restare semplice/efficiente).
    n_neighbors : quanti vicini mediare per il punteggio di anomalia.
    """

    def __init__(self, input_shape=(256, 256, 3),
                 layer_names=("block_3_project_BN", "block_6_project_BN"),
                 coreset_size=8000, n_neighbors=3, seed=42):
        self.input_shape = input_shape
        self.layer_names = list(layer_names)
        self.coreset_size = coreset_size
        self.n_neighbors = n_neighbors
        self.seed = seed
        self._rng = np.random.RandomState(seed)

        self.backbone = self._build_backbone()
        self.feature_map_size = None   # (h, w) del livello piu' grande, impostato al primo forward
        self.knn = None
        self.bank_ = None

    def _build_backbone(self):
        base = applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=self.input_shape
        )
        base.trainable = False
        outputs = [base.get_layer(name).output for name in self.layer_names]
        return tf.keras.Model(inputs=base.input, outputs=outputs, name="patchcore_backbone")

    def _extract_patch_features(self, images):
        """
        images: tensor/array (B, H, W, C) in [0,1].
        Ritorna un array (B, h0, w0, C_tot) di feature patch-level, dove
        (h0, w0) e' la risoluzione del primo layer (la piu' grande tra quelle
        scelte) e C_tot e' la concatenazione dei canali di tutti i livelli
        (i livelli piu' piccoli vengono ricampionati per bilineare a (h0, w0)).
        """
        images = applications.mobilenet_v2.preprocess_input(images * 255.0)
        feats = self.backbone(images, training=False)
        if not isinstance(feats, (list, tuple)):
            feats = [feats]

        h0, w0 = feats[0].shape[1], feats[0].shape[2]
        if self.feature_map_size is None:
            self.feature_map_size = (h0, w0)

        aligned = [feats[0]]
        for f in feats[1:]:
            aligned.append(tf.image.resize(f, (h0, w0), method="bilinear"))

        return tf.concat(aligned, axis=-1).numpy()  # (B, h0, w0, C_tot)

    def fit(self, dataset):
        """
        dataset: iterabile di batch immagine (tf.data.Dataset o lista di
        array), SOLO pillole sane. Costruisce la memory bank di riferimento.
        """
        all_patches = []
        for batch in dataset:
            imgs = batch[0] if isinstance(batch, (tuple, list)) else batch
            patch_feats = self._extract_patch_features(imgs)
            b, h, w, c = patch_feats.shape
            all_patches.append(patch_feats.reshape(b * h * w, c))

        bank = np.concatenate(all_patches, axis=0)

        # Sottocampionamento stile coreset: se la banca e' piu' grande del
        # budget, ne teniamo un sottoinsieme casuale invece di tutti i patch
        # (mantiene la ricerca del vicino piu' prossimo veloce e leggera).
        if bank.shape[0] > self.coreset_size:
            idx = self._rng.choice(bank.shape[0], size=self.coreset_size, replace=False)
            bank = bank[idx]

        self.bank_ = bank
        self.knn = NearestNeighbors(n_neighbors=self.n_neighbors, metric="euclidean")
        self.knn.fit(bank)
        return self

    def anomaly_map(self, images, output_size=None):
        """
        Ritorna, per ogni immagine del batch, una mappa 2D (H, W) di distanza
        media dal vicino piu' prossimo nella memory bank, ricampionata alla
        risoluzione `output_size` (default: risoluzione di input) — e'
        direttamente la heatmap di anomalia, confrontabile con le mappe
        d'errore degli autoencoder in lib/utils.py.
        """
        if self.knn is None:
            raise RuntimeError("Chiama fit() su un dataset di pillole sane prima di anomaly_map().")

        output_size = output_size or (self.input_shape[0], self.input_shape[1])
        patch_feats = self._extract_patch_features(images)
        b, h, w, c = patch_feats.shape

        flat = patch_feats.reshape(b * h * w, c)
        distances, _ = self.knn.kneighbors(flat)
        patch_scores = distances.mean(axis=1).reshape(b, h, w)

        maps = tf.image.resize(
            patch_scores[..., np.newaxis], output_size, method="bilinear"
        ).numpy()[..., 0]
        return maps

    def score(self, images):
        """Punteggio immagine = max della anomaly_map (criterio 'max-local',
        coerente con calculate_reconstruction_errors in lib/utils.py, per
        rendere le soglie/metriche confrontabili tra tutti i modelli)."""
        maps = self.anomaly_map(images)
        return maps.reshape(maps.shape[0], -1).max(axis=1)
