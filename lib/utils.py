import os
import glob
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, classification_report
import cv2
from matplotlib.patches import Rectangle


def load_cuda():
    # Rileva e usa la GPU se disponibile
    print(tf.config.list_physical_devices('GPU'))
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Configura TensorFlow per usare solo una GPU e abilitare la crescita della memoria
            tf.config.set_visible_devices(gpus[0], 'GPU')
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print(f"GPU rilevata e configurata: {gpus[0].name}")
        except RuntimeError as e:
            # Errori in caso di configurazione della GPU
            print(e)
    else:
        print("Nessuna GPU rilevata. TensorFlow utilizzerà la CPU.")


def plot_raw_images(dir_path, num_images=4, max_cols=4):
    """
    Seleziona immagini casuali da una cartella e le mostra in una griglia
    calcolando dimensioni e canali dinamicamente.
    """
    image_paths = glob.glob(os.path.join(dir_path, '*.png'))

    if not image_paths:
        print(f"Nessuna immagine trovata in: {dir_path}")
        return

    num_display = min(num_images, len(image_paths))
    selected_paths = random.sample(image_paths, num_display)
    
    num_cols = min(num_display, max_cols)
    num_rows = (num_display + num_cols - 1) // num_cols
    
    plt.figure(figsize=(3.5 * num_cols, 3.5 * num_rows))
    plt.suptitle("Raw Images Inspection (Before Dataset Loading)", fontsize=14, weight='bold')

    for i, img_path in enumerate(selected_paths):
        img = Image.open(img_path)
        ax = plt.subplot(num_rows, num_cols, i + 1)
        ax.imshow(img)

        width, height = img.size
        num_channels = len(img.getbands())

        filename = os.path.basename(img_path)
        ax.set_title(f"{filename}\nSize: {height}x{width}x{num_channels}", fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    plt.show()
    print(f"Visualizzate {num_display} immagini casuali estratte da: {dir_path}")


def normalize(image):
    image = tf.cast(image, tf.float32) / 255.0
    return image, image


def plot_dataset_batch_images(dataset, num_to_show=3):
    """
    Estrae un batch dal TensorFlow Dataset, converte i dati in NumPy
    e mostra le immagini preprocessate per un controllo di qualità (Sanity Check).
    """
    for images, _ in dataset.take(1):
        images = images.numpy()
        num_to_show = min(num_to_show, len(images), 9)
        
        plt.figure(figsize=(12, 12))
        plt.suptitle("Sanity Check: Pillole Sane (Preprocessed Dataset)", fontsize=16, weight='bold')
    
        for i in range(num_to_show):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i])
            plt.title(f"Pillola #{i+1}\nShape: {images[i].shape}\nDtype: {images[i].dtype}", fontsize=10)
            plt.axis('off')
    
        plt.tight_layout()
        plt.show()
        break


def plot_training_history(history):
    """
    Genera un'analisi visiva completa delle curve di addestramento dell'Autoencoder.
    Mostra la Loss complessiva a sinistra e il dettaglio di MAE e SSIM a destra.
    """
    h = history.history
    
    plt.figure(figsize=(14, 5))
    plt.suptitle("U-Net Autoencoder Training Analysis", fontsize=14, weight='bold', y=1.02)

    # GRAPH 1: COMBINED LOSS
    plt.subplot(1, 2, 1)
    plt.plot(h['loss'], label='Train Loss', color='blue', linewidth=2)
    if 'val_loss' in h:
        plt.plot(h['val_loss'], label='Val Loss', color='orange', linewidth=2)
    plt.title("Combined Loss Evolution", fontsize=11, weight='bold')
    plt.xlabel("Epochs")
    plt.ylabel("Loss Value")
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)

    # GRAPH 2: DETAILED METRICS (MAE & SSIM)
    plt.subplot(1, 2, 2)
    plt.title("Metrics Breakdown: MAE & SSIM", fontsize=11, weight='bold')
    
    ax1 = plt.gca()
    line1 = ax1.plot(h['mae'], label='MAE (Train)', color='green', linestyle='--')
    if 'val_mae' in h:
        line2 = ax1.plot(h['val_mae'], label='MAE (Val)', color='lightgreen', linestyle='--')
    else:
        line2 = []
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("MAE (Lower is Better)", color='green')
    ax1.tick_params(axis='y', labelcolor='green')

    ax2 = ax1.twinx()
    line3 = ax2.plot(h['ssim_metric'], label='SSIM (Train)', color='red', linestyle='-')
    if 'val_ssim_metric' in h:
        line4 = ax2.plot(h['val_ssim_metric'], label='SSIM (Val)', color='coral', linestyle='-')
    else:
        line4 = []
    ax2.set_ylabel("SSIM (Higher is Better, Max: 1.0)", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    all_lines = line1 + line2 + line3 + line4
    all_labels = [line.get_label() for line in all_lines]
    ax1.legend(all_lines, all_labels, loc='center right')
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def calculate_reconstruction_errors(model, dataset, mode="max_local"):
    """
    Calcola l'errore di ricostruzione in modo ottimizzato per il controllo qualità.
    """
    errors = []
    for batch in dataset:
        images = batch[0] if isinstance(batch, tuple) else batch
        reconstructed = model(images, training=False)
        abs_diff = tf.abs(images - reconstructed)
        pixel_errors = tf.reduce_mean(abs_diff, axis=-1)

        if mode == "max_local":
            batch_errors = tf.reduce_max(pixel_errors, axis=[1, 2])
        elif mode == "mean":
            batch_errors = tf.reduce_mean(pixel_errors, axis=[1, 2])
        
        errors.extend(batch_errors.numpy())
    return np.array(errors)


import numpy as np
import tensorflow as tf

def calculate_pixel_threshold(model, dataset, percentile=99.5):
    """
    Calcola una soglia per i pixel usando gli errori di ricostruzione
    del validation set (composto da immagini sane).

    Parameters
    ----------
    model : tf.keras.Model
        Autoencoder.
    dataset : tf.data.Dataset
        Dataset di validazione.
    percentile : float
        Percentile da utilizzare (es. 99, 99.5, 99.9).

    Returns
    -------
    float
        Pixel threshold.
    """
    pixel_errors = []

    for batch in dataset:
        images = batch[0] if isinstance(batch, tuple) else batch

        reconstructed = model(images, training=False)

        abs_diff = tf.abs(images - reconstructed)

        # errore medio sui canali (H, W)
        error_map = tf.reduce_mean(abs_diff, axis=-1)

        # raccoglie tutti i pixel del batch
        pixel_errors.extend(error_map.numpy().ravel())

    pixel_errors = np.array(pixel_errors)

    threshold = np.percentile(pixel_errors, percentile)

    print(f"Pixel threshold ({percentile}° percentile): {threshold:.6f}")

    return threshold


def evaluate_anomaly_detector(model, sane_dataset, defect_dataset, threshold):
    """
    Valuta l'autoencoder come classificatore binario (Sano vs Difettoso).
    """
    errors_sane = []
    for batch in sane_dataset:
        imgs = batch[0] if isinstance(batch, tuple) else batch
        reco = model(imgs, training=False)
        batch_err = tf.reduce_max(tf.reduce_mean(tf.abs(imgs - reco), axis=-1), axis=[1, 2])
        errors_sane.extend(batch_err.numpy())
        
    errors_defect = []
    for batch in defect_dataset:
        imgs = batch[0] if isinstance(batch, tuple) else batch
        reco = model(imgs, training=False)
        batch_err = tf.reduce_max(tf.reduce_mean(tf.abs(imgs - reco), axis=-1), axis=[1, 2])
        errors_defect.extend(batch_err.numpy())
    
    y_true = np.array([0] * len(errors_sane) + [1] * len(errors_defect))
    y_scores = np.array(errors_sane + errors_defect)
    y_pred = (y_scores > threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    print("="*60)
    print(f"REPORT DI VALUTAZIONE (Soglia impostata: {threshold:.6f})")
    print("="*60)
    print(f"Accuracy Generale: {acc:.4f}")
    print(f"ROC-AUC Score:     {roc_auc:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=['Sano', 'Difettoso']))
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Pred Sano', 'Pred Difetto'],
                yticklabels=['Vero Sano', 'Vero Difetto'])
    plt.title(f"Confusion Matrix (Acc: {acc:.2f})", weight='bold')
    
    plt.subplot(1, 2, 2)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Falsi Allarmi)')
    plt.ylabel('True Positive Rate (Sensibilità)')
    plt.title('Receiver Operating Characteristic (ROC)', weight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def apply_anomaly_overlay(original_img, mask,
                          color=(1.0, 0.0, 0.0),
                          alpha=0.45):
    """
    Evidenzia in rosso le regioni della maschera.
    """

    overlay = original_img.copy()

    color = np.array(color, dtype=np.float32)

    # maschera booleana 2D
    idx = mask.astype(bool)

    overlay[idx] = (
        (1 - alpha) * overlay[idx]
        + alpha * color
    )

    return np.clip(overlay, 0, 1)

def compute_pixel_threshold(model, dataset, percentile=99.5, gaussian_ksize=5):
    """
    Calcola automaticamente la soglia per-pixel come percentile alto della
    distribuzione degli errori di ricostruzione per-pixel su un dataset di
    immagini sane (consigliato: validation set, mai visto in training).

    NOTA DI COERENZA: applica alle mappe d'errore lo STESSO GaussianBlur usato
    da segment_anomaly, perché la segmentazione soglia la mappa smussata:
    soglia e segmentazione devono vedere la stessa distribuzione.

    Parameters
    ----------
    model : tf.keras.Model
        Autoencoder addestrato.
    dataset : tf.data.Dataset
        Dataset di immagini sane normalizzate in [0, 1].
    percentile : float
        Percentile della distribuzione degli errori per-pixel (default 99.5).
    gaussian_ksize : int
        Kernel del filtro gaussiano (deve combaciare con segment_anomaly).

    Returns
    -------
    float
        Soglia per-pixel.
    """
    all_pixel_errors = []
    for batch in dataset:
        images = batch[0] if isinstance(batch, tuple) else batch
        reconstructed = model(images, training=False)
        images = np.clip(np.asarray(images), 0.0, 1.0)
        reconstructed = np.clip(np.asarray(reconstructed), 0.0, 1.0)
        for img, reco in zip(images, reconstructed):
            err = np.mean(np.abs(img - reco), axis=-1).astype(np.float32)
            err_smooth = cv2.GaussianBlur(err, (gaussian_ksize, gaussian_ksize), 0)
            all_pixel_errors.append(err_smooth.ravel())
    all_pixel_errors = np.concatenate(all_pixel_errors)
    return float(np.percentile(all_pixel_errors, percentile))

def segment_anomaly(original_img, reconstructed_img, threshold,
                    gaussian_ksize=5, border_margin=3, min_area=5,
                    error_offset=None):
    """
    Segmenta le regioni anomale e restituisce un'UNICA bounding box globale.

    Pipeline (identica alla vecchia segment_with_fixed_threshold fino alla
    maschera): mappa d'errore = media |orig - reco| sui canali -> GaussianBlur
    -> sogliatura binaria -> azzeramento bordi -> apertura morfologica 3x3 ->
    dilatazione ellittica 5x5. Le componenti con area < min_area vengono
    scartate; le restanti vengono racchiuse in una sola box (unione).

    Returns
    -------
    tuple (err_raw, mask, bbox)
        err_raw : np.ndarray HxW - mappa di differenza grezza (senza blur),
            per la visualizzazione.
        mask : np.ndarray HxW uint8 - maschera binaria dopo pulizia morfologica.
        bbox : tuple (x, y, w, h) oppure None - unica box globale che racchiude
            tutte le regioni anomale; None se nessuna anomalia rilevata.
    """
    original_img = np.asarray(original_img, dtype=np.float32)
    reconstructed_img = np.asarray(reconstructed_img, dtype=np.float32)

    err_raw = np.mean(np.abs(original_img - reconstructed_img), axis=-1)
    if error_offset is not None:
        err_raw = np.maximum(err_raw - np.asarray(error_offset, dtype=np.float32), 0.0)
    err_smooth = cv2.GaussianBlur(err_raw, (gaussian_ksize, gaussian_ksize), 0)
    mask = (err_smooth > threshold).astype(np.uint8)

    if border_margin > 0:
        mask[:border_margin, :] = 0
        mask[-border_margin:, :] = 0
        mask[:, :border_margin] = 0
        mask[:, -border_margin:] = 0

    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_dilated = cv2.dilate(mask_cleaned, kernel_dilate, iterations=1)

    contours, _ = cv2.findContours(mask_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]

    if not rects:
        return err_raw, mask_dilated, None

    x_min = min(x for x, y, w, h in rects)
    y_min = min(y for x, y, w, h in rects)
    x_max = max(x + w for x, y, w, h in rects)
    y_max = max(y + h for x, y, w, h in rects)
    return err_raw, mask_dilated, (x_min, y_min, x_max - x_min, y_max - y_min)


def get_all_bboxes(mask, min_area=5):
    """
    Estrae TUTTE le bounding box delle regioni connesse in una maschera
    binaria, non solo la piu' grande.

    Parameters
    ----------
    mask : np.ndarray (H, W), binaria (0/255 o 0/1)
    min_area : int
        Area minima in pixel per considerare valida una regione (filtra
        rumore/regioni troppo piccole).

    Returns
    -------
    list of tuple
        Lista di bbox (x, y, w, h), una per ogni regione connessa valida.
        Lista vuota se nessuna regione supera min_area.
    """
    mask_uint8 = (mask > 0).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_uint8, connectivity=8
    )

    boxes = []
    # label 0 e' sempre lo sfondo, si parte da 1
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]
        boxes.append((x, y, w, h))

    return boxes


def plot_anomaly_results(model, dataset, pixel_threshold,
                          title="Risultati Anomaly Detection", max_images=4,
                          gaussian_ksize=5, border_margin=3, min_area=5,
                          err_vmax=None, err_vmin=None, error_offset=None):
    """
    Funzione unificata di visualizzazione. Per un batch del dataset mostra
    5 colonne:

    Colonna 1: Immagine originale
    Colonna 2: Ricostruzione dell'autoencoder
    Colonna 3: Mappa di differenza GREZZA (senza blur), scala di grigi/jet, senza colorbar
    Colonna 4: Maschera binaria (calcolata su errore smussato + soglia)
    Colonna 5: Overlay rosso + UNA bounding box gialla per OGNI regione
               anomala connessa (se nessuna regione: etichetta "Nessuna anomalia")

    Parameters
    ----------
    err_vmax : float o None
        Limite superiore della colormap per la mappa di differenza (colonna 3).
        Se None, viene calcolato dinamicamente come massimo degli errori
        del batch corrente, invece di un valore fisso arbitrario.

    Returns
    -------
    list of list
        Una lista di bbox (x, y, w, h) per ciascuna immagine mostrata
        (lista vuota se nessuna anomalia rilevata in quell'immagine).
    """
    all_boxes = []

    for batch in dataset.take(1):
        images = batch[0] if isinstance(batch, tuple) else batch
        reconstructions = model(images, training=False)

        images = np.asarray(images)
        reconstructions = np.asarray(reconstructions)
        num_samples = min(max_images, len(images))

        # Calcola prima tutte le err_raw del batch, per poter fissare
        # un vmax coerente su tutte le immagini mostrate (se non specificato)
        err_maps = []
        for i in range(num_samples):
            img = np.clip(images[i], 0.0, 1.0)
            reco = np.clip(reconstructions[i], 0.0, 1.0)
            # bbox singola di segment_anomaly ignorata: si ricalcolano
            # tutte le bbox dalla mask con get_all_bboxes qui sotto
            err_raw, mask, _ = segment_anomaly(
                img, reco, pixel_threshold,
                gaussian_ksize=gaussian_ksize,
                border_margin=border_margin,
                min_area=min_area,
                error_offset=error_offset,
            )
            boxes = get_all_bboxes(mask, min_area=min_area)
            err_maps.append((img, reco, err_raw, mask, boxes))

        # Calcolo dinamico di vmax
        if err_vmax is None:
            vmax = np.max([e[2] for e in err_maps])
        else:
            vmax = err_vmax

        vmin = 0.0 if err_vmin is None else err_vmin

        fig, axes = plt.subplots(num_samples, 5, figsize=(20, 3.8 * num_samples))
        fig.suptitle(f"{title} (Soglia pixel: {pixel_threshold:.5f}, vmax mappa: {vmax:.4f})",
                     fontsize=14, weight='bold', y=1.02)
        if num_samples == 1:
            axes = np.expand_dims(axes, axis=0)

        for i, (img, reco, err_raw, mask, boxes) in enumerate(err_maps):
            all_boxes.append(boxes)

            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"Originale #{i+1}", weight='bold', fontsize=10)

            axes[i, 1].imshow(reco)
            axes[i, 1].set_title("Ricostruzione", weight='bold', fontsize=10)

            axes[i, 2].imshow(err_raw, cmap='magma', vmin=vmin, vmax=vmax)
            axes[i, 2].set_title("Mappa di Differenza (grezza)", weight='bold', fontsize=10)

            axes[i, 3].imshow(mask, cmap='gray')
            axes[i, 3].set_title("Maschera Binaria", weight='bold', fontsize=10)

            axes[i, 4].imshow(img)
            if boxes:
                for (x, y, w, h) in boxes:
                    axes[i, 4].add_patch(Rectangle((x, y), w, h, edgecolor='yellow',
                                                     facecolor='none', linewidth=2))
                axes[i, 4].set_title(
                    f"Localizzazione Anomalie ({len(boxes)})", weight='bold', fontsize=10
                )
            else:
                axes[i, 4].set_title("Nessuna anomalia", weight='bold', fontsize=10, color='green')

            for j in range(5):
                axes[i, j].axis('off')

        plt.tight_layout()
        plt.show()

    return all_boxes

def evaluate_across_anomaly_categories(score_fn, good_scores, base_path, img_height, img_width,
                                        anomaly_types=None, batch_size=8, title="Modello"):
    """
    Verifica se un rilevatore di anomalie gia' addestrato separa le pillole
    sane da OGNI categoria di difetto MVTec Pill disponibile in data/pill/test/.
    """
    if anomaly_types is None:
        anomaly_types = ["color", "combined", "contamination", "crack",
                          "faulty_imprint", "pill_type", "scratch"]

    results = {}
    y_true_good = np.zeros(len(good_scores))

    for category in anomaly_types:
        path = os.path.join(base_path, "pill", "test", category)
        if not os.path.isdir(path):
            print(f"[skip] cartella non trovata per la categoria '{category}': {path}")
            continue

        ds = tf.keras.utils.image_dataset_from_directory(
            path, label_mode=None, image_size=(img_height, img_width),
            batch_size=batch_size, shuffle=False
        ).map(normalize)

        cat_scores = score_fn(ds)
        y_true = np.concatenate([y_true_good, np.ones(len(cat_scores))])
        y_scores = np.concatenate([good_scores, cat_scores])
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        results[category] = {
            "roc_auc": float(auc(fpr, tpr)),
            "n_images": int(len(cat_scores)),
            "mean_score": float(np.mean(cat_scores)),
        }

    cats = list(results.keys())
    aucs = [results[c]["roc_auc"] for c in cats]

    plt.figure(figsize=(8, 4))
    bars = plt.bar(cats, aucs, color="steelblue")
    plt.axhline(0.5, color="red", linestyle="--", label="Random (AUC=0.5)")
    plt.ylim(0, 1.05)
    plt.ylabel("ROC-AUC (vs test/good)")
    plt.title(f"{title}: separazione sano/difetto per categoria MVTec")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    for bar, a in zip(bars, aucs):
        plt.text(bar.get_x() + bar.get_width() / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.show()

    return results


def compute_harmonic_inverse_histogram(image_dataset, num_samples=400):
    """
    Calcola il target H_mid^{-1} gestendo dinamicamente immagini RGB o scala di grigi.
    """
    percentiles = np.linspace(0, 100, 256)
    quantiles_accumulator = None
    count = 0
    
    for batch in image_dataset.take(num_samples):
        samples = batch.numpy() if hasattr(batch, 'numpy') else batch
        if samples.ndim == 3:
            samples = [samples]
            
        for img in samples:
            if count >= num_samples:
                break
            if img.ndim == 2:
                img = np.expand_dims(img, axis=-1)
                
            num_channels = img.shape[-1]
            if quantiles_accumulator is None:
                quantiles_accumulator = np.zeros((256, num_channels))
                
            for c in range(num_channels):
                quantiles_accumulator[:, c] += np.percentile(img[:, :, c], percentiles)
            count += 1
            
        if count >= num_samples:
            break
            
    return quantiles_accumulator / count


def match_histogram_compiled(image, h_mid_inverse):
    """
    Applica il mapping di specifica dell'istogramma a una singola immagine
    usando il target H_mid_inverse pre-calcolato.
    """
    matched_img = np.zeros_like(image)
    percentiles = np.linspace(0, 100, 256)
    
    for c in range(3):
        channel = image[:, :, c]
        flattened = channel.ravel()
        old_quantiles = np.percentile(flattened, percentiles)
        pixel_percentiles = np.interp(flattened, old_quantiles, percentiles)
        new_values = np.interp(pixel_percentiles, percentiles, h_mid_inverse[:, c])
        matched_img[:, :, c] = new_values.reshape(channel.shape)

    return matched_img
        
def generate_perlin_noise(height, width, min_scale_exp=0, max_scale_exp=5,
                          threshold=0.7, rng=None):
    """
    Genera una maschera binaria di anomalia da rumore Perlin 2D
    (implementazione pure-numpy, nessuna dipendenza esterna).

    La risoluzione della griglia dei gradienti è campionata come potenza
    di due 2**U(min_scale_exp, max_scale_exp) indipendente per asse (come
    nell'augmentation di DRAEM): scale basse producono poche macchie
    grandi, scale alte tante macchie piccole.

    Parameters
    ----------
    height, width : int
        Dimensioni della maschera.
    min_scale_exp, max_scale_exp : int
        Esponenti minimo/massimo della risoluzione (2**exp celle per asse).
    threshold : float
        Soglia sul rumore normalizzato in [0, 1]: i pixel sopra soglia
        diventano anomalia. Con la normalizzazione min-max la maschera
        non è mai completamente vuota.
    rng : np.random.Generator, optional

    Returns
    -------
    np.ndarray
        Maschera binaria float32 di shape (height, width).
    """
    if rng is None:
        rng = np.random.default_rng()

    res_y = 2 ** int(rng.integers(min_scale_exp, max_scale_exp + 1))
    res_x = 2 ** int(rng.integers(min_scale_exp, max_scale_exp + 1))

    # Dimensioni interne multiple della risoluzione della griglia
    pad_h = int(np.ceil(height / res_y) * res_y)
    pad_w = int(np.ceil(width / res_x) * res_x)
    d_y, d_x = pad_h // res_y, pad_w // res_x

    grid = np.mgrid[0:res_y:1.0 / d_y, 0:res_x:1.0 / d_x].transpose(1, 2, 0) % 1
    angles = 2 * np.pi * rng.random((res_y + 1, res_x + 1))
    gradients = np.dstack((np.cos(angles), np.sin(angles)))

    g00 = gradients[:-1, :-1].repeat(d_y, 0).repeat(d_x, 1)
    g10 = gradients[1:, :-1].repeat(d_y, 0).repeat(d_x, 1)
    g01 = gradients[:-1, 1:].repeat(d_y, 0).repeat(d_x, 1)
    g11 = gradients[1:, 1:].repeat(d_y, 0).repeat(d_x, 1)

    n00 = np.sum(np.dstack((grid[..., 0], grid[..., 1])) * g00, 2)
    n10 = np.sum(np.dstack((grid[..., 0] - 1, grid[..., 1])) * g10, 2)
    n01 = np.sum(np.dstack((grid[..., 0], grid[..., 1] - 1)) * g01, 2)
    n11 = np.sum(np.dstack((grid[..., 0] - 1, grid[..., 1] - 1)) * g11, 2)

    # Interpolazione smoothstep di quinto grado (fade di Perlin)
    t = 6 * grid ** 5 - 15 * grid ** 4 + 10 * grid ** 3
    n0 = n00 * (1 - t[..., 0]) + t[..., 0] * n10
    n1 = n01 * (1 - t[..., 0]) + t[..., 0] * n11
    noise = np.sqrt(2) * ((1 - t[..., 1]) * n0 + t[..., 1] * n1)
    noise = noise[:height, :width]

    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    return (noise > threshold).astype(np.float32)

def draem_augment(image, source_pool, rng=None, anomaly_prob=0.5,
                  beta_range=(0.1, 0.8), perlin_threshold=0.7):
    """
    Crea una coppia (immagine aumentata, maschera) per il training DRAEM
    in modalità SELF-SUPERVISED: l'anomalia sintetica è una regione
    Perlin riempita con una patch "distrutta" di un'altra immagine del
    training set (nessun dataset di texture esterno tipo DTD).

    Blending come nel paper: dentro la maschera M, con opacità beta,
        I_aug = (1-M)*I + M*[(1-beta)*S + beta*I]

    Parameters
    ----------
    image : np.ndarray
        Immagine float32 in [0, 1], shape (H, W, 3).
    source_pool : np.ndarray
        Pool (N, H, W, 3) di immagini di training da usare come sorgente.
    rng : np.random.Generator, optional
    anomaly_prob : float
        Probabilità di iniettare un'anomalia; altrimenti ritorna
        l'immagine intatta con maschera zero (il modello deve vedere
        anche esempi sani).
    beta_range : tuple
        Range dell'opacità del blending.
    perlin_threshold : float
        Soglia passata a generate_perlin_noise.

    Returns
    -------
    (np.ndarray, np.ndarray)
        (augmented (H, W, 3), mask (H, W, 1)), entrambe float32.
    """
    if rng is None:
        rng = np.random.default_rng()

    image = np.asarray(image, dtype=np.float32)
    h, w = image.shape[:2]

    if rng.random() > anomaly_prob:
        return image.copy(), np.zeros((h, w, 1), dtype=np.float32)

    mask = generate_perlin_noise(h, w, threshold=perlin_threshold, rng=rng)

    # Sorgente self-supervised: un'altra immagine del pool, resa
    # "estranea" con rotazioni/flip, shuffle dei canali e jitter
    # di luminosità/contrasto.
    src = np.asarray(source_pool[int(rng.integers(len(source_pool)))],
                     dtype=np.float32)
    src = np.rot90(src, k=int(rng.integers(4)))
    if rng.random() < 0.5:
        src = np.flip(src, axis=1)
    src = src[..., rng.permutation(3)]
    src = np.clip(src * rng.uniform(0.5, 1.5) + rng.uniform(-0.1, 0.1), 0.0, 1.0)
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)

    beta = rng.uniform(*beta_range)
    m3 = mask[..., None]
    augmented = image * (1.0 - m3) + m3 * ((1.0 - beta) * src + beta * image)
    return augmented.astype(np.float32), m3.astype(np.float32)

def make_draem_dataset(images, batch_size=8, shuffle=True, anomaly_prob=0.5,
                       seed=None):
    """
    Costruisce il tf.data.Dataset per il training di DRAEM a partire dalle
    sole immagini sane: ogni elemento e' (augmented, (original, mask)),
    il formato atteso da DRAEM.train_step/test_step.

    L'augmentation (draem_augment: maschera Perlin + sorgente
    self-supervised presa dallo stesso pool) gira in numpy dentro
    tf.numpy_function, quindi ad ogni epoca le anomalie simulate sono
    diverse — e' il comportamento voluto: il modello non vede mai due
    volte lo stesso difetto sintetico.

    Parameters
    ----------
    images : np.ndarray
        Immagini sane float32 in [0, 1], shape (N, H, W, 3). Usate sia
        come esempi sia come pool sorgente per draem_augment.
    batch_size : int
    shuffle : bool
        Rimescola gli indici ad ogni epoca (disattivare per validazione).
    anomaly_prob : float
        Passato a draem_augment.
    seed : int, optional
        Rende riproducibili shuffle e augmentation.

    Returns
    -------
    tf.data.Dataset
        Batch di (augmented (B,H,W,3), (original (B,H,W,3), mask (B,H,W,1))).
    """
    images = np.asarray(images, dtype=np.float32)
    n, h, w, c = images.shape
    rng = np.random.default_rng(seed)

    def _augment_np(idx):
        img = images[int(idx)]
        aug, mask = draem_augment(img, images, rng=rng,
                                  anomaly_prob=anomaly_prob)
        return aug, img.copy(), mask

    def _tf_map(idx):
        aug, orig, mask = tf.numpy_function(
            _augment_np, [idx], [tf.float32, tf.float32, tf.float32])
        aug.set_shape((h, w, c))
        orig.set_shape((h, w, c))
        mask.set_shape((h, w, 1))
        return aug, (orig, mask)

    ds = tf.data.Dataset.from_tensor_slices(np.arange(n, dtype=np.int64))
    if shuffle:
        ds = ds.shuffle(n, seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_tf_map, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def calculate_anomaly_map_scores(model, dataset, smoothing_ksize=21):
    """
    Score di anomalia per-immagine da un modello DRAEM: massimo della
    anomaly map predetta dalla subnetwork discriminativa, dopo mean-pool
    smoothing (come nel paper DRAEM), NON errore di ricostruzione.

    Stessa firma di ritorno di calculate_reconstruction_errors, quindi
    utilizzabile con evaluate_across_anomaly_categories via
    score_fn=lambda ds: calculate_anomaly_map_scores(model, ds).

    Parameters
    ----------
    model : DRAEM
        Modello il cui call() ritorna (ricostruzione, maschera).
    dataset : tf.data.Dataset
        Batch di immagini (o tuple il cui primo elemento sono immagini).
    smoothing_ksize : int
        Lato del filtro di mean-pooling applicato alla mappa prima del
        massimo (21 nel paper); riduce i falsi massimi da singolo pixel.

    Returns
    -------
    np.ndarray
        Uno score per immagine (piu' alto = piu' anomala).
    """
    scores = []
    for batch in dataset:
        imgs = batch[0] if isinstance(batch, tuple) else batch
        _, masks = model(imgs, training=False)
        maps = tf.nn.avg_pool2d(masks, ksize=smoothing_ksize,
                                strides=1, padding="SAME")
        scores.extend(tf.reduce_max(maps, axis=[1, 2, 3]).numpy())
    return np.array(scores)

    
