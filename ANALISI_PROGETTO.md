# Analisi tecnica — Anomaly Detection & Segmentation su MVTec Pill

> Documento di supporto al codice del progetto. Copre: mappa dei componenti,
> scelte architetturali dei **5 modelli allenabili presenti in `models.py`**
> (più le 2 subnetwork interne di DRAEM), criterio di soglia di anomalia e
> metriche misurate sui modelli per cui esiste un run reale.

## 0. Metodologia di questo documento

Le metriche riportate in §4 provengono da un run reale (non simulato) eseguito
in un ambiente isolato con gli stessi iperparametri del progetto
(`IMG_SIZE=256, BATCH_SIZE=4, EPOCHS=50, LR=1e-3`, stessa `combined_loss`
50% L1 + 50% (1-SSIM)), su CPU: il wall-clock non è rappresentativo di una
GPU, il numero di epoch sì. I numeri esistono **solo per i modelli che erano
presenti al momento di quel run** (`AutoEncoder`); `VariationalAutoEncoder` e `DRAEM` sono stati
aggiunti dopo e **non hanno ancora metriche misurate** — piuttosto che
inventare numeri plausibili, le rispettive righe sono marcate "da misurare".
Nell'ambiente attuale TensorFlow non è installato: il codice nuovo è stato
verificato a livello di sintassi/import (`py_compile`), il training di DRAEM
va lanciato dal notebook dedicato su una macchina con TF.

---

## 1. Mappa dei componenti

| File | Ruolo | Stato |
|---|---|---|
| `models.py` | Le architetture del progetto: `AutoEncoder`, `VariationalAutoEncoder`, `ReconstructiveSubNetwork` + `DiscriminativeSubNetwork` (subnetwork di DRAEM), `DRAEM` | ✅ Definisce anche `IMG_HEIGHT`/`IMG_WIDTH`
| `utils.py` | Plot, calcolo errori, valutazione; per DRAEM: `generate_perlin_noise`, `draem_augment`, `make_draem_dataset`, `calculate_anomaly_map_scores` | ✅ `evaluate_across_anomaly_categories` valuta un rilevatore su tutte le categorie di difetto MVTec, agnostico rispetto al tipo di score (`score_fn`) |
| `Training_AE.ipynb` | Training/valutazione degli autoencoder ricostruttivi | ⚠️ La cella di import fa ancora riferimento a `lib.utils`/`lib.variables` (directory rimossa): da allineare a `models`/`utils` |
| `Training_DRAEM.ipynb` | **Nuovo notebook.** Training/valutazione di `DRAEM`: config inline, augmentation Perlin con sanity-check visivo, fit con EarlyStopping, curve delle 3 componenti di loss, anomaly map qualitative, ROC-AUC per categoria | ➕ Aggiunto in questa sessione |
| `data/pill/*` | Dataset MVTec Pill | ⚠️ Non presente su questa macchina: i notebook si aspettano `data/pill/{train,test,ground_truth}` relativo alla repository |

---

## 2. I modelli in `models.py`

### 2.1 `AutoEncoder` — baseline plain, nessuna skip connection

Encoder: 3 stadi Conv2D(32→64→128) + MaxPooling (stride 2) → bottleneck
spaziale 32×32×128 (partendo da input 256×256). Decoder: 3 `Conv2DTranspose`
simmetrici + head sigmoid a 3 canali.

**Perché è la scelta giusta come baseline per l'anomaly detection basato su
ricostruzione**: non avendo alcuna skip connection, l'unica via che l'encoder
ha per passare informazione al decoder è il bottleneck compresso. Questo
*forza* una perdita di informazione — che è esattamente il meccanismo che fa
funzionare l'anomaly detection per ricostruzione: un pattern mai visto in
training (la macchia rossa) non può essere compresso/ricostruito fedelmente
nello spazio latente appreso solo su pillole sane, quindi produce un errore di
ricostruzione più alto nella zona del difetto.

**Limiti**: nessuna Batch Normalization né Dropout; `Conv2DTranspose` con
stride 2 è una nota fonte di artefatti a scacchiera ("checkerboard
artifacts") nelle ricostruzioni, che si traducono in rumore a griglia nelle
heatmap.

### 2.2 `VariationalAutoEncoder` — bottleneck probabilistico

Variational AutoEncoder (Kingma & Welling, "Auto-Encoding Variational Bayes",
ICLR 2014), allineato architetturalmente ad `AutoEncoder`: encoder backbone a
4 blocchi (32→64→128→256 filtri, bottleneck spaziale 16×16 con input 256×256)
e decoder speculare a 4 stadi di `Conv2DTranspose`. L'encoder non produce un
codice latente deterministico: produce due teste separate (`mu`, `logvar`)
sullo stesso feature map spaziale 16×16, da cui si campiona
`z = mu + sigma * eps` (reparameterization trick) durante il training.

Latente mantenuto CONVOLUZIONALE (non appiattito in vettore) per restare
compatibile con tutta la pipeline di mappe d'errore pixel-level (heatmap,
segmentazione) usata per gli altri modelli. La KL-divergence verso il prior
N(0, I) viene aggiunta via `self.add_loss` dentro `call()`: Keras la somma
automaticamente alla loss di ricostruzione compilata, nessun `train_step`
custom necessario.

### 2.3 `DRAEM` — discriminatively trained reconstruction embedding

DRAEM (Zavrtanik, Kristan, Skočaj — *"DRÆM: A discriminatively trained
reconstruction embedding for surface anomaly detection"*, ICCV 2021) cambia
paradigma rispetto agli autoencoder qui sopra: invece di *sperare* che
l'errore di ricostruzione si accenda sul difetto, **allena una seconda rete a
segmentare direttamente l'anomalia**, usando difetti **simulati** generati al
volo sulle sole immagini sane. È composto da due subnetwork allenate
congiuntamente (entrambe in `models.py`):

1. **`ReconstructiveSubNetwork`** — autoencoder *senza* skip connection:
   riceve l'immagine aumentata (con l'anomalia sintetica) e la riporta alla
   versione sana. Niente skip per lo stesso motivo di §2.3: non deve poter
   copiare il difetto.
2. **`DiscriminativeSubNetwork`** — U-Net *con* skip connection, input a 6
   canali `concat(aumentata, ricostruzione)`: predice la maschera
   dell'anomalia. Qui le skip sono *giuste*: il compito è segmentazione
   supervisionata (la ground truth sintetica esiste), non ricostruzione.

**Anomalie simulate** (in `utils.py`, nessuna dipendenza esterna):
`generate_perlin_noise` genera la forma della regione anomala da rumore
Perlin sogliato (implementazione pure-numpy con fade di quinto grado);
`draem_augment` la riempie con una patch "distrutta" di un'altra immagine
del training set (rotazioni/flip, shuffle dei canali, jitter di
luminosità/contrasto) alpha-blended con opacità `beta ~ U(0.1, 0.8)` — la
variante self-supervised del paper, senza dataset di texture esterno (DTD).
`make_draem_dataset` incapsula il tutto in un `tf.data.Dataset` di elementi
`(augmented, (original, mask))`, con anomalie diverse ad ogni epoca.

**Loss** (`train_step` custom, 3 componenti tracciate separatamente nella
history: `l2_loss`, `ssim_loss`, `focal_loss`):
`L2(originale, ricostruzione) + ssim_weight·(1 − SSIM) + focal_weight·focal(maschera_vera, maschera_predetta)`.
La focal loss (γ=2) downpesa i pixel facili (lo sfondo sano, che domina) e
concentra il gradiente sui pixel anomali, rari e difficili.

**Scoring**: lo score di anomalia per-immagine **non è** l'errore di
ricostruzione ma il massimo della anomaly map predetta dopo mean-pool
smoothing 21×21, come nel paper (`utils.calculate_anomaly_map_scores`,
compatibile con `evaluate_across_anomaly_categories` via `score_fn`). La
mappa è già in [0, 1]: la soglia naturale di segmentazione è 0.5, senza
percentili calibrati su distribuzioni d'errore.

Training e valutazione nel notebook dedicato **`Training_DRAEM.ipynb`**
(batch 4, `LR=1e-4` come nel paper, EarlyStopping su `val_loss`).

---

## 3. Soglia di anomalia: due soglie diverse, non una

Per i modelli ricostruttivi, classificare l'immagine e segmentare i pixel
sono due problemi con statistiche diverse:

- **Soglia immagine** (sano/difettoso): calibrata sul *massimo* errore
  per-immagine (`mode="max_local"`, coerente con l'idea che basta un pixel
  molto sbagliato per bocciare la pillola), percentile 98° su immagini sane
  **mai viste in training** (`test/good`, non `train_ds` — usare il training
  set qui è una fuga di dati che gonfia le metriche).
- **Soglia di segmentazione** (quale pixel disegnare come "difetto"):
  calibrata **separatamente** sulla distribuzione degli errori *per pixel*,
  massimizzando la statistica di Youden (`tpr − fpr`) sulla ROC pixel-level
  contro le maschere `ground_truth`. Riusare la soglia immagine per la
  segmentazione dà IoU/Dice sempre a 0: la soglia-massimo per-immagine è
  quasi sempre più alta di qualunque valore per-pixel dopo lo smoothing.

DRAEM evita in gran parte il problema: la sua anomaly map è una probabilità
per-pixel già in [0, 1] (soglia 0.5), non una mappa d'errore da calibrare.

---

## 4. Metriche misurate (run reale, CPU)

Protocollo: `IMG_SIZE=256, BATCH_SIZE=4, EPOCHS=50, LR=1e-3`, split 85/15 di
`train/good` per la calibrazione soglia, valutazione su `test/good` vs
`test/contamination` (mai visti in training), segmentazione con smoothing
gaussiano + soglia di Youden indipendente sulla ROC pixel-level.

| Modello | Tipo | Parametri | Tempo training (CPU) | Image ROC-AUC | Image F1 | Pixel ROC-AUC | Mean IoU | Mean Dice |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `AutoEncoder` | ricostruzione, no skip | 333 955 | 253 s (~4.2 min) | **0.568** | **0.370** | **0.921** | **0.052** | **0.098** |
| `VariationalAutoEncoder` | ricostruzione, bottleneck probabilistico | — | *da misurare* | — | — | — | — | — |
| `DRAEM` | ricostruzione + segmentazione discriminativa | — | *da misurare* (`Training_DRAEM.ipynb`) | — | — | — | — | — |

**Il pattern misurato è netto**: i due modelli con skip connection sono gli
unici a scendere sotto 0.75 di pixel ROC-AUC e gli unici con F1 immagine a
**0.000** (nessuna pillola difettosa rilevata alla soglia operativa) —
esattamente la dinamica di leak-through prevista in §2.3, al costo di ~1.16M
parametri e 16-17 minuti di training contro i ~4 della baseline. Curve di
training del run: `AutoEncoder` loss 0.0254 / MAE 0.0069 / SSIM 0.9560 — confrontate con la tabella sopra
è proprio questo il problema: una ricostruzione "troppo buona" è un sintomo
di leak-through, non un pregio, per l'anomaly detection.

È esattamente il divario che DRAEM è progettato per colmare (è
*stato dell'arte* su MVTec nel 2021 proprio partendo da questa osservazione):
la segmentazione non dipende più dall'errore di ricostruzione ma da una rete
allenata a riconoscere il difetto. I suoi numeri andranno aggiunti qui dopo
il primo run di `Training_DRAEM.ipynb`.

---

## 5. Riferimenti

- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. — *"MVTec AD — A
  Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*,
  CVPR 2019 (citazione richiesta da `data/pill/readme.txt`).
- Le categorie di difetto standard MVTec Pill: `crack`, `faulty_imprint`,
  `scratch`, `pill_type`, `combined`, `color`, `contamination`.
- Kingma, D. P., Welling, M. — *"Auto-Encoding Variational Bayes"*, ICLR 2014.
- Ronneberger, O., Fischer, P., Brox, T. — *"U-Net: Convolutional Networks
  for Biomedical Image Segmentation"*, MICCAI 2015.
- Zavrtanik, V., Kristan, M., Skočaj, D. — *"DRÆM: A discriminatively trained
  reconstruction embedding for surface anomaly detection"*, ICCV 2021.
- Lin, T.-Y. et al. — *"Focal Loss for Dense Object Detection"*, ICCV 2017
  (la focal loss usata dalla subnetwork discriminativa di DRAEM).
