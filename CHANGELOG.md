# Changelog

Modifiche applicate a `lib/` e `Training.ipynb` in questa sessione, in aggiunta
a quanto già documentato in `ANALISI_PROGETTO.md` (bug fix, 3 modelli
aggiunti). Ogni voce riporta cosa è cambiato e perché.

## `lib/utils.py`

- **Aggiunti import**: `cv2`, `from matplotlib.patches import Rectangle`
  (necessari alle funzioni nuove sotto).
- **`segment_anomaly_map(error_map, threshold, ...)`** — nuova funzione.
  Trasforma una mappa 2D continua di anomalia (errore di ricostruzione o
  distanza PatchCore) in una maschera di segmentazione binaria e in una
  **lista di bounding box**, una per ogni regione anomala connessa: una
  pillola con più difetti separati produce più box, non una sola. Pipeline:
  smoothing gaussiano → soglia → pulizia bordi → apertura morfologica →
  dilatazione → contorni esterni.
- **`plot_anomaly_localization(images, error_maps, threshold, ...)`** — nuova
  funzione. Per ogni pillola mostra originale con bounding box multiple,
  maschera di segmentazione e overlay heatmap (JET alpha-blended). Riusa
  `segment_anomaly_map`, unificando le due pipeline heatmap incoerenti che
  esistevano prima (una in `plot_reconstructions_with_heatmap`, una ad-hoc
  nell'ultima cella del notebook — gap segnalato in `ANALISI_PROGETTO.md`
  §4.3/§6 punto 7). Ritorna le box per immagine.
- **`evaluate_across_anomaly_categories(score_fn, good_scores, ...)`** — nuova
  funzione. Verifica se un rilevatore già addestrato separa le pillole sane
  da **ogni** categoria di difetto MVTec Pill (`color, combined,
  contamination, crack, faulty_imprint, pill_type, scratch`), non solo da
  quella impostata in `ANOMALY_TYPE`. Nessun nuovo training: un solo forward
  pass per categoria. Mostra un grafico a barre della ROC-AUC per categoria e
  ritorna i risultati numerici.

## `lib/variables.py`

- **`EPOCHS`**: invariato (50), ma ora è documentato come tetto massimo, non
  come numero di epoche effettivo (vedi sotto, `EarlyStopping`).
- **`VALIDATION_SPLIT = 0.15`** — nuovo. Percentuale di `train/good` riservata
  a validazione (mai vista nei pesi).
- **`EARLY_STOPPING_PATIENCE = 8`** — nuovo. Epoche di tolleranza senza
  miglioramento di `val_loss` prima dello stop.

## `Training.ipynb`

Da 34 a 44 celle. Nessuna cella preesistente è stata rimossa; le celle
originali 0-21 restano quelle del progetto (a parte le modifiche mirate
elencate sotto).

- **Cella 0 (import)**: aggiunti `segment_anomaly_map`,
  `plot_anomaly_localization`, `evaluate_across_anomaly_categories` da
  `lib.utils`.
- **Cella 3 (caricamento dataset)**: `val_ds` — prima commentato e mai usato
  — è ora attivo (`validation_split=VALIDATION_SPLIT`), riservato da
  `train/good` per calibrare `EarlyStopping`.
- **Cella 5 (normalizzazione)**: `val_ds` normalizzato e messo in prefetch
  come `train_ds`/`test_ds`.
- **Cella 7 (training `AutoEncoder`)**: aggiunto `EarlyStopping(monitor=
  'val_loss', patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)` e
  `validation_data=val_ds`; stampa il numero di epoche effettive a fine
  training invece di assumere sempre `EPOCHS`.
- **Cella 21 (localizzazione su pillole difettose)**: la soglia fissa
  `THRESHOLD_ANOMALY = 0.20` (scollegata dalle soglie calibrate, bug
  documentato in `ANALISI_PROGETTO.md` §3.5) è sostituita da `threshold_98`
  già calcolato; il codice ad-hoc di bounding box è sostituito dalla chiamata
  a `plot_anomaly_localization`.
- **Nuova cella dopo la 21**: ciclo `evaluate_across_anomaly_categories` per
  la baseline `AutoEncoder` su tutte le 7 categorie MVTec.
- **Cella "InpaintingAutoEncoder" (training)**: stesso trattamento della
  cella 7 (`EarlyStopping` + `validation_data=val_ds` + stampa epoche
  effettive).
- **Nuova cella dopo la valutazione di `InpaintingAutoEncoder`**: ciclo
  `evaluate_across_anomaly_categories`.
- **Cella "MemAEAutoEncoder" (training)**: stesso trattamento.
- **Nuova cella dopo la valutazione di `MemAEAutoEncoder`**: ciclo
  `evaluate_across_anomaly_categories`.
- **Nuove celle nella sezione `PatchCoreLite`**:
  - segmentazione + bounding box multiple sulle pillole con contaminazione,
    tramite `plot_anomaly_localization` sulla mappa di distanza k-NN
    (`patchcore.anomaly_map`), soglia `threshold_98_pc` già calcolata;
  - ciclo `evaluate_across_anomaly_categories` su tutte le 7 categorie
    (usando `patchcore.score`, nessun training aggiuntivo).

## Note aperte

- Non eseguibile in questo ambiente: `tensorflow`/`cv2`/`nbformat` non sono
  installati qui, quindi le modifiche sono state verificate per sintassi
  (`ast.parse`) e coerenza di variabili/ordine celle, non eseguendo
  effettivamente il notebook. Da rilanciare per vedere epoche effettive per
  modello e ROC-AUC reali per categoria.
- `UNetAutoEncoder`/`UNetAutoEncoderUpsampling` restano non istanziate nel
  notebook (solo corrette in `lib/models.py`, mai allenate qui) — se in
  futuro vengono aggiunte celle di training per queste due, andrebbero
  wired allo stesso schema `EarlyStopping`/`validation_data`.
- Recommendation ancora aperte da `ANALISI_PROGETTO.md` non toccate in questa
  sessione: `ANOMALY_TYPE="crack"` invariato, data leak in cella 17
  originale (`train_ds` passato come "sano" a `evaluate_anomaly_detector`),
  metriche pixel-level (IoU/Dice) non integrate in `lib/utils.py`, pulizia di
  `lib/dataloader.py` (mai importato).
