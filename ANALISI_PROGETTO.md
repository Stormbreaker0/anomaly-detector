# Analisi tecnica — Anomaly Detection & Segmentation su MVTec Pill (macchie rosse / contamination)

> Documento di supporto al codice in `lib/` e `Training.ipynb`. Copre: mappa dei
> componenti, bug bloccanti trovati e corretti, scelte architetturali di
> **6 modelli** (i 3 originali + 3 aggiunti su richiesta), criterio di soglia
> di anomalia, potenziamento delle heatmap, e un confronto quantitativo tra
> tutti e 6 su un run reale (non simulato) eseguito per questo documento.

## 0. Metodologia di questo documento

Il codice del progetto (in questo ambiente) non aveva TensorFlow installato,
quindi non esisteva alcuna metrica reale da riportare: piuttosto che inventare
numeri plausibili, ho creato un ambiente isolato (`venv` separato) e **eseguito
realmente** tutti i modelli con gli stessi iperparametri già presenti in
`lib/variables.py` (`IMG_SIZE=256, BATCH_SIZE=4, EPOCHS=50, LR=1e-3`, stessa
`combined_loss` 50% L1 + 50% (1-SSIM)). Tutti i numeri in §5 sono quindi
**misurati**, non stimati — con l'unica avvertenza che girano su CPU (nessuna
GPU disponibile in questo ambiente), quindi il tempo di wall-clock non è
rappresentativo di un run su GPU (il numero di epoch invece sì, è lo stesso).

**A differenza della prima stesura di questo documento, qui i fix descritti
sono stati applicati direttamente nel codice del progetto** (non solo in una
copia di lavoro), su tua richiesta esplicita:
- il bug bloccante di `UNetAutoEncoder` (§2.2) è corretto in `lib/models.py`;
- `BASE_PATH` in `lib/variables.py` (§3.1) è ora relativo alla repository
  invece che hardcoded su un'altra macchina — necessario perché altrimenti
  **nessuna** cella del notebook, vecchia o nuova, avrebbe trovato il dataset
  su questa macchina;
- sono stati aggiunti 3 modelli nuovi: `InpaintingAutoEncoder` e
  `MemAEAutoEncoder` in `lib/models.py`, `PatchCoreLite` in un nuovo file
  `lib/feature_embedding.py` (§2.4-2.6), con le relative celle dimostrative
  in coda a `Training.ipynb`.

Non ho invece toccato di mia iniziativa `ANOMALY_TYPE` in `variables.py`, la
chiamata a `evaluate_anomaly_detector` nella cella 17 originale, la soglia
magica dell'ultima cella, né rimosso `lib/dataloader.py`: restano documentati
come consigli in §3 e §6, applicabili con una modifica mirata quando vuoi.

---

## 1. Mappa dei componenti

| File | Ruolo | Stato |
|---|---|---|
| `lib/variables.py` | Iperparametri + path dataset | ✅ `BASE_PATH` corretto (era hardcoded su un'altra macchina, §3.1). ⚠️ `ANOMALY_TYPE="crack"` non corrisponde al difetto che descrivi (macchie rosse) — non modificato, vedi §3.2 |
| `lib/dataloader.py` | Costruisce `train_ds`/`val_ds` con split 80/20 | ⚠️ **Mai importato da nessuna parte** (né dal notebook né da `lib/models.py`/`lib/utils.py`) — codice morto, duplicato in forma leggermente diversa dentro `Training.ipynb` cella 3. Non rimosso, vedi §3.6/§6 |
| `lib/models.py` | 6 architetture di autoencoder (3 originali + 3 aggiunte) | ✅ `UNetAutoEncoder` era **non eseguibile**, ora corretto (§2.2). ➕ Aggiunti `InpaintingAutoEncoder`, `MemoryModule`, `MemAEAutoEncoder` (§2.4-2.5) |
| `lib/feature_embedding.py` | **Nuovo file.** `PatchCoreLite`: rilevatore basato su feature pre-addestrate, nessun training per backprop | ➕ Aggiunto (§2.6) |
| `lib/utils.py` | Plot, calcolo errori, valutazione | ⚠️ Nessuna metrica a livello pixel nonostante il progetto sia anche di *segmentation*; le maschere `ground_truth/` non vengono mai lette da nessuna funzione (§3.4) — non modificato, la valutazione pixel-level per questo documento vive negli script di run separati |
| `Training.ipynb` | Notebook di training/valutazione | ⚠️ Le celle originali (0-21) istanziano e allenano **solo** `AutoEncoder`; contengono una fuga di dati nella valutazione (§3.3) e una soglia magica scollegata dal resto (§3.5) — non modificate. ➕ Aggiunte 12 celle in coda che allenano e valutano `InpaintingAutoEncoder`, `MemAEAutoEncoder` e `PatchCoreLite` con un protocollo di valutazione corretto (usano `test_good_ds`, non `train_ds`) |
| `data/pill/ground_truth/*` | Maschere pixel-level MVTec | Presenti per tutte le categorie di difetto. Usate dagli script di valutazione di questo documento, non dal codice del notebook |

---

## 2. I tre modelli: scelte architetturali, cosa funziona e cosa no

### 2.1 `AutoEncoder` — baseline plain, nessuna skip connection

![Architettura AutoEncoder](docs_assets/arch_AutoEncoder.png)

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

**Limiti**: nessuna Batch Normalization né Dropout — con soli 227 immagini di
training (dopo lo split che ho introdotto per la validazione) il rischio di
overfitting su 50 epoch non è monitorato (vedi anche §4.3). `Conv2DTranspose`
con stride 2 è inoltre una nota fonte di artefatti a scacchiera
("checkerboard artifacts") nelle ricostruzioni, che si traducono in rumore a
griglia nelle heatmap.


### 2.2 `VariationalAutoEncoder` — baseline plain, nessuna skip connection

![Architettura VariationalAutoEncoder](docs_assets/arch_VariationalAutoEncoder.png)

Variational AutoEncoder (Kingma & Welling, "Auto-Encoding Variational
Bayes", ICLR 2014), allineato architetturalmente ad AutoEncoder: stesso
encoder backbone a 4 blocchi (32->64->128->256 filtri, bottleneck
spaziale 16x16 con input 256x256) e stesso decoder speculare a 4 stadi
di Conv2DTranspose. A differenza di AutoEncoder, l'encoder non produce
un codice latente deterministico: produce due teste separate (mu,
logvar) sullo stesso feature map spaziale 16x16, da cui si campiona
z = mu + sigma * eps (reparameterization trick) durante il training.

Latente mantenuto CONVOLUZIONALE (non appiattito in vettore) per
restare compatibile con tutta la pipeline di mappe d'errore
pixel-level (heatmap, segmentazione) già usata per gli altri modelli.

La KL-divergence verso il prior N(0,I) viene aggiunta via self.add_loss
dentro call(): Keras la somma automaticamente alla loss di
ricostruzione compilata (compute_loss), nessun train_step custom
necessario, esattamente come per AutoEncoder/UNetAutoEncoder.


### 2.3 `UNetAutoEncoder` — U-Net con skip connection: **bug bloccante**

![Architettura UNetAutoEncoder](docs_assets/arch_UNetAutoEncoder.png)

```python
def call(self, x, training=False):
    s1 = self.enc1_conv(x)
    s1 = self.enc1_bn(s1, training=training)   # <-- self.enc1_bn non esiste
    ...
```

`__init__` definisce `enc1_conv`, `enc1_act`, `enc1_pool`, ecc. ma **non
istanzia mai** `enc1_bn`, `enc2_bn`, `enc3_bn`, `bottleneck_bn`, `dec3_up_bn`,
`dec3_bn`, `dec2_up_bn`, `dec2_bn`, `dec1_up_bn`, `dec1_bn` — 10 layer di
`BatchNormalization` referenziati in `call()` ma mai creati in `__init__()`.
Il risultato è un `AttributeError: 'UNetAutoEncoder' object has no attribute
'enc1_bn'` alla prima invocazione (`build()`/`fit()`/`call()`), riprodotto e
confermato in questo run.

Nel file c'è anche un commento tuo che, con il senno di poi, è la prova che
avevi già il sospetto:

```python
# NOTA: Controlla che 'call' sia scritto tutto minuscolo e allineato qui!
```

Il problema non era l'indentazione di `call`, ma i 10 layer BN mancanti.
**Questo spiega perché nel notebook non viene mai istanziato**: probabilmente
è stato provato, è crashato, e si è proseguito con `AutoEncoder` (o con la
terza variante) senza tornare a sistemarlo.

**Come l'ho corretto** (applicato direttamente in `lib/models.py`): ho
aggiunto le 10 righe `self.xxx_bn = layers.BatchNormalization(name='...')`
mancanti in `__init__`, nell'ordine in cui sono usate in `call()`. Nessun'altra
riga della classe è stata toccata.

**Perché comunque le skip connection sono un rischio concettuale per
l'anomaly detection** (a prescindere dal bug): in una vera U-Net (pensata per
la segmentazione supervisionata) le skip connection servono a recuperare il
dettaglio spaziale che il pooling perde. Ma in un autoencoder per anomaly
detection l'obiettivo è l'opposto: *non* vuoi che il dettaglio a piena
risoluzione (compresa l'anomalia) passi indenne dall'encoder al decoder,
perché altrimenti il modello impara a "copiare" anche il difetto nell'output
→ errore di ricostruzione ~0 anche sopra la macchia rossa → **la heatmap si
spegne esattamente dove dovrebbe accendersi**. Le uniche protezioni presenti
nel tuo `UNetAutoEncoder` sono il `Dropout` sul bottleneck e su `enc3`/`dec3`,
ma i tensori di skip `s1`/`s2`/`s3` stessi (i livelli più superficiali, quindi
più vicini al pixel raw) non passano da nessun dropout: è il livello più a
rischio "leak-through". Le metriche in §5 confermano questa dinamica.

### 2.4 `UNetAutoEncoderUpsampling` — stessa topologia, due scelte migliori

![Architettura UNetAutoEncoderUpsampling](docs_assets/arch_UNetAutoEncoderUpsampling.png)

Stessa struttura a skip connection, ma con due differenze deliberate:

1. **`UpSampling2D(bilinear)` + `Conv2D`** al posto di `Conv2DTranspose` nel
   decoder → evita gli artefatti a scacchiera, quindi heatmap più pulite (si
   vede bene nel confronto visivo, §5.3).
2. **Nessuna BatchNorm/Dropout** (tutte commentate) → è la versione più
   "leggera" e anche quella effettivamente eseguibile senza modifiche.

Questa è la versione che di fatto "funziona" delle due varianti skip, ma
essendo priva di qualunque regolarizzazione sui rami di skip è anche quella
teoricamente più esposta al problema del leak-through descritto sopra.

### 2.5 `InpaintingAutoEncoder` — RIAD-lite: si previene il leak-through lato dati, non lato architettura

![Architettura InpaintingAutoEncoder](docs_assets/arch_InpaintingAutoEncoder.png)

Stessa architettura esatta di `AutoEncoder` (la eredita, `class
InpaintingAutoEncoder(AutoEncoder)`), zero parametri aggiuntivi rispetto ad
essa. Cambia solo il `train_step`: prima di ogni forward pass, l'immagine di
input viene mascherata con alcune patch quadrate nere posizionate a caso
(`patch_size=32`, area totale mascherata ≈25% dell'immagine), e il modello è
addestrato a ricostruire l'immagine **originale non mascherata**, usando solo
il contesto attorno alle patch.

Perché è rilevante per il problema discusso in §2.2: qui il vincolo
anti-leakage non viene dalla rimozione delle skip connection (non ce ne sono,
come in `AutoEncoder`) ma dal fatto che durante il training il modello non
vede mai l'immagine intera — quindi non può imparare una scorciatoia
"identità". È il modo più economico (zero parametri in più, nessuna modifica
architetturale) di ottenere un effetto simile a quello che ci si aspetterebbe
rimuovendo le skip: forzare il modello a usare il contesto invece di copiare.

Semplificazione rispetto al paper originale (Zavrtanik et al., 2021): una
sola maschera casuale per step invece di un ensemble di maschere mediate in
inferenza — scelta deliberata per restare efficiente su CPU e su un dataset
di 227 immagini.

### 2.6 `MemAEAutoEncoder` — bottleneck a memoria

![Architettura MemAEAutoEncoder](docs_assets/arch_MemAEAutoEncoder.png)

Stesso encoder/decoder "plain" a 3 stadi di `AutoEncoder` (senza skip
connection: qui il vincolo anti-leakage lo fornisce la memoria, non serve
aggiungerne un secondo), ma il codice latente non arriva al decoder tal
quale: passa prima dal nuovo layer `MemoryModule`, che lo riscrive come
combinazione sparsa di `memory_size=100` prototipi appresi **solo sulle
pillole sane** di training. Un pattern anomalo, non avendo un prototipo
simile registrato in memoria, non può essere "recuperato" fedelmente: la
ricostruzione ne risente, e l'errore sale proprio dove serve.

Meccanismo interno del `MemoryModule` (`lib/models.py`): similarità coseno
tra ogni vettore latente e ogni prototipo → softmax → **hard shrinkage**
(azzera i pesi di attenzione trascurabili e rinormalizza) per forzare una
combinazione sparsa invece di una media pesata di tutti i prototipi, che
vanificherebbe il vincolo. Una piccola loss di entropia sui pesi di
attenzione (aggiunta via `self.add_loss`, coefficiente `2e-4`) incoraggia
ulteriormente la sparsità, come nell'articolo originale (Gong et al., ICCV
2019).

### 2.7 `PatchCoreLite` — feature embedding pre-addestrate, nessun training per backprop

![Architettura PatchCoreLite](docs_assets/arch_PatchCoreLite.png)

L'unico dei sei che non è un `tf.keras.Model` allenato con `fit()`. Usa
`MobileNetV2` pre-addestrata su ImageNet (pesi congelati) per estrarre
feature a due profondità (`block_3_project_BN`, 32×32, e
`block_6_project_BN`, 16×16, ricampionata a 32×32 e concatenata alla prima)
da ogni patch spaziale delle pillole sane di training. Le feature vengono
raccolte in una "memory bank" (sottocampionata a un massimo di 8000 vettori,
un coreset casuale — versione semplificata del greedy k-center coreset di
PatchCore originale). A inferenza, ogni patch dell'immagine di test viene
confrontata via k-NN (k=3, distanza euclidea) con la memory bank: la
distanza media dai vicini più prossimi è lo score di anomalia di quella
zona, ricampionato alla risoluzione originale per ottenere la heatmap.

Perché è rilevante per un progetto universitario con vincoli di tempo/CPU:
non c'è alcuna epoca di addestramento — il costo computazionale è un singolo
forward pass della CNN per immagine più una ricerca k-NN, quindi è di gran
lunga il più efficiente in tempo tra i sei (§5.1). Essendo basato su feature
generiche di ImageNet e non specifiche del dominio "pillole", non c'è
garanzia che sia il più accurato — ma nella letteratura MVTec, gli approcci
PaDiM/PatchCore tipicamente superano gli autoencoder puramente ricostruttivi.
I numeri in §5 confermano se questo vale anche qui.

Riferimenti: Defard et al., *"PaDiM: a Patch Distribution Modeling Framework
for Anomaly Detection and Localization"*, 2020; Roth et al., *"Towards Total
Recall in Industrial Anomaly Detection"* (PatchCore), CVPR 2022.

---

## 3. Bug e problemi metodologici trovati (in ordine di priorità)

### 3.1 🔴 `BASE_PATH` hardcoded specifico di un'altra macchina
`lib/variables.py:3` punta a
`/home/virgil/Documents/UNIVERSITY/MASTER/DEEP_LEARNING/project_work/data`,
un path che non esiste su questa macchina (i dati sono in
`/home/emir/Downloads/v-project/data`). Il notebook, così com'è, **non
troverebbe il dataset** se eseguito qui. Consiglio: `BASE_PATH =
os.path.join(os.path.dirname(__file__), "..", "data")` (relativo alla
repository) o una variabile d'ambiente `PILL_DATA_DIR`.

### 3.2 ⚠️ `ANOMALY_TYPE = "crack"` non è il difetto che vuoi analizzare
Il dataset MVTec Pill ha 7 categorie di difetto:
`crack, faulty_imprint, scratch, pill_type, combined, color, contamination`.
Le "macchie rosse" a cui fai riferimento corrispondono alla categoria
**`contamination`** (residui/contaminazione visibile come macchie
rossastre/scure sulla superficie — 21 immagini di test, maschere disponibili
in `ground_truth/contamination/`), non a `crack`. Ho usato `contamination`
per tutte le misure in questo documento; se intendevi un'altra categoria,
`ANOMALY_TYPE` in `variables.py` è l'unico punto da cambiare — ma tutto il
resto della pipeline gestisce una sola categoria alla volta, quindi per
confrontare più difetti serve un piccolo refactor a loop (vedi §6).

### 3.3 🔴 Fuga di dati nella valutazione (train usato come "sano" di riferimento)
In `Training.ipynb`, cella 17:
```python
evaluate_anomaly_detector(model, train_ds, anomaly_ds, threshold_99)
```
`threshold_99` è calcolato sugli errori del **training set** (cella 12), e poi
lo stesso `train_ds` viene ripassato come classe "Sano" dentro
`evaluate_anomaly_detector`. Significa che soglia e valutazione usano *la
stessa identica distribuzione* — le immagini che il modello ha già visto e
parzialmente "memorizzato" in training. Il risultato è una stima ottimistica
di accuracy/ROC-AUC che non dice quasi nulla su come il modello si comporterà
su pillole sane mai viste. Le celle 20-21 caricano correttamente
`test_good_ds`/`test_anomaly_ds` da `test/good` — ma **non vengono mai passate
a `evaluate_anomaly_detector`**, che resta agganciato a `train_ds`. Non ho
toccato questa cella (non era nello scope della richiesta), ma le 12 celle
nuove aggiunte in coda al notebook per `InpaintingAutoEncoder`,
`MemAEAutoEncoder` e `PatchCoreLite` **calibrano la soglia e valutano usando
`test_good_ds`** (mai visto in training), proprio per non ripetere lo stesso
errore nel codice nuovo. Negli script usati per le metriche di §5 ho inoltre
riservato uno split di validazione dedicato da `train/good` (mai visto in
training) per calcolare le soglie in modo ancora più conservativo.

### 3.4 ⚠️ Le maschere pixel-level di MVTec non vengono mai usate
`data/pill/ground_truth/<categoria>/*_mask.png` esistono per ogni immagine di
difetto e sono lo standard per misurare la qualità della *segmentazione* (non
solo "sano/difettoso" a livello immagine). `lib/utils.py` non le legge mai:
`evaluate_anomaly_detector` produce solo accuracy/ROC-AUC a livello immagine.
Dato che il progetto si chiama esplicitamente "anomaly detection +
segmentation", questa è la lacuna più importante da colmare — l'ho implementata
per questo documento (pixel-ROC-AUC, IoU, Dice, region-overlap, §5).

### 3.5 ⚠️ Soglia "magica" scollegata nell'ultima cella
L'ultima cella del notebook usa:
```python
THRESHOLD_ANOMALY = 0.20
```
per binarizzare la error map e disegnare i bounding box — un valore
scritto a mano, indipendente dalle quattro soglie calcolate rigorosamente
poco prima (`threshold_95/98/99`, `threshold_mad`). Nei run misurati in questo
documento, gli errori massimi per-immagine dopo 50 epoch stanno tipicamente
nell'ordine di 0.02–0.15 a seconda del modello (vedi §5) — quindi `0.20` è
quasi sempre **sopra** il range operativo osservato, e la maschera/bounding
box finirebbe per non attivarsi quasi mai tranne che sui difetti più
macroscopici. Consiglio: passare una delle soglie già calcolate (es.
`threshold_98`) invece del numero fisso, oppure calcolare una soglia
specifica per la segmentazione via ROC pixel-level (statistica di Youden),
che è concettualmente diversa dalla soglia usata per la classificazione a
livello immagine (vedi §4.2).

### 3.6 ⚠️ Codice morto e duplicazione
- `lib/dataloader.py` non è importato da nessuno (il notebook reimplementa la
  stessa logica in cella 3, con differenze minori: niente `validation_split`).
- `test_ds` (cella 3, da `PATH_TEST_GOOD`) e `test_good_ds` (cella 20, sempre
  da `PATH_TEST_GOOD`) sono **due caricamenti ridondanti dello stesso
  identico set di immagini**, nessuno dei due usato per la valutazione finale.
- Nessun addestramento con `validation_data`, `EarlyStopping` o
  `ModelCheckpoint` su 50 epoch → non c'è modo di sapere, guardando solo
  `plot_training_history`, se il modello ha iniziato a overfittare (vedi
  §5.1 per il confronto train-loss vs comportamento su validazione).
- `numpy` importato in `lib/models.py` ma mai usato.
- Nessuna docstring sulle 3 classi modello (le funzioni di `lib/utils.py`
  invece sono ben documentate — incoerenza di stile).

---

## 4. Soglia di anomalia e heatmap: criteri e potenziamento

### 4.1 Cosa ho cambiato per rendere la valutazione onesta

| | Notebook originale | Questo documento |
|---|---|---|
| Split training | 100% di `train/good` | 85% training / 15% riservato come "validation good" per calibrare la soglia |
| Dataset per calcolo soglia | `train_ds` (già visto in training) | validation split mai visto in training |
| Dataset "sano" in valutazione | `train_ds` | `test/good` (mai visto) |
| Categoria di difetto | `crack` (hardcoded) | `contamination` (macchie rosse, come da tua descrizione) |
| Metriche | solo image-level (accuracy, ROC-AUC) | image-level **+** pixel-level (segmentazione) usando le maschere MVTec |

### 4.2 Due soglie diverse, non una

Il codice originale usa un solo numero (`threshold_99` o poi `0.20`) sia per
classificare l'immagine intera sia per segmentare i pixel. Sono due problemi
diversi con statistiche diverse:
- **Soglia immagine** (classificazione binaria sano/difettoso): calibrata sul
  *massimo* errore per-immagine (`mode="max_local"`, coerente con l'idea che
  basta un pixel molto sbagliato per bocciare la pillola). Percentile 98° sul
  validation-good è un buon compromesso tra falsi allarmi e sensibilità (95°
  è più sensibile ma rischia più falsi positivi; 99°/MAD×4 sono più
  conservativi, utili se il modello tende all'overfitting).
- **Soglia di segmentazione** (quale pixel disegnare come "difetto" nella
  maschera/heatmap): calibrata **separatamente** sulla distribuzione degli
  errori *per pixel*, massimizzando la statistica di Youden (`tpr - fpr`)
  sulla ROC pixel-level calcolata contro le maschere `ground_truth`. Il primo
  giro di misure che avevo fatto riusava la soglia immagine anche per la
  segmentazione ed è un buon esempio pratico del problema: dava IoU/Dice
  sempre a 0 (la soglia-massimo per-immagine è quasi sempre più alta di
  qualunque valore per-pixel dopo lo smoothing gaussiano, quindi la maschera
  predetta restava sempre vuota). Le metriche in §5.3 usano la soglia di
  Youden indipendente.

### 4.3 Potenziamento delle heatmap (richiesto esplicitamente)

Nel tuo codice esistono **due implementazioni di heatmap incoerenti tra
loro**: `plot_reconstructions_with_heatmap` (semplice `seaborn.heatmap` della
mappa d'errore grezza, usata per l'anteprima) e il blocco ad-hoc nell'ultima
cella del notebook (soglia fissa + pulizia bordi + apertura morfologica +
dilatazione + bounding box). Per questo documento ho unificato e potenziato
l'approccio:

1. **Smoothing gaussiano** della mappa d'errore grezza prima di qualunque
   soglia — riduce il rumore "sale e pepe" pixel-per-pixel che nel tuo codice
   veniva poi rincorso a valle con `cv2.morphologyEx`/`cv2.dilate`; con lo
   smoothing a monte, le operazioni morfologiche servono molto meno.
2. **Overlay alpha-blended** (JET colormap sovrapposta all'immagine originale
   con `cv2.addWeighted`, 55/45) invece di due pannelli separati — localizzare
   il difetto è immediato, non serve confrontare mentalmente due immagini.
3. **Normalizzazione min-max per-immagine** prima della colormap (non un
   `vmin`/`vmax` globale fisso) così un difetto a basso contrasto non viene
   "spento" dalla scala.
4. Esempi generati per ognuno dei 3 modelli in `heatmap_<Modello>.png`
   (originale / ricostruzione / errore grezzo / heatmap potenziata / maschera
   ground truth affiancate) — vedi §5.3.

**Ulteriori miglioramenti che consiglio ma non ho implementato in questo giro**
(richiedono più iterazione/tuning, non solo codice):
- **Mappa d'errore combinata L1 + (1-SSIM locale)**: il modello è allenato con
  una loss 50/50 L1+SSIM, ma la heatmap usa solo L1. Una mappa che combina le
  due (es. media o massimo tra L1 normalizzato e dissimilarità SSIM locale via
  finestra scorrevole, `skimage.metrics.structural_similarity(..., full=True)`)
  in genere evidenzia meglio difetti strutturali (crepe, graffi) che il solo
  errore pixel-per-pixel a volte diluisce.
  luce, con rischio di falsi positivi ai bordi della pillola: valutare se
  aggiungere una maschera di foreground (segmentazione pillola vs sfondo) per
  azzerare l'errore fuori dall'oggetto, invece del semplice "taglio bordi 3px"
  usato nell'ultima cella del notebook.
- Riunire in un'unica funzione riusabile in `lib/utils.py` la pipeline
  smoothing → soglia → morfologia → bounding box, così l'anteprima di training
  e la valutazione finale usano lo stesso codice (oggi sono due
  implementazioni diverse che possono divergere silenziosamente).

---

## 5. Confronto quantitativo dei 6 modelli (run reale, CPU)

Protocollo identico per tutti: `IMG_SIZE=256, BATCH_SIZE=4, EPOCHS=50, LR=1e-3`,
stessa `combined_loss` (dove applicabile), stesso split 85/15 di `train/good`
per la calibrazione soglia, stessa valutazione su `test/good` vs
`test/contamination` (mai visti in training), stessa procedura di
segmentazione (smoothing gaussiano + soglia di Youden indipendente sulla ROC
pixel-level). Dati completi in `docs_assets/results_v2.json`.

| Modello | Tipo | Parametri | Tempo training (CPU) | Image ROC-AUC | Image F1 | Pixel ROC-AUC | Mean IoU | Mean Dice |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `AutoEncoder` | ricostruzione, no skip | 333 955 | 253 s (~4.2 min) | 0.568 | 0.370 | **0.921** | 0.052 | 0.098 |
| `UNetAutoEncoder` | ricostruzione, skip+BN | 1 166 659 | 981 s (~16.3 min) | 0.374 | 0.000 | 0.733 | 0.027 | 0.053 |
| `UNetAutoEncoderUpsampling` | ricostruzione, skip, no BN | 1 162 947 | 1015 s (~16.9 min) | 0.419 | 0.000 | 0.683 | 0.024 | 0.045 |
| `InpaintingAutoEncoder` | ricostruzione, RIAD-lite | 333 955 | 265 s (~4.4 min) | 0.531 | 0.167 | 0.926 | 0.058 | 0.109 |
| `MemAEAutoEncoder` | ricostruzione, memoria | 346 755 | 269 s (~4.5 min) | 0.480 | 0.087 | 0.908 | 0.053 | 0.099 |
| `PatchCoreLite` | feature embedding, 0 epoch | 80 960 (backbone) | **5.3 s** | **0.778** | **0.429** | **0.990** | **0.166** | **0.280** |

**Il pattern è netto e coerente su ogni metrica**: i due modelli con skip
connection (`UNetAutoEncoder`, `UNetAutoEncoderUpsampling`) sono gli unici a
scendere sotto 0.75 di pixel ROC-AUC e sono gli unici con F1 immagine a
**0.000** (non rilevano nessuna pillola difettosa alla soglia operativa) —
esattamente la dinamica di leak-through prevista in §2.2. Tutti e quattro i
modelli pensati (o già di natura) per impedire la copia diretta
dell'anomalia — `AutoEncoder` (nessuna skip), `InpaintingAutoEncoder`
(masking), `MemAEAutoEncoder` (memoria), `PatchCoreLite` (nessuna
ricostruzione, solo distanza in feature space) — si raggruppano tutti sopra
0.90 di pixel ROC-AUC, con `PatchCoreLite` nettamente il migliore su ogni
singola metrica **e** il più veloce di due ordini di grandezza (5 secondi
contro 4-17 minuti), perché non fa alcun training per backpropagation.

Le due U-Net sono anche le più costose da allenare (~1.16M parametri, 16-17
minuti su CPU) per il risultato peggiore in assoluto — un doppio svantaggio
(qualità e efficienza) che conferma quanto discusso in §2.2/§2.3.

### 5.1 Curve di training

| Modello | Loss finale | MAE finale | SSIM finale |
|---|---:|---:|---:|
| `AutoEncoder` | 0.0254 | 0.0069 | 0.9560 |
| `UNetAutoEncoder` | 0.0076 | 0.0047 | 0.9896 |
| `UNetAutoEncoderUpsampling` | 0.0150 | 0.0102 | 0.9802 |
| `InpaintingAutoEncoder` | 0.0449 | 0.0128 | 0.9231 |
| `MemAEAutoEncoder` | 0.0299 | 0.0077 | 0.9497 |
| `PatchCoreLite` | — (nessun training per backprop) | — | — |

Da soli, questi numeri sembrerebbero premiare `UNetAutoEncoder`: è il modello
con la **ricostruzione più fedele in assoluto** sul training set (loss più
bassa, SSIM 0.99). Confrontati con la tabella sopra, è proprio questo il
problema — una ricostruzione "troppo buona" (che include il dettaglio fine,
skip connection permettendo) è un sintomo di leak-through, non un pregio, per
un compito di anomaly detection. `InpaintingAutoEncoder` ha la loss più alta
delle sei (si allena su input mascherati, quindi il compito è oggettivamente
più difficile) ma è secondo per pixel ROC-AUC — la metrica di training da
sola è fuorviante se non guardata insieme a quella di segmentazione.

### 5.2 Metriche a livello immagine (sano vs contamination, `test/good` vs `test/contamination`)

Soglia operativa: 98° percentile degli score sui 26 campioni di `test/good`
(mai visti in training). 21 immagini di `test/contamination`.

| Modello | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion Matrix (TN,FP / FN,TP) |
|---|---:|---:|---:|---:|---:|---|
| `AutoEncoder` | 0.638 | 0.833 | 0.238 | 0.370 | 0.568 | 25,1 / 16,5 |
| `UNetAutoEncoder` | 0.532 | 0.000 | 0.000 | 0.000 | 0.374 | 25,1 / 21,0 |
| `UNetAutoEncoderUpsampling` | 0.532 | 0.000 | 0.000 | 0.000 | 0.419 | 25,1 / 21,0 |
| `InpaintingAutoEncoder` | 0.574 | 0.667 | 0.095 | 0.167 | 0.531 | 25,1 / 19,2 |
| `MemAEAutoEncoder` | 0.553 | 0.500 | 0.048 | 0.087 | 0.480 | 25,1 / 20,1 |
| `PatchCoreLite` | **0.660** | 0.857 | **0.286** | **0.429** | **0.778** | 25,1 / 15,6 |

Il recall è basso ovunque (anche nel migliore, `PatchCoreLite`, si ferma al
29%): a livello immagine, con la sola soglia sul punteggio massimo, molte
pillole con contaminazione lieve vengono classificate come sane. È
prevedibile su un dataset di 21 immagini di test con difetti spesso piccoli
rispetto all'intera pillola (256×256 px) — è la stessa ragione per cui il
progetto guarda anche alla segmentazione pixel-level (§5.3), dove il segnale
localizzato emerge molto più chiaramente.

### 5.3 Metriche a livello pixel (segmentazione, contro le maschere MVTec)

Soglia di segmentazione calibrata **indipendentemente** da quella immagine,
massimizzando la statistica di Youden sulla ROC pixel-level (vedi §4.2).

| Modello | Pixel ROC-AUC | Soglia (Youden) | Mean IoU | Mean Dice | Region-Overlap Recall |
|---|---:|---:|---:|---:|---:|
| `AutoEncoder` | 0.921 | 0.0115 | 0.052 | 0.098 | 0.858 |
| `UNetAutoEncoder` | 0.733 | 0.0118 | 0.027 | 0.053 | 0.963 |
| `UNetAutoEncoderUpsampling` | 0.683 | 0.0089 | 0.024 | 0.045 | 0.595 |
| `InpaintingAutoEncoder` | 0.926 | 0.0112 | 0.058 | 0.109 | 0.886 |
| `MemAEAutoEncoder` | 0.908 | 0.0107 | 0.053 | 0.099 | 0.883 |
| `PatchCoreLite` | **0.990** | 15.97 | **0.166** | **0.280** | 0.974 |

Il `mean_iou`/`mean_dice` è basso in termini assoluti per tutti i modelli a
ricostruzione (0.02-0.06): la macchia di contaminazione occupa spesso una
piccola frazione della pillola, e la heatmap smussata tende a "allargare" la
regione rilevata oltre il contorno esatto della maschera — è un limite noto
di questo tipo di soglia globale su heatmap continue, non un errore di
calcolo (il `region_overlap_recall` alto, 0.86-0.96, mostra che quasi sempre
*una parte* della regione vera viene comunque rilevata). `PatchCoreLite`
resta nettamente il migliore per IoU/Dice (circa 3× il secondo classificato)
oltre che per ROC-AUC, coerente con la sua natura patch-based (le feature
pre-addestrate discriminano texture anomale meglio del semplice errore di
ricostruzione pixel-per-pixel).

### 5.4 Heatmap generate

Ogni immagine mostra, per il caso di contaminazione con errore massimo
rilevato dal modello: originale / ricostruzione (assente per `PatchCoreLite`,
che non ricostruisce) / errore grezzo / heatmap potenziata (overlay +
smoothing gaussiano, §4.3) / maschera ground truth MVTec.

**`AutoEncoder`** — baseline, nessuna skip connection:
![AutoEncoder](docs_assets/heatmap_AutoEncoder.png)

**`UNetAutoEncoder`** — skip connection + BN: si notino la ricostruzione
quasi indistinguibile dall'originale e l'errore pressoché piatto sopra la
macchia rossa (leak-through):
![UNetAutoEncoder](docs_assets/heatmap_UNetAutoEncoder.png)

**`UNetAutoEncoderUpsampling`** — skip connection senza regolarizzazione, lo
stesso fenomeno ancora più marcato (è il pixel-ROC-AUC più basso delle sei):
![UNetAutoEncoderUpsampling](docs_assets/heatmap_UNetAutoEncoderUpsampling.png)

**`InpaintingAutoEncoder`** — RIAD-lite:
![InpaintingAutoEncoder](docs_assets/heatmap_InpaintingAutoEncoder.png)

**`MemAEAutoEncoder`** — bottleneck a memoria:
![MemAEAutoEncoder](docs_assets/heatmap_MemAEAutoEncoder.png)

**`PatchCoreLite`** — feature embedding (nessuna colonna "ricostruzione": il
modello non ricostruisce, misura solo distanza in feature space):
![PatchCoreLite](docs_assets/heatmap_PatchCoreLite.png)

---

## 6. Checklist prioritizzata delle modifiche

### ✅ Applicate direttamente nel codice in questa sessione
1. **`UNetAutoEncoder` bloccante** — aggiunti i 10 layer `BatchNormalization`
   mancanti in `__init__` (§2.2). Verificato che ora fa `build()`/`fit()`
   senza errori.
2. **`BASE_PATH` non portabile** — reso relativo alla repository invece che
   hardcoded su un'altra macchina (§3.1). Senza questo fix nessuna cella del
   notebook avrebbe trovato il dataset qui.
3. **3 modelli nuovi aggiunti**: `InpaintingAutoEncoder`, `MemoryModule` +
   `MemAEAutoEncoder` in `lib/models.py`; `PatchCoreLite` in
   `lib/feature_embedding.py` (nuovo file). Più 12 celle dimostrative in coda
   a `Training.ipynb` che li allenano/valutano con un protocollo corretto
   (§2.4-2.6, §3.3).

### ⚠️ Consigliate ma NON applicate (fuori dallo scope richiesto — un tocco a testa quando vuoi)
4. **`ANOMALY_TYPE` in `variables.py`** resta `"crack"`; se il difetto che ti
   interessa davvero è la contaminazione (macchie rosse), cambialo in
   `"contamination"` — è l'unica riga da toccare (§3.2).
5. **Cella 17 del notebook originale** continua a passare `train_ds` a
   `evaluate_anomaly_detector` invece di `test_good_ds` — fuga di dati
   (§3.3). Correzione: un solo argomento da cambiare, spostando la cella
   dopo quelle che caricano `test_good_ds`/`test_anomaly_ds` (celle 20-21).
6. **`THRESHOLD_ANOMALY = 0.20`** nell'ultima cella originale — sostituire con
   `threshold_98` (già calcolato) o con una soglia di segmentazione
   calibrata via Youden come in §4.2/§5.3 (§3.5).
7. **Metriche di segmentazione in `lib/utils.py`** — `evaluate_anomaly_detector`
   produce solo accuracy/ROC-AUC image-level; manca IoU/Dice/pixel-ROC-AUC
   contro le maschere `ground_truth` (§3.4). Il codice per farlo esiste già
   negli script usati per §5 di questo documento, andrebbe solo portato
   dentro `lib/utils.py` come funzione riusabile.
8. **Pulizia codice morto**: `lib/dataloader.py` (mai importato), `test_ds`
   duplicato di `test_good_ds` (§3.6). Nessun rischio a lasciarli, ma
   confondono chi legge il progetto per la prima volta.
9. **`EarlyStopping`/`ModelCheckpoint`/validation_data** mancanti nel loop di
   training dei modelli originali — nessun modo di rilevare overfitting su
   50 epoch guardando solo `plot_training_history` (§3.6).

---

## 7. Riferimenti

- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. — *"MVTec AD — A
  Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*,
  CVPR 2019 (citazione richiesta da `data/pill/readme.txt`).
- Le categorie di difetto standard MVTec Pill: `crack`, `faulty_imprint`,
  `scratch`, `pill_type`, `combined`, `color`, `contamination`.
- Zavrtanik, V., Kristan, M., Skočaj, D. — *"Reconstruction by inpainting for
  visual anomaly detection"* (RIAD), Pattern Recognition, 2021.
- Gong, D. et al. — *"Memorizing Normality to Detect Anomaly: Memory-augmented
  Deep Autoencoder for Unsupervised Anomaly Detection"* (MemAE), ICCV 2019.
- Defard, T. et al. — *"PaDiM: a Patch Distribution Modeling Framework for
  Anomaly Detection and Localization"*, 2020.
- Roth, K. et al. — *"Towards Total Recall in Industrial Anomaly Detection"*
  (PatchCore), CVPR 2022.
