# Anomaly detection su MVTec Pill

Progetto sperimentale per rilevare e localizzare difetti sulle immagini di
pillole del dataset MVTec AD. I notebook confrontano modelli basati su
ricostruzione e mappe di anomalia.

## Dataset

La pipeline si aspetta la categoria `pill` di MVTec AD in questa struttura:

```text
data/pill/
├── train/good/
├── test/
│   ├── good/
│   ├── color/
│   ├── combined/
│   ├── contamination/
│   ├── crack/
│   ├── faulty_imprint/
│   ├── pill_type/
│   └── scratch/
└── ground_truth/
    └── <categoria-difetto>/
```

Il codice costruisce i percorsi relativi alla root del repository; non è
necessario modificare path assoluti. Se il dataset non è già presente, scarica
MVTec AD dalla fonte ufficiale e colloca la categoria `pill` in `data/pill`.
Consulta [data/pill/readme.txt](data/pill/readme.txt) per attribuzione e
licenza: il dataset è CC BY-NC-SA 4.0 e l'uso commerciale richiede il
permesso indicato dai titolari.

## Installazione

Ambiente di riferimento: Linux, Python 3.11.9, TensorFlow 2.21.0.
`requirements.txt` contiene versioni bloccate.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name anomaly-detector \
  --display-name "Python (anomaly-detector)"
```

Apri il repository in VS Code, seleziona il kernel `Python (anomaly-detector)`
e usa **Run All** nel notebook desiderato. I notebook sono indipendenti ed
eseguibili dalla root del repository:

1. `Training_AE.ipynb`
2. `Training_VAE.ipynb`
3. `Training_DRAEM.ipynb`

I notebook salvano i modelli in `saved_models/`. Le soglie vengono ricalcolate
durante l'esecuzione: quella immagine è il 98° percentile degli score di
ricostruzione sulle immagini sane `test/good`; quella pixel per la
segmentazione è calcolata separatamente sulla validation sana (`train/good`
riservato tramite `VALIDATION_SPLIT`). Il set `test/good` è quindi usato per
calibrare la soglia immagine: per confronti rigorosi, conserva un insieme
indipendente di immagini sane per la valutazione finale.
In DRAEM la mappa è una probabilità per pixel e la visualizzazione usa soglia
0.5.

## Interfaccia web di inferenza

Dalla root del repository, con l'ambiente attivato, avvia la pagina locale:

```bash
streamlit run app.py
```

Seleziona U-Net o Autoencoder, carica un'immagine PNG/JPG/BMP (massimo 20 MB)
e scegli **Run inspection**. La pagina mostra il risultato, la heatmap, la
maschera binaria e le bounding box delle regioni rilevate; dalla sidebar puoi
attivare il tema scuro. I file dei modelli devono essere presenti in
`saved_models/`; U-Net legge le soglie dal relativo file dei risultati, mentre
Autoencoder usa le soglie salvate nel notebook `Training_AE.ipynb`.
L'inferenza viene eseguita localmente.

## Risultati registrati

ROC-AUC immagine per categoria, riportate dagli output salvati nei notebook
(ordine: color, combined, contamination, crack, faulty_imprint, pill_type,
scratch):

| Modello | Color | Combined | Contamination | Crack | Faulty imprint | Pill type | Scratch | Media macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoEncoder | 0.705 | 0.851 | 0.542 | 0.629 | 0.476 | 0.859 | 0.561 | 0.660 |
| VariationalAutoEncoder | 0.729 | 0.869 | 0.582 | 0.615 | 0.480 | 0.816 | 0.495 | 0.655 |
| DRAEM | 0.671 | 0.959 | 0.850 | 0.812 | 0.621 | 0.932 | 0.601 | 0.778 |

Sono i risultati già registrati, non una nuova esecuzione dopo la modifica
della calibrazione: rilancia i notebook per aggiornare soglie e report. Il
benchmark aggiuntivo in `docs_assets/results_v2.json` riporta per
`PatchCoreLite` ROC-AUC immagine 0.778 e pixel ROC-AUC 0.990; usa un protocollo
separato e non è direttamente confrontabile con la tabella.

## Modelli disponibili

- **AutoEncoder** — ricostruzione convoluzionale senza skip connection.
- **VariationalAutoEncoder** — ricostruzione con latente probabilistico e
  regolarizzazione KL.
- **DRAEM** — ricostruzione e segmentazione discriminativa allenate insieme
  con anomalie sintetiche.
- **PatchCoreLite** — embedding MobileNetV2 pre-addestrato e nearest-neighbor;
  implementato in `lib/feature_embedding.py`, senza training per
  backpropagation.

`ReconstructiveSubNetwork` e `DiscriminativeSubNetwork` in `lib/models.py`
sono componenti interni di DRAEM, non pipeline autonome.

## Limiti hardware

I notebook usano immagini ridimensionate a 256×256 e batch da 4; il training
di AE, VAE e DRAEM può richiedere una GPU NVIDIA per tempi ragionevoli.
TensorFlow usa la CPU se non riesce a rilevare una GPU CUDA compatibile; in
quel caso training e inferenza possono essere molto più lenti. La disponibilità
della GPU dipende da driver NVIDIA e librerie CUDA/cuDNN compatibili con la
versione TensorFlow installata. Verifica il rilevamento all'avvio del notebook
tramite `load_cuda()`. Gli output dei notebook registrano run su NVIDIA RTX
A400; nel virtualenv attuale TensorFlow 2.21 non rileva una GPU, quindi i nuovi
run in questo ambiente useranno la CPU.

## Riproducibilità

I notebook usano `SEED = 42` e la validation è riservata da
`train/good`; le metriche e le soglie vengono stampate nei notebook. I
risultati dipendono comunque da versione TensorFlow, backend GPU/CPU e
dimensione limitata del set di test. Per confronti validi, usa gli stessi
split e parametri e non scegliere soglie usando immagini difettose.
