import os

# Path relativo alla repository (prima era hardcoded su una macchina specifica
# e non esisteva su altre installazioni del progetto: `os.path.dirname` risale
# da lib/variables.py alla root del progetto, poi entra in data/).
BASE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

PATH_SANE = os.path.join(BASE_PATH, 'pill/train/good')

PATH_TEST_GOOD = os.path.join(BASE_PATH, 'pill/test/good')

ANOMALY_TYPE = "color"
PATH_TEST_ANOMALY = os.path.join(BASE_PATH, 'pill/test/', ANOMALY_TYPE)


# Configurazione iperparametri della pipeline
IMG_HEIGHT, IMG_WIDTH = 256, 256
BATCH_SIZE = 4
EPOCHS = 400  # tetto massimo: il numero di epoche effettivo lo decide EarlyStopping per modello
MIN_NUM_DISPLAY_IMAGES = 8
LR = 1e-4  # learning rate

# Split di validazione riservato da train/good (mai visto nei pesi), usato per
# calibrare EarlyStopping: non esiste un numero di epoche "giusto" identico
# per tutti i modelli, dipende da quando il val_loss smette di migliorare.
VALIDATION_SPLIT = 0.2
EARLY_STOPPING_PATIENCE = 10

NBINS = 256

ANOMALY_PROB = 0.5        # probabilità di iniettare un'anomalia simulata

SEED = 42