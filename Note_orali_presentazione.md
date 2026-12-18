# Note orali — Rilevamento anomalie su MVTec Pill

Durata indicativa: 14–15 minuti. Sostituire `[Nome Cognome]`, `[Corso]` e
`[Data]` nella slide iniziale.

## Slide 1 — Qualità sotto la lente · 20 secondi

Buongiorno, presento il progetto di rilevamento e localizzazione dei difetti
nelle pillole. Il lavoro esplora più approcci di computer vision, dai modelli
che imparano a ricostruire immagini sane fino alla segmentazione supervisionata.
Il caso di studio è la categoria Pill del dataset MVTec AD.

## Slide 2 — Il problema · 45 secondi

In un controllo qualità reale, gli esempi difettosi possono essere rari e
variabili. Un modello addestrato soprattutto su campioni sani può quindi essere
utile per rilevare anomalie non viste durante il training. Non basta però
emettere un allarme: vogliamo anche una mappa che indichi dove si trova il
difetto. Classificazione dell’immagine e localizzazione pixel-level sono due
obiettivi distinti.

## Slide 3 — Dataset e protocollo · 55 secondi

MVTec AD Pill comprende 267 immagini sane nel training, 26 immagini sane nel
test e 141 esempi difettosi ripartiti in sette categorie. Le categorie sono
sbilanciate: `pill_type`, per esempio, contiene nove immagini. AE e VAE
imparano dalle pillole sane. La U-Net supervisionata usa invece immagini
difettose con maschere reali e immagini sane con maschere vuote. Per questa
U-Net, gli esempi difettosi vengono suddivisi per categoria in training,
validation e test con rapporto 60/20/20: non è il test ufficiale MVTec, quindi
i numeri non vanno messi direttamente in classifica con quelli degli altri
esperimenti.

## Slide 4 — Preprocessing · 1 minuto e 10 secondi

La pipeline parte dalla lettura dei file e dalla conversione delle immagini in
RGB. Ogni esperimento ridimensiona all’ingresso previsto dal proprio modello e
porta i pixel da interi tra zero e 255 a valori float tra zero e uno,
dividendo per 255. Per la segmentazione, a ogni immagine difettosa si abbina
la maschera corrispondente; la maschera viene letta in scala di grigi,
ridimensionata con nearest-neighbor e binarizzata. Questa interpolazione
preserva le etichette, senza introdurre valori intermedi. Le immagini sane
della U-Net ricevono una maschera vuota. Nei dataset che usano augmentation,
flip e rotazioni di 90 gradi vengono applicati nello stesso modo a immagine e
maschera, e solo ai dati di training. Nell’interfaccia, l’AutoEncoder lavora
a 256 per 256 e la U-Net a 128 per 128.

## Slide 5 — AutoEncoder e VAE · 1 minuto e 10 secondi

L’AutoEncoder ha un encoder e un decoder convoluzionali. L’encoder riduce
progressivamente la risoluzione e comprime la rappresentazione in un
bottleneck; non ci sono skip connection, quindi la ricostruzione deve passare
dal codice latente. Il VAE mantiene una struttura simile, ma l’encoder produce
media e log-varianza invece di un unico codice deterministico. Durante il
training campiona il latente con il reparameterization trick e aggiunge una
regolarizzazione KL verso una distribuzione normale. In inferenza usa la media
del latente. Entrambi ricostruiscono una pillola sana; la differenza tra input
e ricostruzione può diventare una mappa d’anomalia.

## Slide 6 — DRAEM · 1 minuto

DRAEM crea esempi di training sintetici a partire da immagini sane: una
maschera irregolare e una texture simulano un difetto, e la maschera generata
fornisce l’etichetta pixel-level. Due reti lavorano insieme. La rete
ricostruttiva cerca di recuperare l’immagine sana dall’input alterato; la rete
discriminativa, una U-Net, riceve in concatenazione input e ricostruzione e
predice la maschera. In questo modo la localizzazione è appresa direttamente,
non affidata solo all’errore di ricostruzione. Il limite è che il risultato
dipende da quanto le anomalie simulate somigliano a quelle reali.

## Slide 7 — Strategie di training · 1 minuto e 20 secondi

Questa slide riassume i diversi regimi. AE e VAE apprendono dalle sole immagini
sane e usano l’errore di ricostruzione come segnale. DRAEM parte ancora da
campioni sani, ma aggiunge difetti sintetici e maschere note per allenare la
segmentazione. La U-Net autonoma è supervisionata con difetti reali annotati;
la loss combina Binary Cross-Entropy e Dice, che aiuta con lo sbilanciamento
tra pixel sani e difettosi. PatchCoreLite è un benchmark aggiuntivo basato su
embedding pre-addestrati e nearest neighbors, con un protocollo distinto. Per
questo la tabella dei risultati non costituisce un unico confronto controllato.

## Slide 8 — Esempio qualitativo · 50 secondi

Qui si vede il percorso ricostruttivo: un campione entra nel modello, viene
ricostruito e poi confrontato con l’originale. Le differenze locali producono
una heatmap, da confrontare con la ground truth. È un esempio qualitativo utile
per comprendere l’output, ma non sostituisce le metriche e non dimostra da solo
la qualità del rilevamento.

## Slide 9 — Soglie · 50 secondi

Usiamo soglie distinte per rispondere a due domande. Lo score immagine riduce
la mappa a un valore, per esempio il massimo o la media dei pixel più anomali;
la soglia immagine decide se segnalare la pillola. Per la maschera, la soglia
si applica a ogni pixel e viene calibrata separatamente. Nel training U-Net
viene scelta sulla validation massimizzando Dice rispetto alle maschere. DRAEM
produce una probabilità per pixel e nel report usa 0,5. I protocolli storici
non sono uniformi: per stimare i falsi allarmi finali serve un insieme sano
indipendente, mai usato per scegliere la soglia.

## Slide 10 — Risultati · 1 minuto e 20 secondi

Per gli output storici, la media macro della ROC-AUC immagine su sette
categorie è 0,660 per AutoEncoder, 0,655 per VAE e 0,778 per DRAEM. Questi
valori sono già registrati e non sono stati ricalcolati in questa revisione.
La U-Net supervisionata ha accuracy immagine 0,907 e F1 0,909; a livello pixel
raggiunge Dice 0,881 e IoU 0,787 sul proprio split 60/20/20. PatchCoreLite
riporta ROC-AUC immagine 0,778 e pixel 0,990, ma su un benchmark separato.
Questi indicatori misurano cose diverse e provengono da protocolli diversi:
non si deve concludere che un modello sia il migliore in assoluto confrontando
direttamente tutte le righe.

## Slide 11 — Limiti · 1 minuto

Il test è piccolo e sbilanciato, quindi le stime per categoria possono essere
instabili. Inoltre, la U-Net supervisionata, gli esperimenti storici di
ricostruzione e il benchmark PatchCoreLite non condividono lo stesso split e
la stessa calibrazione. Nel checkout attuale alcuni notebook o
implementazioni storiche di VAE, DRAEM e PatchCoreLite non sono presenti,
anche se ne rimangono i risultati registrati. Per una conclusione riproducibile
bisogna consolidare codice e split, ripetere i run e mantenere un holdout
indipendente per le metriche finali.

## Slide 12 — Conclusioni · 30 secondi

Il progetto mette a confronto ricostruzione, anomalie sintetiche, segmentazione
supervisionata e un benchmark basato su feature. La lezione principale è che
rilevamento dell’immagine e segmentazione pixel-level sono compiti differenti.
I risultati sono promettenti ma vanno letti insieme a split, soglie e limiti
di riproducibilità.

## Slide 13 — Architettura AutoEncoder · 45 secondi

La versione usata dall’interfaccia riceve un’immagine RGB a 256 per 256. Quattro
blocchi di convoluzione, batch normalization, ReLU e max pooling portano la
risoluzione a 16 per 16. Una convoluzione 1×1 riduce il bottleneck a 16 canali.
Il decoder esegue quattro upsampling con convoluzioni trasposte e restituisce
l’immagine RGB. L’assenza di skip connection costringe il decoder a usare il
codice compresso. In inferenza, la differenza assoluta media tra input e
ricostruzione alimenta la mappa d’anomalia.

## Slide 14 — Architettura U-Net · 45 secondi

La U-Net supervisionata riceve immagini a 128 per 128. L’encoder estrae feature
a risoluzioni via via più piccole; il decoder recupera la risoluzione e
concatena a ogni livello le feature corrispondenti dell’encoder. Le skip
connection aiutano a preservare i dettagli spaziali. Una testa 1×1 con sigmoid
produce una probabilità di difetto per pixel. Questa è la U-Net autonoma
allenata sulle maschere reali; è distinta dalla U-Net discriminativa interna
a DRAEM.

## Slide 15 — Inferenza web · 1 minuto

Nell’interfaccia si sceglie AutoEncoder o U-Net e si carica un’immagine. Il
preprocessing corregge l’orientamento EXIF, converte in RGB, ridimensiona alla
taglia richiesta e normalizza i pixel. L’AutoEncoder restituisce una
ricostruzione da cui si calcola l’errore; la U-Net restituisce direttamente la
mappa di probabilità. Soglia immagine e soglia pixel vengono applicate
separatamente. La maschera viene ripulita, le componenti connesse diventano
bounding box e mappe e box sono riportate all’immagine originale. La pagina
mostra score, heatmap, maschera binaria e overlay. L’elaborazione avviene
localmente. Grazie per l’attenzione; sono disponibile per le domande.

## Promemoria prima di presentare

- Inserire nome, corso e data nella slide iniziale.
- Presentare come storici i valori AE/VAE/DRAEM e dichiarare che non sono stati
  rieseguiti in questa revisione.
- Non confrontare direttamente i protocolli della U-Net e di PatchCoreLite
  con gli esperimenti storici.
- Distinguere la U-Net supervisionata dell’interfaccia dalla sub-rete interna
  a DRAEM.
- Citare MVTec AD, DRAEM, VAE e U-Net; rispettare la licenza del dataset.
