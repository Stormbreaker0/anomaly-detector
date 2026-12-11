# Note orali — Rilevamento anomalie su MVTec Pill

Durata indicativa: circa 10 minuti. Sostituire `[Nome Cognome]`, `[Corso]` e
`[Data]` nella slide iniziale prima della presentazione.

## Slide 1 — Qualità sotto la lente · 20 secondi

Buongiorno, presento il mio project work sul rilevamento automatico dei difetti
nelle pillole. Ho confrontato approcci di computer vision che imparano
principalmente dalle immagini sane e che, oltre a segnalare un campione
sospetto, cercano di localizzare il difetto. Il caso di studio è la categoria
Pill del dataset MVTec AD.

## Slide 2 — Il problema · 55 secondi

Nel controllo qualità, non è realistico avere esempi di ogni possibile difetto:
possono essere rari, cambiare aspetto oppure comparire in combinazioni nuove.
Per questo il progetto parte dall’ipotesi di allenare il modello sulle sole
pillole sane. In fase di test cerchiamo di rispondere a due domande diverse:
l’immagine nel complesso è anomala? E, se sì, in quale regione? La seconda
domanda è importante perché una semplice etichetta non aiuta l’operatore a
capire dove intervenire.

## Slide 3 — Dataset e protocollo · 1 minuto

La categoria Pill contiene 267 immagini sane di training, 26 sane nel test e
141 immagini difettose distribuite in sette categorie. La distribuzione è
sbilanciata: per esempio pill_type ha soltanto nove immagini. Le immagini
vengono ridimensionate a 256 per 256 pixel. Il training usa immagini sane e
riserva il 20 per cento di train/good alla validation, per controllare
l’addestramento e calibrare la soglia pixel. La soglia immagine è calibrata
sugli score di test/good. Questo è il protocollo implementato, ma la
sovrapposizione con la valutazione sana va tenuta presente e migliorata per un
benchmark definitivo.

## Slide 4 — Architetture AE e VAE · 1 minuto e 10 secondi

Qui confronto le architetture ricostruttive. L’AutoEncoder riduce la risoluzione
con quattro blocchi convoluzionali e pooling, fino a un bottleneck spaziale
16 per 16 con 256 canali; il decoder risale alla risoluzione originale. Non
usa skip connection, quindi la ricostruzione deve passare dal codice compresso.
Il VAE usa un encoder simile, ma produce due mappe: media μ e log-varianza.
Durante il training campiona z con il reparameterization trick; durante
l’inferenza usa μ. La loss aggiunge la divergenza KL per regolarizzare il
latente. Entrambi restituiscono una ricostruzione RGB, ma il latente del VAE
non è deterministico nel training.

## Slide 5 — Architettura DRAEM · 1 minuto e 10 secondi

In alto è mostrato come si costruiscono gli esempi sintetici: a una pillola
sana si applicano una forma generata da rumore Perlin e una patch di texture;
in questo modo conosciamo anche la maschera esatta. La prima rete, senza skip
connection, prova a ricostruire la pillola sana a partire dall’input alterato.
La seconda rete è una U-Net discriminativa: riceve in concatenazione input
alterato e ricostruzione, e produce la maschera di anomalia. Le due reti
vengono allenate con una loss congiunta di ricostruzione e segmentazione. La
rete non ha bisogno di difetti reali etichettati durante il training, ma la
qualità dipende da quanto le anomalie sintetiche somigliano a quelle reali.

## Slide 6 — Pipeline e risultato visivo · 55 secondi

Questa figura riassume la pipeline ricostruttiva di AE e VAE: si parte dalle
immagini sane, si allena encoder e decoder e si confronta poi un campione di
test con la sua ricostruzione. L’errore tra i due produce una mappa: le zone
più luminose indicano dove il modello ricostruisce peggio. L’immagine è un
esempio qualitativo già incluso nel progetto e mostra anche la ground truth.
Serve per visualizzare il tipo di output, non sostituisce le metriche
quantitative.

## Slide 7 — Due soglie · 1 minuto

Per AE e VAE distinguo due soglie. La soglia immagine si applica al massimo
errore locale e serve a decidere se segnalare l’intera pillola; il codice la
calibra al 98° percentile degli score di test/good. La soglia pixel, invece,
si applica separatamente a ogni posizione della mappa ed è calibrata al 99,9°
percentile degli errori sulle immagini sane di validation. Riutilizzare la
soglia immagine per segmentare i pixel non sarebbe corretto, perché le due
distribuzioni hanno scale e scopi diversi. DRAEM, invece, produce direttamente
una probabilità per pixel e la visualizzazione applica 0,5. Nota metodologica:
poiché test/good contribuisce sia alla calibrazione sia ai report, la stima dei
falsi allarmi non è pienamente indipendente.

## Slide 8 — Risultati · 1 minuto e 20 secondi

Questi sono gli AUC immagine per categoria registrati negli output dei
notebook. La media macro è circa 0,660 per l’AutoEncoder, 0,655 per il VAE e
0,778 per DRAEM. DRAEM raggiunge 0,959 su combined, 0,850 su contamination e
0,812 su crack; il risultato è però meno forte su scratch e faulty imprint.
Quindi il vantaggio medio non significa che il problema sia risolto per ogni
difetto. La ROC-AUC misura la capacità di ordinare campioni sani e difettosi
sulle soglie possibili, non la precisione della maschera pixel. I valori sono
quelli già salvati e non sono stati rigenerati dopo l’aggiornamento della
calibrazione; i notebook andrebbero rieseguiti per confermare il protocollo.

## Slide 9 — Limiti e prossimi passi · 1 minuto

Il limite principale è la dimensione ridotta e sbilanciata del test: con nove
esempi di pill_type, per esempio, la stima per quella categoria è instabile.
Inoltre, calibrare la soglia immagine sul test/good e poi usare quegli stessi
campioni nei report può rendere ottimistica la stima dei falsi positivi. Il
passo metodologico successivo è separare un insieme sano per la calibrazione e
un holdout finale che non venga toccato. Poi ripeterei i run in un ambiente
GPU riproducibile, raccoglierei metriche pixel-level per modello e
validerei su nuove acquisizioni, perché condizioni di luce e camera diverse
possono cambiare gli errori.

## Slide 10 — Conclusione e domande · 25 secondi

In sintesi, il lavoro mostra che classificazione dell’immagine e
localizzazione sono decisioni diverse, che DRAEM è il modello con la migliore
media AUC fra quelli confrontati e che la qualità della valutazione dipende
anche da soglie e split corretti. Ringrazio per l’attenzione e sono
disponibile per le domande.

## Promemoria prima di presentare

- Inserire nome, corso e data nella prima slide.
- Rieseguire i notebook se si vogliono presentare risultati aggiornati dopo
  la modifica delle soglie.
- Specificare che gli AUC sono risultati immagine-level, non pixel-level.
- Citare MVTec AD e DRAEM; il dataset MVTec è CC BY-NC-SA 4.0 e non va
  riutilizzato commercialmente senza autorizzazione.
