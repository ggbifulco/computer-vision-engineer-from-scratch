[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 3: Classificare immagini

*Livello: Fondamenta.* Reti convoluzionali, buoni risultati con pochi esempi e un esame che non inganna.

[English](README.md) · Italiano

## Lezioni

- **17. [Reti convoluzionali: riconoscere una cosa ovunque si trovi](17-convolutions/README.it.md)** (150 min): Una rete normale impara una cifra in un angolo e non la riconosce più se si sposta di due pixel. Costruisci da zero la convoluzione, che risolve il problema con meno numeri da imparare.
- **18. [ResNet: come addestrare reti molto profonde](18-resnet/README.it.md)** (150 min): Aggiungi layer a una rete e invece di migliorare peggiora, perfino sulle foto che ha studiato. Scopri perché, e la riga di codice che ha risolto il problema: x + f(x).
- **19. [Data augmentation: insegnare che cosa non conta](19-image-augmentation/README.it.md)** (130 min): Hai foto scattate a mezzogiorno e in produzione arrivano di sera, storte e tagliate. Modifica le foto che hai per preparare il modello, senza cambiare per sbaglio la risposta giusta.
- **20. [Transfer learning: partire da una rete che sa già guardare](20-transfer-learning/README.it.md)** (130 min): Hai dieci foto per ogni pezzo da riconoscere e una rete da zero sbaglia una volta su quattro. Riusi una rete addestrata su altre immagini e arrivi al 98%, senza raccogliere niente.
- **21. [Dividere i dati ed evitare il leakage](21-data-splits-leakage/README.it.md)** (140 min): Un modello può prendere 100% nei tuoi test e fallire il primo giorno di lavoro. Impari a dividere i dati in modo onesto e a scovare le informazioni che non dovevano esserci.
- **22. [Precision, recall e le altre metriche](22-classification-metrics/README.it.md)** (140 min): Un modello con il 98% di accuracy può essere inutile. Impari a leggere i quattro esiti possibili, a scegliere la metrica giusta per il problema e a scoprire i gruppi che la media nasconde.

## Progetto: Un classificatore con le tue foto

Scatti tu le foto, scegli almeno cinque categorie difficili da distinguere e testi il modello in condizioni mai viste.

Circa 14 ore. **Hai finito quando:**

- [ ] Il test set è stato raccolto in un altro giorno e in un altro posto
- [ ] Hai verificato che il modello non si basi sullo sfondo
- [ ] La demo web avvisa quando il modello non è sicuro
