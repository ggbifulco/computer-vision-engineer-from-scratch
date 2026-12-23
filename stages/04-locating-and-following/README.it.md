[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 4: Detection, segmentazione e tracking

Trovare gli oggetti, ritagliarne i contorni e seguirli nel tempo, partendo da dati annotati bene.

[English](README.md) · Italiano

## Lezioni

- **13. [Costruire un dataset di immagini](13-vision-data/README.it.md)** (60 min): Linee guida, accordo tra annotatori, active learning e copertura dei casi reali.
- **14. [Object detection: cosa c'è e dove si trova](14-object-detection/README.it.md)** (100 min): IoU, target assignment, NMS e un detector che impara davvero.
- **15. [Capire la mAP](15-detection-metrics/README.it.md)** (55 min): Come si valuta un detector, e perché due mAP uguali possono avere un valore diverso.
- **16. [Segmentazione con U-Net](16-segmentation/README.it.md)** (90 min): Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice.
- **17. [Tracking: seguire gli oggetti nel video](17-tracking/README.it.md)** (75 min): Predire, abbinare, aggiornare: un multi-object tracker scritto da zero.

## Progetto: Contare oggetti in un video reale

Il sistema rileva, segue e conta gli oggetti che attraversano una linea, in un posto che non compare nei dati di training.

Circa 20 ore. **Hai finito quando:**

- [ ] Su dieci minuti di video l'errore di conteggio è sotto il 5%
- [ ] Hai scritto le linee guida di annotazione e misurato l'accordo
- [ ] Hai classificato 20 errori in base alla causa
