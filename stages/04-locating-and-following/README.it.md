[Computer Vision Engineer from scratch](../../README.it.md)

# Tappa 4: Localizzare e seguire

Riquadri, maschere e identità nel tempo, con dati annotati bene.

[English](README.md) · Italiano

## Lezioni

- **13. [Costruire un dataset di immagini](13-vision-data/README.it.md)** (60 min): Linee guida, accordo tra annotatori, active learning e copertura.
- **14. [Object detection: cosa e dove](14-object-detection/README.it.md)** (100 min): IoU, assegnazione dei bersagli, NMS e un rilevatore che impara davvero.
- **15. [mAP senza misteri](15-detection-metrics/README.it.md)** (55 min): Come si valuta un rilevatore e perché due mAP uguali possono valere diversamente.
- **16. [Segmentazione con U-Net](16-segmentation/README.it.md)** (90 min): Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice.
- **17. [Tracking: la stessa auto, fotogramma dopo fotogramma](17-tracking/README.it.md)** (75 min): Predire, abbinare, aggiornare: un tracker multi-oggetto da zero.

## Progetto: Contatore su video reale

Rileva, segue e conta oggetti che attraversano una linea, in un luogo assente dai dati di addestramento.

Circa 20 ore. **È finito quando:**

- [ ] Errore di conteggio sotto il 5% su dieci minuti
- [ ] Linee guida di annotazione e accordo misurato
- [ ] 20 errori classificati per causa
