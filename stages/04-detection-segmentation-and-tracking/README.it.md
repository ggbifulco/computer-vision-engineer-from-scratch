[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 4: Detection, segmentazione e tracking

*Livello: Professionista.* Trovare gli oggetti, ritagliarne i contorni e seguirli nel tempo, partendo da dati annotati bene. E scoprire i difetti che nessuno ha annotato.

[English](README.md) · Italiano

## Lezioni

- **23. [I dati per la computer vision: raccogliere, etichettare, controllare](23-vision-data/README.it.md)** (140 min): Due persone guardano lo stesso graffio e danno risposte diverse. Impari a scrivere regole chiare, trovare le etichette sbagliate, scegliere quali foto etichettare e preparare un test di cui fidarti.
- **24. [Object detection: trovare gli oggetti e dire dove sono](24-object-detection/README.it.md)** (170 min): Sapere che nella foto c'è un'auto non basta: quante sono, e dove? Costruisci da zero un detector che divide la foto in celle, propone dei box e toglie i doppioni.
- **25. [Misurare un detector: AP, mAP e quello che nascondono](25-detection-metrics/README.it.md)** (130 min): Un detector può sbagliare in cinque modi diversi. Calcoli l'AP con carta e penna, scopri perché lo stesso modello può valere 0,93 o 0,34 e impari a scegliere con i numeri che servono al cliente.
- **26. [Segmentazione: una risposta per ogni pixel](26-segmentation/README.it.md)** (160 min): Un box intorno a una crepa non dice quanto è lunga. Costruisci una U-Net che la segue pixel per pixel, la misuri con il Dice e trasformi la maschera in lunghezze, aree e conteggi.
- **27. [Tracking: seguire gli oggetti in un video](27-tracking/README.it.md)** (150 min): Un detector vede ogni frame come se fosse il primo. Costruisci un tracker che prevede dove sarà ogni persona, la riconosce dopo un'occlusione e conta davvero chi passa.
- **28. [Trovare difetti con poche foto difettose](28-visual-anomaly/README.it.md)** (150 min): In fabbrica hai migliaia di pezzi buoni e quasi nessun difetto da mostrare alla rete. Costruisci un controllo qualità che impara solo dai pezzi buoni e indica dove guardare.

## Progetto: Contare oggetti in un video reale

Il sistema rileva, segue e conta gli oggetti che attraversano una linea, in un posto che non compare nei dati di training.

Circa 20 ore. **Hai finito quando:**

- [ ] Su dieci minuti di video l'errore di conteggio è sotto il 5%
- [ ] Hai scritto le linee guida di annotazione e misurato l'accordo
- [ ] Hai classificato 20 errori in base alla causa
