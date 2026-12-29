[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 5: Posa, 3D e azioni

Andare oltre il box: come si muove una persona, quanto è lontano un oggetto, che cosa sta succedendo.

[English](README.md) · Italiano

## Lezioni

- **28. [Stimare la posa: dalle articolazioni agli angoli](28-pose-estimation/README.it.md)** (150 min): Un box dice dov'è una persona, non che cosa sta facendo. Costruisci una rete che trova sette articolazioni, misuri l'angolo del ginocchio, conti gli squat e ricavi come è girata una scatola.
- **29. [Profondità e nuvole di punti: vedere in tre dimensioni](29-depth-3d/README.it.md)** (150 min): Una foto non dice quanto è lontano un oggetto. Ricavi la distanza da due foto, trasformi i pixel in punti nello spazio e misuri in litri le scatole di un magazzino.
- **30. [Capire i video: riconoscere le azioni nel tempo](30-video-understanding/README.it.md)** (150 min): Da una sola foto non sai se una persona si sta sedendo o alzando. Costruisci reti che guardano 16 frame insieme, scopri quando l'ordine conta e trovi le azioni dentro un video lungo.

## Progetto: Un allenatore che conta e corregge

Dalla webcam riconosci due esercizi, conti le ripetizioni e segnali l'errore più comune di ognuno, mentre la persona si allena.

Circa 18 ore. **Hai finito quando:**

- [ ] Su 30 serie girate da tre persone, sbaglia al massimo una ripetizione per serie
- [ ] Gli angoli sono confrontati con un goniometro e l'errore è dichiarato
- [ ] Quando le articolazioni non si vedono bene avvisa, e non salva i video
