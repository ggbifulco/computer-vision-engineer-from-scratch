[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 5: Azioni, 3D e robot

*Livello: Professionista.* Andare oltre il box: come si muove una persona, quanto è lontano un oggetto. Poi più telecamere e più sensori insieme, fino a una macchina che sa dove si trova.

[English](README.md) · Italiano

## Lezioni

- **29. [Stimare la posa: dalle articolazioni agli angoli](29-pose-estimation/README.it.md)** (150 min): Un box dice dov'è una persona, non che cosa sta facendo. Costruisci una rete che trova sette articolazioni, misuri l'angolo del ginocchio, conti gli squat e ricavi come è girata una scatola.
- **30. [Capire i video: riconoscere le azioni nel tempo](30-video-understanding/README.it.md)** (150 min): Da una sola foto non sai se una persona si sta sedendo o alzando. Costruisci reti che guardano 16 frame insieme, scopri quando l'ordine conta e trovi le azioni dentro un video lungo.
- **31. [Profondità e nuvole di punti: vedere in tre dimensioni](31-depth-3d/README.it.md)** (150 min): Una foto non dice quanto è lontano un oggetto. Ricavi la distanza da due foto, trasformi i pixel in punti nello spazio e misuri in litri le scatole di un magazzino.
- **32. [Tante telecamere, una sola scena](32-multi-camera/README.it.md)** (180 min): Quattro telecamere guardano la stessa sala e contano 29 persone. Sono 8. Impari a mettere in batch gli stream, ad allineare gli orologi, a riportare tutto su un'unica mappa e a riconoscere chi passa da una sala all'altra.
- **33. [Sensor fusion: telecamera, LiDAR, radar e IMU insieme](33-sensor-fusion/README.it.md)** (180 min): La telecamera sa in che direzione è un pedone, il radar sa a che distanza. Impari a combinarli in base a quanto sono affidabili, a calibrarli, a scartare le misure false e a usare quelle che arrivano in ritardo.
- **34. [Visual odometry e SLAM: sapere dove sei senza GPS](34-visual-odometry-slam/README.it.md)** (200 min): Due foto bastano per capire come ti sei mosso. Impari a ricavare il movimento dalle immagini, a scartare le coppie sbagliate, a costruire una mappa e a correggerla quando riconosci un posto già visto.

## Progetto: Un allenatore che conta e corregge

Dalla webcam riconosci due esercizi, conti le ripetizioni e segnali l'errore più comune di ognuno, mentre la persona si allena.

Circa 18 ore. **Hai finito quando:**

- [ ] Su 30 serie girate da tre persone, sbaglia al massimo una ripetizione per serie
- [ ] Gli angoli sono confrontati con un goniometro e l'errore è dichiarato
- [ ] Quando le articolazioni non si vedono bene avvisa, e non salva i video
