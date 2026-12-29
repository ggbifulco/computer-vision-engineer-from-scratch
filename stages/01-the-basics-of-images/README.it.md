[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 1: Le basi delle immagini

Immagini, filtri e geometria: quanto si può fare senza addestrare nessun modello.

[English](README.md) · Italiano

## Lezioni

- **1. [Vettori, matrici e NumPy](01-numpy-vectors/README.it.md)** (120 min): Come si trasformano le cose in numeri, come si misura quanto si somigliano e come si fanno milioni di calcoli in pochi millesimi di secondo.
- **2. [Algebra lineare: che cosa fa una matrice](02-linear-algebra/README.it.md)** (150 min): Una matrice trasforma i vettori: li allunga, li ruota, li schiaccia. Capire come lo fa ti serve per leggere qualsiasi modello, e anche per comprimere una foto.
- **3. [Come una macchina vede un'immagine](03-image-fundamentals/README.it.md)** (140 min): Una foto è una tabella di numeri, e basta leggerla in modo un po' diverso perché un modello non la riconosca più. Pixel, colori, resize e coordinate, con gli errori che non danno nessun avviso.
- **4. [Filtri, bordi e computer vision classica](04-image-filtering/README.it.md)** (150 min): Contare le pastiglie su un nastro e trovare quella rotta, senza addestrare niente. Blur, soglie, morfologia, componenti connesse e bordi: strumenti che si usano ancora ogni giorno, anche accanto alle reti neurali.
- **5. [La geometria della fotocamera: dai pixel ai metri](05-camera-geometry/README.it.md)** (160 min): Una telecamera sopra una strada vede un'auto spostarsi di 51 pixel. A quanti chilometri all'ora andava? Impari come il mondo finisce in un'immagine, e come tornare indietro con quattro punti misurati.

## Progetto: Uno scanner di documenti

Dalla foto storta di un foglio a una pagina dritta e leggibile, usando solo la computer vision classica.

Circa 10 ore. **Hai finito quando:**

- [ ] Funziona su 18 foto su 20, con luci e sfondi diversi
- [ ] Se non trova il foglio lo segnala, invece di inventarselo
- [ ] Impiega meno di 200 ms a foto sul tuo portatile
