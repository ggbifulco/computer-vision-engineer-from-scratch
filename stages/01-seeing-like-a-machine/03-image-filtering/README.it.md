[Computer Vision Engineer from scratch](../../../README.it.md) / [Vedere come una macchina](../README.it.md)

# Filtri, bordi e visione classica

Risolvere un problema senza reti neurali, quando si può.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering)

## Perché ti serve

Non tutto richiede una rete. Contare pastiglie, leggere un indicatore, trovare un graffio su metallo lucido: con luce controllata bastano poche operazioni sui pixel. E anche quando usi una rete, la visione classica prepara gli ingressi e ripulisce le uscite.

## Come funziona

Un **filtro** fa scorrere una piccola matrice sull'immagine e a ogni posizione calcola una somma pesata. I pesi decidono l'effetto: tutti uguali sfocano, a campana (gaussiana) sfocano con grazia, positivi da un lato e negativi dall'altro trovano i **bordi**. È la stessa operazione delle reti convoluzionali, con pesi scelti da te invece che imparati.

Una catena classica tipica: sfoca → **soglia** → pulisci con operazioni **morfologiche** → separa le **componenti connesse** → misura. Il metodo di Otsu sceglie la soglia da solo, cercando quella che separa meglio i due gruppi di luminosità.

## Costruiscilo

Contiamo oggetti in un'immagine rumorosa, da zero: sfocatura, Otsu, componenti connesse, misura. Poi un filtro per i bordi.

```python
import numpy as np
rng = np.random.default_rng(0)

yy, xx = np.mgrid[:120, :160]
img = np.full((120, 160), 200.0)                                       # bright belt
parts = [(30, 30, 10), (30, 90, 14), (80, 50, 12), (85, 120, 18), (25, 140, 9)]
for cy, cx, r in parts: img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 90
img = np.clip(img + rng.normal(0, 40, img.shape), 0, 255)              # heavy sensor noise

def filter2d(img, k):
    h, w = k.shape; p = np.pad(img, ((h // 2,) * 2, (w // 2,) * 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, (h, w))
    return np.einsum("ijkl,kl->ij", win, k)

def gaussian(sigma):
    r = int(3 * sigma); g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2)); g /= g.sum()
    return np.outer(g, g)

def otsu(img):
    hist = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    w = hist.cumsum(); m = (hist * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w - m) ** 2 / (w * (1 - w))                 # variance between the two groups
    return int(np.nanargmax(between))

def components(mask, min_area=0):
    seen, out = np.zeros_like(mask), []
    for start in zip(*np.nonzero(mask)):
        if seen[start]: continue
        stack, px = [start], []; seen[start] = True
        while stack:
            y, x = stack.pop(); px.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not seen[q]:
                    seen[q] = True; stack.append(q)
        if len(px) >= min_area: out.append(np.array(px))
    return out

raw = components(img < otsu(img))
smooth = filter2d(img, gaussian(2.0))
blobs = components(smooth < otsu(smooth), min_area=50)
print(f"without blur: {len(raw)} objects; with blur and minimum area: {len(blobs)}; truth: {len(parts)}")
for b in sorted(blobs, key=len):
    print(f"  centre {b.mean(0).round()}, radius from area {np.sqrt(len(b) / np.pi):.1f}")

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
gx, gy = filter2d(smooth, sobel_x), filter2d(smooth, sobel_x.T)
edge = np.hypot(gx, gy)
print("edge strength on the rim / inside:", edge[80, 38].round(), "/", edge[80, 50].round())
```

Eseguilo: `python learn.py run 3`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
without blur: 1966 objects; with blur and minimum area: 5; truth: 5
  centre [ 25. 140.], radius from area 8.8
  centre [30. 30.], radius from area 9.7
  centre [80. 50.], radius from area 11.6
  centre [30. 90.], radius from area 14.0
  centre [ 85. 120.], radius from area 17.9
edge strength on the rim / inside: 182.0 / 14.0
```

## In produzione

OpenCV offre tutto questo ottimizzato: `GaussianBlur`, `threshold`, `morphologyEx`, `connectedComponentsWithStats`. Prima di scrivere codice, migliora la scena: una luce diffusa e uno sfondo uniforme valgono più di mille righe. Usa la visione classica anche come controllo di qualità: la varianza del laplaciano scopre foto sfocate prima che arrivino al modello.

## Dove si rompe

- **Soglia fissa con luce variabile.** La stessa soglia fallisce al tramonto. Usa soglie adattive o controlla la luce.
- **Oggetti che si toccano** diventano uno solo. Serve il watershed, o un modello di segmentazione.
- **Catene di dieci parametri.** Quando ogni nuovo caso richiede una regola in più, è il momento di passare a un modello.

## Esercizio: Pulire una maschera con la morfologia

Dopo una soglia ci sono puntini da eliminare e buchi da riempire. Due operazioni, erosione e dilatazione, si combinano negli strumenti che lo fanno. Poi misura ogni oggetto, così la maschera diventa numeri utilizzabili.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 3
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Fotografa monete su un foglio e calcola il valore totale usando solo visione classica. **È fatto quando** è corretto su 9 foto su 10 scattate con luci diverse, e hai elencato le condizioni in cui smette di funzionare.

## Controlla di aver capito

**1. Telecamera fissa, luce controllata, pezzi scuri su nastro chiaro. Da dove parti?**

- **A.** Soglia e componenti connesse
- **B.** Un modello di segmentazione da addestrare
- **C.** Un modello multimodale

<details>
<summary>Risposta</summary>

**A.** Funziona in microsecondi, senza etichette, ed è facile da spiegare.

</details>

**2. Perché si sfoca prima di cercare i bordi?**

- **A.** Per rendere l'immagine più piccola
- **B.** Perché la derivata amplifica il rumore
- **C.** Per aumentare la saturazione

<details>
<summary>Risposta</summary>

**B.** Un singolo pixel anomalo produce una variazione enorme.

</details>

## Per approfondire

- [Szeliski: Computer Vision, Algorithms and Applications (free book)](https://szeliski.org/Book/)
- [OpenCV: Image Processing tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)

---

[← 2. Cos'è un'immagine per una macchina](../02-image-fundamentals/README.it.md) &nbsp;·&nbsp; [4. Geometria della fotocamera →](../04-camera-geometry/README.it.md)
