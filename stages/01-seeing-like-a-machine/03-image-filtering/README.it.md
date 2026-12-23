[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Filtri, bordi e computer vision classica

Come risolvere un problema senza reti neurali, quando si può.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering)

## A cosa serve

Non sempre serve una rete. Contare pastiglie, leggere un indicatore, trovare un graffio su un pezzo di metallo: con una luce controllata bastano poche operazioni sui pixel. E anche quando la rete c'è, la computer vision classica serve a preparare gli input e a ripulire gli output.

## Come funziona

Un **filtro** fa scorrere una piccola matrice sull'immagine e in ogni posizione calcola una somma pesata. L'effetto dipende dai pesi: se sono tutti uguali ottieni un blur, se hanno la forma di una gaussiana un blur più morbido, se sono positivi da una parte e negativi dall'altra trovi i **bordi**. È la stessa operazione delle reti convoluzionali, solo che i pesi li scegli tu.

Una pipeline classica di solito è fatta così: blur → **soglia** → pulizia con operazioni **morfologiche** → separazione delle **componenti connesse** → misura. Il metodo di Otsu sceglie la soglia da solo, cercando quella che separa meglio i due gruppi di luminosità.

## Scriviamo il codice

Contiamo gli oggetti in un'immagine rumorosa scrivendo tutto da zero: blur, Otsu, componenti connesse e misure. Poi aggiungiamo un filtro per i bordi.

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

Per eseguirlo: `python learn.py run 3`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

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

OpenCV offre tutto questo già ottimizzato: `GaussianBlur`, `threshold`, `morphologyEx`, `connectedComponentsWithStats`. Prima di scrivere codice, però, migliora la scena: una luce diffusa e uno sfondo uniforme valgono più di mille righe. Puoi usare la computer vision classica anche come controllo di qualità: la varianza del laplaciano scopre le foto sfocate prima che arrivino al modello.

## Errori tipici

- **Soglia fissa con luce variabile.** Quella che va bene a mezzogiorno non funziona più al tramonto. Usa soglie adattive o controlla l'illuminazione.
- **Oggetti che si toccano.** Diventano uno solo. Serve l'algoritmo watershed o un modello di segmentazione.
- **Pipeline con dieci parametri.** Quando ogni nuovo caso richiede una regola in più, è il momento di passare a un modello.

## Esercizio: Ripulire una maschera con la morfologia

Dopo aver applicato una soglia restano puntini da eliminare e buchi da riempire. Per farlo bastano due operazioni, erosione e dilatazione, combinate nel modo giusto. Alla fine misura ogni oggetto, così dalla maschera ricavi numeri che puoi usare.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 3
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Fotografa delle monete su un foglio e calcola il valore totale usando soltanto computer vision classica. **Hai finito quando** il risultato è corretto su 9 foto su 10, scattate con luci diverse, e hai elencato le condizioni in cui smette di funzionare.

## Mettiti alla prova

**1. Telecamera fissa, luce controllata, pezzi scuri su un nastro chiaro. Da dove parti?**

- **A.** Da una soglia e dalle componenti connesse
- **B.** Da un modello di segmentazione da addestrare
- **C.** Da un modello multimodale

<details>
<summary>Risposta</summary>

**A.** Funziona in pochissimo tempo, non richiede etichette ed è facile da spiegare.

</details>

**2. Perché si applica un blur prima di cercare i bordi?**

- **A.** Per rendere l'immagine più piccola
- **B.** Perché la derivata amplifica il rumore
- **C.** Per aumentare la saturazione

<details>
<summary>Risposta</summary>

**B.** Basta un solo pixel anomalo per produrre una variazione enorme.

</details>

## Per approfondire

- [Szeliski: Computer Vision, Algorithms and Applications (free book)](https://szeliski.org/Book/)
- [OpenCV: Image Processing tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)

---

[← 2. Come una macchina vede un'immagine](../02-image-fundamentals/README.it.md) &nbsp;·&nbsp; [4. La geometria della fotocamera →](../04-camera-geometry/README.it.md)
