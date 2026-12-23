[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Come una macchina vede un'immagine

Pixel, canali, spazi colore e resize: gli errori di cui nessuno si accorge.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals)

## A cosa serve

Una rete non vede un gatto, vede una griglia di numeri. Se quei numeri arrivano in un ordine, su una scala o a una risoluzione diversi da quelli del training, il modello peggiora senza dirti niente. Gran parte dei problemi "misteriosi" in produzione nasce nelle tre righe che caricano l'immagine.

## Come funziona

Un'immagine a colori è un array `(altezza, larghezza, 3)` di interi da 0 a 255. Fai attenzione a quattro cose:

- **Ordine degli assi**: PyTorch vuole `(canali, altezza, larghezza)`, le librerie di immagini usano `(altezza, larghezza, canali)`.
- **Ordine dei colori**: RGB quasi ovunque, BGR in OpenCV.
- **Gamma**: i valori salvati non sono proporzionali alla luce. Per calcolare medie e blur fisicamente corretti bisogna prima passare allo spazio lineare.
- **Coordinate**: `x` è la colonna e `y` è la riga, quindi si scrive `img[y, x]`.

Gli spazi colore separano informazioni diverse: HSV isola la tinta ed è utile per selezionare oggetti colorati, LAB isola la luminosità ed è utile per correggere l'illuminazione.

## Scriviamo il codice

Facciamo un resize prima nel modo ingenuo e poi in quello corretto su un pattern fine, poi prepariamo da capo a fondo l'input di una rete.

```python
import numpy as np

# Fine stripes, one pixel wide: their true average is mid grey
stripes = np.zeros((64, 64), np.float32); stripes[:, ::2] = 1.0

def subsample(img, k): return img[::k, ::k]                       # nearest neighbour
def area(img, k):                                                 # average every k x k block
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    return img[:h, :w].reshape(h // k, k, w // k, k, *img.shape[2:]).mean((1, 3))

print("true mean 0.50 | subsample:", subsample(stripes, 4).mean(), "| area:", area(stripes, 4).mean())

# Averaging black and white: gamma matters
to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1 / 2.4) - 0.055)
print("black+white averaged on stored values:", round(255 * 0.5), " in linear light:", int(255 * to_srgb((to_linear(0.0) + to_linear(1.0)) / 2)))

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])   # ImageNet statistics

def letterbox(img, size):
    """Resize keeping proportions, pad the rest. Returns what is needed to map boxes back."""
    h, w = img.shape[:2]; s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    ys = np.clip((np.arange(nh) / s).astype(int), 0, h - 1); xs = np.clip((np.arange(nw) / s).astype(int), 0, w - 1)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img[ys][:, xs]
    return out, (s, left, top)

def preprocess(bgr, size=224):
    rgb = bgr[..., ::-1]
    boxed, back = letterbox(rgb, size)
    x = (boxed.astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32), back      # (1, 3, H, W)

frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
x, (s, left, top) = preprocess(frame)
print(x.shape, x.dtype, "range", x.min().round(1), x.max().round(1))
px, py = 320, 240                                                  # a point in the original frame
qx, qy = px * s + left, py * s + top
print("point maps to", (qx, qy), "and back to", ((qx - left) / s, (qy - top) / s))
```

Per eseguirlo: `python learn.py run 2`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
true mean 0.50 | subsample: 1.0 | area: 0.5
black+white averaged on stored values: 128  in linear light: 187
(1, 3, 224, 224) float32 range -2.1 2.6
point maps to (112.0, 112.0) and back to (320.0, 240.00000000000003)
```

## In produzione

Scrivi **una sola** funzione di preprocessing e usala in training, valutazione e serving. Se il servizio è scritto in un altro linguaggio, salva dieci immagini con il tensore atteso e confrontale in un test automatico. Leggi l'orientamento EXIF, perché le foto dei telefoni spesso sono ruotate nei metadati e non nei pixel. Per rimpicciolire usa le funzioni con antialiasing (`antialias=True` in torchvision, `INTER_AREA` in OpenCV).

## Errori tipici

- **Immagini deformate.** Se passi da 1920×1080 a 640×640 senza aggiungere bordi, deformi tutti gli oggetti.
- **Normalizzare due volte**, una nel dataset e una nel modello.
- **Annotazioni non aggiornate.** Hai ridimensionato l'immagine, ma i bounding box sono rimasti nelle vecchie coordinate.

## Esercizio: Resize e ritorno, preciso al pixel

Due librerie possono fare il resize della stessa immagine con mezzo pixel di differenza: quanto basta per perdere accuracy in produzione. Scrivi un resize bilineare che usi il centro del pixel come riferimento, poi la funzione che inverte il letterbox e riporta i bounding box nel frame originale.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 2
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scrivi una funzione che mostri quello che la rete riceve davvero, riconvertendo il tensore in immagine e disegnandoci sopra i bounding box. **Hai finito quando** la usi su 20 esempi di un dataset pubblico e trovi almeno un'anomalia nei dati.

## Mettiti alla prova

**1. Il modello funziona bene in Python, ma male nell'app che legge le immagini con OpenCV. Qual è il primo sospetto?**

- **A.** Il modello è troppo piccolo
- **B.** I canali sono in ordine BGR invece di RGB
- **C.** Servono più epoche

<details>
<summary>Risposta</summary>

**B.** OpenCV carica le immagini in BGR. Se rosso e blu sono scambiati non ricevi errori, solo predizioni peggiori.

</details>

**2. Perché bisogna filtrare un'immagine prima di rimpicciolirla?**

- **A.** Per risparmiare memoria
- **B.** Per aumentare il contrasto
- **C.** Per evitare l'aliasing, cioè dettagli fini che diventano pattern inesistenti

<details>
<summary>Risposta</summary>

**C.** Se prendi un pixel ogni quattro, ignori tutto quello che c'è in mezzo.

</details>

## Per approfondire

- [OpenCV: Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222)

---

[← 1. NumPy: ragionare per vettori](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Filtri, bordi e computer vision classica →](../03-image-filtering/README.it.md)
