[Computer Vision Engineer from scratch](../../../README.it.md) / [Vedere come una macchina](../README.it.md)

# Cos'è un'immagine per una macchina

Pixel, canali, spazi colore e ridimensionamento: gli errori che nessuno vede.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals)

## Perché ti serve

Una rete non vede un gatto: vede una griglia di numeri. Se quei numeri arrivano in un ordine, una scala o una risoluzione diversa da quella dell'addestramento, il modello peggiora in silenzio. Gran parte dei problemi "misteriosi" in produzione nasce nelle tre righe che caricano l'immagine.

## Come funziona

Un'immagine a colori è un array `(altezza, larghezza, 3)` di interi da 0 a 255. Attenzione a quattro cose:

- **Ordine degli assi**: PyTorch vuole `(canali, altezza, larghezza)`, le librerie di immagini usano `(altezza, larghezza, canali)`.
- **Ordine dei colori**: RGB quasi ovunque, BGR in OpenCV.
- **Gamma**: i valori salvati non sono proporzionali alla luce. Per medie e sfocature fisicamente corrette si passa prima allo spazio lineare.
- **Coordinate**: `x` è la colonna, `y` la riga, quindi si indicizza `img[y, x]`.

Gli spazi colore separano informazioni diverse: HSV isola la tinta, utile per selezionare oggetti colorati, LAB isola la luminosità, utile per correggere l'illuminazione.

## Costruiscilo

Ridimensionamento ingenuo e corretto su un motivo fine, poi la preparazione completa di un ingresso per una rete.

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

Eseguilo: `python learn.py run 2`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
true mean 0.50 | subsample: 1.0 | area: 0.5
black+white averaged on stored values: 128  in linear light: 187
(1, 3, 224, 224) float32 range -2.1 2.6
point maps to (112.0, 112.0) and back to (320.0, 240.00000000000003)
```

## In produzione

Scrivi **una sola** funzione di preprocessing e usala in addestramento, valutazione e servizio. Quando il servizio è in un altro linguaggio, salva dieci immagini con il tensore atteso e confrontale in un test automatico. Leggi l'orientamento EXIF: le foto dei telefoni sono spesso ruotate nei metadati e non nei pixel. Usa le funzioni con antialias (`antialias=True` in torchvision, `INTER_AREA` in OpenCV) per rimpicciolire.

## Dove si rompe

- **Stirare le immagini.** Passare da 1920×1080 a 640×640 senza bordi deforma ogni oggetto.
- **Normalizzare due volte**, una nel dataset e una nel modello.
- **Annotazioni non aggiornate.** Ridimensioni l'immagine e lasci i riquadri nelle vecchie coordinate.

## Esercizio: Ridimensionare e tornare indietro, al pixel

Due librerie possono ridimensionare la stessa immagine e differire di mezzo pixel: abbastanza per perdere accuratezza dopo il rilascio. Scrivi un ridimensionamento bilineare con la convenzione del centro del pixel, e il letterbox inverso che riporta i riquadri nel fotogramma originale.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 2
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scrivi una funzione che disegna ciò che la rete riceve davvero, riportando il tensore a immagine con i riquadri sopra. **È fatto quando** la usi su 20 esempi di un dataset pubblico e trovi almeno un'anomalia nei dati.

## Controlla di aver capito

**1. Il modello rende bene in Python ma male nell'app che legge con OpenCV. Primo sospetto?**

- **A.** Il modello è troppo piccolo
- **B.** I canali sono in ordine BGR invece di RGB
- **C.** Mancano epoche

<details>
<summary>Risposta</summary>

**B.** OpenCV carica in BGR. Rosso e blu scambiati non danno errori, solo previsioni peggiori.

</details>

**2. Perché filtrare prima di rimpicciolire?**

- **A.** Per risparmiare memoria
- **B.** Per aumentare il contrasto
- **C.** Per evitare l'aliasing: dettagli fini che diventano motivi falsi

<details>
<summary>Risposta</summary>

**C.** Prendere un pixel ogni quattro ignora ciò che sta in mezzo.

</details>

## Per approfondire

- [OpenCV: Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222)

---

[← 1. Pensare in vettori con NumPy](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Filtri, bordi e visione classica →](../03-image-filtering/README.it.md)
