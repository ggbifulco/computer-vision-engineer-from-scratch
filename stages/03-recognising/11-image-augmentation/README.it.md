[Computer Vision Engineer from scratch](../../../README.it.md) / [Riconoscere](../README.it.md)

# Data augmentation che riflette la realtà

Trasformazioni geometriche e fotometriche, con etichette che le seguono.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation)

## Perché ti serve

Hai 800 foto scattate a mezzogiorno. In produzione arriveranno di sera, storte e mosse. L'augmentation insegna al modello che cosa **non** conta, e di solito costa meno di qualsiasi raccolta dati. Se però inventa situazioni impossibili, insegna cose sbagliate.

## Come funziona

Due famiglie:

- **Geometriche**: ritaglio, specchio, rotazione, scala. Spostano i pixel, quindi devono spostare anche riquadri, maschere e punti chiave.
- **Fotometriche**: luminosità, contrasto, sfocatura, compressione. Le annotazioni restano valide.

Poi ci sono quelle che mescolano esempi: **mixup** fonde due immagini e le loro etichette, **CutMix** incolla un pezzo dell'una sull'altra, **mosaic** ne unisce quattro ed è comune nei rilevatori.

Il criterio per scegliere è una domanda sola: *una persona esperta darebbe ancora la stessa etichetta, e questa immagine potrebbe arrivare davvero?*

## Costruiscilo

Una piccola libreria in cui immagine e riquadri viaggiano insieme, con il controllo che i riquadri restino sull'oggetto.

```python
import numpy as np
rng = np.random.default_rng(0)

def hflip(img, boxes, p=0.5):                               # boxes: x1, y1, x2, y2
    if rng.random() > p: return img, boxes
    w = img.shape[1]; b = boxes.copy()
    b[:, [0, 2]] = w - boxes[:, [2, 0]]                     # swap: the left edge becomes the right one
    return img[:, ::-1], b

def random_crop(img, boxes, scale=(0.6, 1.0), min_visible=0.3):
    h, w = img.shape[:2]; s = rng.uniform(*scale)
    ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    b = boxes - [x0, y0, x0, y0]
    clipped = np.clip(b, 0, [cw, ch, cw, ch])
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    keep = area(clipped) / area(boxes) >= min_visible       # a sliver of an object is not an example
    return img[y0:y0 + ch, x0:x0 + cw], clipped[keep]

def photometric(img, boxes, strength=0.3):
    gain, bias = 1 + rng.uniform(-strength, strength), rng.uniform(-strength, strength) * 80
    noisy = img.astype(np.float32) * gain + bias + rng.normal(0, 6, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), boxes   # clip BEFORE going back to uint8

def compose(*fs):
    def run(img, boxes):
        for f in fs: img, boxes = f(img, boxes)
        return img, boxes
    return run

def scene():
    img = np.full((100, 150, 3), 60, np.uint8); box = np.array([[20, 30, 60, 55]])
    img[30:55, 20:60] = 200
    return img, box

def alignment(img, boxes):                                  # is the object really inside its box?
    bright = img.mean(-1) > 110; x1, y1, x2, y2 = boxes[0].astype(int)
    return bright[y1:y2, x1:x2].mean()

aug = compose(hflip, random_crop, photometric)
scores, lost = [], 0
for _ in range(300):
    img, boxes = aug(*scene())
    if len(boxes) == 0: lost += 1
    else: scores.append(alignment(img, boxes))
print(f"object fills its box: {np.mean(scores):.1%} on average, minimum {min(scores):.1%}; dropped {lost} of 300")

img, box = scene()                                          # the classic bug: flip pixels, forget the box
print(f"flipped image with the old box: {alignment(img[:, ::-1], box):.1%}")
```

Eseguilo: `python learn.py run 11`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
object fills its box: 100.0% on average, minimum 99.9%; dropped 9 of 300
flipped image with the old box: 0.0%
```

## In produzione

Usa Albumentations o `torchvision.transforms.v2`, che trasformano insieme immagini, riquadri e maschere. Parti con specchio, ritaglio e colore leggero, poi aggiungi solo ciò che imita difetti osservati in produzione. Guarda sempre una griglia di 50 immagini trasformate: se fai fatica tu, hai esagerato. Per le classi rare la raccolta mirata batte l'augmentation.

## Dove si rompe

- **Stesso seme in ogni processo di caricamento.** Tutti i worker producono le stesse variazioni.
- **Il colore è l'etichetta.** Se classifichi la maturazione della frutta, cambiare la tinta cambia la risposta.
- **Augmentation offline prima della divisione.** Varianti della stessa foto finiscono in training e in test.

## Esercizio: Etichette che seguono i pixel

Ruotare un'immagine richiede una riga; è ruotando i riquadri che si nascondono gli errori. Poi implementa CutMix, la cui etichetta dipende da quanta area è stata davvero incollata, non dal numero estratto a caso.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 11
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un classificatore e un test set "difficile" costruito da te: buio, mosso, ruotato. **È fatto quando** una tabella mostra quale trasformazione migliora quale condizione e quanto costa sulle immagini normali.

## Controlla di aver capito

**1. Classifichi cartelli stradali. Quale trasformazione è pericolosa?**

- **A.** Leggera variazione di luminosità
- **B.** Piccolo rumore
- **C.** Specchiatura orizzontale

<details>
<summary>Risposta</summary>

**C.** 'Svolta a destra' diventa 'svolta a sinistra' ma l'etichetta resta la stessa.

</details>

**2. Quando si applica l'augmentation casuale?**

- **A.** Solo in training, prima della normalizzazione
- **B.** Anche in validazione
- **C.** Solo in produzione

<details>
<summary>Risposta</summary>

**A.** La validazione deve misurare il modello sempre sulle stesse immagini reali.

</details>

## Per approfondire

- [Albumentations documentation](https://albumentations.ai/docs/)
- [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

[← 10. ResNet: come andare in profondità](../10-resnet/README.it.md) &nbsp;·&nbsp; [12. Transfer learning con pochi dati →](../12-transfer-learning/README.it.md)
