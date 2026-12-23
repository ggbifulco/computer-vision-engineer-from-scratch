[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Data augmentation realistica

Trasformazioni geometriche e fotometriche, con le etichette che si aggiornano insieme all'immagine.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation)

## A cosa serve

Hai 800 foto scattate a mezzogiorno, ma in produzione arriveranno di sera, storte e mosse. La data augmentation insegna al modello che cosa **non** conta, e di solito costa meno che raccogliere altri dati. Se però inventa situazioni impossibili, gli insegna cose sbagliate.

## Come funziona

Le trasformazioni sono di due tipi:

- **Geometriche**: crop, flip, rotazione, scala. Spostano i pixel, quindi devono spostare anche bounding box, maschere e keypoint.
- **Fotometriche**: luminosità, contrasto, blur, compressione. Le annotazioni restano valide.

Poi ci sono quelle che combinano più esempi: **mixup** fonde due immagini e le loro etichette, **CutMix** incolla un pezzo di un'immagine su un'altra, **mosaic** ne unisce quattro ed è molto usata nell'object detection.

Per scegliere basta farsi una domanda: *una persona esperta darebbe ancora la stessa etichetta? E un'immagine così potrebbe arrivare davvero?*

## Scriviamo il codice

Scriviamo una piccola libreria che trasforma insieme l'immagine e i bounding box, e controlliamo che i box restino sull'oggetto.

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

Per eseguirlo: `python learn.py run 11`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
object fills its box: 100.0% on average, minimum 99.9%; dropped 9 of 300
flipped image with the old box: 0.0%
```

## In produzione

Usa Albumentations o `torchvision.transforms.v2`, che trasformano insieme immagini, bounding box e maschere. Parti da flip, crop e leggere variazioni di colore, poi aggiungi solo ciò che imita difetti visti in produzione. Guarda sempre una griglia con 50 immagini trasformate: se fai fatica tu a riconoscerle, hai esagerato. Per le classi rare una raccolta mirata funziona meglio di qualsiasi augmentation.

## Errori tipici

- **Stesso seed in tutti i worker del data loader.** Ognuno produce le stesse variazioni.
- **Il colore è l'etichetta.** Se devi capire quanto è matura la frutta, cambiando la tinta cambi la risposta.
- **Augmentation fatta prima dello split.** Le varianti della stessa foto finiscono sia nel training sia nel test set.

## Esercizio: Etichette che si aggiornano con l'immagine

Per ruotare un'immagine basta una riga, ma gli errori si nascondono nella rotazione dei bounding box. Dopo quella, implementa CutMix: l'etichetta dipende da quanta area è stata incollata davvero, non dal numero estratto a caso.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un classificatore e prepara un test set "difficile" con foto buie, mosse e ruotate. **Hai finito quando** hai una tabella che mostra quale trasformazione migliora quale condizione e quanto si perde sulle immagini normali.

## Mettiti alla prova

**1. Stai classificando cartelli stradali. Quale trasformazione è pericolosa?**

- **A.** Una leggera variazione di luminosità
- **B.** Un po' di rumore
- **C.** Il flip orizzontale

<details>
<summary>Risposta</summary>

**C.** 'Svolta a destra' diventa 'svolta a sinistra', ma l'etichetta resta la stessa.

</details>

**2. Quando si applica la data augmentation casuale?**

- **A.** Solo in training, prima della normalizzazione
- **B.** Anche in validation
- **C.** Solo in produzione

<details>
<summary>Risposta</summary>

**A.** La validation deve misurare il modello sempre sulle stesse immagini reali.

</details>

## Per approfondire

- [Albumentations documentation](https://albumentations.ai/docs/)
- [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

[← 10. ResNet: come addestrare reti profonde](../10-resnet/README.it.md) &nbsp;·&nbsp; [12. Transfer learning con pochi dati →](../12-transfer-learning/README.it.md)
