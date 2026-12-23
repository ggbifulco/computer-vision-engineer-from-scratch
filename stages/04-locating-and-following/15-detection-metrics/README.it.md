[Computer Vision Engineer from scratch](../../../README.it.md) / [Localizzare e seguire](../README.it.md)

# mAP senza misteri

Come si valuta un rilevatore e perché due mAP uguali possono valere diversamente.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics)

## Perché ti serve

"mAP 52,3" non dice al cliente se il sistema troverà i pedoni di notte. Eppure è il numero con cui si confrontano tutti i rilevatori. Capire come nasce serve a due cose: non farsi ingannare e sapere cosa chiedere al suo posto.

## Come funziona

Il calcolo, per una classe e una soglia di IoU:

1. Ordina tutti i rilevamenti del dataset per confidenza decrescente.
2. Scorri la lista. Se il riquadro supera la soglia di IoU con un oggetto **non ancora abbinato** è un vero positivo, altrimenti un falso positivo.
3. Dopo ogni elemento calcola precision e recall: ottieni una curva.
4. L'area sotto la curva è l'**AP**.

La media sulle classi è la **mAP**. La versione COCO media anche su dieci soglie di IoU, da 0,50 a 0,95. Nota che la confidenza conta solo per **ordinare**: la mAP non dice nulla sulla soglia che userai in produzione.

## Costruiscilo

AP da zero e due rilevatori con difetti opposti: uno perde oggetti, l'altro li trova con riquadri approssimativi.

```python
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1); area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def average_precision(dets, gts, thr):
    """dets: (image, score, box) list; gts: {image: boxes}"""
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = []
    for img, score, box in sorted(dets, key=lambda d: -d[1]):
        o = np.where(used[img], -1, iou(box[None], gts[img])[0])    # matched objects are off the table
        j = o.argmax(); hit = o[j] >= thr
        if hit: used[img][j] = True
        tp.append(hit)
    tp = np.cumsum(tp); recall = tp / sum(map(len, gts.values())); precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]        # envelope: best precision at this recall or more
    return float((np.diff(recall, prepend=0) * precision).sum())

def boxes(n): c, s = rng.uniform(50, 450, (n, 2)), rng.uniform(30, 80, (n, 2)); return np.c_[c - s / 2, c + s / 2]
gts = {i: boxes(5) for i in range(100)}

def detector(miss, jitter):
    out = []
    for i, g in gts.items():
        for b in g:
            if rng.random() > miss: out.append((i, rng.uniform(.5, 1), b + rng.normal(0, jitter, 4)))
        for b in boxes(1): out.append((i, rng.uniform(0, .6), b))   # some low-confidence false alarms
    return out

thresholds = np.arange(0.5, 1.0, 0.05)
for name, d in {"misses 30%, tight": detector(.30, 0.8), "misses 3%, sloppy": detector(.03, 4.5)}.items():
    ap = [average_precision(d, gts, t) for t in thresholds]
    print(f"{name}: AP50 {ap[0]:.2f}  AP75 {ap[5]:.2f}  AP50-95 {np.mean(ap):.2f}")

g = gts[0]                                                          # each duplicate ranks right below its original
once = [(0, .9 - .1 * k, b) for k, b in enumerate(g)]; twice = once + [(0, s - .01, b + .5) for _, s, b in once]
print("no duplicates", average_precision(once, {0: g}, .5), " with duplicates", round(average_precision(twice, {0: g}, .5), 2))
```

Quale dei due sceglieresti? Per contare persone il secondo, per guidare un braccio robotico il primo. La classifica AP50-95 dà una sola risposta.

Eseguilo: `python learn.py run 15`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
misses 30%, tight: AP50 0.74  AP75 0.74  AP50-95 0.69
misses 3%, sloppy: AP50 0.96  AP75 0.36  AP50-95 0.47
no duplicates 1.0  with duplicates 0.68
```

## In produzione

Usa `pycocotools` o `torchmetrics` per numeri confrontabili con altri. Accanto alla mAP riporta sempre: recall alla soglia che userai davvero, falsi allarmi **per ora di video** (la misura che il cliente capisce), risultati per dimensione dell'oggetto e per condizione. Poi scomponi gli errori: classe sbagliata, riquadro impreciso, duplicato, sfondo, oggetto perso. Ognuno ha una cura diversa.

## Dove si rompe

- **Filtrare per confidenza prima di calcolare la mAP.** Tagli la coda della curva e il numero scende. Per la valutazione usa una soglia bassissima.
- **mAP media su classi sbilanciate.** Una classe con cinque esempi pesa quanto quella con cinquemila.
- **Fotogrammi vicini in training e test.** Dividi per video, non per fotogramma.

## Esercizio: Dare un nome a ogni errore

Due rilevatori con la stessa mAP possono sbagliare in modi opposti. Classifica ogni previsione come corretta, duplicata, classe sbagliata, riquadro impreciso o sfondo, e conta ciò che è stato perso: ora sai cosa correggere.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 15
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un rilevatore pubblico e un piccolo dataset, calcola la mAP con il tuo codice e con `pycocotools`. **È fatto quando** i due numeri differiscono meno di un punto e sai spiegare il resto.

## Controlla di aver capito

**1. Lo stesso oggetto viene rilevato due volte con IoU 0,8. Come si conta?**

- **A.** Un vero positivo e un falso positivo
- **B.** Due veri positivi
- **C.** Due falsi positivi

<details>
<summary>Risposta</summary>

**A.** Ogni oggetto reale può essere abbinato una volta sola.

</details>

**2. mAP@0.5 alta e mAP@0.5:0.95 bassa. Significa che…**

- **A.** il modello confonde le classi
- **B.** trova gli oggetti ma i riquadri sono imprecisi
- **C.** mancano oggetti

<details>
<summary>Risposta</summary>

**B.** Le soglie alte chiedono sovrapposizioni quasi perfette.

</details>

## Per approfondire

- [COCO: Detection evaluation](https://cocodataset.org/#detection-eval)
- [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115)

---

[← 14. Object detection: cosa e dove](../14-object-detection/README.it.md) &nbsp;·&nbsp; [16. Segmentazione con U-Net →](../16-segmentation/README.it.md)
