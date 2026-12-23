[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Capire la mAP

Come si valuta un detector, e perché due mAP uguali possono avere un valore diverso.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics)

## A cosa serve

"mAP 52,3" non dice al cliente se il sistema riconoscerà i pedoni di notte. Eppure è il numero con cui si confrontano tutti i detector. Se capisci come si calcola non ti fai ingannare e, soprattutto, sai che cosa chiedere al suo posto.

## Come funziona

Il calcolo, per una classe e una soglia di IoU, funziona così:

1. Ordina tutte le detection del dataset per confidenza decrescente.
2. Scorri la lista. Se il box supera la soglia di IoU con un oggetto **non ancora abbinato** è un vero positivo, altrimenti è un falso positivo.
3. Dopo ogni elemento calcola precision e recall: ottieni una curva.
4. L'area sotto la curva è l'**AP**.

La media su tutte le classi è la **mAP**. La versione COCO fa anche la media su dieci soglie di IoU, da 0,50 a 0,95. Nota che la confidenza serve solo per **ordinare**: la mAP non dice niente sulla soglia che userai in produzione.

## Scriviamo il codice

Calcoliamo l'AP da zero e confrontiamo due detector con difetti opposti: uno perde oggetti, l'altro li trova ma con box approssimativi.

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

Quale dei due sceglieresti? Per contare persone il secondo, per guidare un braccio robotico il primo. Una classifica basata sulla AP50-95 ti dà invece una risposta sola.

Per eseguirlo: `python learn.py run 15`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
misses 30%, tight: AP50 0.74  AP75 0.74  AP50-95 0.69
misses 3%, sloppy: AP50 0.96  AP75 0.36  AP50-95 0.47
no duplicates 1.0  with duplicates 0.68
```

## In produzione

Per avere numeri confrontabili con quelli degli altri usa `pycocotools` o `torchmetrics`. Oltre alla mAP riporta sempre la recall alla soglia che userai davvero, i falsi allarmi **per ora di video** (la misura che il cliente capisce) e i risultati per dimensione dell'oggetto e per condizione. Poi scomponi gli errori: classe sbagliata, box impreciso, duplicato, sfondo, oggetto perso. Ognuno si risolve in modo diverso.

## Errori tipici

- **Filtrare per confidenza prima di calcolare la mAP.** Tagli la parte finale della curva e il numero scende. Per la valutazione usa una soglia bassissima.
- **mAP media con classi sbilanciate.** Una classe con cinque esempi pesa quanto una che ne ha cinquemila.
- **Frame vicini in training e test.** Dividi per video, non per frame.

## Esercizio: Classificare gli errori di un detector

Due detector con la stessa mAP possono sbagliare in modi opposti. Classifica ogni predizione come corretta, duplicata, con la classe sbagliata, con un box impreciso o sullo sfondo, e conta gli oggetti persi. A quel punto saprai che cosa correggere.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 15
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un detector pubblico e un piccolo dataset, e calcola la mAP sia con il tuo codice sia con `pycocotools`. **Hai finito quando** i due numeri differiscono di meno di un punto e sai spiegare la differenza che resta.

## Mettiti alla prova

**1. Lo stesso oggetto viene rilevato due volte con IoU 0,8. Come si conta?**

- **A.** Un vero positivo e un falso positivo
- **B.** Due veri positivi
- **C.** Due falsi positivi

<details>
<summary>Risposta</summary>

**A.** Ogni oggetto reale può essere abbinato una volta sola.

</details>

**2. La mAP@0.5 è alta, la mAP@0.5:0.95 è bassa. Significa che il modello…**

- **A.** confonde le classi
- **B.** trova gli oggetti, ma con bounding box imprecisi
- **C.** non trova alcuni oggetti

<details>
<summary>Risposta</summary>

**B.** Le soglie alte richiedono una sovrapposizione quasi perfetta.

</details>

## Per approfondire

- [COCO: Detection evaluation](https://cocodataset.org/#detection-eval)
- [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115)

---

[← 14. Object detection: cosa c'è e dove si trova](../14-object-detection/README.it.md) &nbsp;·&nbsp; [16. Segmentazione con U-Net →](../16-segmentation/README.it.md)
