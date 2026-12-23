[Computer Vision Engineer from scratch](../../../README.it.md) / [Localizzare e seguire](../README.it.md)

# Object detection: cosa e dove

IoU, assegnazione dei bersagli, NMS e un rilevatore che impara davvero.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection)

## Perché ti serve

Classificare risponde a una domanda sull'intera immagine. Nel mondo reale ci sono sette auto, due biciclette e un cane, e serve sapere dove. La difficoltà nuova è che il **numero** di risposte non è noto in anticipo, mentre una rete ha un'uscita di dimensione fissa.

## Come funziona

La soluzione dei rilevatori a singolo passaggio: dividere l'immagine in una griglia e far dire a ogni cella "qui c'è il centro di un oggetto? con quali distanze dai bordi? di che classe?".

Quattro ingredienti:
- **IoU**: area comune diviso area totale di due riquadri. Misura quanto coincidono.
- **Assegnazione**: quale cella è responsabile di quale oggetto in addestramento. È la scelta che più distingue i modelli moderni.
- **Loss**: una per la presenza, una per la posizione. Quasi tutte le celle sono sfondo, quindi va bilanciata (focal loss).
- **NMS**: alla fine si tengono i riquadri più sicuri e si scartano quelli che li coprono troppo.

I modelli della famiglia DETR seguono un'altra strada: un insieme fisso di "domande" che un transformer abbina agli oggetti uno a uno, senza NMS.

## Costruiscilo

Un rilevatore minimo ma completo, addestrato in un minuto su CPU a trovare da uno a tre rettangoli.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)
S, G = 64, 8                                              # image side, cells per side
cell = S // G

def iou(a, b):                                            # (n, 4), (m, 4) -> (n, m)
    tl = torch.maximum(a[:, None, :2], b[None, :, :2]); br = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (br - tl).clamp(min=0).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def nms(boxes, scores, thr=0.4):
    order, keep = scores.argsort(descending=True), []
    while len(order):
        i = order[0]; keep.append(i.item())
        order = order[1:][iou(boxes[i][None], boxes[order[1:]])[0] < thr]
    return keep

def sample():
    img, boxes = torch.randn(1, S, S) * 0.2, []
    for _ in range(torch.randint(1, 4, ()).item()):
        w, h = torch.randint(10, 25, (2,)).tolist()
        x, y = torch.randint(0, S - w, ()).item(), torch.randint(0, S - h, ()).item()
        new = torch.tensor([[x, y, x + w, y + h]]).float()
        if boxes and iou(new, torch.cat(boxes)).max() > 0: continue          # keep objects apart
        img[0, y:y + h, x:x + w] += 1; boxes.append(new)
    return img, torch.cat(boxes)

centres = (torch.arange(G) + 0.5) * cell
cy, cx = torch.meshgrid(centres, centres, indexing="ij")

def targets(boxes):                                       # the cell holding the centre is responsible
    obj, reg = torch.zeros(G, G), torch.zeros(4, G, G)
    for x1, y1, x2, y2 in boxes.tolist():
        i, j = int((y1 + y2) / 2 // cell), int((x1 + x2) / 2 // cell)
        obj[i, j] = 1
        reg[:, i, j] = torch.stack([cx[i, j] - x1, cy[i, j] - y1, x2 - cx[i, j], y2 - cy[i, j]]) / cell
    return obj, reg

conv = lambda a, b, s: nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(conv(1, 16, 2), conv(16, 32, 2), conv(32, 64, 2), conv(64, 64, 1), conv(64, 64, 1), nn.Conv2d(64, 5, 1))
nn.init.constant_(net[-1].bias[:1], -3.0)                 # start by assuming "background"

data = [sample() for _ in range(1500)]
X = torch.stack([d[0] for d in data]); T = [targets(d[1]) for d in data]
O, R = torch.stack([t[0] for t in T]), torch.stack([t[1] for t in T])
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for epoch in range(12):
    for i in torch.randperm(len(X)).split(32):
        out = net(X[i]); p, pos = out[:, 0], O[i] > 0
        bce = F.binary_cross_entropy_with_logits(p, O[i], reduction="none")
        focal = (torch.where(pos, 1 - p.sigmoid(), p.sigmoid()) ** 2 * bce).sum() / pos.sum()
        box = F.smooth_l1_loss(out[:, 1:].permute(0, 2, 3, 1)[pos], R[i].permute(0, 2, 3, 1)[pos])
        opt.zero_grad(); (focal + box).backward(); opt.step()

@torch.inference_mode()
def detect(img, conf=0.4):
    out = net.eval()(img[None])[0]; s = out[0].sigmoid(); r = out[1:] * cell
    boxes = torch.stack([cx - r[0], cy - r[1], cx + r[2], cy + r[3]], -1)[s > conf]
    k = nms(boxes, s[s > conf]); return boxes[k], s[s > conf][k]

found = total = false = 0; quality = []
for img, gt in [sample() for _ in range(200)]:
    b, _ = detect(img); total += len(gt)
    best = iou(gt, b).max(1).values if len(b) else torch.zeros(len(gt))
    found += (best > 0.5).sum().item(); quality += best[best > 0.5].tolist()
    false += (iou(b, gt).max(1).values <= 0.5).sum().item() if len(b) else 0
print(f"found {found}/{total} objects, false alarms {false}, mean IoU {sum(quality) / len(quality):.2f}")
```

Eseguilo: `python learn.py run 14`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
found 323/330 objects, false alarms 1, mean IoU 0.84
```

## In produzione

In un progetto vero parti da un modello pre-addestrato: la famiglia RT-DETR o D-FINE, oppure YOLO. **Controlla la licenza**: alcune implementazioni molto diffuse sono AGPL e richiedono una licenza commerciale per prodotti chiusi. La risoluzione d'ingresso è la leva più forte sugli oggetti piccoli, e per immagini enormi conviene analizzare riquadri sovrapposti e unire i risultati.

## Dove si rompe

- **Formati dei riquadri confusi.** `x1y1x2y2`, `xywh`, centro normalizzato: disegna sempre le annotazioni prima di addestrare.
- **Oggetti non annotati.** Il modello viene punito quando li trova, e impara a ignorarli.
- **Nessuna immagine vuota nel dataset.** In produzione il modello vede oggetti ovunque.

## Esercizio: Riquadri senza confusione

Metà degli errori nella detection sono scambi di formato. Scrivi conversioni sicure, una NMS che non cancelli mai un cane perché sta davanti a una persona, e la GIoU, che dà un segnale utile anche quando due riquadri non si toccano.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 14
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Annota 150 immagini di un oggetto a tua scelta e addestra un rilevatore pre-addestrato. **È fatto quando** funziona su un video girato in un luogo assente dal dataset e hai classificato 20 errori per causa.

## Controlla di aver capito

**1. A cosa serve la non-maximum suppression?**

- **A.** A migliorare i colori
- **B.** A eliminare rilevamenti duplicati dello stesso oggetto
- **C.** A ingrandire i riquadri

<details>
<summary>Risposta</summary>

**B.** Celle vicine rilevano lo stesso oggetto: si tiene la più sicura.

</details>

**2. Folla di persone che si coprono a vicenda. Con NMS rischi di…**

- **A.** cancellare persone vere
- **B.** vedere i colori invertiti
- **C.** nulla di particolare

<details>
<summary>Risposta</summary>

**A.** Due persone sovrapposte sembrano un duplicato. Aiutano soglie più alte o modelli senza NMS.

</details>

## Per approfondire

- [You Only Look Once](https://arxiv.org/abs/1506.02640)
- [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872)
- [RT-DETR: DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069)

---

[← 13. Costruire un dataset di immagini](../13-vision-data/README.it.md) &nbsp;·&nbsp; [15. mAP senza misteri →](../15-detection-metrics/README.it.md)
