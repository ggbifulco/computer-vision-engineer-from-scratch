[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Object detection: cosa c'è e dove si trova

IoU, target assignment, NMS e un detector che impara davvero.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection)

## A cosa serve

La classificazione risponde a una domanda sull'intera immagine. Nella realtà però ci sono sette auto, due biciclette e un cane, e bisogna sapere dove sono. La difficoltà è che non sai in anticipo **quanti** oggetti troverai, mentre l'output di una rete ha una dimensione fissa.

## Come funziona

I detector single-stage risolvono il problema dividendo l'immagine in una griglia. Per ogni cella la rete risponde a tre domande: qui c'è il centro di un oggetto? A che distanza sono i bordi? Di che classe è?

Gli ingredienti sono quattro:
- **IoU**: l'area in comune tra due box divisa per l'area totale. Misura quanto coincidono.
- **Assignment**: durante il training, quale cella è responsabile di quale oggetto. È la scelta che distingue di più i modelli moderni.
- **Loss**: una per la presenza e una per la posizione. Quasi tutte le celle sono sfondo, quindi va bilanciata (focal loss).
- **NMS**: alla fine si tengono i box più sicuri e si scartano quelli che si sovrappongono troppo.

I modelli della famiglia DETR seguono un'altra strada: hanno un numero fisso di query, che un transformer abbina una a una agli oggetti, senza bisogno della NMS.

## Scriviamo il codice

Scriviamo un detector minimale ma completo e in un minuto di CPU lo addestriamo a trovare da uno a tre rettangoli.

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

Per eseguirlo: `python learn.py run 14`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
found 323/330 objects, false alarms 1, mean IoU 0.84
```

## In produzione

In un progetto vero parti da un modello pre-addestrato, come RT-DETR, D-FINE o YOLO. **Controlla la licenza**: alcune implementazioni molto diffuse sono AGPL e per i prodotti closed source richiedono una licenza commerciale. Per gli oggetti piccoli la cosa che incide di più è la risoluzione di input; con immagini enormi conviene lavorare su tile sovrapposte e poi unire i risultati.

## Errori tipici

- **Formati dei bounding box confusi.** `x1y1x2y2`, `xywh`, centro normalizzato: prima del training disegna sempre le annotazioni sulle immagini.
- **Oggetti non annotati.** Il modello viene penalizzato quando li trova e impara a ignorarli.
- **Nessuna immagine vuota nel dataset.** In produzione il modello vedrà oggetti dappertutto.

## Esercizio: Bounding box senza errori di formato

Metà dei bug nell'object detection nasce da un formato scambiato per un altro. Scrivi delle conversioni sicure, una NMS che non elimini mai un cane solo perché sta davanti a una persona e la GIoU, che dà un segnale utile anche quando due box non si toccano.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 14
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Annota 150 immagini di un oggetto a tua scelta e fai il fine-tuning di un detector pre-addestrato. **Hai finito quando** funziona su un video girato in un posto che non compare nel dataset e hai classificato 20 errori in base alla causa.

## Mettiti alla prova

**1. A cosa serve la non-maximum suppression?**

- **A.** A migliorare i colori
- **B.** A eliminare le detection duplicate dello stesso oggetto
- **C.** A ingrandire i bounding box

<details>
<summary>Risposta</summary>

**B.** Celle vicine rilevano lo stesso oggetto: si tiene la detection più sicura.

</details>

**2. In una folla le persone si coprono a vicenda. Con la NMS rischi di…**

- **A.** eliminare persone vere
- **B.** vedere i colori invertiti
- **C.** niente di particolare

<details>
<summary>Risposta</summary>

**A.** Due persone sovrapposte sembrano un duplicato. Aiutano una soglia più alta o i modelli senza NMS.

</details>

## Per approfondire

- [You Only Look Once](https://arxiv.org/abs/1506.02640)
- [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872)
- [RT-DETR: DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069)

---

[← 13. Costruire un dataset di immagini](../13-vision-data/README.it.md) &nbsp;·&nbsp; [15. Capire la mAP →](../15-detection-metrics/README.it.md)
