[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Object detection: trovare gli oggetti e dire dove sono

Sapere che nella foto c'è un'auto non basta: quante sono, e dove? Costruisci da zero un detector che divide la foto in celle, propone dei box e toglie i doppioni.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/23-object-detection/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/object-detection)

## A cosa serve

Un parcheggio vuole sapere quanti posti sono liberi. Hai già un classificatore: gli mostri la foto e risponde "auto". Grazie, ma quante? E in quali posti?

![Una risposta per tutta la foto, o una per ogni oggetto](figures/tasks.it.svg)

*Un classificatore risponde una volta sola. Un detector risponde una volta per ogni oggetto.*

**Object detection** vuol dire trovare tutti gli oggetti di una foto e per ognuno dare un rettangolo, una classe e una confidenza. È alla base di moltissimi prodotti: contare persone e merci, controllare che gli operai indossino il casco, leggere targhe, far fermare un robot davanti a un ostacolo.

C'è una difficoltà nuova. Una rete ha un'uscita di dimensione fissa, sempre gli stessi numeri. Gli oggetti invece possono essere zero, tre o cinquanta. Come si fa a rispondere con un elenco di lunghezza variabile?

In questa lezione costruisci la soluzione, un pezzo alla volta. In circa mezzo minuto di training sul tuo computer avrai un detector che trova 638 oggetti su 652.

## Come funziona

### Misurare quanto due box coincidono

Prima di tutto serve un modo per dire se un box è giusto. Non sarà mai identico al pixel, quindi misuriamo quanto si sovrappone a quello vero. È la **IoU** (*intersection over union*):

$$\text{IoU} = \frac{\text{area in comune}}{\text{area totale coperta dai due}}$$

![Bianco il box vero, arancione la previsione, verde l'area in comune](figures/overlap.it.svg)

*Uno spostamento di un quarto del lato basta per scendere a 0,6.*

Vale 1 se coincidono e 0 se non si toccano. Un conto a mano, per il primo caso: due quadrati 20 × 20, uno spostato di 5. In comune hanno $15 \times 20 = 300$. In tutto coprono $400 + 400 - 300 = 500$. Quindi $300 / 500 = 0{,}6$.

Per abitudine si considera giusto un box con IoU sopra 0,5. Per un robot che deve afferrare un oggetto si chiede molto di più.

### La griglia

L'idea che risolve il problema della lunghezza variabile è dividere la foto in **celle**. Ogni cella risponde sempre, alla stessa domanda: *c'è un oggetto qui? Di che classe? Quanto sono lontani i suoi quattro lati?*

![La griglia: solo le celle colorate devono rispondere](figures/cells.it.svg)

*A sinistra le celle responsabili di ogni oggetto. A destra che cosa risponde una di loro.*

Con una griglia 8 × 8 e due classi, ogni cella dà 6 numeri: 2 per le classi e 4 per le distanze. L'uscita è sempre $6 \times 8 \times 8$, qualunque sia il numero di oggetti. Dove non c'è niente, la cella dice "niente".

Una rete convoluzionale fa questo in modo naturale. Dopo tre riduzioni a metà, una foto 64 × 64 è diventata una mappa 8 × 8, e ogni posizione della mappa guarda la sua zona della foto. Basta un ultimo layer che produca 6 canali.

### Chi risponde di che cosa

Nel training bisogna decidere quale cella è responsabile di quale oggetto. Si chiama **assignment**. Qui usiamo una regola semplice: rispondono le celle vicine al centro. Nei detector moderni questa scelta è più furba (si assegnano le celle che stanno già predicendo meglio) ed è una delle cose che più li distingue.

### Imparare i quattro lati

Per i lati la risposta non è una classe ma un numero, quindi la loss misura la distanza. La più semplice è la differenza assoluta tra la distanza prevista e quella vera. Ha un difetto: un errore di 3 pixel pesa lo stesso su un oggetto largo 10 e su uno largo 300, ma nel primo caso il box è inutilizzabile e nel secondo è perfetto.

Per questo molti detector usano come loss proprio la IoU, cioè $1 - \text{IoU}$, che tiene conto della grandezza. Con un'aggiunta: se i due box non si toccano la IoU vale 0 comunque, vicini o lontani che siano, e la rete non saprebbe in che direzione muoversi. Le varianti come la **GIoU** aggiungono un termine che dice quanto sono distanti. La scriverai nell'esercizio della repo.

Nella lezione usiamo la prima strada, perché i nostri oggetti hanno grandezze simili.

### Quasi tutto è sfondo

Su 64 celle, in media meno di 5 contengono un oggetto. Le altre sono sfondo, facile da riconoscere. Prese una per una hanno una loss minuscola, ma sono tantissime, e sommate coprono la voce delle poche che contano. La rete scopre che dire sempre "niente" conviene.

La **focal loss** cambia il volume a ogni cella:

$$\text{focal} = (1 - p)^2 \cdot \bigl(-\log p\bigr)$$

$p$ è la probabilità data alla risposta giusta, e $-\log p$ è la solita cross-entropy. Il fattore davanti è quasi 0 quando la rete ha già ragione.

![Focal loss: le celle facili smettono quasi di contare](figures/focal.it.svg)

*Con p = 0,9 il fattore è 0,01: quella cella pesa cento volte meno.*

### I doppioni

Più celle vicine vedono lo stesso oggetto e propongono box quasi uguali.

![Più celle vicine vedono lo stesso oggetto](figures/before-after.it.svg)

*Sette proposte per tre oggetti.*

La **NMS** (*non-maximum suppression*) fa pulizia:

1. prendi il box con la confidenza più alta e tienilo;
2. elimina quelli della stessa classe che si sovrappongono molto a lui;
3. ripeti con quelli rimasti.

## Scriviamo il codice

### Passo 1: la IoU

La funzione confronta tutti i box di un elenco con tutti quelli di un altro, in un colpo solo. `clamp(min=0)` serve quando i box non si toccano: senza, due lati negativi moltiplicati darebbero un'area positiva inventata.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 64
NAMES = ["box", "ball"]

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m) table of overlaps"""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = (bottom_right - top_left).clamp(min=0).prod(-1)     # 0 if they do not touch
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = torch.tensor([[10., 10, 30, 30]])
guesses = torch.tensor([[10., 10, 30, 30], [15, 10, 35, 30], [20, 20, 40, 40], [40, 40, 60, 60]])
print("IoU:", [round(v, 2) for v in iou(real, guesses)[0].tolist()])
```
```text
IoU: [1.0, 0.6, 0.14, 0.0]
```

### Passo 2: le foto

Scene piene di disturbo, con scatole e palle di grandezza e luce casuali. Le annotazioni sono esatte, perché siamo noi a disegnare.

```python
yy, xx = torch.meshgrid(torch.arange(SIZE) + 0.5, torch.arange(SIZE) + 0.5, indexing="ij")

def scene():
    """A noisy photo with one to four objects, their boxes and their classes"""
    img, boxes, classes = torch.randn(1, SIZE, SIZE) * 0.25, [], []
    for _ in range(torch.randint(1, 5, ()).item()):
        w = torch.randint(10, 25, ()).item()
        x, y = torch.randint(0, SIZE - w, (2,)).tolist()
        new = torch.tensor([[x, y, x + w, y + w]]).float()
        if boxes and iou(new, torch.cat(boxes)).max() > 0.1:     # not one on top of the other
            continue
        kind = torch.randint(0, 2, ()).item()
        inside = (xx > x) & (xx < x + w) & (yy > y) & (yy < y + w)
        if kind == 1:
            inside = (xx - x - w / 2) ** 2 + (yy - y - w / 2) ** 2 < (w / 2) ** 2
        img[0][inside] += 0.6 + 0.6 * torch.rand(())
        boxes.append(new); classes.append(kind)
    return img, torch.cat(boxes), torch.tensor(classes)

photos = [scene() for _ in range(2000)]
test = [scene() for _ in range(300)]
count = [len(b) for _, b, _ in photos]
print(f"{len(photos)} photos, from {min(count)} to {max(count)} objects each")
```
```text
2000 photos, from 1 to 4 objects each
```

### Passo 3: le risposte che vogliamo da ogni cella

`targets` trasforma l'elenco di box in due tabelle. `what` dice a ogni cella la classe giusta, `where` le quattro distanze, misurate in celle, così i numeri restano piccoli.

```python
GRID, CELL = 8, SIZE // 8                                        # 8 x 8 cells of 8 pixels
centre = (torch.arange(GRID) + 0.5) * CELL
cy, cx = torch.meshgrid(centre, centre, indexing="ij")

def targets(boxes, classes):
    """What each cell should answer: the class (or nothing) and the distance of the four sides"""
    what, where = torch.zeros(2, GRID, GRID), torch.zeros(4, GRID, GRID)
    for (x1, y1, x2, y2), k in zip(boxes.tolist(), classes.tolist()):
        mx, my, reach = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 3, CELL / 2)
        mine = ((cx - mx).abs() <= reach) & ((cy - my).abs() <= reach)   # cells near the middle
        what[:, mine] = 0
        what[k, mine] = 1
        where[:, mine] = torch.stack([cx - x1, cy - y1, x2 - cx, y2 - cy])[:, mine] / CELL
    return what, where

X = torch.stack([p[0] for p in photos])
pairs = [targets(b, c) for _, b, c in photos]
WHAT, WHERE = (torch.stack(v) for v in zip(*pairs))
print("answers for one photo:", tuple(WHAT[0].shape), "and", tuple(WHERE[0].shape))
print(f"cells with an object: {WHAT.amax(1).mean():.1%}, all the others are background")
```
```text
answers for one photo: (2, 8, 8) and (4, 8, 8)
cells with an object: 7.0%, all the others are background
```

Il 93% delle celle deve rispondere "niente".

### Passo 4: la rete e il training

Sei layer convoluzionali. Il bias iniziale a −3 fa partire ogni cella da "qui probabilmente non c'è niente" (probabilità del 5% circa), e il training comincia senza scossoni. La loss ha due parti: la classe, per tutte le celle, e i lati, **solo dove c'è un oggetto**.

```python
def step(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

net = nn.Sequential(step(1, 16, 2), step(16, 32, 2), step(32, 64, 2),    # 64 -> 32 -> 16 -> 8
                    step(64, 64), step(64, 64), nn.Conv2d(64, 6, 1))
nn.init.constant_(net[-1].bias[:2], -3.0)                        # start from "nothing here"
print("a photo becomes", tuple(net(X[:1]).shape))

def loss(out, what, where):
    p, there = out[:, :2].sigmoid(), what.amax(1) > 0
    miss = F.binary_cross_entropy_with_logits(out[:, :2], what, reduction="none")
    sure = torch.where(what > 0, p, 1 - p)                       # how right it already is
    focal = ((1 - sure) ** 2 * miss).sum() / there.sum()
    sides = F.smooth_l1_loss(out[:, 2:].movedim(1, -1)[there], where.movedim(1, -1)[there])
    return focal + 2 * sides

opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=15 * 63)
for epoch in range(15):
    for i in torch.randperm(len(X)).split(32):
        value = loss(net(X[i]), WHAT[i], WHERE[i])
        opt.zero_grad(); value.backward(); opt.step(); plan.step()
    if epoch % 7 == 0: print(f"epoch {epoch:>2}: loss {value.item():.3f}")
```
```text
a photo becomes (1, 6, 8, 8)
epoch  0: loss 0.568
epoch  7: loss 0.027
epoch 14: loss 0.007
```

### Passo 5: che cosa propone la griglia

Una foto di test mai vista. Trasformiamo le distanze di nuovo in box e teniamo quelli con confidenza sopra 0,4.

```python
@torch.no_grad()
def raw(img):
    """All the boxes the grid proposes, with their confidence and class"""
    out = net.eval()(img[None])[0]
    score, kind = out[:2].sigmoid().max(0)
    left, up, right, down = out[2:] * CELL
    boxes = torch.stack([cx - left, cy - up, cx + right, cy + down], -1)
    return boxes.view(-1, 4), score.view(-1), kind.view(-1)

img, real, kinds = test[6]
boxes, score, kind = raw(img)
sure = score > 0.4
print(f"{len(real)} objects in the photo, {sure.sum()} boxes proposed")
for b, s, k in zip(boxes[sure], score[sure], kind[sure]):
    print(f"  {NAMES[k]:<5}{s:.2f}", b.round().int().tolist())
```
```text
3 objects in the photo, 7 boxes proposed
  ball 0.99 [4, 9, 19, 24]
  ball 0.99 [23, 15, 43, 35]
  ball 1.00 [24, 15, 44, 34]
  ball 0.99 [24, 14, 45, 35]
  ball 1.00 [23, 14, 45, 36]
  box  0.99 [37, 40, 52, 55]
  box  0.90 [37, 40, 52, 55]
```

Le classi sono giuste e i box quasi perfetti, ma la palla grande compare quattro volte.

### Passo 6: togliere i doppioni

```python
def nms(boxes, score, kind, limit=0.5):
    """Keep the most confident box, drop those of the same class that overlap it, repeat"""
    order, keep = score.argsort(descending=True), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best.item())
        same = (iou(boxes[best][None], boxes[rest])[0] > limit) & (kind[rest] == kind[best])
        order = rest[~same]
    return torch.tensor(keep, dtype=torch.long)

def detect(img, confidence=0.4):
    boxes, score, kind = raw(img)
    boxes, score, kind = (v[score > confidence] for v in (boxes, score, kind))
    k = nms(boxes, score, kind)
    return boxes[k], score[k], kind[k]

print("after NMS:", len(detect(img)[0]), "boxes")
print("real:     ", sorted(real.int().tolist()))
print("found:    ", sorted(detect(img)[0].round().int().tolist()))
```
```text
after NMS: 3 boxes
real:      [[4, 10, 18, 24], [24, 15, 44, 35], [37, 40, 52, 55]]
found:     [[4, 9, 19, 24], [23, 14, 45, 36], [37, 40, 52, 55]]
```

Tre oggetti, tre box, sbagliati al massimo di un pixel.

### Passo 7: scegliere la soglia

Ripetiamo su 300 foto con soglie diverse. Un oggetto è trovato se c'è un box della classe giusta con IoU sopra 0,5. Un box senza oggetto è un **falso allarme**.

```python
def examine(confidence):
    found = total = false = 0
    for img, real, kinds in test:
        boxes, _, kind = detect(img, confidence)
        ok = (iou(real, boxes) > 0.5) & (kinds[:, None] == kind[None])
        total += len(real)
        found += ok.any(1).sum().item()                          # objects with a good box
        false += (~ok.any(0)).sum().item()                       # boxes with no object
    return found, total, false

for confidence in (0.05, 0.2, 0.4, 0.6, 0.8):
    found, total, false = examine(confidence)
    print(f"confidence {confidence:.2f}: found {found} of {total}, false alarms {false}")
```
```text
confidence 0.05: found 643 of 652, false alarms 313
confidence 0.20: found 642 of 652, false alarms 29
confidence 0.40: found 638 of 652, false alarms 22
confidence 0.60: found 629 of 652, false alarms 11
confidence 0.80: found 606 of 652, false alarms 6
```

![Alzando la soglia spariscono i falsi allarmi, e poi anche gli oggetti](figures/threshold.it.svg)

*Non esiste la soglia giusta in assoluto.*

Per contare le auto di un parcheggio va bene 0,4. Se ogni allarme fa uscire una guardia, meglio 0,8. Se cerchi una persona dispersa con un drone, 0,2: si perde meno, e qualcuno controllerà. Come riassumere tutta la curva in un numero è il tema della prossima lezione.

Per eseguirlo: `python learn.py run 23`.

## In produzione

### Oggetti di tutte le grandezze

La nostra griglia ha celle da 8 pixel. Un oggetto di 5 pixel ci si perde dentro, uno di 300 ne copre troppe. I detector veri usano **più griglie insieme**, prese da punti diversi della rete.

![Celle fitte per gli oggetti piccoli, larghe per quelli grandi](figures/scales.it.svg)

*Le informazioni delle griglie larghe vengono riportate in quelle fitte. Si chiama feature pyramid.*

### Quali modelli

| Famiglia | Idea | Da sapere |
|---|---|---|
| **YOLO** | Una griglia come la nostra, molto ottimizzata | Velocissimi e ben documentati. Le versioni di Ultralytics (YOLOv8, YOLO11, YOLO26) hanno licenza AGPL-3.0: per un prodotto con codice chiuso serve quella a pagamento |
| **DETR** e derivati: RT-DETR, D-FINE, RF-DETR | Un transformer con un numero fisso di "domande", abbinate una a una agli oggetti | Non hanno bisogno della NMS. Il codice di questi tre ha licenza Apache 2.0, ma controlla i singoli pesi |
| **Faster R-CNN** | Prima cerca le zone interessanti, poi le classifica | Più lento, ancora comune nella ricerca |

La distinzione si sta sfumando: YOLO26 può funzionare anche senza NMS. Le licenze sono aggiornate a dicembre 2026, ricontrollale prima di scegliere.

### Usarne uno già pronto

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

name = "PekingU/rtdetr_v2_r18vd"
processor = AutoImageProcessor.from_pretrained(name)
model = RTDetrV2ForObjectDetection.from_pretrained(name).eval()

photo = Image.open("car-park.jpg")
with torch.inference_mode():
    out = model(**processor(images=photo, return_tensors="pt"))
size = torch.tensor([(photo.height, photo.width)])                # height first
result = processor.post_process_object_detection(out, target_sizes=size, threshold=0.4)[0]
for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
    print(model.config.id2label[label.item()], round(score.item(), 2), box.round().tolist())
```

Questi modelli conoscono le 80 classi del dataset COCO: persone, auto, sedie, cani. Per le tue classi fai fine-tuning, spesso con poche centinaia di foto annotate, seguendo quello che hai visto nel transfer learning.

### Il fine-tuning, passo per passo

1. **Decidi le classi e le regole di annotazione**, come nella lezione sui dati. Classi quasi uguali, come "furgone" e "furgoncino", raddoppiano il lavoro e gli errori.
2. **Annota 150-300 foto** prese da situazioni diverse, comprese alcune senza oggetti.
3. **Metti da parte il test**, diviso per video o per luogo.
4. **Addestra** partendo dai pesi già pronti, con specchio, variazioni di luce e ritagli. Il mosaic aiuta molto, ma di solito si spegne nelle ultime epoche, così il modello finisce il training su foto normali.
5. **Guarda gli errori** e dividili: oggetti persi, box imprecisi, classi scambiate, falsi allarmi. Ogni gruppo ha un rimedio diverso.
6. **Aggiungi foto** per il gruppo più grande, e ricomincia dal passo 4.

### Il tempo vero

Il tempo dichiarato da un modello è quasi sempre quello della sola rete, su una GPU potente. Nel tuo programma ci sono anche la decodifica del video, il resize, il passaggio dei dati alla GPU e la NMS. Misura dall'arrivo della foto fino all'elenco dei box, sul dispositivo che userai. Per un video a 25 fotogrammi al secondo hai 40 millisecondi in tutto, e non sempre servono tutti i fotogrammi: per contare auto parcheggiate ne basta uno ogni dieci secondi.

### Oggetti piccoli

È il problema più comune. In ordine di efficacia:

1. **più risoluzione**: un oggetto di 8 pixel non ha abbastanza dettagli, qualunque modello usi;
2. **dividere la foto in tessere** sovrapposte, analizzarle una per una e unire i risultati con una NMS finale. Serve per foto dal satellite e pezzi industriali;
3. **avvicinare la telecamera**. Costa meno di un mese di training.

## Errori tipici

- **Formati dei box confusi.** `x1, y1, x2, y2`, oppure angolo e lati, oppure centro e lati divisi per la foto. Prima del training disegna le annotazioni su 20 foto.
- **Oggetti non annotati.** Il modello li trova, viene punito, e impara a ignorarli. È una delle cause più frequenti di oggetti persi.
- **Nessuna foto vuota nel training.** Il modello non impara che a volte non c'è niente, e in produzione vede oggetti dappertutto.
- **NMS tra oggetti ammassati.** In una folla due persone vere si sovrappongono molto, e la NMS ne elimina una. Alza il limite, oppure usa un modello che non ne ha bisogno.
- **Box sulla foto ridotta.** Il modello risponde nelle coordinate dell'immagine ridimensionata. Vanno riportati all'originale, bande comprese, come nella prima lezione.
- **Una soglia uguale per tutte le classi.** Le classi rare hanno spesso confidenze più basse. Scegline una per classe, sui dati di validazione.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Object detection | Trovare gli oggetti, con un box e una classe per ognuno |
| Bounding box | Il rettangolo intorno a un oggetto |
| IoU | L'area in comune tra due box divisa per l'area totale |
| Confidenza | Quanto il modello è sicuro di un box |
| Cella | Una zona della foto che risponde per conto suo |
| Assignment | Decidere quale cella è responsabile di quale oggetto |
| Focal loss | Una loss che dà poco peso ai casi già capiti |
| NMS | Eliminare i box doppi tenendo il più sicuro |
| Feature pyramid | Più griglie, fitte e larghe, per oggetti di grandezze diverse |
| Falso allarme | Un box dove non c'è nessun oggetto |

## Esercizio: Box senza errori di formato

Lo stesso box si può scrivere in modi diversi: due angoli, un angolo più i lati, il centro più i lati in proporzione alla foto. Confonderli è l'errore più comune nell'object detection. Qui scrivi una conversione sicura e i due calcoli che servono sempre.

- **`convert`** passa da un formato all'altro. *Suggerimento: non scrivere una formula per ogni coppia. Porta tutto prima a `xyxy` (due angoli), e da lì al formato richiesto.*
- **`giou`** è una IoU che resta utile quando i due box non si toccano: toglie punti in base allo spazio vuoto del rettangolo più piccolo che li contiene entrambi. *Suggerimento: calcola intersezione e unione come nella lezione; per il rettangolo che li contiene prendi il minimo degli angoli in alto e il massimo di quelli in basso.*
- **`nms`** elimina i doppioni, ma **solo tra box della stessa classe**: un cane davanti a una persona non è un doppione. *Suggerimento: visita i box dal più sicuro al meno sicuro, e confronta ognuno con quelli già tenuti.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un box va da (0, 0) a (10, 10), un altro da (5, 5) a (15, 15). Quanto vale la IoU? *Suggerimento: l'area in comune è 5 × 5.*
2. **Senza focal loss.** Togli il fattore `(1 - sure) ** 2` e confronta la tabella finale. Quale colonna cambia di più? *Suggerimento: rimetti anche il bias iniziale a zero e guarda le prime epoche.*
3. **Oggetti ammassati.** In `scene` permetti sovrapposizioni fino a 0,6 e prova diversi `limit` nella NMS. Dove perdi oggetti, e dove compaiono doppioni? *Suggerimento: usa solo palle, così la classe non aiuta.*
4. **Una terza classe.** Aggiungi un triangolo. *Suggerimento: cambia i canali di uscita da 6 a 7 e tutti i punti in cui compare `:2`.*

**Hai finito quando** hai annotato 150 foto di un oggetto a tua scelta, hai fatto il fine-tuning di un detector già addestrato, funziona su un video girato in un posto che non è nel dataset, e hai diviso 20 errori in base alla causa.

## Mettiti alla prova

**1. Due box hanno un'area di 100 ciascuno e in comune un'area di 50. Quanto vale la IoU?**

- **A.** 0,5
- **B.** 0,33
- **C.** 0,25

<details>
<summary>Risposta</summary>

**B.** L'area totale è 100 + 100 − 50 = 150, perché la parte in comune va contata una volta. 50 / 150 = 0,33.

</details>

**2. Perché una rete non può rispondere direttamente con l'elenco dei box?**

- **A.** Perché l'elenco cambia lunghezza da foto a foto, mentre l'uscita di una rete ha una dimensione fissa
- **B.** Perché i box sono numeri interi
- **C.** Perché serve troppa memoria

<details>
<summary>Risposta</summary>

**A.** Per questo si usa una griglia: ogni cella risponde sempre, anche solo per dire "qui non c'è niente".

</details>

**3. Che cosa fa la NMS?**

- **A.** Aumenta la confidenza dei box giusti
- **B.** Sposta i box verso gli oggetti
- **C.** Tra i box che si sovrappongono molto tiene il più sicuro

<details>
<summary>Risposta</summary>

**C.** Più celle vicine vedono lo stesso oggetto e propongono quasi lo stesso box. La NMS ne lascia uno.

</details>

**4. Il 93% delle celle è sfondo. Che problema crea, e come si rimedia?**

- **A.** Nessuno, più dati è sempre meglio
- **B.** La loss è dominata dalle celle facili; la focal loss le fa pesare pochissimo
- **C.** Il training è più lento; si aggiungono layer

<details>
<summary>Risposta</summary>

**B.** Alla rete converrebbe dire sempre "niente". La focal loss toglie peso a quello che ha già capito.

</details>

**5. Abbassi la soglia di confidenza da 0,4 a 0,05. Che cosa ti aspetti?**

- **A.** Qualche oggetto trovato in più e molti più falsi allarmi
- **B.** Meno box
- **C.** Box più precisi

<details>
<summary>Risposta</summary>

**A.** Nella lezione si passa da 638 a 643 oggetti trovati, ma i falsi allarmi salgono da 22 a 313.

</details>

## Per approfondire

- [You Only Look Once](https://arxiv.org/abs/1506.02640)
- [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872)
- [RT-DETRv2 in Hugging Face Transformers](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)

---

[← 22. I dati per la computer vision: raccogliere, etichettare, controllare](../22-vision-data/README.it.md) &nbsp;·&nbsp; [24. Misurare un detector: AP, mAP e quello che nascondono →](../24-detection-metrics/README.it.md)
