[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Data augmentation: insegnare che cosa non conta

Hai foto scattate a mezzogiorno e in produzione arrivano di sera, storte e tagliate. Modifica le foto che hai per preparare il modello, senza cambiare per sbaglio la risposta giusta.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/18-image-augmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-augmentation)

## A cosa serve

Un'azienda ti dà 400 foto di cartelli stradali, scattate da un tecnico molto ordinato: mezzogiorno, cartello dritto e al centro. Addestri il modello, fa il 100% sul test. Lo monti su un furgone.

![Le foto del training e quelle che arrivano dopo](figures/worlds.it.svg)

*Il furgone passa anche di sera, prende le buche e non mette il cartello al centro.*

Sul furgone le cose vanno così: di sera 62% di risposte giuste, con le foto storte 83%, con il cartello fuori centro 33%. Poco più che a caso tra quattro cartelli.

Raccogliere foto in ogni condizione sarebbe la soluzione migliore, ma costa mesi. C'è una strada più veloce: **prendere le foto che hai e modificarle**. Una foto scurita sembra una foto di sera. Una ruotata sembra presa da un furgone storto. L'etichetta la conosci già, perché il cartello è sempre quello.

Si chiama **data augmentation**, e in questa lezione vedrai che per ognuna di quelle tre condizioni c'è una modifica che la porta al 100%. Usata male, però, fa danni: basta una scelta sbagliata, e il modello comincia a confondere "dare precedenza" con "pericolo".

## Come funziona

### Un modello impara anche le coincidenze

Il modello non sa che cosa è importante. Cerca qualsiasi regolarità che lo aiuti a rispondere, e nelle foto del tecnico ce n'erano tre che non c'entrano niente: la luce forte, il cartello dritto, la posizione al centro. Nessuno gli ha detto che sono un caso.

La data augmentation glielo dice con gli esempi. Se vede lo stesso cartello chiaro e scuro, dritto e storto, e la risposta non cambia mai, l'unico modo per rispondere sempre giusto è **ignorare** luce e rotazione. Si dice che diventa **invariante** a quelle modifiche.

![Da una foto, quante ne vuoi](figures/variants.it.svg)

*Le modifiche sono estratte a caso ogni volta, durante il training. Non si salva niente su disco.*

In pratica a ogni epoca il modello vede versioni nuove. Con 40 epoche, 400 foto diventano 16.000 immagini tutte diverse. Attenzione però: sono 16.000 variazioni degli **stessi 400 cartelli**. Un tipo di cartello che non hai mai fotografato non comparirà.

### Due famiglie di modifiche

**Fotometriche.** Cambiano i valori dei pixel, non la posizione: luminosità, contrasto, colore, sfocatura, disturbo, compressione. La più semplice è

$$\text{nuovo} = a \cdot \text{vecchio} + b$$

dove $a$ cambia il contrasto e $b$ la luminosità.

**Geometriche.** Spostano i pixel: specchiare, ruotare, tagliare, ingrandire, cambiare prospettiva. Per una rotazione di un angolo $\alpha$, il pixel nuovo $(x', y')$ prende il valore da:

$$\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} \begin{bmatrix} x' \\ y' \end{bmatrix}$$

È la domanda "da dove vieni?" che hai già usato per vedere la strada dall'alto.

La differenza diventa importante quando le annotazioni hanno una posizione. Se cerchi oggetti, ogni foto ha i suoi **bounding box**, i rettangoli intorno agli oggetti. Scurire la foto non li tocca. Specchiarla sì.

![Se si sposta la foto, devono spostarsi anche i suoi box](figures/boxes.it.svg)

*L'errore al centro non dà nessun messaggio: il training va avanti e insegna una cosa sbagliata. Foto di danielbuechele, CC BY 2.0.*

Per specchiare un box in una foto larga $w$:

$$x_1' = w - x_2 \qquad x_2' = w - x_1$$

Nota lo scambio: il lato che era a destra adesso è a sinistra.

### La domanda da farsi ogni volta

Prima di aggiungere una modifica chiediti due cose:

1. **Chi guarda la foto modificata darebbe ancora la stessa risposta?**
2. **Una foto così potrebbe arrivare davvero?**

![La prima modifica conserva il significato, la seconda ne fa un altro cartello](figures/mirror.it.svg)

*Il cartello di precedenza capovolto è quello di pericolo.*

Le risposte dipendono dal problema, non dalla foto:

| Modifica | Va bene per | È un errore per |
|---|---|---|
| Specchio orizzontale | Animali, frutta, auto | Testi, frecce, destra e sinistra nel corpo umano |
| Capovolgere | Foto dal satellite, cellule al microscopio | Quasi tutte le foto a terra |
| Cambiare tinta | Riconoscere un'auto | Capire se un pomodoro è maturo |
| Ritaglio | Oggetti grandi | Un difetto piccolo che potrebbe finire fuori |

### Mescolare più foto

Ci sono tecniche che combinano esempi diversi, e a prima vista sembrano assurde.

![Tre modi di combinare più foto](figures/mixes.it.svg)

*In mixup e CutMix anche l'etichetta diventa una miscela.*

- **mixup** fonde due foto in trasparenza. Con una quota $\lambda$ della prima, l'etichetta è $\lambda$ "divieto" e $1 - \lambda$ "priorità".
- **CutMix** incolla un rettangolo di una sull'altra. La quota è l'area incollata.
- **Mosaic** ne affianca quattro, con tutti i loro box. È molto usata nell'object detection, perché mostra oggetti più piccoli e in contesti diversi.

Le foto non sono realistiche, quindi violano la seconda domanda. Eppure funzionano, perché obbligano il modello a essere meno sicuro di sé e a non decidere in base a un solo dettaglio. Vanno provate, non date per buone.

## Scriviamo il codice

### Passo 1: due mondi

`sign` disegna un cartello, con tre manopole: luce, inclinazione, spostamento. Il training usa solo luce forte, cartello dritto e centrato. Poi prepariamo **un test per ogni condizione**, invece di uno solo.

```python
import math, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
NAMES = ["yield", "danger", "no entry", "priority"]
RED, WHITE, YELLOW = torch.tensor([[0.8, 0.1, 0.1], [0.9, 0.9, 0.9], [0.9, 0.75, 0.1]])

def sign(kind, light=1.0, angle=0.0, shift=0.0):
    """One road sign: `light` is how bright it is, `angle` how tilted, `shift` how far off centre"""
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    r = 7.5 + 1.5 * torch.rand(())
    cy, cx = SIZE / 2 - 0.5 + shift * (2 * torch.rand(2) - 1)
    a = math.radians(angle)
    dy, dx = (yy - cy) / r, (xx - cx) / r
    y, x = math.cos(a) * dy - math.sin(a) * dx, math.sin(a) * dy + math.cos(a) * dx
    v = -y if kind == 0 else y                                   # "yield" is "danger" upside down
    if kind < 2:
        shape, inner = (v < 0.8) & (v > 2.2 * x.abs() - 1), (v < 0.55) & (v > 2.2 * x.abs() - 0.5)
    elif kind == 2:
        shape, inner = x ** 2 + y ** 2 < 0.9, (y.abs() < 0.2) & (x.abs() < 0.65)
    else:
        shape, inner = x.abs() + y.abs() < 1, x.abs() + y.abs() < 0.6
    img = (0.2 + 0.6 * torch.rand(3))[:, None, None] * torch.ones(3, SIZE, SIZE)
    img = torch.where(shape, (WHITE if kind == 3 else RED)[:, None, None], img)
    img = torch.where(inner, (YELLOW if kind == 3 else WHITE)[:, None, None], img)
    return (img * light + 0.05 * torch.randn(3, SIZE, SIZE)).clamp(0, 1)

def album(n, **how):
    y = torch.randint(0, 4, (n,))
    return torch.stack([sign(k, **{name: f() for name, f in how.items()}) for k in y.tolist()]), y

def between(a, b):
    return lambda: (a + (b - a) * torch.rand(())).item()

X, y = album(400, light=between(0.9, 1.1))                       # noon, straight, centred
tests = {"as in training": album(400, light=between(0.9, 1.1)),
         "evening": album(400, light=between(0.06, 0.2)),
         "tilted": album(400, angle=lambda: 38 * (1 if torch.rand(()) > 0.5 else -1)),
         "off centre": album(400, shift=lambda: 5.0)}
print("training", tuple(X.shape), "| tests:", ", ".join(tests))
```
```text
training (400, 3, 24, 24) | tests: as in training, evening, tilted, off centre
```

### Passo 2: il punto di partenza

Una piccola rete convoluzionale. `train` riceve una funzione, `change`, che modifica ogni batch al volo. Per ora non fa niente.

```python
def network():
    return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                         nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                         nn.Flatten(), nn.Linear(64 * 9, 4))

def train(change=lambda x: x, epochs=40, seed=0):
    """`change` is applied to every batch: the network never sees the same photo twice"""
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(50):
            loss = F.cross_entropy(net(change(X[i])), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def report(net):
    return [(net(a).argmax(1) == b).float().mean().item() for a, b in tests.values()]

print("                " + "  ".join(f"{name:>14}" for name in tests))
print("no augmentation " + "  ".join(f"{v:14.0%}" for v in report(train())))
```
```text
                as in training         evening          tilted      off centre
no augmentation           100%             62%             83%             33%
```

La prima colonna è quella che avresti messo nella presentazione. Le altre tre sono quelle che contano.

Il 33% del cartello fuori centro forse ti sorprende: non dovevano essere le reti convoluzionali a reggere gli spostamenti? Sì, ma questa finisce con `Flatten` invece del pooling globale. Come hai visto nella lezione sulle convoluzioni, così il layer finale impara ogni posizione a parte.

### Passo 3: le modifiche

`light` moltiplica e somma due numeri estratti a caso, **diversi per ogni foto** del batch. `move` costruisce per ognuna una piccola matrice con rotazione e spostamento. `grid_sample` va a prendere i valori, con l'interpolazione tra i quattro pixel vicini che conosci già.

```python
def light(x):
    """Each photo gets its own brightness and contrast"""
    n = len(x)
    gain = torch.empty(n, 1, 1, 1).uniform_(0.08, 1.2)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.05, 0.1)
    return (x * gain + bias + 0.03 * torch.randn_like(x)).clamp(0, 1)

def move(x, degrees=0.0, pixels=0.0):
    """Rotate and shift. For each new pixel: where do you come from?"""
    n = len(x)
    a = torch.empty(n).uniform_(-degrees, degrees) * math.pi / 180
    t = torch.empty(n, 2).uniform_(-pixels, pixels) * 2 / SIZE   # the side goes from -1 to 1
    matrix = torch.stack([torch.stack([a.cos(), -a.sin(), t[:, 0]], 1),
                          torch.stack([a.sin(), a.cos(), t[:, 1]], 1)], 1)
    where = F.affine_grid(matrix, x.shape, align_corners=False)
    return F.grid_sample(x, where, padding_mode="border", align_corners=False)

turn = lambda x: move(x, degrees=45)
shift = lambda x: move(x, pixels=5)
print(light(X[:8]).shape, turn(X[:8]).shape, shift(X[:8]).shape)
```
```text
torch.Size([8, 3, 24, 24]) torch.Size([8, 3, 24, 24]) torch.Size([8, 3, 24, 24])
```

### Passo 4: quale modifica aiuta dove

Un training per ogni ricetta, e una riga della tabella ciascuno.

```python
def table(recipes):
    for name, change in recipes.items():
        print(f"{name:<16}" + "  ".join(f"{v:14.0%}" for v in report(train(change))))

everything = lambda x: light(move(x, degrees=45, pixels=5))
table({"light": light, "turn": turn, "shift": shift, "everything": everything})
print("everything, 4x  " + "  ".join(f"{v:14.0%}" for v in report(train(everything, epochs=160))))
```
```text
light                     100%            100%             75%             29%
turn                      100%             73%            100%             34%
shift                     100%             23%             70%            100%
everything                100%             79%             82%             99%
everything, 4x            100%             83%             96%            100%
```

![Risposte giuste per ogni augmentation e ogni tipo di foto](figures/table.it.svg)

*Leggila per colonne: ogni problema ha la sua cura.*

Tre cose da notare:

- **Ogni modifica cura il suo problema.** La luce porta la sera dal 62% al 100%, la rotazione porta le foto storte al 100%, lo spostamento quelle fuori centro.
- **Può peggiorare il resto.** Con il solo spostamento la sera crolla al 23%. Il modello si è concentrato su altro, e nessuno gli ha chiesto di reggere il buio.
- **Tutte insieme servono più tempo.** In 40 epoche il risultato è a metà strada. Con quattro volte tanto migliora ovunque, anche se la sera si ferma all'83%.

L'ultimo punto è la parte onesta della storia: di sera il modello con tutte le modifiche fa peggio di quello con la sola luce. Chiedere di essere robusti a tutto ha un prezzo. Si paga con training più lunghi, reti più grandi, o scegliendo solo le modifiche che servono davvero.

### Passo 5: la modifica sbagliata

Capovolgiamo metà delle foto e proviamo il modello sulle foto facili, quelle di mezzogiorno.

```python
upside_down = lambda x: torch.where(torch.rand(len(x), 1, 1, 1) < 0.5, x.flip(2), x)
net = train(upside_down)
images, labels = tests["as in training"]
with torch.no_grad():
    guess = net(images).argmax(1)
for k, name in enumerate(NAMES):
    print(f"{name:<9} right {(guess[labels == k] == k).float().mean():.0%}")
```
```text
yield     right 36%
danger    right 44%
no entry  right 100%
priority  right 100%
```

I due cartelli tondi o simmetrici stanno benissimo. "Precedenza" e "pericolo" sono finiti sotto il 50%, cioè peggio di una moneta. Il modello non è scarso: gli abbiamo mostrato triangoli identici con due etichette diverse, e lui ha fatto quello che poteva.

Senza guardare i cartelli uno per uno avresti visto solo un'accuracy del 70% circa, e magari avresti cercato la colpa altrove.

### Passo 6: spostare anche i box

Una strada finta con due oggetti chiari. Per controllare i box usiamo un test semplice: quanta parte del rettangolo è davvero coperta dall'oggetto?

```python
def flip(img, boxes):
    """Mirror left and right; boxes are x1, y1, x2, y2"""
    side = img.shape[2]
    x1, y1, x2, y2 = boxes.unbind(1)
    return img.flip(2), torch.stack([side - x2, y1, side - x1, y2], 1)

def crop(img, boxes, top, left, h, w, visible=0.3):
    """Cut a rectangle; drop the objects of which too little is left"""
    area = lambda b: (b[:, 2] - b[:, 0]).clamp(0) * (b[:, 3] - b[:, 1]).clamp(0)
    moved = boxes - torch.tensor([left, top, left, top])
    cut = torch.stack([moved[:, 0].clamp(0, w), moved[:, 1].clamp(0, h),
                       moved[:, 2].clamp(0, w), moved[:, 3].clamp(0, h)], 1)
    return img[:, top:top + h, left:left + w], cut[area(cut) / area(boxes) >= visible]

street = torch.full((3, 100, 160), 0.2)
boxes = torch.tensor([[20, 30, 50, 60], [120, 10, 150, 40]])
for x1, y1, x2, y2 in boxes.tolist():
    street[:, y1:y2, x1:x2] = 0.9

def bright_share(img, boxes):
    """How much of each box is really covered by the object"""
    return [round((img[0, b[1]:b[3], b[0]:b[2]] > 0.5).float().mean().item(), 2)
            for b in boxes.tolist()]

print("flip with its boxes  ", bright_share(*flip(street, boxes)))
print("flip, boxes forgotten", bright_share(street.flip(2), boxes))
img, kept = crop(street, boxes, 0, 0, 100, 125)
print("crop: from", len(boxes), "boxes to", len(kept), "| covered", bright_share(img, kept))
```
```text
flip with its boxes   [1.0, 1.0]
flip, boxes forgotten [0.22, 0.22]
crop: from 2 boxes to 1 | covered [1.0]
```

Con i box aggiornati la copertura è del 100%, dimenticandoli del 22%. Un controllo di tre righe così vale la pena di tenerlo nel progetto.

Il ritaglio ha eliminato il secondo oggetto: ne restava dentro solo un sesto. Tenere un box su una striscia di 5 pixel insegnerebbe che quella striscia è un'auto. La soglia (qui il 30% visibile) è una scelta tua.

### Passo 7: mixup

La quota è estratta da una distribuzione **Beta**, che produce numeri tra 0 e 1. Con forza 0,4 escono quasi sempre valori vicini a 0 o a 1: una foto domina e l'altra si intravede.

```python
def mixup(x, y, strength=0.4):
    """Blend each photo with another one, and their answers in the same proportion"""
    share = torch.distributions.Beta(strength, strength).sample().item()
    other = torch.randperm(len(x))
    target = F.one_hot(y, 4).float()
    return share * x + (1 - share) * x[other], share * target + (1 - share) * target[other]

torch.manual_seed(1)
mixed, target = mixup(X[:4], y[:4])
print("answers", [NAMES[k] for k in y[:4]])
print(target.numpy().round(2))
```
```text
answers ['yield', 'priority', 'danger', 'yield']
[[1.  0.  0.  0. ]
 [0.2 0.  0.  0.8]
 [0.  0.8 0.  0.2]
 [0.8 0.2 0.  0. ]]
```

La seconda riga dice: 80% "priorità" e 20% "precedenza". La cross-entropy accetta anche risposte così, sfumate. La prima foto è stata mescolata con sé stessa: succede, e non fa danni.

Per eseguirlo: `python learn.py run 18`.

## In produzione

### Con le librerie

Non serve riscrivere tutto. **Albumentations** e **`torchvision.transforms.v2`** hanno decine di modifiche pronte e spostano insieme foto, box, maschere e punti:

```python
import albumentations as A

training = A.Compose([
    A.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.OneOf([A.MotionBlur(blur_limit=7), A.GaussianBlur()], p=0.2),
    A.ImageCompression(quality_range=(40, 95), p=0.3),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3))

out = training(image=image, bboxes=boxes, labels=labels)
```

`format` è importante. `pascal_voc` vuol dire `x1, y1, x2, y2` in pixel, altri formati usano centro e lati o valori tra 0 e 1. Se lo sbagli i box finiscono in posti assurdi.

### Un metodo per scegliere

1. **Parti dagli errori.** Raccogli le foto che il modello sbaglia in produzione e raggruppale: buie, mosse, tagliate, lontane.
2. **Prepara un test per ogni gruppo**, fatto di foto vere.
3. **Aggiungi una modifica alla volta**, quella che imita un gruppo, e guarda tutta la tabella.
4. **Guarda 50 foto modificate.** Se fai fatica tu, hai esagerato.
5. **Conferma con foto vere.** Una foto scurita non è una foto di sera: mancano i lampioni, i riflessi, i fari. Se il miglioramento sulle foto vere è piccolo, è ora di raccoglierne.

### Dati sintetici

Quando una situazione è rara o pericolosa, per esempio un bambino che attraversa di notte, si possono generare le immagini: con un motore 3D, incollando oggetti ritagliati su sfondi nuovi, o con un modello generativo. Il vantaggio è che le annotazioni arrivano gratis e perfette. Il limite è la distanza dal mondo vero, che si riduce **mescolando** foto sintetiche e reali. Il test va fatto sempre e solo su foto reali. Ne riparliamo nella lezione sui dati.

### Augmentation nel test

Si può usare anche al momento della risposta: fai vedere al modello la foto normale e quella specchiata, e fai la media. Si chiama **test-time augmentation**, spesso guadagna qualcosa e costa il doppio del tempo. Ha senso per una radiografia, molto meno per un video in diretta.

## Errori tipici

- **La stessa modifica per tutto il batch.** Se estrai un numero solo per 50 foto, ne ottieni molta meno varietà. Estrai un valore per foto.
- **Gli stessi numeri casuali in ogni processo.** Chi carica i dati usa più processi in parallelo, e se partono tutti dallo stesso seed producono le stesse variazioni. Capita soprattutto usando il generatore globale di NumPy.
- **Modificare prima di dividere.** Le versioni della stessa foto finiscono sia nel training sia nel test, e il risultato è troppo bello per essere vero.
- **Modificare anche la validazione.** I numeri cambiano a ogni giro e non sono più confrontabili. Lì solo resize e normalizzazione.
- **Tagliare fuori l'oggetto.** Con un ritaglio troppo piccolo resta solo lo sfondo, ma l'etichetta dice ancora "difetto".
- **Usarla al posto dei dati.** Una classe con 12 foto resta una classe con 12 foto, anche ruotate mille volte. Vai a farne altre 50.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Data augmentation | Modificare gli esempi senza cambiare la risposta giusta |
| Invarianza | La risposta resta uguale quando cambia qualcosa che non conta |
| Modifica fotometrica | Cambia i valori dei pixel, non la posizione |
| Modifica geometrica | Sposta i pixel, e quindi anche box e maschere |
| Bounding box | Il rettangolo intorno a un oggetto |
| mixup | Fonde due foto e le loro etichette |
| CutMix | Incolla un pezzo di una foto su un'altra |
| Mosaic | Affianca quattro foto con tutti i loro box |
| Dati sintetici | Immagini generate, con annotazioni già pronte |
| Test-time augmentation | Fare la media delle risposte su più versioni della stessa foto |

## Esercizio: Ruotare i box e mescolare due foto

Girare una foto è una riga di codice. Girare nel modo giusto anche i suoi box è dove si sbaglia.

- **`rotate90`** ruota foto e box di 90 gradi, una o più volte. *Suggerimento: fai un quarto di giro alla volta e disegna su carta dove finisce l'angolo in alto a sinistra.*
- **`rotate_boxes`** ruota i box di un angolo qualsiasi. *Suggerimento: ruota i quattro angoli, poi prendi il rettangolo dritto che li contiene tutti.*
- **`cutmix`** incolla un pezzo di una foto su un'altra e mescola le etichette. *Suggerimento: se il rettangolo esce dal bordo ne viene incollato meno; per l'etichetta conta l'area incollata davvero.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 18
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** In una foto 640 × 480 un box è `(100, 50, 220, 300)`. Dove va dopo uno specchio orizzontale? E dopo uno verticale? *Suggerimento: nel secondo caso cambiano le y.*
2. **Una rete diversa.** Sostituisci `Flatten` con `AdaptiveMaxPool2d(1)` e rifai la tabella. Serve ancora lo spostamento? *Suggerimento: il layer finale riceve 64 numeri.*
3. **La nebbia.** Scrivi una modifica che schiarisce e appiattisce il contrasto, prepara un test con la nebbia e misura quanto aiuta. *Suggerimento: mescola la foto con il bianco, in quantità casuale.*
4. **Solo ciò che serve.** Trova la ricetta più leggera che porta tutte e quattro le colonne sopra il 95%. *Suggerimento: riduci gli intervalli, non solo il numero di modifiche.*

**Hai finito quando** hai preso un classificatore tuo, hai fotografato un test con foto buie, mosse e storte, e hai una tabella che dice quale modifica aiuta quale condizione e quanto si perde sulle foto normali.

## Mettiti alla prova

**1. Il modello fa il 100% sul test ma il 62% di sera. Che cosa ti dice?**

- **A.** Che il test non conteneva foto di sera, quindi non misurava la produzione
- **B.** Che il modello è troppo piccolo
- **C.** Che la batch norm è sbagliata

<details>
<summary>Risposta</summary>

**A.** Un test simile al training non mostra che cosa succede quando cambiano le condizioni. Servono foto per ogni condizione che ti aspetti.

</details>

**2. Quale di queste modifiche NON va bene per leggere cifre scritte a mano?**

- **A.** Una rotazione di 5 gradi
- **B.** Un leggero cambio di luminosità
- **C.** Capovolgere l'immagine

<details>
<summary>Risposta</summary>

**C.** Un 6 capovolto è un 9. La modifica cambia la risposta, ma l'etichetta resta quella vecchia.

</details>

**3. Ribalti una foto larga 160 pixel in orizzontale. Il box andava da x = 20 a x = 50. Dove va adesso?**

- **A.** Da 20 a 50
- **B.** Da 110 a 140
- **C.** Da 140 a 110

<details>
<summary>Risposta</summary>

**B.** Il nuovo lato sinistro viene dal vecchio lato destro: 160 − 50 = 110. E quello destro da 160 − 20 = 140.

</details>

**4. Applichi molte modifiche insieme e il risultato peggiora un po' dappertutto. Che cosa provi per prima cosa?**

- **A.** Togliere la data augmentation
- **B.** Addestrare più a lungo: il compito è diventato più difficile
- **C.** Aumentare ancora le modifiche

<details>
<summary>Risposta</summary>

**B.** Con foto sempre diverse la rete ha più cose da imparare. Se la loss di training è ancora alta, non ha finito.

</details>

**5. Quando si applica la data augmentation?**

- **A.** Prima di dividere in training e test, così ci sono più foto
- **B.** Anche sul test, per renderlo più difficile
- **C.** Solo sulle foto di training, dopo averle separate dal test

<details>
<summary>Risposta</summary>

**C.** Se modifichi prima di dividere, due versioni della stessa foto finiscono nei due gruppi, e il modello viene interrogato su qualcosa che ha già visto.

</details>

## Per approfondire

- [Albumentations: documentation](https://albumentations.ai/docs/)
- [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

[← 17. ResNet: come addestrare reti molto profonde](../17-resnet/README.it.md) &nbsp;·&nbsp; [19. Transfer learning: partire da una rete che sa già guardare →](../19-transfer-learning/README.it.md)
