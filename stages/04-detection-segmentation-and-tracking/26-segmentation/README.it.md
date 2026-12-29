[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Segmentazione: una risposta per ogni pixel

Un box intorno a una crepa non dice quanto è lunga. Costruisci una U-Net che la segue pixel per pixel, la misuri con il Dice e trasformi la maschera in lunghezze, aree e conteggi.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-segmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation)

## A cosa serve

Un drone fotografa un ponte e il detector trova una crepa: ecco il box. Bene. Ma chi fa la manutenzione chiede: quanto è lunga? Quanto è larga? È cresciuta rispetto a sei mesi fa?

Il box non sa rispondere. Una crepa sottile in diagonale riempie forse il 3% del suo rettangolo. Serve sapere **quali pixel** sono crepa e quali no.

La **segmentazione** fa questo: dà una risposta a ogni pixel. Serve ogni volta che bisogna misurare un'area, seguire un contorno o ritagliare un oggetto: il volume di un tumore, la superficie di un campo coltivato, lo sfondo sfocato in una videochiamata, la strada libera davanti a un'auto.

In questa lezione costruisci una **U-Net**, la rete più usata per questo lavoro. La addestri su crepe sottili in mezzo al disturbo e alla fine ottieni quello che interessa davvero: una lunghezza, con un errore tipico del 2,6%.

## Come funziona

### Tre tipi di risposta

![La stessa foto, tre tipi di risposta](figures/kinds.it.svg)

*Tre cellule e un granello di polvere. Guarda le due cellule che si toccano.*

- **Semantica**: ogni pixel riceve una classe. Le due cellule attaccate diventano un'unica macchia blu.
- **Instance**: ogni oggetto ha la sua maschera, quindi si possono contare.
- **Panottica**: tutte e due le cose, su tutta la foto.

Per misurare la superficie di un prato basta la prima. Per contare le mucche serve la seconda.

### Misurare una maschera

L'accuracy, cioè la percentuale di pixel giusti, qui inganna.

![Per l'accuracy le due risposte sono uguali. Per il Dice no](figures/trap.it.svg)

*In verde i pixel giusti, in rosso quelli sbagliati o persi.*

Una risposta quasi buona e una che non ha visto niente prendono lo stesso 84%, perché lo sfondo domina. Servono misure che guardino solo la sovrapposizione:

$$\text{Dice} = \frac{2 \times \text{pixel in comune}}{\text{pixel veri} + \text{pixel dati}} \qquad \text{IoU} = \frac{\text{pixel in comune}}{\text{pixel coperti in tutto}}$$

![Due modi di misurare la stessa sovrapposizione](figures/dice.it.svg)

*Se una maschera migliora, migliorano entrambe. Il Dice è sempre un po' più alto.*

Il conto per la risposta spostata: la crepa ha 16 pixel, la risposta 16, in comune 8. Il Dice è $2 \times 8 / 32 = 0{,}5$. La IoU è $8 / 24 = 0{,}33$.

### Sapere che cosa e sapere dove

Per capire che una linea è una crepa e non un graffio della lente bisogna guardare intorno, quindi serve un receptive field ampio. Lo si ottiene riducendo l'immagine. Ma se la riduci di quattro volte, una crepa larga 2 pixel sparisce.

La **U-Net** risolve il conflitto con una forma a U:

![U-Net: si scende per capire, si risale per essere precisi](figures/unet.it.svg)

*Le linee tratteggiate sono i ponti tra i due lati.*

1. L'**encoder** scende: la mappa rimpicciolisce e i canali aumentano. In fondo sa che cosa c'è, in modo approssimativo.
2. Il **decoder** risale, ingrandendo la mappa fino alla misura di partenza.
3. Le **skip connection** copiano le mappe dell'encoder, ancora dettagliate, accanto a quelle del decoder della stessa misura. Il decoder sa che cosa cercare e i ponti gli dicono dove passa il bordo.

Sono parenti delle scorciatoie della ResNet, con una differenza: lì si **somma**, qui si **affianca**, cioè si raddoppiano i canali.

### Ingrandire una mappa

Il decoder deve raddoppiare le dimensioni di una mappa, cioè inventare tre pixel nuovi per ognuno che ha. Ci sono due strade:

- **interpolare**, come quando ingrandisci una foto, e poi applicare una convoluzione che sistema il risultato;
- usare una **convoluzione trasposta**, che impara da sola come distribuire ogni valore sui vicini.

La seconda sembra più potente, ma ha un difetto noto: se i filtri si sovrappongono in modo irregolare, nella maschera compare una specie di **scacchiera**. Noi usiamo la prima, che è più semplice e non dà questo problema.

### La loss

Ogni pixel è una piccola classificazione, quindi si parte dalla cross-entropy. Il suo limite è lo stesso dell'accuracy: con pochissimi pixel di crepa, dire "niente" costa poco. Spesso si aggiunge la **Dice loss**, cioè $1 - \text{Dice}$, calcolata sulle probabilità. Guarda la sovrapposizione, e quanto sfondo ci sia non le importa.

## Scriviamo il codice

### Passo 1: Dice e IoU

I tre disegni di prima, con una crepa di 16 pixel in un'immagine 10 × 10.

```python
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def overlap(guess, real):
    """Dice and IoU of two masks made of 0 and 1"""
    both = (guess * real).sum()
    return 2 * both / (guess.sum() + real.sum()), both / torch.maximum(guess, real).sum()

real = torch.zeros(10, 10); real[4:6, 1:9] = 1                   # a crack of 16 pixels
shifted = torch.zeros(10, 10); shifted[5:7, 1:9] = 1             # the right shape, one row lower
nothing = torch.zeros(10, 10)
for name, m in (("shifted by a row", shifted), ("nothing at all", nothing)):
    dice, iou = overlap(m, real)
    print(f"{name:<17} accuracy {(m == real).float().mean():.0%} | Dice {dice:.2f} | IoU {iou:.2f}")
```
```text
shifted by a row  accuracy 84% | Dice 0.50 | IoU 0.33
nothing at all    accuracy 84% | Dice 0.00 | IoU 0.00
```

### Passo 2: muri con crepe

Ogni crepa è una linea spessa 2 pixel che cammina da sinistra a destra salendo e scendendo a caso, quasi sommersa dal disturbo. La maschera segna esattamente i suoi pixel.

```python
SIZE = 64
def photos(n):
    """Noisy walls with a thin, wandering crack, and the mask that marks it"""
    x, mask = torch.randn(n, 1, SIZE, SIZE) * 0.5, torch.zeros(n, 1, SIZE, SIZE)
    for i in range(n):
        row = torch.randint(8, SIZE - 8, ()).item()
        for c in range(torch.randint(0, 20, ()).item(), torch.randint(40, SIZE, ()).item()):
            mask[i, 0, row:row + 2, c] = 1                       # two pixels thick
            row = min(max(row + torch.randint(-1, 2, ()).item(), 0), SIZE - 2)
    return x + 1.1 * mask, mask

X, M = photos(400)
Xt, Mt = photos(100)
print(f"cracks cover {M.mean():.1%} of the pixels")
print(f"answering 'no crack' everywhere: accuracy {1 - Mt.mean():.1%}, Dice 0")
```
```text
cracks cover 2.1% of the pixels
answering 'no crack' everywhere: accuracy 98.0%, Dice 0
```

### Passo 3: la U-Net

Leggi `forward` seguendo il disegno. `a` e `b` sono le mappe della discesa, `h` il fondo. Poi `grow` raddoppia le dimensioni, un layer 1 × 1 riduce i canali, e `join` affianca la mappa che arriva dal ponte. Con `bridges=False` i ponti spariscono, così potremo misurare quanto valgono.

```python
def two(a, b):
    layer = lambda i, o: [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*layer(a, b), *layer(b, b))

class UNet(nn.Module):
    def __init__(self, c=12, bridges=True):
        super().__init__()
        self.bridges, k = bridges, 2 if bridges else 1
        self.down1, self.down2, self.bottom = two(1, c), two(c, 2 * c), two(2 * c, 4 * c)
        self.less2, self.less1 = nn.Conv2d(4 * c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)
        self.up2, self.up1 = two(k * 2 * c, 2 * c), two(k * c, c)
        self.last = nn.Conv2d(c, 1, 1)                           # one number per pixel

    def forward(self, x, show=False):
        a = self.down1(x)                                        # full size, fine details
        b = self.down2(F.max_pool2d(a, 2))                       # half
        h = self.bottom(F.max_pool2d(b, 2))                      # a quarter: sees far
        if show: print("going down:", *(tuple(t.shape[1:]) for t in (a, b, h)))
        grow = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear")
        join = lambda t, old: torch.cat([t, old], 1) if self.bridges else t
        h = self.up2(join(self.less2(grow(h)), b))
        h = self.up1(join(self.less1(grow(h)), a))
        if show: print("coming up: ", tuple(h.shape[1:]))
        return self.last(h)

print("answer:    ", tuple(UNet()(X[:1], show=True).shape[1:]))
```
```text
going down: (12, 64, 64) (24, 32, 32) (48, 16, 16)
coming up:  (12, 64, 64)
answer:     (1, 64, 64)
```

Entra una foto 64 × 64, esce un numero per ogni pixel.

### Passo 4: i ponti servono?

Tre training identici: senza ponti, con i ponti, e con i ponti ma senza Dice loss.

```python
def dice_loss(out, mask):
    p, axes = out.sigmoid(), (1, 2, 3)
    return 1 - ((2 * (p * mask).sum(axes) + 1) / (p.sum(axes) + mask.sum(axes) + 1)).mean()

def train(bridges=True, dice=True, epochs=5):
    torch.manual_seed(1)
    net = UNet(bridges=bridges)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(16):
            out = net(X[i])
            loss = F.binary_cross_entropy_with_logits(out, M[i])
            if dice: loss = loss + dice_loss(out, M[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def masks(net, x=Xt): return (net(x) > 0).float()                # above 50% it is crack

nets = {"without bridges": train(bridges=False), "with bridges": train(),
        "no Dice loss": train(dice=False)}
for name, net in nets.items():
    dice, iou = overlap(masks(net), Mt)
    print(f"{name:<16} Dice {dice:.3f} | IoU {iou:.3f}")
```
```text
without bridges  Dice 0.765 | IoU 0.620
with bridges     Dice 0.927 | IoU 0.865
no Dice loss     Dice 0.939 | IoU 0.885
```

![I ponti restituiscono i bordi sottili](figures/results.it.svg)

*Senza ponti la crepa c'è, ma è gonfia e approssimativa.*

I ponti portano il Dice da 0,77 a 0,93. E la Dice loss? **Qui non ha aiutato**: senza, il risultato è persino un filo migliore. È una lezione utile: un consiglio che trovi ovunque può non valere per i tuoi dati, e per saperlo bastano due training.

### Passo 5: quando la Dice loss serve

Allora perché esiste? Guardiamo quanto costa ogni risposta sbagliata.

```python
nothing = torch.full_like(Mt, -4.0)                              # "crack: 2%" for every pixel
half = torch.where(Mt * (torch.arange(SIZE) < 32) > 0, 4.0, -4.0)   # sure, but only on the left
for name, out in (("nothing anywhere", nothing), ("half of the crack", half)):
    ce = F.binary_cross_entropy_with_logits(out, Mt)
    print(f"{name:<18} cross-entropy {ce:.2f} | Dice loss {dice_loss(out, Mt):.2f}")
```
```text
nothing anywhere   cross-entropy 0.10 | Dice loss 0.97
half of the crack  cross-entropy 0.06 | Dice loss 0.55
```

Per la cross-entropy non trovare niente costa 0,10, un errore da poco. Per la Dice loss costa 0,97, quasi il massimo. Con crepe al 2% la rete se la cava comunque. Con una lesione che occupa lo 0,1% di una radiografia rischia di fermarsi alla risposta comoda, e lì il secondo termine fa la differenza.

### Passo 6: dalla maschera alla misura

A chi ripara il ponte il Dice non interessa. Vuole la lunghezza.

```python
found = masks(nets["with bridges"])
length = lambda m: m.amax(2).sum(-1)[:, 0]                       # columns touched by the crack
off = (length(found) - length(Mt)).abs() / length(Mt)
print(f"length: on average {length(Mt).mean():.0f} pixels, typical error {off.median():.1%}")
```
```text
length: on average 42 pixels, typical error 2.6%
```

Se sai quanti millimetri vale un pixel, la moltiplicazione finale è facile. Come si ottiene quel numero l'hai visto nella lezione sulla geometria della camera.

### Passo 7: contare oggetti che si toccano

`ndimage.label` raggruppa i pixel collegati tra loro. Con due cellule attaccate sbaglia il conto.

```python
yy, xx = np.mgrid[:60, :90]
cells = [(22, 20, 13), (22, 42, 13), (40, 72, 11)]               # row, column, radius
together = np.any([(yy - r) ** 2 + (xx - c) ** 2 < q ** 2 for r, c, q in cells], 0)
print("groups of connected pixels:", ndimage.label(together)[1])

depth = ndimage.distance_transform_edt(together)                 # distance from the nearest edge
cores, n = ndimage.label(depth > 0.7 * depth.max())
print("cores far from the edge:   ", n)
nearest = ndimage.distance_transform_edt(cores == 0, return_indices=True)[1]
separate = cores[tuple(nearest)] * together                      # each pixel to its nearest core
print("pixels per cell:", np.bincount(separate.ravel())[1:].tolist())
```
```text
groups of connected pixels: 2
cores far from the edge:    3
pixels per cell: [508, 495, 373]
```

![Due cellule che si toccano sembrano una: i nuclei le distinguono](figures/touching.it.svg)

*Il ponticello tra le due cellule è vicino al bordo, i centri no.*

Il trucco: per ogni pixel calcola quanto è lontano dal bordo. I punti più interni formano un **nucleo** per ogni cellula. Contati i nuclei, ogni pixel va a quello più vicino. È la versione semplice di un algoritmo classico, il *watershed*, e funziona bene con oggetti tondeggianti.

Per eseguirlo: `python learn.py run 26`.

## In produzione

### Quale strumento per quale lavoro

| Situazione | Da dove partire |
|---|---|
| Crepe, macchie, terreni, vegetazione | U-Net con encoder già addestrato, per esempio con `segmentation_models_pytorch` |
| Radiografie, TAC, microscopia | **nnU-Net**: si configura da sola in base ai dati, ed è un riferimento difficile da battere |
| Oggetti da contare o ritagliare | Un detector che dà anche le maschere: Mask R-CNN, YOLO e RF-DETR nelle versioni *seg* |
| Oggetti qualsiasi, senza training | **SAM** |

### SAM: ritagliare tutto

**Segment Anything** è una famiglia di modelli di Meta. Gli dai un clic o un box e restituisce la maschera dell'oggetto, anche se non ha mai visto quella categoria. La versione 3 accetta anche una breve descrizione: scrivi "casco giallo" e segmenta tutti i caschi gialli, nelle foto e nei video.

```python
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

processor = Sam3Processor(build_sam3_image_model())       # needs a GPU and access to the weights
state = processor.set_image(Image.open("site.jpg"))
found = processor.set_text_prompt(state=state, prompt="yellow helmet")
print(len(found["masks"]), found["scores"])
```

Per scaricare i pesi bisogna chiedere l'accesso e accettare la licenza: leggila prima di usarlo in un prodotto.

È grande e lento. Il suo uso migliore spesso è **preparare le annotazioni**: SAM fa la bozza, una persona corregge, e con quelle maschere addestri una piccola U-Net che gira sul dispositivo.

### Ripulire la maschera

La risposta grezza ha quasi sempre qualche granello: tre pixel di "crepa" in mezzo al muro, un buco dentro una cellula. Poche regole dopo il modello valgono quanto molte epoche di training:

- **togliere i gruppi troppo piccoli**: conta i pixel di ogni gruppo con `ndimage.label` e scarta quelli sotto una misura che non può essere reale;
- **riempire i buchi** negli oggetti che per natura non ne hanno, con `ndimage.binary_fill_holes`;
- **unire i pezzi vicini**, per esempio una crepa interrotta da un pixel, allargando la maschera di un pixel e poi restringendola (*chiusura*);
- **trasformare la maschera in un contorno**, se il risultato va in una mappa o in un disegno tecnico.

Fai una regola alla volta e misura prima e dopo. Una soglia sulla grandezza toglie i granelli, ma anche le crepe appena nate, che forse sono quelle più importanti.

### Partire da un encoder già addestrato

Come nel transfer learning, metà della U-Net può arrivare già pronta: al posto dell'encoder si mette una ResNet addestrata su milioni di foto. Il decoder resta da addestrare, ma è piccolo. Con poche centinaia di maschere di solito si guadagnano parecchi punti rispetto a partire da zero, e il training è più corto. Ricorda di normalizzare le foto come si aspetta quell'encoder.

### Immagini enormi

Una foto dal satellite di 20.000 pixel di lato non entra nella GPU. Si divide in tessere, si analizza una alla volta e si ricompone. Vicino ai bordi di una tessera la rete vede solo metà del contesto e sbaglia di più, quindi le tessere si fanno **sovrapposte** e nelle zone in comune si fa una media che pesa di più il centro. È l'esercizio della repo.

### Quanto è il massimo?

Fai segnare lo stesso bordo a due persone esperte: non saranno mai d'accordo al pixel. Se il loro Dice reciproco è 0,88, quello è più o meno il tetto. Prima di inseguire decimali, misuralo.

Con oggetti sottili succede in modo estremo: su una crepa larga 2 pixel, sbagliare di un pixel dimezza il Dice, e la lunghezza misurata non cambia di niente. Riporta sempre **anche la grandezza che serve**: lunghezza, area, conteggio.

## Errori tipici

- **Maschere ridimensionate con la media.** Tra la classe 0 e la classe 2 compare una classe 1 mai esistita. Per le maschere si usa sempre l'interpolazione *nearest*.
- **Specchiare la foto e non la maschera.** Le trasformazioni geometriche vanno applicate a entrambe, identiche.
- **Dice calcolato foto per foto o tutto insieme.** Sono due numeri diversi, e con foto vuote cambiano molto. Decidi prima, e scrivi quale usi.
- **Maschere salvate in JPEG.** La compressione inventa valori intermedi lungo i bordi. Usa PNG.
- **Dimensioni non divisibili.** Con due riduzioni a metà il lato deve essere multiplo di 4, altrimenti le mappe dei ponti non combaciano.
- **Soglia lasciata a 0,5.** È un punto di partenza. Provane alcune sulla validazione, soprattutto con oggetti piccoli.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Segmentazione semantica | Una classe per ogni pixel |
| Segmentazione instance | Una maschera separata per ogni oggetto |
| Segmentazione panottica | Le due cose insieme |
| Maschera | L'immagine che dice quali pixel appartengono a che cosa |
| Dice | Due volte i pixel in comune, diviso la somma dei pixel delle due maschere |
| Encoder | La parte che riduce l'immagine e capisce che cosa c'è |
| Decoder | La parte che torna alla misura originale |
| Skip connection | Un ponte che porta i dettagli dall'encoder al decoder |
| Dice loss | Una loss che guarda solo la sovrapposizione |
| SAM | Una famiglia di modelli che ritaglia oggetti qualsiasi |

## Esercizio: Segmentare un'immagine troppo grande

Una foto dal satellite può avere centinaia di milioni di pixel, e non entra nella memoria della GPU. Si taglia in riquadri (*tile*) che si sovrappongono un po', si elaborano uno alla volta e si ricompone il risultato senza che si vedano le giunture.

- **`starts`** dice da quale pixel parte ogni riquadro lungo un lato. L'ultimo va spostato indietro, in modo da finire esattamente sul bordo. *Suggerimento: i riquadri avanzano di `tile - overlap`; usa `range` e aggiungi a mano l'ultimo.*
- **`predict_tiled`** ricompone la mappa. Dove due riquadri si sovrappongono fai una media pesata: il centro di un riquadro conta più del bordo, perché lì la rete vede meno contesto. *Suggerimento: tieni due matrici, la somma delle predizioni moltiplicate per i pesi e la somma dei pesi. Alla fine dividi.*
- **`mean_dice`** calcola il Dice medio. Se in una foto non c'è niente da trovare e il modello non trova niente, il voto è 1. *Suggerimento: è l'unico caso in cui il denominatore è zero.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 26
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Una maschera vera ha 100 pixel, la risposta 80, in comune 60. Quanto valgono Dice e IoU? *Suggerimento: i pixel coperti in tutto sono 100 + 80 − 60.*
2. **Uno strato in più.** Aggiungi un terzo livello alla U-Net. Migliora? Che cosa succede se la foto è 60 × 60? *Suggerimento: serve un'altra coppia `down` e `up`, e il lato deve essere multiplo di 8.*
3. **Crepe più rare.** In `photos` lascia senza crepa metà delle immagini e riprova con e senza Dice loss. *Suggerimento: con maschere vuote guarda anche quanti pixel inventa.*
4. **Cellule difficili.** Nel passo 7 avvicina due centri finché i nuclei si uniscono. A che distanza succede? *Suggerimento: prova anche a cambiare il valore 0,7.*

**Hai finito quando** su un dataset pubblico di crepe o di cellule hai addestrato una U-Net con encoder già pronto e riporti, oltre al Dice, l'errore percentuale su lunghezza o conteggio, misurato su immagini di un'altra fonte.

## Mettiti alla prova

**1. Le crepe occupano il 2% dei pixel. Un modello risponde sempre "nessuna crepa". Che accuracy ha?**

- **A.** 98%
- **B.** 50%
- **C.** 2%

<details>
<summary>Risposta</summary>

**A.** Ha ragione su tutto lo sfondo, che è il 98%. Il Dice invece è 0, perché non ha trovato neanche un pixel di crepa.

</details>

**2. A che cosa servono le skip connection in una U-Net?**

- **A.** A rendere il training più veloce
- **B.** A riportare nel decoder i dettagli fini persi nelle riduzioni
- **C.** A ridurre i parametri

<details>
<summary>Risposta</summary>

**B.** In fondo alla U la mappa è piccola e sa che cosa c'è, ma non esattamente dove. I dettagli arrivano dai ponti.

</details>

**3. Devi contare cellule che si toccano. Che cosa ti serve?**

- **A.** Una maschera semantica
- **B.** Un classificatore
- **C.** Una segmentazione instance, o un passaggio che separi le cellule

<details>
<summary>Risposta</summary>

**C.** La maschera semantica dice "cellula" per tutti i pixel: due cellule attaccate diventano una macchia sola.

</details>

**4. Ridimensioni una maschera con classi 0, 1 e 2. Quale interpolazione usi?**

- **A.** Bilinear
- **B.** Nearest
- **C.** È indifferente

<details>
<summary>Risposta</summary>

**B.** La bilinear farebbe la media: tra 0 e 2 comparirebbe un 1, cioè una classe che lì non c'è.

</details>

**5. Due annotatori esperti hanno tra loro un Dice di 0,88. Il tuo modello arriva a 0,87. Che cosa ne pensi?**

- **A.** È vicino al massimo misurabile con questi dati
- **B.** Serve un modello più grande
- **C.** Le maschere sono da buttare

<details>
<summary>Risposta</summary>

**A.** Se neanche le persone sono più d'accordo di così, un Dice più alto vorrebbe dire solo imitare le abitudini di una di loro.

</details>

## Per approfondire

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [SAM 3: Segment Anything with Concepts](https://github.com/facebookresearch/sam3)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)

---

[← 25. Misurare un detector: AP, mAP e quello che nascondono](../25-detection-metrics/README.it.md) &nbsp;·&nbsp; [27. Tracking: seguire gli oggetti in un video →](../27-tracking/README.it.md)
