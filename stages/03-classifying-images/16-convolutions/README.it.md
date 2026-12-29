[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Reti convoluzionali: riconoscere una cosa ovunque si trovi

Una rete normale impara una cifra in un angolo e non la riconosce più se si sposta di due pixel. Costruisci da zero la convoluzione, che risolve il problema con meno numeri da imparare.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/16-convolutions/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions)

## A cosa serve

Addestri una rete a leggere le cifre scritte a mano. Nelle foto di training la cifra è sempre nell'angolo in alto a sinistra del foglio. La rete arriva al 97,6% di risposte giuste. Poi qualcuno scrive il numero un po' più in là.

![La stessa cifra, in un altro punto del foglio](figures/sheets.it.svg)

*Per te è lo stesso 3. Per la rete è un'immagine mai vista.*

Con uno spostamento di appena due pixel l'accuracy crolla al 16,5%. Poco più che tirare a caso tra dieci cifre. Potresti raccogliere esempi in tutte le posizioni, ma ne servirebbero tantissimi, e lo stesso varrebbe per ogni altro oggetto.

Il problema è nella forma della rete. Le **reti convoluzionali** (CNN, *convolutional neural network*) lo risolvono con un'idea presa dalla lezione sui filtri: far scorrere una piccola finestra su tutta l'immagine. La novità è che i pesi della finestra non li scegli più tu, li impara la rete.

Alla fine della lezione avrai una rete più piccola della prima, che legge la cifra in qualsiasi punto del foglio dopo averla vista solo nell'angolo.

## Come funziona

### Che cosa non va in un layer normale

In un layer **fully connected** ogni neurone è collegato a tutti i pixel, e ogni collegamento ha il suo peso. Due conseguenze:

- **Non esiste la vicinanza.** Se mescolassi i pixel di tutte le immagini nello stesso modo, la rete imparerebbe ugualmente bene. Non sa che due pixel accanto fanno parte dello stesso tratto.
- **Ogni posizione va imparata da capo.** I pesi che riconoscono una curva nell'angolo non servono a niente al centro.

E poi i numeri sono enormi. Una foto a colori 224 × 224 ha 150.528 valori. Collegarli a mille neuroni richiede 150 milioni di pesi, solo per il primo layer.

### Due idee per rimediare

![Ogni neurone guarda solo i vicini, con gli stessi pesi dappertutto](figures/wires.it.svg)

*In basso i pixel di una riga, in alto i neuroni. A destra lo stesso colore vuol dire lo stesso peso.*

1. **Guardare solo i vicini.** Per capire se c'è un bordo bastano pochi pixel intorno.
2. **Usare gli stessi pesi dappertutto.** Un bordo verticale è fatto allo stesso modo in alto a sinistra e in basso a destra. Se impari a riconoscerlo una volta, vale per tutta l'immagine.

È esattamente un filtro che scorre, come il blur o Sobel. Nella computer vision classica i nove numeri del kernel li decide una persona. Qui partono a caso e vengono corretti dal gradiente, come qualsiasi altro peso.

### Tanti canali dentro, tanti fuori

Una foto ha tre canali, quindi anche il kernel deve averne tre: un quadratino di pesi per il rosso, uno per il verde e uno per il blu. Moltiplica tutto e somma: **un kernel produce un numero solo per posizione**, cioè un'immagine in grigio. Si chiama **feature map**, e dice quanto un certo disegno è presente in ogni punto.

![Ogni kernel guarda tutti i canali in ingresso e produce una mappa](figures/volume.it.svg)

*Qui i tre kernel sono scritti a mano, per mostrare l'idea. In una rete li sceglie il training. Foto di danielbuechele, CC BY 2.0.*

Un layer ha molti kernel, per esempio 64, e produce 64 mappe. Il layer dopo le riceve come se fossero un'immagine con 64 canali. Così può combinarle: "bordo verticale qui" più "bordo orizzontale lì" fa un angolo. Strato dopo strato si passa da bordi ad angoli, a pezzi di oggetti, a oggetti interi.

In formula, il valore del kernel numero $o$ nella posizione $(y, x)$ è:

$$\text{out}_o(y, x) = b_o + \sum_{c}\sum_{i, j} W_{o, c}(i, j)\;\text{in}_c(y + i,\; x + j)$$

- $c$ scorre sui canali in ingresso;
- $i, j$ scorrono sul quadratino $k \times k$;
- $b_o$ è il **bias**, un numero per kernel.

Quanti numeri da imparare? $k \cdot k$ per ogni canale in ingresso, per ogni kernel, più i bias:

$$\text{parametri} = k^2 \cdot C_{\text{in}} \cdot C_{\text{out}} + C_{\text{out}}$$

Con kernel 3 × 3, da 3 a 64 canali: $9 \times 3 \times 64 + 64 = 1.792$. E la dimensione della foto non compare: gli stessi 1.792 numeri valgono per un'icona e per un manifesto.

### I bordi e i salti

Se la finestra deve stare tutta dentro l'immagine, sui margini si perde un pixel per lato. Per evitarlo si aggiunge una cornice di zeri, il **padding**. Con kernel 3 e padding 1 il lato resta uguale.

A volte invece *si vuole* ridurre l'immagine, per risparmiare calcoli e guardare più in grande. Un modo è spostare la finestra di due pixel alla volta: è lo **stride**.

![Il kernel si ferma sui punti blu: con stride 2 salta una posizione su due](figures/stride.it.svg)

*Un'immagine di lato 7 e un kernel 3 × 3, senza padding.*

Con lato $n$, kernel $k$, padding $p$ e stride $s$, il lato dell'uscita è:

$$\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

Le parentesi con il piede vogliono dire "arrotonda per difetto". Con $n = 7$, $k = 3$, $p = 0$ e $s = 2$: $4 / 2 + 1 = 3$.

### Pooling: riassumere

L'altro modo di ridurre è il **pooling**. Si divide la mappa in quadratini e di ognuno si tiene un numero solo: il più grande (**max pooling**) o la media. Non ha pesi.

Alla fine di un classificatore si usa la versione estrema, il **global pooling**: di tutta la mappa resta un solo numero. Se la mappa risponde alla domanda "c'è una curva qui?", il suo massimo risponde a "c'è una curva da qualche parte?". È questo passaggio a rendere la risposta indipendente dalla posizione.

### Quanto vede un neurone

Un neurone del primo layer vede 3 × 3 pixel. Uno del secondo guarda 3 × 3 neuroni del primo, che insieme coprono 5 × 5 pixel.

![Quanta immagine vede un solo numero](figures/field.it.svg)

*Ogni layer 3 × 3 aggiunge un pixel per lato.*

Questa zona si chiama **receptive field**. A ogni layer cresce così:

$$\text{nuovo} = \text{vecchio} + (k - 1) \cdot j$$

dove $j$ è il prodotto degli stride incontrati **prima** di quel layer. Dopo uno stride 2, un passo sulla mappa vale due pixel della foto, quindi il campo cresce al doppio della velocità.

Serve a rispondere a una domanda molto pratica: la rete può vedere l'oggetto per intero? Se cerchi camion larghi 200 pixel con un receptive field di 60, dovrà riconoscerli da una ruota.

## Scriviamo il codice

### Passo 1: le cifre su un foglio

Usiamo quasi 1.800 cifre scritte da persone vere, piccole immagini 8 × 8. `place` le appoggia su un foglio nero 20 × 20, nel punto che vogliamo.

```python
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
torch.manual_seed(0); torch.set_num_threads(2)

digits = load_digits()                                       # 1,797 handwritten digits, 8 x 8
small = torch.tensor(digits.images, dtype=torch.float32) / 16
label = torch.tensor(digits.target)
order = torch.randperm(len(small), generator=torch.Generator().manual_seed(0))
train, test = order[:1300], order[1300:]

def place(images, row, col, size=20):
    """Put the 8 x 8 digits on a larger black sheet"""
    sheet = torch.zeros(len(images), 1, size, size)
    sheet[:, 0, row:row + 8, col:col + 8] = images
    return sheet

corner = place(small, 1, 1)                                  # always in the top left corner
print("sheets", tuple(corner.shape), "| training on", len(train), "| test on", len(test))
```
```text
sheets (1797, 1, 20, 20) | training on 1300 | test on 497
```

### Passo 2: la rete che non regge gli spostamenti

Una rete con uno strato nascosto, come quella che hai già costruito. La addestriamo con le cifre nell'angolo e la mettiamo alla prova altrove.

```python
def fit(net, X, y, epochs=30):
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(64):
            loss = F.cross_entropy(net(X[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

dense = nn.Sequential(nn.Flatten(), nn.Linear(400, 64), nn.ReLU(), nn.Linear(64, 10))
fit(dense, corner[train], label[train])
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): {accuracy(dense, X, label[test]):.1%}")
```
```text
digit at ( 1,  1): 97.6%
digit at ( 1,  3): 16.5%
digit at ( 2,  6): 8.2%
digit at (11, 11): 6.6%
```

Nella posizione conosciuta va benissimo, e proprio per questo il difetto è pericoloso: un test fatto con immagini simili a quelle di training non lo mostrerebbe mai.

### Passo 3: la convoluzione da zero

È `filter2d` della lezione sui filtri, con due aggiunte: più canali in ingresso e più kernel. In `einsum`, `c` è il canale in ingresso, `h` e `w` la posizione, `i` e `j` il quadratino, `o` il kernel. Tutto ciò che non compare a destra di `->` viene sommato.

Per essere sicuri confrontiamo il risultato con quello di PyTorch, a parità di pesi.

```python
def conv2d(x, kernels, bias, stride=1, pad=0):
    """x (in, H, W), kernels (out, in, k, k) -> (out, new H, new W)"""
    k = kernels.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]                 # skip positions
    return np.einsum("chwij,ocij->ohw", windows, kernels) + bias[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
mine = conv2d(x.numpy(), W, b, stride=2, pad=1)
print("same as PyTorch:", np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5))
print("kernels", W.shape, "| output", mine.shape)
```
```text
same as PyTorch: True
kernels (8, 3, 3, 3) | output (8, 16, 16)
```

Una curiosità: i matematici direbbero che questa è una *correlazione*, perché nella convoluzione vera il kernel andrebbe prima capovolto. Dato che i pesi vengono imparati, non cambia nulla, e il nome è rimasto.

### Passo 4: dimensioni e costi

Le due formule, in codice.

```python
def side(n, k, stride=1, pad=0):
    return (n + 2 * pad - k) // stride + 1

def parameters(inside, outside, k):
    return k * k * inside * outside + outside

print("side 224, kernel 3, pad 1:", side(224, 3, 1, 1), "| with stride 2:", side(224, 3, 2, 1))
print(f"conv 3 -> 64:  {parameters(3, 64, 3):>14,} numbers to learn")
print(f"dense, same input and output: {224 * 224 * 3 * 224 * 224 * 64:,}")
```
```text
side 224, kernel 3, pad 1: 224 | with stride 2: 112
conv 3 -> 64:           1,792 numbers to learn
dense, same input and output: 483,385,147,392
```

1.792 numeri contro 483 miliardi, per produrre un'uscita della stessa grandezza. Un layer normale così non starebbe nella memoria di nessun computer.

### Passo 5: che cosa fa il pooling

Un segnale con un solo picco, prima e dopo uno spostamento.

```python
line = torch.tensor([[0, 0, 0, 0, 1.0, 0, 0, 0]])[None]      # a signal with one peak
moved = torch.roll(line, 1, -1)
for name, v in (("peak", line), ("peak moved by one", moved)):
    print(f"{name:<18} max pool: {F.max_pool1d(v, 2)[0, 0].int().tolist()}",
          f"| global: {v.max().item():.0f}")
```
```text
peak               max pool: [0, 0, 1, 0] | global: 1
peak moved by one  max pool: [0, 0, 1, 0] | global: 1
```

Il max pooling ha dato la stessa risposta, perché il picco è rimasto nella stessa coppia. Ma non è una garanzia: con un altro passo sarebbe finito in quella dopo. Il massimo globale invece non cambia mai, dovunque sia il picco.

### Passo 6: misurare il receptive field

`receptive_field` usa la formula. `measured` controlla con un trucco: chiede al gradiente quali pixel dell'ingresso influenzano il neurone al centro. Se il gradiente è zero, quel pixel non conta.

```python
def receptive_field(layers):
    """How many input pixels one output number can see; layers = [(kernel, stride), ...]"""
    field, jump = 1, 1
    for k, stride in layers:
        field += (k - 1) * jump                              # each step is worth `jump` pixels
        jump *= stride
    return field

def measured(layers):
    """Same thing, asking the gradient which pixels matter"""
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in layers])
    for p in net.parameters():
        nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img)
    out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()
    return int((img.grad[0, 0].sum(0) > 0).sum())

for name, spec in (("3 layers", [(3, 1)] * 3), ("5 layers", [(3, 1)] * 5),
                   ("5 layers, two with stride 2", [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)])):
    print(f"{name:<28} formula {receptive_field(spec):>2} | measured {measured(spec):>2}")
```
```text
3 layers                     formula  7 | measured  7
5 layers                     formula 11 | measured 11
5 layers, two with stride 2  formula 21 | measured 21
```

A parità di layer, due riduzioni portano il campo da 11 a 21 pixel. È il motivo per cui quasi tutte le reti rimpiccioliscono l'immagine lungo la strada.

### Passo 7: la prova

Tre layer convoluzionali, il massimo globale e un layer finale per scegliere tra le dieci cifre. Addestrata **solo** con le cifre nell'angolo, come la prima.

```python
torch.manual_seed(0)
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.AdaptiveMaxPool2d(1), nn.Flatten(),                   # the strongest answer, wherever it is
    nn.Linear(64, 10))
fit(cnn, corner[train], label[train])
count = lambda net: sum(p.numel() for p in net.parameters())
print(f"numbers to learn: dense {count(dense):,} | convolutional {count(cnn):,}")
for r, c in ((1, 1), (1, 3), (2, 6), (11, 11)):
    X = place(small[test], r, c)
    print(f"digit at ({r:>2}, {c:>2}): dense {accuracy(dense, X, label[test]):6.1%}",
          f"| convolutional {accuracy(cnn, X, label[test]):.1%}")
```
```text
numbers to learn: dense 26,314 | convolutional 23,946
digit at ( 1,  1): dense  97.6% | convolutional 98.8%
digit at ( 1,  3): dense  16.5% | convolutional 98.8%
digit at ( 2,  6): dense   8.2% | convolutional 97.6%
digit at (11, 11): dense   6.6% | convolutional 98.0%
```

![Risposte giuste per ogni posizione della cifra: scuro è 0, acceso è 100%](figures/places.it.svg)

*Ogni quadratino è una posizione della cifra. Quello con il bordo bianco è l'unico visto nel training.*

Con meno pesi della prima rete, legge la cifra dappertutto. Non ha *imparato* che la posizione non conta: ce l'ha scritto nella forma. È un esempio di quello che si chiama **bias induttivo**, cioè una cosa vera sul mondo messa nell'architettura, così non deve essere scoperta dai dati.

### Passo 8: che cosa guardano i filtri

Prendiamo un 7 mai visto e guardiamo le mappe del primo layer.

```python
seven = place(small[test][label[test] == 7][:1], 6, 6)
with torch.no_grad():
    maps = F.relu(cnn[0](seven))[0]                          # what the 16 filters see
print("16 maps of", tuple(maps.shape[1:]))
for i in maps.amax((1, 2)).argsort(descending=True)[:4].tolist():
    r, c = divmod(maps[i].argmax().item(), 20)
    print(f"filter {i:>2} answers most strongly ({maps[i].max():.1f}) at row {r}, column {c}")
print("filter 15 is\n", cnn[0].weight[15, 0].detach().numpy().round(1))
```
```text
16 maps of (20, 20)
filter 15 answers most strongly (2.2) at row 10, column 9
filter  2 answers most strongly (1.9) at row 10, column 9
filter  5 answers most strongly (1.9) at row 9, column 10
filter  8 answers most strongly (1.8) at row 11, column 10
filter 15 is
 [[ 0.1  0.  -0.1]
 [ 0.3  0.5  0.5]
 [ 0.4  0.6  0.2]]
```

![Che cosa vedono quattro dei sedici filtri imparati](figures/maps.it.svg)

*Ogni filtro reagisce a parti diverse della stessa cifra.*

Il filtro 15 ha pesi alti al centro e in basso: risponde ai tratti pieni con sopra del vuoto. Nessuno gliel'ha chiesto, è il gradiente che l'ha trovato utile. Con foto vere e reti più grandi, nel primo layer compaiono spesso filtri molto simili a Sobel, bordi in tutte le direzioni e macchie di colore.

Per eseguirlo: `python learn.py run 16`.

## In produzione

### Come è fatta una CNN in pratica

Lo schema è quasi sempre lo stesso: man mano che si va avanti, l'immagine si rimpicciolisce e i canali aumentano. Si perde un po' di "dove" e si guadagna in "che cosa".

```python
block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
x = torch.randn(1, 3, 224, 224)
for part in net:
    x = part(x)
    print(type(part).__name__, tuple(x.shape))
```

`BatchNorm2d` tiene i numeri di ogni canale in un intervallo comodo durante il training. La vedremo da vicino nella prossima lezione.

### Convoluzioni speciali

| Tipo | Che cosa fa | Quando serve |
|---|---|---|
| **1 × 1** | Combina i canali senza guardare i vicini | Cambiare il numero di canali spendendo poco |
| **Depthwise separable** | Prima un filtro per canale, poi una 1 × 1 | Telefoni e dispositivi piccoli |
| **Dilatata** | Allarga il kernel lasciando spazi vuoti | Vedere più lontano senza ridurre l'immagine |
| **Trasposta** | Ingrandisce la mappa invece di ridurla | Segmentazione e generazione |

Quanto si risparmia con la seconda? Con kernel 3 × 3 e da 128 a 128 canali, una normale ha $9 \times 128 \times 128 = 147.456$ pesi. Quella separabile ne ha $9 \times 128 + 128 \times 128 = 17.536$: oltre otto volte meno.

### Pochi parametri non vuol dire veloce

I pesi sono pochi, ma vengono usati in ogni posizione. Il lavoro si conta in moltiplicazioni:

$$\text{moltiplicazioni} = k^2 \cdot C_{\text{in}} \cdot C_{\text{out}} \cdot H \cdot W$$

dove $H$ e $W$ sono i lati dell'uscita. Il primo layer con 64 canali su una foto 224 × 224 ha 1.728 pesi ma fa 87 milioni di moltiplicazioni. Raddoppiare il lato dell'immagine moltiplica il lavoro per quattro. Per questo la risoluzione è la prima leva da toccare quando un modello è lento.

## Errori tipici

- **Credere che la posizione non conti mai.** Con stride e pooling, spostare la foto di un pixel può cambiare un po' la risposta. Per questo si allena comunque con immagini spostate, come vedrai nella data augmentation.
- **Aspettarsi che riconosca oggetti ruotati o più grandi.** La convoluzione aiuta solo con gli spostamenti. Un 6 capovolto resta un 9.
- **Receptive field troppo piccolo.** La rete impara i dettagli, come la trama del pelo, e non la forma. Fai il conto prima di addestrare.
- **Dimensioni che non tornano.** Con cinque riduzioni a metà il lato deve essere divisibile per 32, altrimenti chi deve ricostruire l'immagine si ritrova con un pixel in più o in meno.
- **Ridurre subito e troppo.** Un oggetto largo 8 pixel, dopo tre riduzioni, è un pixel solo.
- **Appiattire invece di fare pooling.** Se alla fine usi `Flatten` senza pooling globale, il layer finale torna a imparare ogni posizione da capo, e la rete accetta una sola dimensione di immagine.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Fully connected | Un layer in cui ogni neurone è collegato a tutti gli ingressi |
| Convoluzione | Far scorrere un kernel sull'immagine, con pesi imparati |
| Feature map | L'uscita di un kernel: quanto un disegno è presente in ogni punto |
| Condivisione dei pesi | Gli stessi numeri usati in tutte le posizioni |
| Padding | La cornice aggiunta per non perdere i bordi |
| Stride | Di quanti pixel si sposta la finestra ogni volta |
| Pooling | Riassumere una zona con un numero solo |
| Global pooling | Riassumere tutta la mappa con un numero solo |
| Receptive field | La zona dell'immagine che un neurone può vedere |
| Bias induttivo | Una cosa vera sul mondo messa nella forma della rete |
| Depthwise separable | Una convoluzione divisa in due passi, più economica |

## Esercizio: Pooling, ingrandire una mappa e calcolare i costi

Nella lezione hai scritto la convoluzione. Completa la cassetta degli attrezzi: come si riassume una mappa, come si ingrandisce e quanto costa un layer.

- **`max_pool`** tiene il valore più grande di ogni finestra. *Suggerimento: `sliding_window_view` come nella convoluzione, poi salta le posizioni con lo stride.*
- **`conv_transpose`** ingrandisce la mappa: ogni pixel in ingresso lascia sull'uscita un timbro, cioè il kernel moltiplicato per il suo valore. *Suggerimento: parti da una matrice di zeri e somma; dove i timbri si sovrappongono i valori si aggiungono.*
- **`cost`** conta pesi e moltiplicazioni. *Suggerimento: ogni peso viene usato una volta per ogni posizione dell'uscita. Con `separable=True` i layer sono due.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 16
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Immagine 32 × 32 a colori, `Conv2d(3, 16, 5, stride=2, padding=2)`. Quanto è grande l'uscita, e quanti parametri ha il layer? *Suggerimento: controlla con `sum(p.numel() for p in layer.parameters())`.*
2. **Senza il massimo globale.** Nel passo 7 togli `AdaptiveMaxPool2d` e adatta il layer finale. Che cosa succede alle posizioni nuove? *Suggerimento: dopo `Flatten` i valori sono 64 × 20 × 20.*
3. **Con lo stride.** Metti `stride=2` nel secondo layer e rifai la tabella delle posizioni. Le righe pari e dispari danno lo stesso risultato? *Suggerimento: prova tutte le colonne da 0 a 12.*
4. **Cifre più grandi.** Raddoppia la dimensione delle cifre con `repeat_interleave` e provale senza riaddestrare. *Suggerimento: serve un foglio più grande, e la rete lo accetta.*

**Hai finito quando** hai calcolato il receptive field di ogni stadio di una ResNet-18 e sai dire quale è adatto agli oggetti piccoli, medi e grandi di un dataset che hai scelto tu.

## Mettiti alla prova

**1. Perché una rete fully connected non riconosce una cifra spostata di due pixel?**

- **A.** Perché la cifra è diventata più piccola
- **B.** Perché ogni pixel ha i suoi pesi: quelli nella nuova posizione non hanno mai imparato niente
- **C.** Perché il learning rate era sbagliato

<details>
<summary>Risposta</summary>

**B.** Per quella rete l'immagine è un elenco di numeri senza vicinanza. Spostare la cifra la trasforma in un elenco del tutto diverso.

</details>

**2. Un layer `Conv2d(3, 64, 3)` quanti pesi ha per ogni kernel, senza contare il bias?**

- **A.** 9
- **B.** 27
- **C.** 64

<details>
<summary>Risposta</summary>

**B.** Il kernel è 3 × 3 ma guarda tutti e 3 i canali in ingresso: 3 × 3 × 3 = 27. I 64 sono i kernel.

</details>

**3. Immagine di lato 224, kernel 3, padding 1, stride 2. Quanto è lungo il lato dell'uscita?**

- **A.** 224
- **B.** 112
- **C.** 111

<details>
<summary>Risposta</summary>

**B.** (224 + 2 − 3) / 2 = 111,5, arrotondato in basso a 111, più 1: 112.

</details>

**4. Gli oggetti che cerchi sono larghi 200 pixel e il receptive field è 60. Che cosa succede?**

- **A.** Niente, conta solo il numero di canali
- **B.** Il modello è più veloce
- **C.** Nessun neurone vede l'oggetto intero: decide in base a un pezzo

<details>
<summary>Risposta</summary>

**C.** Servono più layer, oppure qualche riduzione di risoluzione che faccia crescere più in fretta la zona vista.

</details>

**5. A che cosa serve il global max pooling alla fine della rete?**

- **A.** Tiene la risposta più forte di ogni mappa e dimentica dov'era
- **B.** Aumenta la risoluzione
- **C.** Toglie il rumore dall'immagine

<details>
<summary>Risposta</summary>

**A.** Per dire "è un 7" non importa dove si trova. Per trovarlo nell'immagine, invece, la posizione serve, e non si fa questo passaggio.

</details>

## Per approfondire

- [CNN Explainer: a network you can click on](https://poloclub.github.io/cnn-explainer/)
- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
- [CS231n: Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/)

---

[← 15. La rete non impara: come trovare il problema](../../02-neural-networks-from-scratch/15-training-debugging/README.it.md) &nbsp;·&nbsp; [17. ResNet: come addestrare reti molto profonde →](../17-resnet/README.it.md)
