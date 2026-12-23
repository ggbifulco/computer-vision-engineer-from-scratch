[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# ResNet: come addestrare reti profonde

Blocchi residui, batch norm e la struttura di una CNN moderna.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet)

## A cosa serve

Fino al 2015, oltre un certo punto, aggiungere layer peggiorava le reti, perfino sui dati di training. La soluzione sta in una riga: `output = x + f(x)`. Oggi quella riga si trova in ogni ResNet, in ogni transformer e in ogni modello di diffusione.

## Come funziona

Con la **residual connection** un blocco deve imparare solo la correzione da applicare. Se non serve nessuna correzione basta che `f(x)` vada a zero, e questo è facile. Durante il backward, inoltre, il gradiente ha una strada libera fino ai primi layer.

Il **backbone** di una CNN segue quasi sempre lo stesso schema: uno stem che riduce la risoluzione e poi quattro stadi. A ogni stadio il lato si dimezza e i canali raddoppiano, quindi si perde un po' di "dove" e si guadagna in "cosa". Alla fine un global average pooling trasforma la feature map in un vettore e un layer lineare lo classifica.

La **batch norm** normalizza ogni canale: durante il training usa il batch corrente, in valutazione le medie accumulate. Ecco perché `model.eval()` è così importante.

## Scriviamo il codice

Per prima cosa misuriamo il gradiente che arriva al primo layer, con e senza residual connection. Poi scriviamo una piccola ResNet completa e la proviamo su immagini sintetiche.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, residual=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.BatchNorm2d(cout)
        self.residual = residual
        # when the shape changes, a 1x1 conv adapts the shortcut
        self.short = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        y = self.n2(self.c2(F.relu(self.n1(self.c1(x)))))
        return F.relu(y + self.short(x)) if self.residual else F.relu(y)

def shapes(n, size=24):
    """Class 0: horizontal bar, 1: vertical bar, 2: square. Random position, brightness and noise."""
    x, y = torch.randn(n, 1, size, size) * 0.4, torch.randint(0, 3, (n,))
    for i in range(n):
        h, w = [(3, 12), (12, 3), (7, 7)][y[i]]
        r, c = torch.randint(0, size - h, ()).item(), torch.randint(0, size - w, ()).item()
        x[i, 0, r:r + h, c:c + w] += 1 + torch.rand(())
    return x, y

for residual in (False, True):
    deep = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), *[Block(16, 16, residual=residual) for _ in range(25)])
    deep(shapes(16)[0]).square().mean().backward()
    first, last = deep[1].c1.weight.grad.norm(), deep[-1].c1.weight.grad.norm()
    print(f"50 layers, residual={residual!s:5}: gradient first block / last block = {first / last:.1e}")

net = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                    Block(16, 16), Block(16, 32, 2), Block(32, 64, 2),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
X, y = shapes(1500); Xt, yt = shapes(500)
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for epoch in range(4):
    net.train()
    for i in torch.randperm(1500).split(64):
        loss = F.cross_entropy(net(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode(): print(f"epoch {epoch}: test accuracy {(net(Xt).argmax(1) == yt).float().mean():.1%}")
```

In una rete sana i due gradienti hanno lo stesso ordine di grandezza. Qui, senza residual connection, quello del primo blocco è oltre cento volte più grande, e nessun learning rate può andare bene per tutti i layer. Nelle reti senza batch norm spesso succede il contrario e il gradiente svanisce. In entrambi i casi la soluzione è la strada diretta `x + f(x)`.

Per eseguirlo: `python learn.py run 10`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
50 layers, residual=False: gradient first block / last block = 1.2e+02
50 layers, residual=True : gradient first block / last block = 2.0e+00
epoch 0: test accuracy 99.4%
epoch 1: test accuracy 100.0%
epoch 2: test accuracy 100.0%
epoch 3: test accuracy 100.0%
```

## In produzione

In un progetto vero non scrivere la tua ResNet: prendi un backbone pre-addestrato da `timm` o `torchvision`. ResNet-50 è ancora un'ottima base di partenza, ConvNeXt è un'alternativa più recente e solida, EfficientNet e MobileNet sono buone scelte per i dispositivi piccoli. Confronta la **latenza misurata** sul tuo hardware e non il numero di operazioni, perché spesso raccontano due storie diverse.

## Errori tipici

- **`model.eval()` dimenticato.** Con la batch norm il risultato di un'immagine dipende dalle altre del batch.
- **Ridurre troppo presto la risoluzione.** Gli oggetti piccoli spariscono già nello stem.
- **Congelare i pesi ma non la batch norm.** Le statistiche continuano a cambiare e il modello "congelato" si modifica lo stesso.

## Esercizio: Fondere la batch norm nella convoluzione

In inferenza la batch norm è solo una moltiplicazione e una somma per ogni canale, quindi si può incorporare nella convoluzione che la precede. Gli output sono gli stessi con un layer in meno, ed è quello che fanno tutti gli strumenti di deploy. Poi stabilisci quando un blocco ResNet ha bisogno di una proiezione sulla skip connection.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 10
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Addestra su CIFAR-10 una rete da 20 layer e una da 56, con e senza residual connection. **Hai finito quando** riproduci il grafico del paper: la rete profonda senza residual connection ha un errore di *training* più alto.

## Mettiti alla prova

**1. Una rete da 50 layer senza residual connection va peggio di una da 20 anche sul training set. È overfitting?**

- **A.** No: è un problema di ottimizzazione
- **B.** Sì, è troppo grande
- **C.** Sì, servono più dati

<details>
<summary>Risposta</summary>

**A.** Con l'overfitting l'errore di training sarebbe più basso, non più alto.

</details>

**2. Per limiti di memoria usi batch da 2 immagini. Che cosa può andare storto?**

- **A.** Il learning rate diventa negativo
- **B.** Le statistiche della batch norm sono troppo rumorose
- **C.** Le convoluzioni non funzionano

<details>
<summary>Risposta</summary>

**B.** Media e varianza sono stimate su due soli esempi. Usa GroupNorm o congela la batch norm.

</details>

## Per approfondire

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

---

[← 9. Convoluzioni e receptive field](../09-convolutions/README.it.md) &nbsp;·&nbsp; [11. Data augmentation realistica →](../11-image-augmentation/README.it.md)
