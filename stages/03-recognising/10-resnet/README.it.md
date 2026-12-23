[Computer Vision Engineer from scratch](../../../README.it.md) / [Riconoscere](../README.it.md)

# ResNet: come andare in profondità

Blocchi residui, batch norm e lo scheletro di una CNN moderna.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet)

## Perché ti serve

Fino al 2015 aggiungere strati oltre un certo punto peggiorava le reti, perfino sui dati di addestramento. La soluzione è una riga: `uscita = x + f(x)`. Oggi quella riga è dentro ogni ResNet, ogni transformer, ogni modello di diffusione.

## Come funziona

Con la **connessione residua** un blocco impara solo la correzione da applicare. Se non serve nulla, basta che `f(x)` vada a zero: facile. Durante il backward il gradiente ha una strada libera fino ai primi strati.

Lo **scheletro** di una CNN segue sempre lo stesso ritmo: uno stem che riduce la risoluzione, poi quattro stadi. A ogni stadio lato dimezzato e canali raddoppiati: meno "dove", più "cosa". Alla fine una media globale trasforma la mappa in un vettore, e un layer lineare classifica.

**Batch norm** normalizza ogni canale usando il batch corrente in addestramento e medie accumulate in valutazione. Da qui l'importanza di `model.eval()`.

## Costruiscilo

Prima misuriamo il gradiente che arriva al primo strato, con e senza residui. Poi una piccola ResNet completa su immagini sintetiche.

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

In una rete sana i due gradienti sono dello stesso ordine di grandezza. Senza residui, qui, quello del primo blocco è oltre cento volte più grande: nessun learning rate va bene per tutti gli strati. In reti senza batch norm succede spesso il contrario e il gradiente svanisce. In entrambi i casi il rimedio è la strada diretta `x + f(x)`.

Eseguilo: `python learn.py run 10`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
50 layers, residual=False: gradient first block / last block = 1.2e+02
50 layers, residual=True : gradient first block / last block = 2.0e+00
epoch 0: test accuracy 99.4%
epoch 1: test accuracy 100.0%
epoch 2: test accuracy 100.0%
epoch 3: test accuracy 100.0%
```

## In produzione

Non scrivere la tua ResNet per un progetto: prendi uno scheletro pre-addestrato da `timm` o `torchvision`. ResNet-50 resta un ottimo punto di partenza, ConvNeXt un aggiornamento solido, EfficientNet e MobileNet scelte sensate su dispositivi piccoli. Confronta la **latenza misurata** sul tuo hardware e non il numero di operazioni: spesso non vanno d'accordo.

## Dove si rompe

- **`model.eval()` dimenticato.** Con batch norm il risultato di un'immagine dipende da quelle che le stanno accanto.
- **Scorrere troppo presto a bassa risoluzione.** Gli oggetti piccoli spariscono già nello stem.
- **Congelare i pesi ma non batch norm.** Le statistiche continuano a cambiare e il modello "congelato" deriva.

## Esercizio: Fondere la batch norm nella convoluzione

In inferenza la batch norm è solo una moltiplicazione e una somma per canale, quindi può essere assorbita dalla convoluzione che la precede. Stesse uscite, un layer in meno: lo fanno tutti gli strumenti di rilascio. Poi prevedi quando un blocco ResNet ha bisogno di una proiezione sulla scorciatoia.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 10
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Addestra su CIFAR-10 una rete da 20 e una da 56 strati, con e senza residui. **È fatto quando** riproduci il grafico del paper: la rete profonda senza residui ha un errore di *training* maggiore.

## Controlla di aver capito

**1. Una rete da 50 strati senza connessioni residue va peggio di una da 20 anche in training. È overfitting?**

- **A.** No: è un problema di ottimizzazione
- **B.** Sì, è troppo grande
- **C.** Sì, servono più dati

<details>
<summary>Risposta</summary>

**A.** Se fosse overfitting l'errore di training sarebbe più basso, non più alto.

</details>

**2. Batch di 2 immagini per via della memoria. Cosa va storto?**

- **A.** Il learning rate diventa negativo
- **B.** Le statistiche di batch norm sono troppo rumorose
- **C.** Le convoluzioni non funzionano

<details>
<summary>Risposta</summary>

**B.** Media e varianza stimate su due esempi. Usa GroupNorm o congela batch norm.

</details>

## Per approfondire

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

---

[← 9. Convoluzioni e campo recettivo](../09-convolutions/README.it.md) &nbsp;·&nbsp; [11. Data augmentation che riflette la realtà →](../11-image-augmentation/README.it.md)
