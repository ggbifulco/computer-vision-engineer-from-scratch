[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Segmentazione con U-Net

Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice.

[English](README.md) · Italiano &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation)

## A cosa serve

Un bounding box intorno a una crepa non ti dice quanto è lunga. Per misurare un'area, seguire un contorno o separare un oggetto dallo sfondo bisogna decidere pixel per pixel. È quello che serve in medicina, nel controllo qualità, in agricoltura e nelle mappe satellitari.

## Come funziona

Ci sono due esigenze in conflitto. Per capire **che cosa** c'è nell'immagine bisogna guardare un'area ampia, e quindi ridurre la risoluzione; per dire **dove** si trova serve la risoluzione piena. La **U-Net** risolve il problema con una struttura a U: l'encoder scende e interpreta, il decoder risale, e le **skip connection** portano i dettagli fini direttamente da un lato all'altro.

Esistono tre tipi di segmentazione: **semantica** (una classe per ogni pixel), **instance** (oggetti separati) e **panottica** (entrambe).

Per la loss di solito si combinano la cross-entropy e il **Dice**: `2·|A∩B| / (|A| + |B|)`. La prima è stabile, il secondo guarda la sovrapposizione e non si fa condizionare da quanto sfondo c'è.

## Scriviamo il codice

Scriviamo una U-Net compatta che trova crepe sottili in un'immagine rumorosa, e la proviamo con e senza skip connection.

```python
import torch
from torch import nn
from torch.nn import functional as F

def cracks(n, S=48):
    x, m = torch.randn(n, 1, S, S) * 0.5, torch.zeros(n, 1, S, S)
    for i in range(n):
        r, c = torch.randint(8, S - 8, ()).item(), 0
        while c < S:                                                  # a wandering line, two pixels thick
            m[i, 0, r:r + 2, c] = 1; c += 1
            r = min(max(r + torch.randint(-1, 2, ()).item(), 0), S - 2)
    return x + 1.2 * m, m

block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(),
                                   nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU())
class UNet(nn.Module):
    def __init__(self, c=12, skip=True):
        super().__init__(); self.skip = skip; k = 2 if skip else 1
        self.d1, self.d2, self.mid = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.r2, self.r1 = nn.Conv2d(4 * c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)
        self.u2, self.u1, self.out = block(k * 2 * c, 2 * c), block(k * c, c), nn.Conv2d(c, 1, 1)
    def forward(self, x):
        a = self.d1(x); b = self.d2(F.max_pool2d(a, 2)); h = self.mid(F.max_pool2d(b, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear")     # smoother than transposed convs
        join = lambda t, s: torch.cat([t, s], 1) if self.skip else t
        h = self.u2(join(self.r2(up(h)), b))
        return self.out(self.u1(join(self.r1(up(h)), a)))

def dice_loss(logits, m):
    p = logits.sigmoid(); s = (1, 2, 3)
    return 1 - ((2 * (p * m).sum(s) + 1) / (p.sum(s) + m.sum(s) + 1)).mean()

torch.manual_seed(0)
X, M = cracks(400); Xt, Mt = cracks(100)
print(f"cracks cover {M.mean():.1%} of the pixels: predicting 'nothing' scores {1 - Mt.mean():.1%} accuracy and Dice 0")
for skip in (False, True):
    torch.manual_seed(1); net = UNet(skip=skip); opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for epoch in range(8):
        for i in torch.randperm(len(X)).split(16):
            z = net(X[i]); loss = F.binary_cross_entropy_with_logits(z, M[i]) + dice_loss(z, M[i])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode(): p = (net(Xt) > 0).float()
    inter = (p * Mt).sum(); print(f"skip={skip!s:5}  Dice {2 * inter / (p.sum() + Mt.sum()):.3f}  IoU {inter / ((p + Mt) > 0).sum():.3f}")
```

Per eseguirlo: `python learn.py run 16`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
cracks cover 4.2% of the pixels: predicting 'nothing' scores 95.8% accuracy and Dice 0
skip=False  Dice 0.832  IoU 0.712
skip=True   Dice 0.975  IoU 0.951
```

## In produzione

Annotare le maschere costa circa dieci volte più che annotare i bounding box. Puoi far preparare la bozza a un modello come SAM, guidato da clic o box, e poi farla correggere a una persona. In ambito medico `nnU-Net` è una baseline molto difficile da battere. Con immagini grandi lavora su tile sovrapposte e fai la media nelle zone in comune. Valuta anche la grandezza che ti interessa davvero, cioè l'errore su area, lunghezza o conteggio.

## Errori tipici

- **Maschere ridimensionate con interpolazione bilineare.** Compaiono classi che non esistono. Usa nearest neighbour.
- **Bordi annotati in modo diverso** da persone diverse. In questi casi la IoU massima raggiungibile può essere 0,85.
- **Artefatti a scacchiera** dovuti alle convoluzioni trasposte. Meglio interpolare e poi applicare una convoluzione.

## Esercizio: Segmentare immagini troppo grandi per la GPU

Un'immagine satellitare non entra nella memoria della GPU. Dividila in tile sovrapposte, elaborale una alla volta e ricomponi il risultato senza che si vedano le giunture. Poi valuta le maschere con un Dice che funzioni bene anche sulle immagini vuote.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 16
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Su un dataset pubblico di crepe o cellule addestra una U-Net con un encoder pre-addestrato. **Hai finito quando**, oltre al Dice, riporti l'errore percentuale su lunghezza o conteggio, misurato su immagini di un'altra fonte.

## Mettiti alla prova

**1. Una lesione occupa lo 0,5% dell'immagine. Con la sola cross-entropy il modello tende a…**

- **A.** trovarla sempre
- **B.** predire solo sfondo
- **C.** non convergere mai

<details>
<summary>Risposta</summary>

**B.** Così ha ragione sul 99,5% dei pixel. Il Dice misura la sovrapposizione e non si lascia ingannare.

</details>

**2. Devi contare cellule che si toccano. Che tipo di segmentazione ti serve?**

- **A.** Semantica
- **B.** Nessuna
- **C.** Instance segmentation

<details>
<summary>Risposta</summary>

**C.** Quella semantica dice 'cellula' per ogni pixel, senza distinguere una cellula dall'altra.

</details>

## Per approfondire

- [U-Net](https://arxiv.org/abs/1505.04597)
- [Segment Anything](https://arxiv.org/abs/2304.02643)

---

[← 15. Capire la mAP](../15-detection-metrics/README.it.md) &nbsp;·&nbsp; [17. Tracking: seguire gli oggetti nel video →](../17-tracking/README.it.md)
