[Computer Vision Engineer from scratch](../../../README.it.md) / [Localizzare e seguire](../README.it.md)

# Segmentazione con U-Net

Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice.

[English](README.md) · Italiano &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/segmentation)

## Perché ti serve

Un riquadro attorno a una crepa non dice quanto è lunga. Per misurare aree, seguire contorni o separare un oggetto dallo sfondo serve una decisione per ogni pixel. È il compito tipico di medicina, controllo qualità, agricoltura e mappe satellitari.

## Come funziona

C'è una tensione: per capire **cosa** c'è serve guardare lontano, e quindi ridurre la risoluzione; per dire **dove** serve la risoluzione piena. **U-Net** risolve con una forma a U: l'encoder scende e capisce, il decoder risale, e le **skip connection** portano i dettagli fini direttamente da un lato all'altro.

Tre tipi di segmentazione: **semantica** (classe per pixel), **di istanza** (oggetti separati), **panottica** (entrambe).

Per la loss si combinano di solito cross-entropy e **Dice**: `2·|A∩B| / (|A| + |B|)`. La prima è stabile, la seconda guarda la sovrapposizione e ignora quanto sfondo c'è.

## Costruiscilo

Una U-Net compatta che trova crepe sottili in un'immagine rumorosa, con e senza skip connection.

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

Eseguilo: `python learn.py run 16`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
cracks cover 4.2% of the pixels: predicting 'nothing' scores 95.8% accuracy and Dice 0
skip=False  Dice 0.832  IoU 0.712
skip=True   Dice 0.975  IoU 0.951
```

## In produzione

Annotare maschere costa dieci volte più dei riquadri. Un modello come SAM, guidato da clic o riquadri, prepara la bozza e la persona corregge. In medicina `nnU-Net` è un riferimento severo da battere. Su immagini grandi lavora a tasselli sovrapposti e fai la media nelle zone comuni. Valuta anche la grandezza che interessa davvero: errore sull'area, sulla lunghezza, sul conteggio.

## Dove si rompe

- **Ridimensionare le maschere con interpolazione bilineare.** Nascono classi che non esistono. Usa il vicino più prossimo.
- **Bordi annotati in modo diverso** da persone diverse. L'IoU massima raggiungibile può essere 0,85.
- **Artefatti a scacchiera** con le convoluzioni trasposte. Interpola e poi applica una convoluzione.

## Esercizio: Segmentare immagini più grandi della memoria

Un'immagine satellitare non entra nella GPU. Tagliala in riquadri sovrapposti, elaborali uno a uno e uniscili senza che si vedano le giunture. Poi valuta le maschere con un Dice che si comporti bene sulle immagini vuote.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 16
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Su un dataset pubblico di crepe o cellule addestra una U-Net con encoder pre-addestrato. **È fatto quando** oltre al Dice riporti l'errore percentuale su lunghezza o conteggio, su immagini di una fonte diversa.

## Controlla di aver capito

**1. Una lesione occupa lo 0,5% dell'immagine. Con la sola cross-entropy il modello tende a…**

- **A.** trovarla sempre
- **B.** predire tutto sfondo
- **C.** non convergere mai

<details>
<summary>Risposta</summary>

**B.** È corretta sul 99,5% dei pixel. Dice misura la sovrapposizione e non si lascia ingannare.

</details>

**2. Devi contare cellule che si toccano. Che tipo di segmentazione?**

- **A.** Semantica
- **B.** Nessuna
- **C.** Di istanza

<details>
<summary>Risposta</summary>

**C.** Quella semantica dice 'cellula' per ogni pixel, senza distinguere l'una dall'altra.

</details>

## Per approfondire

- [U-Net](https://arxiv.org/abs/1505.04597)
- [Segment Anything](https://arxiv.org/abs/2304.02643)

---

[← 15. mAP senza misteri](../15-detection-metrics/README.it.md) &nbsp;·&nbsp; [17. Tracking: la stessa auto, fotogramma dopo fotogramma →](../17-tracking/README.it.md)
