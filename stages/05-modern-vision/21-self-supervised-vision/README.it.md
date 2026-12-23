[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# Imparare dalle immagini senza etichette

Contrasto, distillazione e ricostruzione: SimCLR, DINO, MAE.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/21-self-supervised-vision/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision)

## Perché ti serve

Etichettare costa, le immagini no: ogni fabbrica, ospedale o satellite ne produce a milioni. L'apprendimento auto-supervisionato crea il compito dai dati stessi. I backbone che ne derivano spesso superano quelli addestrati con etichette, soprattutto lontano dalle solite foto di cani e tazze.

## Come funziona

Tre idee, tre famiglie:

- **Contrasto** (SimCLR, MoCo): due versioni alterate della stessa immagine devono avere vettori vicini, immagini diverse vettori lontani. Le augmentation definiscono ciò che va ignorato.
- **Distillazione** (DINO): uno studente imita un insegnante che è la media mobile di sé stesso. Nessun negativo, qualche accorgimento per non collassare.
- **Ricostruzione** (MAE): nascondi il 75% delle patch e chiedi di ricostruirle.

Si valuta congelando la rete e addestrando sopra un classificatore lineare (*linear probe*), o cercando i vicini più prossimi.

## Costruiscilo

SimCLR su cifre, senza mai usare le etichette. Poi un classificatore lineare con soli 5 esempi per classe, confrontato con i pixel grezzi e una rete casuale.

```python
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
torch.manual_seed(0); rng = np.random.default_rng(0)

d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; y = d.target

def view(x):
    """A random small rotation, scale and shift, plus noise: things that do not change the digit."""
    n = len(x); a = (torch.rand(n) - .5) * 0.7; s = 1 + (torch.rand(n) - .5) * 0.4
    theta = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), (torch.rand(n) - .5) * .5], 1),
                         torch.stack([s * a.sin(), s * a.cos(), (torch.rand(n) - .5) * .5], 1)], 1)
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False) + 0.1 * torch.randn_like(x)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
encoder = nn.Sequential(conv(1, 32), conv(32, 64), nn.MaxPool2d(2), conv(64, 64), nn.AdaptiveAvgPool2d(2), nn.Flatten())
random_net = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))      # used in training, then thrown away

def nt_xent(a, b, t=0.2):
    z = F.normalize(torch.cat([a, b]), dim=1); sim = z @ z.T / t
    sim.fill_diagonal_(-1e9)                                                  # you are not your own neighbour
    n = len(a); target = torch.cat([torch.arange(n) + n, torch.arange(n)])    # my partner is the other view
    return F.cross_entropy(sim, target)

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(30):
    for i in torch.randperm(len(X)).split(256):
        loss = nt_xent(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()

@torch.inference_mode()
def feats(net): f = net.eval()(X).numpy(); return (f - f.mean(0)) / (f.std(0) + 1e-6)

def probe(f, per_class=5, runs=20):
    acc = []
    for _ in range(runs):
        tr = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False) for c in range(10)])
        te = np.setdiff1d(np.arange(len(y)), tr)
        acc.append(LogisticRegression(max_iter=2000, C=0.1).fit(f[tr], y[tr]).score(f[te], y[te]))
    return np.mean(acc)

for name, f in {"raw pixels": X.flatten(1).numpy(), "random network": feats(random_net), "self-supervised": feats(encoder)}.items():
    print(f"{name:16s} linear probe, 5 labels per class: {probe(f):.1%}")
f = feats(encoder); f = f / np.linalg.norm(f, axis=1, keepdims=True)
s = f @ f.T; np.fill_diagonal(s, -1); print(f"nearest neighbour has the same digit: {(y[s.argmax(1)] == y).mean():.1%}")
```

Eseguilo: `python learn.py run 21`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
raw pixels       linear probe, 5 labels per class: 83.7%
random network   linear probe, 5 labels per class: 86.1%
self-supervised  linear probe, 5 labels per class: 93.3%
nearest neighbour has the same digit: 98.6%
```

## In produzione

Quasi mai conviene pre-addestrare da zero: parti da DINOv2 o DINOv3 con pesi pubblici e congelati. Se il tuo dominio è molto lontano (microscopia, raggi X, termico), continua il pre-addestramento sulle tue immagini non etichettate. Le feature dense di DINO sono ottime anche per corrispondenze, segmentazione con pochi esempi e ricerca di anomalie.

## Dove si rompe

- **Augmentation che cancella l'informazione utile.** Se conta il colore e lo alteri, la rete impara a ignorarlo.
- **Dati non etichettati pieni di duplicati.** Nel contrasto diventano falsi negativi: respingi un'immagine da sé stessa.
- **Fidarsi della loss.** Può scendere mentre le feature peggiorano. Valuta con una sonda lineare durante l'addestramento.

## Esercizio: Maschere, insegnanti e k-NN

Costruisci tre pezzi usati da MAE e DINO: una maschera casuale che permetta di rimettere tutto in ordine, un insegnante che segue lentamente lo studente, e la valutazione k-NN che giudica le feature senza alcun addestramento.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 21
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un dataset specialistico e confronta feature supervisionate, CLIP e DINO con 1, 5 e 20 esempi per classe. **È fatto quando** hai un grafico con barre d'errore e una raccomandazione motivata.

## Controlla di aver capito

**1. Cos'è il collasso nell'apprendimento auto-supervisionato?**

- **A.** La loss diventa infinita
- **B.** La rete produce lo stesso vettore per ogni immagine
- **C.** Il dataset è corrotto

<details>
<summary>Risposta</summary>

**B.** 'Rendi uguali due viste' ha una soluzione banale: rendi uguale tutto.

</details>

**2. Hai 100.000 immagini, 500 etichettate. Quale piano?**

- **A.** Butti le non etichettate
- **B.** Etichetti tutto a mano
- **C.** Parti da un backbone auto-supervisionato, eventualmente adattato alle tue immagini

<details>
<summary>Risposta</summary>

**C.** Le immagini senza etichetta insegnano comunque la struttura del dominio.

</details>

## Per approfondire

- [SimCLR](https://arxiv.org/abs/2002.05709)
- [Emerging Properties in Self-Supervised Vision Transformers (DINO)](https://arxiv.org/abs/2104.14294)
- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)

---

[← 20. CLIP e la visione a vocabolario aperto](../20-clip-open-vocabulary/README.it.md) &nbsp;·&nbsp; [22. Diffusione: generare togliendo rumore →](../22-diffusion/README.it.md)
