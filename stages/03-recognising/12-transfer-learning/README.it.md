[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Transfer learning con pochi dati

Riutilizzare feature già imparate: cosa congelare, cosa sbloccare e con quali learning rate.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning)

## A cosa serve

Bordi, texture, occhi, ruote: le feature che servono a riconoscere una razza di cane servono anche a trovare un difetto in una saldatura. Se parti da un modello che ha già visto milioni di immagini, un problema che richiederebbe 100.000 esempi si risolve con poche centinaia.

## Come funziona

Puoi intervenire a tre livelli, dal più economico al più costoso:

1. **Feature extraction**: il backbone non cambia. Estrai i vettori una volta sola e addestri un classificatore lineare.
2. **Fine-tuning parziale**: sblocchi gli ultimi stadi, che sono i più specifici per il dominio.
3. **Fine-tuning completo**: aggiorni tutto, ma con un learning rate da 10 a 100 volte più basso per il backbone.

La scelta dipende da **quanti dati** hai e da **quanto sono diversi** da quelli originali. Se sono pochi e simili, fermati al livello 1; se sono tanti e diversi, come radiografie o immagini satellitari, passa al 3. Per andare sul sicuro, addestra prima la head e sblocca il resto dopo.

## Scriviamo il codice

Per non dover scaricare nulla, il pre-training lo facciamo noi: addestriamo una rete su sette forme rumorose e la trasferiamo a tre forme nuove, con appena dieci esempi per classe.

```python
import copy, numpy as np, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

S = 24; yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
def draw(kind):
    r = torch.randint(5, 8, ()).item(); cy, cx = torch.randint(r, S - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx; box = (dy.abs() < r) & (dx.abs() < r); disc = dy ** 2 + dx ** 2 < r * r
    m = [box, disc, box & (dy.abs() < 2), box & (dx.abs() < 2), box & ((dy - dx).abs() < 2),      # square, disc, bars, diagonal
         disc & (dy ** 2 + dx ** 2 > (r - 2) ** 2),                                              # ring
         box & (dy > 0), box & ((dy.abs() < 2) | (dx.abs() < 2)),                                 # half, plus
         box & (((dy - dx).abs() < 2) | ((dy + dx).abs() < 2)), box & (dy > dx)][kind]            # X, triangle
    return torch.randn(1, S, S) * 0.5 + m * (0.8 + 0.4 * torch.rand(()))
def dataset(kinds, n): return torch.stack([draw(k) for k in kinds for _ in range(n)]), torch.arange(len(kinds)).repeat_interleave(n)

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
def backbone(): return nn.Sequential(conv(1, 32), nn.MaxPool2d(2), conv(32, 64), nn.MaxPool2d(2), conv(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())

def train(model, X, y, groups, steps, freeze=None):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        model.train()
        if freeze is not None: freeze.eval()                # frozen also means frozen batch-norm statistics
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(model(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()

source = nn.Sequential(backbone(), nn.Linear(128, 7))
train(source, *dataset(range(7), 400), [{"params": source.parameters(), "lr": 3e-3}], 600)

NEW = (7, 8, 9)                                              # plus, X and triangle: never seen by the backbone
Xte, yte = dataset(NEW, 200)
def experiment(mode, seed, per_class=10):
    torch.manual_seed(seed); Xtr, ytr = dataset(NEW, per_class)
    b = backbone() if mode == "from scratch" else copy.deepcopy(source[0])
    m = nn.Sequential(b, nn.Linear(128, 3)); head = {"params": m[1].parameters(), "lr": 3e-3}
    if mode == "frozen features":
        for p in b.parameters(): p.requires_grad = False
        train(m, Xtr, ytr, [head], 200, freeze=b)
    else:
        lr_b = 3e-3 if mode == "from scratch" else 3e-4      # fine-tuning: gentle on the backbone
        train(m, Xtr, ytr, [{"params": b.parameters(), "lr": lr_b}, head], 200)
    m.eval()
    with torch.inference_mode(): return (m(Xte).argmax(1) == yte).float().mean().item()

for mode in ("from scratch", "frozen features", "fine-tuned"):
    acc = [experiment(mode, s) for s in range(5)]
    print(f"{mode:16s} {np.mean(acc):.1%} (worst of 5 runs {min(acc):.1%})")
```

Per eseguirlo: `python learn.py run 12`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
from scratch     65.7% (worst of 5 runs 60.8%)
frozen features  83.4% (worst of 5 runs 78.8%)
fine-tuned       85.8% (worst of 5 runs 83.8%)
```

## In produzione

Con `timm` basta una riga: `create_model(nome, pretrained=True, num_classes=0)` restituisce le feature. Se hai pochi dati prova backbone self-supervised come DINOv2 o DINOv3, che con un classificatore lineare danno spesso ottimi risultati anche senza fine-tuning. Usa la normalizzazione e la risoluzione previste dal modello, e controlla la licenza dei pesi, che potrebbe vietare l'uso commerciale.

## Errori tipici

- **Scorciatoie.** Se tutti i pezzi difettosi sono stati fotografati di sera, il modello impara a riconoscere la luce. Verificalo con immagini preparate apposta.
- **Test set troppo piccolo.** Con 20 immagini, una sola vale 5 punti. Ripeti la misura con split diversi.
- **Immagini già viste nel pre-training.** I dataset pubblici più famosi danno risultati troppo ottimistici.

## Esercizio: Un learning rate diverso per ogni layer

I primi layer sanno già riconoscere i bordi e devono cambiare pochissimo, la head invece non sa ancora niente e deve imparare in fretta. Costruisci i gruppi di parametri dell'optimizer, senza weight decay su bias e normalizzazioni, e congela il backbone come si deve, comprese le statistiche della batch norm.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 12
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Con il telefono scatta 30 foto per ognuna di tre categorie scelte da te. **Hai finito quando** hai confrontato feature extraction e fine-tuning su cinque split e hai provato a ingannare il modello cambiando sfondo.

## Mettiti alla prova

**1. Hai 200 immagini etichettate. Da dove cominci?**

- **A.** Da una rete addestrata da zero
- **B.** Da un classificatore lineare su feature pre-addestrate
- **C.** Dalla raccolta di un milione di immagini

<details>
<summary>Risposta</summary>

**B.** Si addestra in pochi secondi e ti dà subito una baseline onesta.

</details>

**2. Perché il backbone deve avere un learning rate più basso della head?**

- **A.** Perché i suoi pesi sono già buoni e vanno solo ritoccati
- **B.** Perché è più grande
- **C.** Per risparmiare memoria

<details>
<summary>Risposta</summary>

**A.** All'inizio la head è casuale e produce gradienti grandi, che rovinerebbero le feature.

</details>

## Per approfondire

- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)
- [CS231n: Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [DINOv2](https://arxiv.org/abs/2304.07193)

---

[← 11. Data augmentation realistica](../11-image-augmentation/README.it.md) &nbsp;·&nbsp; [13. Costruire un dataset di immagini →](../../04-locating-and-following/13-vision-data/README.it.md)
