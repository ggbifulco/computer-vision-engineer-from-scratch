[Computer Vision Engineer from scratch](../../../README.it.md) / [Riconoscere](../README.it.md)

# Transfer learning con pochi dati

Riusare feature già imparate: congelare, scongelare, scegliere i learning rate.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning)

## Perché ti serve

Bordi, texture, occhi, ruote: le feature utili per riconoscere una razza di cane servono anche per trovare un difetto su una saldatura. Partire da un modello che ha già visto milioni di immagini trasforma un problema da 100.000 esempi in uno da poche centinaia.

## Come funziona

Tre livelli di intervento, dal più economico:

1. **Feature fisse**: il backbone non cambia. Estrai i vettori una volta e addestra un classificatore lineare.
2. **Fine-tuning parziale**: sblocchi gli ultimi stadi, più specifici del dominio.
3. **Fine-tuning completo**: tutto si muove, con learning rate da 10 a 100 volte più basso per il backbone.

La scelta dipende da **quanti dati** hai e da **quanto sono diversi** da quelli originali. Pochi e simili: livello 1. Molti e diversi, come radiografie o immagini satellitari: livello 3. La sequenza sicura è addestrare prima la testa, poi sbloccare.

## Costruiscilo

Per girare senza download, pre-addestriamo noi una rete su sette forme rumorose e la trasferiamo a tre forme nuove, con soli dieci esempi per classe.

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

Eseguilo: `python learn.py run 12`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
from scratch     65.7% (worst of 5 runs 60.8%)
frozen features  83.4% (worst of 5 runs 78.8%)
fine-tuned       85.8% (worst of 5 runs 83.8%)
```

## In produzione

Con `timm` bastano due righe: `create_model(nome, pretrained=True, num_classes=0)` restituisce le feature. Per pochi dati prova backbone auto-supervisionati come DINOv2 o DINOv3: con un classificatore lineare danno spesso ottimi risultati senza fine-tuning. Usa la normalizzazione e la risoluzione previste dal modello e controlla la licenza dei pesi, che può escludere l'uso commerciale.

## Dove si rompe

- **Scorciatoie.** Se tutti i pezzi difettosi sono fotografati di sera, il modello impara la luce. Verifica con immagini controllate.
- **Test troppo piccolo.** Con 20 immagini, una sola vale 5 punti. Ripeti con divisioni diverse.
- **Stesse immagini già viste nel pre-training.** I dataset pubblici famosi danno risultati ottimistici.

## Esercizio: Velocità diverse per layer diversi

I primi layer conoscono i bordi e devono muoversi appena; la testa non sa nulla e deve correre. Costruisci i gruppi dell'ottimizzatore che lo esprimono, senza weight decay su bias e normalizzazioni, e congela per bene: statistiche della batch norm comprese.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 12
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Raccogli con il telefono 30 foto per tre categorie tue. **È fatto quando** confronti feature fisse e fine-tuning su cinque divisioni e hai provato a ingannare il modello cambiando sfondo.

## Controlla di aver capito

**1. Hai 200 immagini etichettate. Prima mossa?**

- **A.** Una rete da zero
- **B.** Un classificatore lineare su feature pre-addestrate
- **C.** Raccogliere un milione di immagini

<details>
<summary>Risposta</summary>

**B.** Si addestra in secondi e dà subito un riferimento onesto.

</details>

**2. Perché dare al backbone un learning rate più basso della testa?**

- **A.** Perché i suoi pesi sono già buoni e vanno solo ritoccati
- **B.** Perché è più grande
- **C.** Per risparmiare memoria

<details>
<summary>Risposta</summary>

**A.** All'inizio la testa casuale produce gradienti grandi, che rovinerebbero le feature.

</details>

## Per approfondire

- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)
- [CS231n: Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [DINOv2](https://arxiv.org/abs/2304.07193)

---

[← 11. Data augmentation che riflette la realtà](../11-image-augmentation/README.it.md) &nbsp;·&nbsp; [13. Costruire un dataset di immagini →](../../04-locating-and-following/13-vision-data/README.it.md)
