[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# CLIP e i modelli open-vocabulary

Immagini e testo nello stesso spazio: come classificare senza esempi.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary)

## A cosa serve

Un classificatore tradizionale conosce solo le classi scelte prima del training, e per aggiungerne una bisogna raccogliere dati e ricominciare. Con i modelli open-vocabulary la classe è una frase: "un casco giallo su uno scaffale" funziona da subito.

## Come funziona

CLIP ha due encoder, uno per le immagini e uno per il testo, addestrati insieme su centinaia di milioni di coppie. In un batch di *N* coppie si calcola la matrice *N × N* delle similarità: i valori sulla **diagonale** devono essere alti, tutti gli altri bassi. È un training **contrastivo**, in cui ogni immagine ha come esempi negativi le didascalie delle altre.

Si ottiene uno spazio condiviso che serve a molto più della classificazione:
- **ricerca** di immagini a partire da un testo;
- **pulizia e filtraggio** dei dataset;
- **detector open-vocabulary** (Grounding DINO, OWL) e **segmentazione** guidata dal testo.

Una **temperatura**, imparata durante il training, regola quanto il confronto è severo.

## Scriviamo il codice

Scriviamo un CLIP in miniatura che lavora su forme colorate. La prova decisiva è se riconosce una combinazione **mai vista** nel training.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0)}
SHAPES = ["square", "circle", "cross"]
words = {w: i for i, w in enumerate(["a", *COLORS, *SHAPES])}
S = 24; yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def draw(color, shape):
    r = torch.randint(5, 8, ()).item(); cy, cx = torch.randint(r, S - r, (2,)).tolist()
    dy, dx = (yy - cy).abs(), (xx - cx).abs()
    m = {"square": (dy < r) & (dx < r), "circle": dy ** 2 + dx ** 2 < r * r,
         "cross": ((dy < 2) & (dx < r)) | ((dx < 2) & (dy < r))}[shape]
    return torch.randn(3, S, S) * 0.15 + m * torch.tensor(COLORS[color]).float()[:, None, None]

encode = lambda c, s: torch.tensor([words["a"], words[c], words[s]])
pairs = [(c, s) for c in COLORS for s in SHAPES]
HELD_OUT = ("yellow", "cross")                                  # never shown during training
seen = [p for p in pairs if p != HELD_OUT]

conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.ReLU())
image_enc = nn.Sequential(conv(3, 32), conv(32, 64), conv(64, 64), nn.Flatten(), nn.Linear(64 * 9, 32))
text_enc = nn.Sequential(nn.Embedding(len(words), 32), nn.Flatten(), nn.Linear(96, 32))
log_t = nn.Parameter(torch.tensor(2.0))
unit = lambda v: F.normalize(v, dim=-1)
opt = torch.optim.AdamW([*image_enc.parameters(), *text_enc.parameters(), log_t], lr=2e-3)

for step in range(600):
    # each caption once, with 4 images each: the same caption must never count as a negative of itself
    I = torch.stack([draw(*p) for p in seen for _ in range(4)]); T = torch.stack([encode(*p) for p in seen])
    logits = unit(image_enc(I)) @ unit(text_enc(T)).T * log_t.exp()                       # (images, captions)
    owner = torch.arange(len(seen)).repeat_interleave(4)
    image_to_text = F.cross_entropy(logits, owner)
    text_to_image = -logits.log_softmax(0)[torch.arange(len(I)), owner].mean()
    loss = (image_to_text + text_to_image) / 2
    opt.zero_grad(); loss.backward(); opt.step()

image_enc.eval()
with torch.inference_mode():
    class_vecs = unit(text_enc(torch.stack([encode(*p) for p in pairs])))                # all 12, including the new one
    def accuracy(group, n=60):
        hits = [((unit(image_enc(torch.stack([draw(*p) for _ in range(n)]))) @ class_vecs.T).argmax(1) == pairs.index(p)).float().mean() for p in group]
        return torch.stack(hits).mean().item()
    print(f"seen combinations: {accuracy(seen):.0%}")
    print(f"never seen {HELD_OUT}: {accuracy([HELD_OUT]):.0%}   (chance {1 / len(pairs):.0%})")
```

Per eseguirlo: `python learn.py run 20`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
seen combinations: 77%
never seen ('yellow', 'cross'): 97%   (chance 8%)
```

## In produzione

Parti da SigLIP 2 o OpenCLIP. La formulazione del testo conta: prova più frasi per ogni classe ("una foto di…", "un primo piano di…") e fai la media dei vettori. Se hai delle etichette, un classificatore lineare sulle feature di CLIP va quasi sempre meglio del confronto con il testo. Un workflow molto efficace è questo: un modello open-vocabulary per pre-annotare, una revisione umana e poi un modello piccolo e veloce addestrato su quei dati.

## Errori tipici

- **Scambiare la similarità per una probabilità.** Il modello sceglie sempre una delle classi che gli dai: aggiungi l'opzione "nessuna di queste" e una soglia calibrata.
- **Testo dentro l'immagine.** Una mela con un'etichetta "iPod" può diventare un iPod.
- **Bias del web.** Prima di usarlo su persone verifica i risultati per gruppo, oppure evita del tutto quell'uso.

## Esercizio: Un classificatore zero-shot che sa dire "nessuna di queste"

Un classificatore zero-shot sceglie sempre una delle tue classi, anche quando l'immagine non c'entra niente. Fai la media di più prompt per ogni classe, aggiungi una soglia di rifiuto e misura correttamente la ricerca da testo a immagine.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Costruisci un motore di ricerca testuale per le tue foto. **Hai finito quando**, su 20 ricerche scritte prima di vedere i risultati, la foto giusta è tra le prime cinque almeno 15 volte e hai annotato che tipo di richieste fallisce.

## Mettiti alla prova

**1. Come fa CLIP a classificare senza un training sulle tue classi?**

- **A.** Confronta l'immagine con i testi che descrivono le classi
- **B.** Usa le classi di ImageNet
- **C.** Genera una didascalia

<details>
<summary>Risposta</summary>

**A.** Vince il testo più vicino nello spazio condiviso: le classi sono semplici parole.

</details>

**2. In che cosa CLIP è notoriamente debole?**

- **A.** Distinguere cani e gatti
- **B.** Contare oggetti e capire relazioni spaziali
- **C.** Riconoscere scene

<details>
<summary>Risposta</summary>

**B.** Le didascalie del web lo richiedono raramente: basta riconoscere gli elementi.

</details>

## Per approfondire

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

---

[← 19. Vision Transformer](../19-vision-transformer/README.it.md) &nbsp;·&nbsp; [21. Self-supervised learning per le immagini →](../21-self-supervised-vision/README.it.md)
