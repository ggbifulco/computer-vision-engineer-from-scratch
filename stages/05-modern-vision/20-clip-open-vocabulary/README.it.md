[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# CLIP e la visione a vocabolario aperto

Immagini e testo nello stesso spazio: classificare senza esempi.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary)

## Perché ti serve

Un classificatore tradizionale conosce solo le classi scelte prima dell'addestramento. Aggiungerne una significa raccogliere dati e ricominciare. Con i modelli a vocabolario aperto la classe è una frase: "un casco giallo su uno scaffale" funziona dal primo minuto.

## Come funziona

CLIP ha due encoder, uno per le immagini e uno per il testo, addestrati insieme su centinaia di milioni di coppie. In un batch di *N* coppie si calcola la matrice *N × N* delle similarità: la **diagonale** deve essere alta, tutto il resto basso. È apprendimento **contrastivo**: ogni immagine ha per esempi negativi le didascalie delle altre.

Il risultato è uno spazio comune, che abilita molto più della classificazione:
- **ricerca** di immagini a parole;
- **filtro** e pulizia di dataset;
- **rilevatori aperti** (Grounding DINO, OWL) e **segmentatori** guidati da testo.

Una **temperatura** appresa regola quanto il confronto è severo.

## Costruiscilo

Un CLIP in miniatura su forme colorate. La prova decisiva: riconosce una combinazione **mai vista** in addestramento?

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

Eseguilo: `python learn.py run 20`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
seen combinations: 77%
never seen ('yellow', 'cross'): 97%   (chance 8%)
```

## In produzione

Parti da SigLIP 2 o OpenCLIP. La formulazione conta: prova più frasi per classe ("una foto di…", "un primo piano di…") e fai la media dei vettori. Se hai etichette, un classificatore lineare sulle feature di CLIP batte quasi sempre il confronto con il testo. Un flusso molto efficace: modello aperto per pre-annotare, revisione umana, poi un modello piccolo e veloce addestrato su quei dati.

## Dove si rompe

- **Trattare la similarità come probabilità.** Tra le classi che gli dai ne sceglie sempre una: aggiungi un'opzione "nessuna di queste" e una soglia calibrata.
- **Testo dentro l'immagine.** Una mela con un cartellino "iPod" può diventare un iPod.
- **Pregiudizi del web.** Verifica i risultati per gruppo prima di usarlo su persone, o evita del tutto quell'uso.

## Esercizio: Zero-shot che sa dire "nessuna di queste"

Un classificatore zero-shot sceglie sempre una delle tue classi, anche davanti a tutt'altro. Fai la media di più prompt per classe, aggiungi una soglia di rifiuto, e misura come si deve la ricerca da testo a immagine.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 20
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Costruisci un motore di ricerca a parole sulle tue foto. **È fatto quando** su 20 ricerche scritte prima di vedere i risultati la foto giusta è tra le prime cinque in almeno 15, e hai annotato i tipi di richiesta che falliscono.

## Controlla di aver capito

**1. Come classifica CLIP senza addestramento sulle tue classi?**

- **A.** Confronta l'immagine con i testi che descrivono le classi
- **B.** Usa le classi di ImageNet
- **C.** Genera una didascalia

<details>
<summary>Risposta</summary>

**A.** Il testo più vicino nello spazio comune vince: le classi sono parole.

</details>

**2. In quale compito CLIP è notoriamente debole?**

- **A.** Distinguere cani e gatti
- **B.** Contare oggetti e capire relazioni spaziali
- **C.** Riconoscere scene

<details>
<summary>Risposta</summary>

**B.** Le didascalie del web raramente lo richiedono: basta riconoscere gli elementi.

</details>

## Per approfondire

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

---

[← 19. Vision Transformer](../19-vision-transformer/README.it.md) &nbsp;·&nbsp; [21. Imparare dalle immagini senza etichette →](../21-self-supervised-vision/README.it.md)
