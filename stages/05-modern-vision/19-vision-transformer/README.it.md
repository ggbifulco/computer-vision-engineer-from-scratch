[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Vision Transformer

Un'immagine trattata come una sequenza di patch: vantaggi e costi.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer)

## A cosa serve

La stessa architettura che elabora il testo funziona anche sulle immagini, quasi senza modifiche. Questo ha unificato il campo: CLIP, SAM, DINO e i modelli multimodali si basano tutti su un ViT. Se lo conosci, hai la chiave per capire gran parte della computer vision di oggi.

## Come funziona

L'immagine viene tagliata in **patch** quadrate, per esempio 16×16. Ognuna viene appiattita e proiettata in un vettore, che diventa un token. Si aggiunge la posizione, si passa per i blocchi transformer (questa volta **senza maschera**, quindi ogni patch vede tutte le altre) e si classifica usando la media dei token o un token dedicato.

Rispetto a una CNN:
- **Vantaggi**: ogni layer vede tutta l'immagine, migliora molto quando i dati aumentano ed è facile da combinare con il testo.
- **Svantaggi**: non parte da nessuna nozione di località e il costo cresce con il **quadrato** dei token, quindi se raddoppi il lato l'attention costa 16 volte tanto.

Swin limita l'attention a finestre locali e recupera una struttura a stadi, utile per detection e segmentazione.

## Scriviamo il codice

Scriviamo un ViT completo e lo proviamo su cifre 8×8. Poi facciamo un esperimento curioso: che cosa succede se togliamo le posizioni e mescoliamo le patch?

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits

d = load_digits(); X = torch.tensor(d.images / 16, dtype=torch.float32)[:, None]; y = torch.tensor(d.target)
torch.manual_seed(0); perm = torch.randperm(len(X)); tr, te = perm[:1400], perm[1400:]

class ViT(nn.Module):
    def __init__(self, size=8, patch=2, dim=64, depth=3, heads=4, classes=10, use_pos=True):
        super().__init__()
        n = (size // patch) ** 2
        self.patch = nn.Conv2d(1, dim, patch, stride=patch)          # cut and project in one operation
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02) if use_pos else None
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def tokens(self, x, order=None):
        t = self.patch(x).flatten(2).transpose(1, 2)                 # (batch, patches, dim)
        if order is not None: t = t[:, order]                        # shuffle the content of the patches
        return t if self.pos is None else t + self.pos

    def forward(self, x, order=None): return self.head(self.blocks(self.tokens(x, order)).mean(1))

print("tokens for an 8x8 image, patch 2:", ViT().tokens(X[:1]).shape[1])
order = torch.randperm(16)
for use_pos in (True, False):
    torch.manual_seed(1); m = ViT(use_pos=use_pos); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
    for epoch in range(25):
        for i in tr[torch.randperm(len(tr))].split(64):
            loss = F.cross_entropy(m(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.inference_mode():
        acc = lambda o=None: (m(X[te], o).argmax(1) == y[te]).float().mean().item()
        print(f"positions={use_pos!s:5}  accuracy {acc():.1%}   with shuffled patches {acc(order):.1%}")

for side in (224, 448, 896):
    n = (side // 16) ** 2; print(f"{side}px -> {n} tokens, {n * n / 1e6:.2f}M attention entries per head")
```

Senza le posizioni, per il modello l'immagine è un insieme di patch senza ordine. Mescolarle non cambia nulla, perché non sapeva dove fossero nemmeno prima.

Per eseguirlo: `python learn.py run 19`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
tokens for an 8x8 image, patch 2: 16
positions=True   accuracy 91.4%   with shuffled patches 12.8%
positions=False  accuracy 71.8%   with shuffled patches 71.8%
224px -> 196 tokens, 0.04M attention entries per head
448px -> 784 tokens, 0.61M attention entries per head
896px -> 3136 tokens, 9.83M attention entries per head
```

## In produzione

Non addestrare un ViT da zero su un dataset piccolo: parti da pesi pre-addestrati, meglio se self-supervised. Se cambi la risoluzione bisogna interpolare i positional embedding, ma `timm` lo fa per te. Su dispositivi con poche risorse fai sempre il confronto con una CNN, che a parità di accuracy può essere più veloce. Le patch più piccole (14 o 8) aiutano sui dettagli fini, ma costano parecchio.

## Errori tipici

- **Dettagli più piccoli di una patch.** Un difetto di 4 pixel in una patch da 16 si diluisce già al primo passaggio.
- **Training senza warm-up.** I transformer sono sensibili al learning rate iniziale.
- **Mappe di attention usate come spiegazione.** Alcuni token di sfondo accumulano attention senza un vero significato: i *register* sono nati per questo.

## Esercizio: Dall'immagine alle patch e ritorno

Scrivi le due operazioni su cui si basa ogni ViT: tagliare un'immagine in patch e ricomporla. Poi fai quello che serve ogni volta che cambia la risoluzione, cioè interpolare i positional embedding senza toccare il class token.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 19
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Confronta sul tuo dataset un ViT-S e una ResNet-50 pre-addestrati, usando l'1%, il 10% e il 100% dei dati. **Hai finito quando** hai le curve di entrambi e la latenza misurata sulla macchina di destinazione.

## Mettiti alla prova

**1. Immagine 224×224 con patch da 16. Quanti token sono?**

- **A.** 196
- **B.** 224
- **C.** 3136

<details>
<summary>Risposta</summary>

**A.** 14 × 14 = 196, più un eventuale class token.

</details>

**2. Perché un ViT addestrato da zero su pochi dati va peggio di una CNN?**

- **A.** Perché ha meno parametri
- **B.** Perché deve imparare dai dati che i pixel vicini sono legati tra loro
- **C.** Perché non usa i colori

<details>
<summary>Risposta</summary>

**B.** Nella CNN la località e la condivisione dei pesi fanno già parte dell'architettura.

</details>

## Per approfondire

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

[← 18. L'attention, un tensore alla volta](../18-attention/README.it.md) &nbsp;·&nbsp; [20. CLIP e i modelli open-vocabulary →](../20-clip-open-vocabulary/README.it.md)
