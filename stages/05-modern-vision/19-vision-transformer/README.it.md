[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# Vision Transformer

Un'immagine come sequenza di tasselli: cosa si guadagna e cosa si paga.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer)

## Perché ti serve

La stessa architettura che elabora il testo funziona sulle immagini, quasi senza modifiche. Questo ha unificato il campo: CLIP, SAM, DINO e i modelli multimodali hanno tutti un ViT al centro. Conoscerlo significa leggere gran parte della visione moderna.

## Come funziona

L'immagine si taglia in **patch** quadrate, per esempio 16×16. Ognuna viene appiattita e proiettata in un vettore: è un token. Si aggiunge la posizione, si passa per i blocchi transformer (questa volta **senza maschera**: ogni patch vede tutte le altre), e si classifica dalla media dei token o da un token dedicato.

Rispetto a una CNN:
- **Pro**: ogni strato vede tutta l'immagine; scala molto bene con i dati; è facile da combinare con il testo.
- **Contro**: nessuna conoscenza innata della località; il costo cresce con il **quadrato** dei token, quindi raddoppiare il lato costa 16 volte nell'attenzione.

Swin limita l'attenzione a finestre locali e recupera una struttura a stadi, utile per detection e segmentazione.

## Costruiscilo

Un ViT completo su cifre 8×8, con una prova curiosa: cosa succede se togliamo le posizioni e mescoliamo le patch?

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

Senza posizioni il modello è un "sacco di patch": mescolarle non cambia nulla, perché non sapeva dove fossero nemmeno prima.

Eseguilo: `python learn.py run 19`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
tokens for an 8x8 image, patch 2: 16
positions=True   accuracy 91.4%   with shuffled patches 12.8%
positions=False  accuracy 71.8%   with shuffled patches 71.8%
224px -> 196 tokens, 0.04M attention entries per head
448px -> 784 tokens, 0.61M attention entries per head
896px -> 3136 tokens, 9.83M attention entries per head
```

## In produzione

Non addestrare un ViT da zero su un dataset piccolo: usa pesi pre-addestrati, meglio se auto-supervisionati. Se cambi la risoluzione devi interpolare gli embedding di posizione, cosa che `timm` fa per te. Per dispositivi limitati confronta sempre con una CNN: a parità di accuratezza può essere più veloce. Le patch più piccole (14 o 8) aiutano sui dettagli fini a un costo notevole.

## Dove si rompe

- **Dettagli più piccoli di una patch.** Un difetto di 4 pixel in una patch da 16 è diluito fin dal primo passaggio.
- **Addestrare senza riscaldamento.** I transformer sono sensibili al learning rate iniziale.
- **Mappe di attenzione prese come spiegazione.** Alcuni token di sfondo accumulano attenzione senza significato: i *register* nascono per questo.

## Esercizio: Da immagine a patch e ritorno

Scrivi le due operazioni su cui si regge ogni ViT: tagliare un'immagine in patch e ricomporla. Poi fai ciò che serve ogni volta che cambia la risoluzione: interpolare gli embedding di posizione, lasciando stare il token di classe.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 19
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Confronta un ViT-S e una ResNet-50 pre-addestrati sul tuo dataset con 1%, 10% e 100% dei dati. **È fatto quando** hai le curve di entrambi e la latenza misurata sulla macchina di destinazione.

## Controlla di aver capito

**1. Immagine 224×224 con patch 16. Quanti token?**

- **A.** 196
- **B.** 224
- **C.** 3136

<details>
<summary>Risposta</summary>

**A.** 14 × 14 = 196, più eventualmente un token di classe.

</details>

**2. Perché un ViT da zero su pochi dati perde contro una CNN?**

- **A.** Ha meno parametri
- **B.** Deve imparare dai dati che i pixel vicini sono correlati
- **C.** Non usa i colori

<details>
<summary>Risposta</summary>

**B.** La CNN ha località e condivisione dei pesi incorporate nell'architettura.

</details>

## Per approfondire

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

[← 18. L'attenzione, un tensore alla volta](../18-attention/README.it.md) &nbsp;·&nbsp; [20. CLIP e la visione a vocabolario aperto →](../20-clip-open-vocabulary/README.it.md)
