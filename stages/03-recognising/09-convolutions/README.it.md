[Computer Vision Engineer from scratch](../../../README.it.md) / [Riconoscere](../README.it.md)

# Convoluzioni e campo recettivo

Condividere i pesi nello spazio, e calcolare quanto vede ogni neurone.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions)

## Perché ti serve

Un layer denso su una foto da 224×224 a colori, con mille neuroni, ha 150 milioni di pesi e deve reimparare "bordo verticale" in ogni posizione. La convoluzione sfrutta due fatti sulle immagini: i pixel vicini sono legati, e un gatto è un gatto ovunque si trovi.

## Come funziona

Un kernel piccolo scorre sull'immagine e usa gli **stessi pesi** ovunque. Ogni kernel produce una mappa: "quanto c'è di questo motivo, qui". Con molti kernel ottieni molti canali, e gli strati successivi combinano motivi semplici in motivi complessi.

Tre formule da sapere:
- **Dimensione**: `⌊(n + 2p − k) / s⌋ + 1`
- **Parametri**: `k · k · canali_in · canali_out + canali_out`
- **Campo recettivo**: a ogni strato cresce di `(k − 1) ×` prodotto degli stride precedenti

L'ultima risponde a una domanda pratica: se l'oggetto è largo 200 pixel e il campo recettivo è 60, il modello non può mai vederlo intero.

## Costruiscilo

Convoluzione da zero, verificata contro PyTorch. Poi il campo recettivo calcolato con la formula e misurato con i gradienti.

```python
import numpy as np, torch
from torch import nn
torch.manual_seed(0)

def conv2d(x, w, b, stride=1, pad=0):
    """x (Cin, H, W), w (Cout, Cin, k, k) -> (Cout, H', W')"""
    k = w.shape[-1]
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    return np.einsum("chwij,ocij->ohw", win, w) + b[:, None, None]

layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(3, 32, 32)
mine = conv2d(x.numpy(), layer.weight.detach().numpy(), layer.bias.detach().numpy(), stride=2, pad=1)
assert np.allclose(mine, layer(x[None])[0].detach().numpy(), atol=1e-5)
print("matches PyTorch, output", mine.shape, "parameters", sum(p.numel() for p in layer.parameters()))
print("dense layer with the same output size:", 3 * 32 * 32 * mine.size)

def receptive_field(layers):                      # list of (kernel, stride)
    rf, jump = 1, 1
    for k, s in layers: rf += (k - 1) * jump; jump *= s
    return rf

specs = {"3 plain convs": [(3, 1)] * 3, "with two strides": [(3, 1), (3, 2), (3, 1), (3, 2), (3, 1)]}
for name, spec in specs.items():
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, s, k // 2, bias=False) for k, s in spec])
    for p in net.parameters(): nn.init.ones_(p)
    img = torch.zeros(1, 1, 65, 65, requires_grad=True)
    out = net(img); out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()   # which pixels matter?
    measured = int((img.grad[0, 0].abs().sum(0) > 0).sum())
    print(f"{name:17s} formula {receptive_field(spec)}, measured {measured}")
```

Eseguilo: `python learn.py run 9`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
matches PyTorch, output (8, 16, 16) parameters 224
dense layer with the same output size: 6291456
3 plain convs     formula 7, measured 7
with two strides  formula 21, measured 21
```

## In produzione

Per dispositivi piccoli si usano convoluzioni **separabili**: prima una per canale, poi una 1×1 che li mescola. Con kernel 3×3 costano circa 8-9 volte meno. Per vedere più lontano senza ridurre la risoluzione c'è la dilatazione, che allarga il kernel lasciando spazi. Il campo recettivo effettivo è comunque più piccolo di quello teorico: i pixel centrali pesano di più.

## Dove si rompe

- **Credere all'invarianza perfetta.** Con gli stride, spostare l'immagine di un pixel può cambiare la previsione. L'augmentation aiuta.
- **Dimensioni che non tornano** tra encoder e decoder, quando il lato non è divisibile per 32.
- **Effetti di bordo.** Il padding con zeri crea una cornice artificiale che il modello impara a riconoscere.

## Esercizio: Pooling, ricostruzione e conto finale

Completa i mattoni di base: max pooling, la convoluzione trasposta che risale di risoluzione, e una funzione che dice quanto costa un layer, così vedi perché le reti mobili dividono una convoluzione in due.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 9
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Calcola il campo recettivo di ogni stadio di una ResNet-18 e confrontalo con la dimensione degli oggetti in un dataset a tua scelta. **È fatto quando** sai dire quale stadio dovrebbe occuparsi degli oggetti piccoli, medi e grandi.

## Controlla di aver capito

**1. Ingresso 224×224, kernel 3, stride 2, padding 1. Uscita?**

- **A.** 224×224
- **B.** 112×112
- **C.** 111×111

<details>
<summary>Risposta</summary>

**B.** ⌊(224 + 2 − 3) / 2⌋ + 1 = 112.

</details>

**2. Tre convoluzioni 3×3 in fila vedono la stessa area di…**

- **A.** una 3×3
- **B.** una 9×9
- **C.** una 7×7, con meno parametri

<details>
<summary>Risposta</summary>

**C.** Ogni strato aggiunge 2 pixel: 3 → 5 → 7. E ci sono tre non linearità invece di una.

</details>

## Per approfondire

- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/)

---

[← 8. Quando la rete non impara](../../02-neural-networks-from-scratch/08-training-debugging/README.it.md) &nbsp;·&nbsp; [10. ResNet: come andare in profondità →](../10-resnet/README.it.md)
