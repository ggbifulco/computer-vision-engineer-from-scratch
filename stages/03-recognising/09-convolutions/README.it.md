[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Convoluzioni e receptive field

Usare gli stessi pesi su tutta l'immagine e calcolare quanto vede ogni neurone.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/convolutions)

## A cosa serve

Un layer fully connected con mille neuroni, su una foto a colori 224×224, ha 150 milioni di pesi e deve imparare da capo cos'è un bordo verticale in ogni posizione. La convoluzione sfrutta due proprietà delle immagini: i pixel vicini sono legati tra loro, e un gatto è un gatto ovunque si trovi.

## Come funziona

Un piccolo kernel scorre sull'immagine e usa gli **stessi pesi** dappertutto. Ogni kernel produce una feature map, che dice quanto un certo pattern è presente in ogni punto. Con tanti kernel ottieni tanti canali, e i layer successivi combinano pattern semplici in pattern sempre più complessi.

Ci sono tre formule da conoscere:
- **Dimensione**: `⌊(n + 2p − k) / s⌋ + 1`
- **Parametri**: `k · k · canali_in · canali_out + canali_out`
- **Receptive field**: a ogni layer cresce di `(k − 1) ×` il prodotto degli stride precedenti

L'ultima risponde a una domanda molto pratica: se l'oggetto è largo 200 pixel e il receptive field è di 60, il modello non potrà mai vederlo tutto intero.

## Scriviamo il codice

Scriviamo la convoluzione da zero e la verifichiamo con PyTorch. Poi calcoliamo il receptive field con la formula e lo misuriamo con i gradienti.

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

Per eseguirlo: `python learn.py run 9`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
matches PyTorch, output (8, 16, 16) parameters 224
dense layer with the same output size: 6291456
3 plain convs     formula 7, measured 7
with two strides  formula 21, measured 21
```

## In produzione

Sui dispositivi piccoli si usano le convoluzioni **depthwise separable**: prima una per ogni canale, poi una 1×1 che li combina. Con un kernel 3×3 costano circa 8-9 volte meno. Per vedere più lontano senza abbassare la risoluzione c'è la dilation, che allarga il kernel lasciando degli spazi vuoti. Tieni presente che il receptive field effettivo è più piccolo di quello teorico, perché i pixel centrali pesano di più.

## Errori tipici

- **Dare per scontata l'invarianza alla traslazione.** Con gli stride, basta spostare l'immagine di un pixel per cambiare la predizione. La data augmentation aiuta.
- **Dimensioni che non tornano** tra encoder e decoder, quando il lato non è divisibile per 32.
- **Effetti ai bordi.** Il padding con zeri crea una cornice artificiale che il modello impara a riconoscere.

## Esercizio: Pooling, convoluzione trasposta e costo di un layer

Completa gli elementi di base di una CNN: il max pooling, la convoluzione trasposta che aumenta la risoluzione e una funzione che calcola quanto costa un layer. Capirai perché le reti per dispositivi mobili dividono una convoluzione in due.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 9
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Calcola il receptive field di ogni stadio di una ResNet-18 e confrontalo con le dimensioni degli oggetti in un dataset a tua scelta. **Hai finito quando** sai dire quale stadio è più adatto agli oggetti piccoli, medi e grandi.

## Mettiti alla prova

**1. Input 224×224, kernel 3, stride 2, padding 1. Quanto misura l'output?**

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
- **C.** una 7×7, ma con meno parametri

<details>
<summary>Risposta</summary>

**C.** Ogni layer aggiunge 2 pixel: 3 → 5 → 7. E ci sono tre non linearità invece di una.

</details>

## Per approfondire

- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/)

---

[← 8. Cosa fare quando la rete non impara](../../02-neural-networks-from-scratch/08-training-debugging/README.it.md) &nbsp;·&nbsp; [10. ResNet: come addestrare reti profonde →](../10-resnet/README.it.md)
