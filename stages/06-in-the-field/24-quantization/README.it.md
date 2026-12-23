[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Quantizzazione: gli stessi pesi in meno bit

Scale, zero point e calibrazione per avere modelli più piccoli e veloci.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization)

## A cosa serve

Spesso il limite di un modello non è la potenza di calcolo, ma la memoria e la velocità con cui la si legge. Passando da 16 a 4 bit i pesi occupano un quarto dello spazio: può essere la differenza tra una GPU da data center e un portatile, o tra 5 e 30 fps su una videocamera.

## Come funziona

Quantizzare significa rappresentare i numeri reali con pochi livelli interi: `intero = round(valore / scala)`. Per tornare indietro si moltiplica per la scala. L'errore massimo è pari a mezza scala, quindi l'obiettivo è scegliere scale più piccole possibile.

- **Simmetrica**: lo zero reale coincide con lo zero intero. Va bene per i pesi.
- **Asimmetrica**: aggiunge uno *zero point*, utile quando le attivazioni sono solo positive.
- **Granularità**: una scala per tensore, per canale o per gruppi di pesi. Più è fine, più è precisa.
- **Dopo il training (PTQ)**: è veloce e richiede qualche centinaio di esempi per calibrare le attivazioni.
- **Durante il training (QAT)**: simula l'arrotondamento e recupera qualità quando la PTQ non basta.

## Scriviamo il codice

Misuriamo l'effetto della granularità su una matrice in cui un canale ha valori molto più grandi degli altri, cosa che nelle reti vere capita spesso.

```python
import numpy as np
rng = np.random.default_rng(0)

def quantize(w, bits, axis=None):
    qmax = 2 ** (bits - 1) - 1                              # 127 for int8, 7 for int4
    peak = np.abs(w).max() if axis is None else np.abs(w).max(axis=axis, keepdims=True)
    scale = peak / qmax
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale

def grouped(w, bits, size=32):                              # one scale per 32 consecutive weights
    q, s = quantize(w.reshape(-1, size), bits, axis=1)
    return (q * s).reshape(w.shape)

W = rng.normal(0, 0.05, (256, 256))
W[7] *= 40                                                  # one loud output channel
x = rng.normal(size=(1000, 256))
quiet = np.arange(256) != 7
ref = (x @ W.T)[:, quiet]

def error(W_hat): return np.linalg.norm((x @ W_hat.T)[:, quiet] - ref) / np.linalg.norm(ref)

for bits in (8, 4):
    qt, st = quantize(W, bits); qc, sc = quantize(W, bits, axis=1)
    print(f"int{bits}: error on normal channels  per-tensor {error(qt * st):6.1%}   "
          f"per-channel {error(qc * sc):6.1%}   groups of 32 {error(grouped(W, bits)):6.1%}")
```

Con una sola scala il canale anomalo rovina tutti gli altri, e a 4 bit li azzera del tutto. Una scala per canale risolve il problema a 8 bit. A 4 bit l'errore resta sensibile, ma si riduce dividendo i pesi in gruppi più piccoli: ecco perché i formati a 4 bit lavorano quasi sempre così.

Per eseguirlo: `python learn.py run 24`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
int8: error on normal channels  per-tensor  22.8%   per-channel   0.7%   groups of 32   0.5%
int4: error on normal channels  per-tensor 100.0%   per-channel  12.8%   groups of 32   9.8%
```

## In produzione

Non serve scrivere kernel tuoi: per PyTorch c'è `torchao`, in cui stanno confluendo le vecchie API `torch.ao.quantization`; per CPU ed edge ci sono gli strumenti di ONNX Runtime; per llama.cpp c'è il formato GGUF. Valuta il risultato **sul tuo task** e non sulla perplexity, perché i modelli quantizzati a volte peggiorano proprio in matematica, codice e lingue meno diffuse. E misura la velocità reale: se l'hardware non ha le istruzioni adatte, meno bit non vuol dire più veloce.

## Errori tipici

- **Calibrare con dati poco rappresentativi.** Se calibri con immagini diurne e poi la telecamera lavora di notte, le scale sono sbagliate.
- **Quantizzare tutto.** Il primo e l'ultimo layer sono spesso delicati, e lasciarli a una precisione più alta costa poco.
- **Contare solo i pesi.** In un LLM con un contesto lungo la KV cache può occupare più memoria dei pesi quantizzati.

## Esercizio: Quantizzazione con zero point

I pesi sono distribuiti in modo quasi simmetrico intorno allo zero, le attivazioni dopo una ReLU no: con un intervallo simmetrico sprecheresti metà dei valori disponibili. Implementa la quantizzazione affine, in cui lo zero reale va rappresentato in modo **esatto**, poi moltiplica due matrici di interi e ricava il risultato reale.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 24
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Quantizza un tuo modello a 8 bit e, se il runtime lo permette, anche a 4. **Hai finito quando** hai una tabella con dimensione, latenza al 95° percentile e metrica del task, più cinque esempi in cui la versione quantizzata sbaglia e l'originale no.

## Mettiti alla prova

**1. Quanta memoria occupano, più o meno, i pesi di un modello da 7 miliardi di parametri a 4 bit?**

- **A.** 28 GB
- **B.** 14 GB
- **C.** 3,5 GB

<details>
<summary>Risposta</summary>

**C.** 7 miliardi × mezzo byte. In generazione va aggiunta la KV cache.

</details>

**2. Perché usare una scala per canale è meglio che usarne una sola?**

- **A.** Perché basterebbe un canale con valori grandi per rovinare la precisione di tutti gli altri
- **B.** Perché occupa meno spazio
- **C.** Perché è l'unica supportata

<details>
<summary>Risposta</summary>

**A.** La scala si adatta al valore massimo, quindi un outlier spreca quasi tutti i livelli disponibili.

</details>

## Per approfondire

- [Hugging Face: Quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

[← 23. Vision-language model nella pratica](../../05-modern-vision/23-vision-language-models/README.it.md) &nbsp;·&nbsp; [25. Dalla GPU ai dispositivi edge con ONNX →](../25-onnx-edge/README.it.md)
