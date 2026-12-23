[Computer Vision Engineer from scratch](../../../README.it.md) / [Sul campo](../README.it.md)

# Quantizzazione: gli stessi pesi in meno bit

Scale, zero point e calibrazione per modelli più piccoli e veloci.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization)

## Perché ti serve

Un modello spesso è limitato dalla memoria e dalla banda, non dal calcolo. Passare da 16 a 4 bit riduce i pesi a un quarto: può essere la differenza tra una GPU da data center e un portatile, o tra 5 e 30 fotogrammi al secondo su una videocamera.

## Come funziona

Quantizzare significa mappare numeri reali su pochi livelli interi: `intero = round(valore / scala)`. Per tornare indietro si moltiplica per la scala. L'errore massimo è mezza scala, quindi tutto sta nello scegliere scale piccole.

- **Simmetrica**: lo zero reale è lo zero intero. Adatta ai pesi.
- **Asimmetrica**: aggiunge uno *zero point*, utile per attivazioni solo positive.
- **Granularità**: per tensore, per canale o per gruppi di pesi. Più fine, più precisa.
- **Dopo l'addestramento (PTQ)**: rapida, richiede qualche centinaio di esempi per calibrare le attivazioni.
- **Durante l'addestramento (QAT)**: simula l'arrotondamento e recupera qualità quando PTQ non basta.

## Costruiscilo

Misuriamo l'effetto della granularità su una matrice in cui un canale ha valori molto più grandi degli altri, situazione comune nelle reti vere.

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

Con una sola scala il canale rumoroso rovina gli altri, e a 4 bit li azzera del tutto. Una scala per canale risolve il problema a 8 bit. A 4 bit resta un errore sensibile, che i gruppi più piccoli riducono: per questo i formati a 4 bit usano quasi sempre gruppi.

Eseguilo: `python learn.py run 24`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
int8: error on normal channels  per-tensor  22.8%   per-channel   0.7%   groups of 32   0.5%
int4: error on normal channels  per-tensor 100.0%   per-channel  12.8%   groups of 32   9.8%
```

## In produzione

Non scrivere kernel tuoi: usa `torchao` in PyTorch (le vecchie API `torch.ao.quantization` vi stanno confluendo), le funzioni di ONNX Runtime per CPU ed edge, i formati GGUF per llama.cpp. Valuta **sul tuo compito**, non sulla perplexity: i modelli quantizzati a volte peggiorano proprio su matematica, codice e lingue meno rappresentate. E misura la velocità reale: meno bit non significa più veloce se l'hardware non ha istruzioni adatte.

## Dove si rompe

- **Calibrare con dati non rappresentativi.** Immagini diurne in calibrazione, telecamera notturna in produzione: le scale sono sbagliate.
- **Quantizzare tutto.** Primo e ultimo layer sono spesso sensibili: lasciarli a precisione maggiore costa poco.
- **Contare solo i pesi.** In un LLM con contesto lungo la KV cache può superare i pesi quantizzati.

## Esercizio: Interi con uno zero point

I pesi sono circa simmetrici attorno allo zero, le attivazioni dopo una ReLU no: un intervallo simmetrico spreca metà dei codici. Implementa la quantizzazione affine, in cui lo zero reale va rappresentato **esattamente**, poi moltiplica due matrici di interi e ricava il risultato reale.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 24
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Quantizza un tuo modello a 8 bit e, se il runtime lo consente, a 4. **È fatto quando** hai una tabella con dimensione, latenza al 95° percentile e metrica del compito, più cinque esempi in cui la versione ridotta sbaglia e l'originale no.

## Controlla di aver capito

**1. Quanta memoria occupano circa i pesi di un modello da 7 miliardi di parametri a 4 bit?**

- **A.** 28 GB
- **B.** 14 GB
- **C.** 3,5 GB

<details>
<summary>Risposta</summary>

**C.** 7 miliardi × mezzo byte. A questo si aggiunge la KV cache durante la generazione.

</details>

**2. Perché una scala per canale è meglio di una unica?**

- **A.** Un solo canale con valori grandi rovinerebbe la precisione di tutti
- **B.** Occupa meno spazio
- **C.** È l'unica supportata

<details>
<summary>Risposta</summary>

**A.** La scala si adatta al valore massimo: un outlier spreca quasi tutti i livelli.

</details>

## Per approfondire

- [Hugging Face: Quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

[← 23. Modelli visione-linguaggio in pratica](../../05-modern-vision/23-vision-language-models/README.it.md) &nbsp;·&nbsp; [25. Dalla GPU al dispositivo: ONNX ed edge →](../25-onnx-edge/README.it.md)
