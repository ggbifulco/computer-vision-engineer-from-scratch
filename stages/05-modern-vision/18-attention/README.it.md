[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# L'attention, un tensore alla volta

Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/attention)

## A cosa serve

Nella frase "la banca ha alzato i tassi" la parola "banca" si capisce grazie a "tassi". Un layer che elabora i token uno per uno non ha modo di accorgersene. Con l'attention ogni elemento raccoglie informazioni dagli altri e impara da solo a quali dare peso. Funziona con le parole, ma anche con i pezzi di un'immagine o con i frame di un video.

## Come funziona

Da ogni token si ricavano tre vettori. La **query** descrive cosa sta cercando, la **key** descrive cosa può offrire, il **value** è il contenuto vero e proprio. Confrontando query e key si ottiene un punteggio, la softmax trasforma i punteggi in pesi e l'output è la media dei value, pesata con quei valori.

- **Maschera causale.** Un modello che genera testo non può vedere i token futuri: il loro punteggio viene messo a meno infinito, quindi il peso diventa zero.
- **Multi-head.** Il vettore viene diviso in più parti e ognuna calcola la propria attention. Una head può seguire la sintassi, un'altra i riferimenti.
- **Posizione.** L'attention, da sola, non tiene conto dell'ordine. L'informazione sulla posizione va aggiunta, e oggi lo si fa quasi sempre ruotando query e key (RoPE).

## Scriviamo il codice

Scriviamo la multi-head attention in NumPy e facciamo due controlli che chiariscono più di tante spiegazioni: i pesi devono sommare a uno e, se cambi un token futuro, quelli passati non devono cambiare.

```python
import numpy as np
rng = np.random.default_rng(0)

def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)

class MultiHeadAttention:
    def __init__(self, d, heads):
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                                   # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.h, self.dk).transpose(1, 0, 2)

    def __call__(self, x, causal=True):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)       # (heads, n, n)
        if causal:
            n = len(x)
            scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf  # hide the future
        w = softmax(scores)
        out = (w @ v).transpose(1, 0, 2).reshape(x.shape)           # glue heads back
        return out @ self.Wo, w

attn = MultiHeadAttention(d=32, heads=4)
x = rng.normal(size=(6, 32))                              # 6 tokens
out, w = attn(x)
assert np.allclose(w.sum(-1), 1)

changed = x.copy(); changed[5] += 10                      # tamper with the last token
out2, _ = attn(changed)
print("past untouched :", np.allclose(out[:5], out2[:5]))
print("last one moved :", not np.allclose(out[5], out2[5]))
print("head 0 weights\n", w[0].round(2))
```

Per eseguirlo: `python learn.py run 18`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
past untouched : True
last one moved : True
head 0 weights
 [[1.   0.   0.   0.   0.   0.  ]
 [0.87 0.13 0.   0.   0.   0.  ]
 [0.7  0.08 0.22 0.   0.   0.  ]
 [0.14 0.26 0.46 0.14 0.   0.  ]
 [0.23 0.23 0.02 0.17 0.35 0.  ]
 [0.15 0.05 0.49 0.19 0.03 0.09]]
```

## In produzione

Nei progetti veri si chiama `torch.nn.functional.scaled_dot_product_attention`, che sceglie da sola l'implementazione più efficiente. In generazione, key e value dei token già visti si conservano in una **KV cache**, altrimenti a ogni nuovo token bisognerebbe ricalcolare tutto. Su un server LLM quella cache occupa buona parte della memoria, ed è il motivo per cui molti modelli condividono key e value tra gruppi di head.

## Errori tipici

- **Maschera sfasata di una posizione.** Il modello vede la risposta, la loss crolla in modo sospetto e il testo generato non ha senso.
- **Padding non mascherato.** I token vuoti si prendono una parte dell'attention e il risultato finisce per dipendere dalla lunghezza degli altri esempi del batch.
- **Usare i pesi come spiegazione.** Ti dicono dove passa l'informazione, non perché il modello ha deciso in quel modo.

## Esercizio: La KV cache

Quando genera un token alla volta, un transformer scritto in modo ingenuo ricalcola ogni volta tutto dall'inizio. Implementa la causal attention, poi una versione che riceve solo i token nuovi e riutilizza key e value già calcolati. I risultati sono identici, il lavoro è molto meno.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 18
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Aggiungi una KV cache, cioè una funzione che elabora un token alla volta riutilizzando key e value precedenti. **Hai finito quando** l'output coincide, a meno della precisione numerica, con quello calcolato sull'intera sequenza in una volta sola.

## Mettiti alla prova

**1. Perché si divide per la radice di d?**

- **A.** Perché i punteggi crescono con d e saturano la softmax
- **B.** Per risparmiare memoria
- **C.** Per rendere simmetrica la matrice

<details>
<summary>Risposta</summary>

**A.** Quando la softmax è satura i gradienti sono quasi nulli e il training si blocca.

</details>

**2. Se raddoppi la lunghezza della sequenza, il costo della matrice di attention…**

- **A.** raddoppia
- **B.** resta uguale
- **C.** quadruplica

<details>
<summary>Risposta</summary>

**C.** Ogni token guarda tutti gli altri, quindi il costo è n × n.

</details>

## Per approfondire

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

[← 17. Tracking: seguire gli oggetti nel video](../../04-locating-and-following/17-tracking/README.it.md) &nbsp;·&nbsp; [19. Vision Transformer →](../19-vision-transformer/README.it.md)
