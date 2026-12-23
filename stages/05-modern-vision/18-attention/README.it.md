[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# L'attenzione, un tensore alla volta

Query, key, value, maschera causale e più teste: il cuore di ogni transformer.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/attention)

## Perché ti serve

In "la banca ha alzato i tassi", la parola "banca" prende senso da "tassi". Un layer che elabora i token uno per uno non può saperlo. L'attenzione lascia che ogni elemento raccolga informazioni dagli altri e impari da solo quali contano. Vale per le parole, per i pezzi di un'immagine, per i fotogrammi di un video.

## Come funziona

Ogni token produce tre vettori. La **query** è la domanda che pone, la **key** è l'etichetta con cui si presenta, il **value** è il contenuto che offre. Il confronto tra query e key dà un punteggio, la softmax trasforma i punteggi in pesi, e l'uscita è la media dei value con quei pesi.

- **Maschera causale.** Un modello che genera testo non può guardare i token futuri: i loro punteggi diventano meno infinito, quindi peso zero.
- **Più teste.** Si divide il vettore in parti e ognuna fa la propria attenzione. Una può seguire la sintassi, un'altra i riferimenti.
- **Posizione.** L'attenzione da sola ignora l'ordine. Va aggiunta un'informazione di posizione, oggi quasi sempre con rotazioni applicate a query e key (RoPE).

## Costruiscilo

Attenzione multi-testa in NumPy, con due verifiche che valgono più di qualsiasi spiegazione: i pesi sommano a uno e cambiare il futuro non cambia il passato.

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

Eseguilo: `python learn.py run 18`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Nei progetti reali chiami `torch.nn.functional.scaled_dot_product_attention`, che sceglie l'implementazione più efficiente disponibile. In generazione, key e value dei token già visti si conservano in una **KV cache**: senza, ogni nuovo token ricalcolerebbe tutto. Quella cache è il principale consumatore di memoria di un server LLM e spiega perché molti modelli condividono key e value tra gruppi di teste.

## Dove si rompe

- **Maschera sbagliata di una posizione.** Il modello vede la risposta, la loss crolla in modo sospetto e la generazione è spazzatura.
- **Padding non mascherato.** I token vuoti assorbono attenzione e i risultati dipendono dalla lunghezza degli altri esempi nel batch.
- **Leggere i pesi come spiegazioni.** Mostrano dove passa l'informazione, non perché il modello ha deciso.

## Esercizio: La KV cache

Generando un token alla volta, un transformer ingenuo ricalcola tutto dall'inizio. Implementa l'attenzione causale, poi una versione che riceve solo i token nuovi e riusa key e value già visti. Stessi numeri, molto meno lavoro.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 18
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Aggiungi una KV cache: una funzione che elabora un token alla volta riusando key e value precedenti. **È fatto quando** l'uscita coincide, entro la precisione numerica, con quella calcolata sull'intera sequenza in un colpo solo.

## Controlla di aver capito

**1. Perché si divide per la radice di d?**

- **A.** Perché i punteggi crescono con d e saturano la softmax
- **B.** Per risparmiare memoria
- **C.** Per rendere simmetrica la matrice

<details>
<summary>Risposta</summary>

**A.** Con una softmax saturata i gradienti sono quasi nulli e l'addestramento si blocca.

</details>

**2. Raddoppi la lunghezza della sequenza. Il costo della matrice di attenzione…**

- **A.** raddoppia
- **B.** resta uguale
- **C.** quadruplica

<details>
<summary>Risposta</summary>

**C.** Ogni token guarda ogni altro token: n × n.

</details>

## Per approfondire

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

[← 17. Tracking: la stessa auto, fotogramma dopo fotogramma](../../04-locating-and-following/17-tracking/README.it.md) &nbsp;·&nbsp; [19. Vision Transformer →](../19-vision-transformer/README.it.md)
