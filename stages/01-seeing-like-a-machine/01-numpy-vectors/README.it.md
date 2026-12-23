[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# NumPy: ragionare per vettori

Shape, broadcasting e operazioni vettoriali: le basi per leggere e scrivere qualsiasi codice di machine learning.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors)

## A cosa serve

Un modello, in fondo, è una sequenza di operazioni su array. Se ragioni elemento per elemento finisci per scrivere cicli lenti e pieni di indici; se ragioni per shape, riesci a leggere un'architettura quasi come se fosse testo. E la maggior parte dei bug che incontrerai non avrà a che fare con la matematica, ma con un asse usato al posto di un altro.

## Come funziona

Per gestire quasi tutti i casi bastano tre concetti.

- **La shape è un contratto.** `(batch, feature)` dice che cosa rappresenta ogni asse. Scrivilo nei commenti: è documentazione che puoi verificare con una riga di codice.
- **Broadcasting.** NumPy confronta le shape da destra verso sinistra. Due dimensioni sono compatibili se sono uguali oppure se una delle due vale 1: in quel caso viene ripetuta, senza occupare altra memoria.
- **Riduzioni.** `sum`, `mean` e `max` eliminano un asse. Con `keepdims=True` l'asse rimane, con dimensione 1, ed è già pronto per il broadcasting successivo.

Il trucco che userai più spesso è aggiungere un asse di dimensione 1: così il confronto tra ogni riga di A e ogni riga di B diventa una semplice sottrazione.

## Scriviamo il codice

Calcoliamo in due modi le distanze tra tutte le coppie di punti, poi usiamo il risultato per costruire un classificatore nearest neighbour completo.

```python
import numpy as np
from time import perf_counter

rng = np.random.default_rng(0)
A = rng.normal(size=(500, 16))   # (n, d)
B = rng.normal(size=(400, 16))   # (m, d)

def dist_loop(A, B):
    out = np.empty((len(A), len(B)))
    for i in range(len(A)):
        for j in range(len(B)):
            out[i, j] = np.sqrt(((A[i] - B[j]) ** 2).sum())
    return out

def dist_vec(A, B):
    diff = A[:, None, :] - B[None, :, :]      # (n, 1, d) - (1, m, d) -> (n, m, d)
    return np.sqrt((diff ** 2).sum(axis=-1))  # (n, m)

t0 = perf_counter(); slow = dist_loop(A, B)
t1 = perf_counter(); fast = dist_vec(A, B)
t2 = perf_counter()
assert np.allclose(slow, fast)
print(f"loop {t1 - t0:.3f}s   vectorised {t2 - t1:.3f}s")

# 1-nearest-neighbour: two blobs, no training step at all
X = np.concatenate([rng.normal(-1, 1, (200, 2)), rng.normal(1, 1, (200, 2))])
y = np.repeat([0, 1], 200)
test = np.concatenate([rng.normal(-1, 1, (50, 2)), rng.normal(1, 1, (50, 2))])
truth = np.repeat([0, 1], 50)
pred = y[dist_vec(test, X).argmin(axis=1)]    # index of the closest training point
print("accuracy", (pred == truth).mean())
```

Per eseguirlo: `python learn.py run 1`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
loop 0.594s   vectorised 0.017s
accuracy 0.86
```

## In produzione

La versione vettoriale alloca un array `(n, m, d)`, che con 100.000 punti per lato non entra in memoria. In produzione si sfrutta l'identità `|a-b|² = |a|² + |b|² - 2a·b`, che richiede una sola moltiplicazione tra matrici, e si lavora a blocchi. È la stessa operazione che fa un database vettoriale quando cerchi un embedding.

## Errori tipici

- **Broadcasting involontario.** `(n,) - (n, 1)` restituisce una matrice `(n, n)` senza dare errore. Se una loss resta stranamente piatta, per prima cosa stampa le shape.
- **View e copie.** Uno slice condivide la memoria con l'array originale, quindi se lo modifichi cambi anche quello. Se invece indicizzi con una lista, ottieni una copia.
- **Tipi interi.** Le immagini di solito arrivano in `uint8`, dove `200 + 100` fa 44. Convertile in float prima di fare qualsiasi calcolo.

## Esercizio: Nearest neighbour senza esaurire la memoria

La versione con il broadcasting crea un array `(n, m, d)`: con 5.000 punti per parte e 128 dimensioni sono 25 GB. Usa invece `|a-b|² = |a|² + |b|² - 2a·b`, poi trova i punti più vicini senza ordinare tutto l'array.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 1
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Riscrivi `dist_vec` usando l'identità vista sopra, senza mai creare un array a tre dimensioni. **Hai finito quando** `np.allclose` conferma che il risultato è lo stesso e, con `n = m = 5000`, il codice resta sotto 1 GB di memoria. Occhio ai valori negativi piccolissimi che possono finire sotto la radice.

## Mettiti alla prova

**1. A ha shape (32, 1, 8) e B ha shape (5, 8). Che shape ha A + B?**

- **A.** Errore: le shape sono incompatibili
- **B.** (32, 5, 8)
- **C.** (32, 8)

<details>
<summary>Risposta</summary>

**B.** Le shape si allineano partendo da destra: 8 con 8, l'1 si espande a 5 e la dimensione che manca a B diventa 32.

</details>

**2. Perché è rischioso sottrarre una media di shape (n,) da una matrice (n, d)?**

- **A.** Perché è lento
- **B.** Perché si perde precisione
- **C.** Perché, se n = d, non dà errore ma sottrae lungo l'asse sbagliato

<details>
<summary>Risposta</summary>

**C.** Il broadcasting allinea (n,) con l'ultimo asse. Con keepdims=True invece si capisce subito cosa volevi fare.

</details>

## Per approfondire

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)

---

[2. Come una macchina vede un'immagine →](../02-image-fundamentals/README.it.md)
