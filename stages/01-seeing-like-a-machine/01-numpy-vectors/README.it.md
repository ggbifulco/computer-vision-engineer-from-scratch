[Computer Vision Engineer from scratch](../../../README.it.md) / [Vedere come una macchina](../README.it.md)

# Pensare in vettori con NumPy

Shape, broadcasting e operazioni vettoriali: la grammatica in cui è scritto tutto il resto.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors)

## Perché ti serve

Un modello è una catena di operazioni su array. Chi ragiona "per ogni elemento, fai…" scrive codice lento e pieno di indici; chi ragiona per shape legge un'architettura come una frase. La maggior parte dei bug che incontrerai non sarà matematica: sarà un asse al posto di un altro.

## Come funziona

Tre idee bastano per quasi tutto.

- **Shape come contratto.** `(batch, feature)` dice cosa significa ogni asse. Scrivilo nei commenti: è documentazione che si può verificare.
- **Broadcasting.** Due shape si confrontano da destra verso sinistra. Due dimensioni sono compatibili se sono uguali o se una vale 1; quella che vale 1 si ripete, senza copiare memoria.
- **Riduzioni.** `sum`, `mean`, `max` eliminano un asse. Con `keepdims=True` l'asse resta con dimensione 1, pronto per il broadcasting successivo.

Il trucco da ricordare: inserire un asse di dimensione 1 trasforma "confronta ogni riga di A con ogni riga di B" in una singola sottrazione.

## Costruiscilo

Calcoliamo le distanze tra tutte le coppie di punti in due modi, poi usiamo il risultato per un classificatore nearest neighbour completo.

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

Eseguilo: `python learn.py run 1`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
loop 0.594s   vectorised 0.017s
accuracy 0.86
```

## In produzione

La versione vettoriale alloca un array `(n, m, d)`: con 100.000 punti per lato non entra in memoria. In produzione si usa l'identità `|a-b|² = |a|² + |b|² - 2a·b`, che richiede solo una moltiplicazione tra matrici, e si procede a blocchi. È la stessa operazione che un database vettoriale esegue quando cerchi un embedding.

## Dove si rompe

- **Broadcasting silenzioso.** `(n,) - (n, 1)` produce `(n, n)` senza alcun errore. Se una loss è stranamente piatta, stampa le shape.
- **View o copia.** Uno slice condivide la memoria con l'originale: modificarlo modifica la sorgente. L'indicizzazione con una lista invece copia.
- **Tipi interi.** Le immagini arrivano in `uint8`: `200 + 100` fa 44. Converti in float prima di fare calcoli.

## Esercizio: I vicini più prossimi senza far esplodere la memoria

La versione con il broadcasting crea un array `(n, m, d)`: con 5.000 punti per lato e 128 dimensioni sono 25 GB. Usa `|a-b|² = |a|² + |b|² - 2a·b`, poi trova i punti più vicini senza ordinare tutto.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 1
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Riscrivi `dist_vec` con l'identità qui sopra, senza mai creare un array a tre dimensioni. **È fatto quando** `np.allclose` conferma lo stesso risultato e con `n = m = 5000` il codice gira senza superare 1 GB di memoria. Attenzione ai valori negativi minuscoli sotto la radice.

## Controlla di aver capito

**1. A ha shape (32, 1, 8) e B ha shape (5, 8). Che shape ha A + B?**

- **A.** Errore: shape incompatibili
- **B.** (32, 5, 8)
- **C.** (32, 8)

<details>
<summary>Risposta</summary>

**B.** Si allinea da destra: 8 con 8, 1 si espande a 5, e la dimensione mancante di B diventa 32.

</details>

**2. Perché sottrarre una media di shape (n,) da una matrice (n, d) è pericoloso?**

- **A.** È lento
- **B.** Perde precisione
- **C.** Se n = d non dà errore ma sottrae sull'asse sbagliato

<details>
<summary>Risposta</summary>

**C.** Il broadcasting allinea (n,) con l'ultimo asse. Con keepdims=True l'intenzione è esplicita.

</details>

## Per approfondire

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)

---

[2. Cos'è un'immagine per una macchina →](../02-image-fundamentals/README.it.md)
