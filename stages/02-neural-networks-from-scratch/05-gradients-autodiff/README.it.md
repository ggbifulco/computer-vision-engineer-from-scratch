[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Gradienti e autodiff da zero

Un motore di derivazione automatica in 50 righe: lo stesso principio di PyTorch.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff)

## Perché ti serve

Addestrare significa rispondere milioni di volte a una sola domanda: "se tocco questo peso, la loss sale o scende, e di quanto?". L'autodiff risponde per tutti i pesi insieme, al costo di poche volte il calcolo in avanti. Costruirlo una volta toglie il mistero a qualsiasi framework.

## Come funziona

Ogni operazione semplice conosce la propria derivata locale. Mentre calcoli in avanti, registri chi ha prodotto cosa: nasce un grafo. Poi lo percorri al contrario, e ogni nodo moltiplica il gradiente che riceve per la propria derivata locale e lo passa agli ingressi. Questa è la regola della catena, applicata nodo per nodo.

La discesa del gradiente usa il risultato: `peso -= learning_rate * gradiente`. Il learning rate è la lunghezza del passo. Troppo corto e non arrivi, troppo lungo e voli via.

## Costruiscilo

Il motore completo, verificato contro le differenze finite, e poi usato per trovare i parametri di una retta.

```python
import math

class Value:
    def __init__(self, data, parents=(), backward=lambda g: ()):
        self.data, self.grad = float(data), 0.0
        self.parents, self._backward = parents, backward

    def _wrap(x): return x if isinstance(x, Value) else Value(x)

    def __add__(self, o):
        o = Value._wrap(o)
        return Value(self.data + o.data, (self, o), lambda g: (g, g))

    def __mul__(self, o):
        o = Value._wrap(o)
        return Value(self.data * o.data, (self, o), lambda g: (g * o.data, g * self.data))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1 - t * t),))

    __radd__, __rmul__ = __add__, __mul__
    def __sub__(self, o): return self + Value._wrap(o) * -1

    def backward(self):
        order, seen = [], set()
        def visit(v):                       # topological order: inputs before outputs
            if id(v) in seen: return
            seen.add(id(v))
            for p in v.parents: visit(p)
            order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, g in zip(v.parents, v._backward(v.grad)):
                p.grad += g                 # sum over all paths

def f(a, b): return (a * b + a).tanh() * a

a, b = Value(0.5), Value(-0.3)
f(a, b).backward()
h = 1e-6
numeric = (f(Value(0.5 + h), b).data - f(Value(0.5 - h), b).data) / (2 * h)
print(f"autodiff {a.grad:.6f}   finite differences {numeric:.6f}")
assert abs(a.grad - numeric) < 1e-6

# Fit y = 3x + 1 by gradient descent
data = [(x / 5, 3 * x / 5 + 1) for x in range(-5, 6)]
w, c = Value(0.0), Value(0.0)
for step in range(200):
    loss = Value(0.0)
    for x, y in data:
        err = w * x + c - y
        loss = loss + err * err * (1 / len(data))
    w.grad = c.grad = 0.0                   # forget the previous step
    loss.backward()
    w.data -= 0.3 * w.grad
    c.data -= 0.3 * c.grad
print(f"w={w.data:.3f}  c={c.data:.3f}  loss={loss.data:.2e}")
```

Eseguilo: `python learn.py run 5`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
autodiff 0.646774   finite differences 0.646774
w=3.000  c=1.000  loss=2.66e-31
```

## In produzione

PyTorch fa la stessa cosa su tensori invece che su singoli numeri, con derivate scritte in C++ e CUDA. Per aggiornare i pesi quasi nessuno usa la discesa semplice: AdamW mantiene una media mobile dei gradienti e adatta il passo a ogni parametro. Il controllo con le differenze finite resta il test giusto ogni volta che scrivi un'operazione personalizzata: si chiama `torch.autograd.gradcheck`.

## Dove si rompe

- **Gradienti non azzerati.** Si accumulano da un passo all'altro. In PyTorch è il classico `zero_grad()` dimenticato.
- **Gradienti che svaniscono.** La derivata di `tanh` è al massimo 1 e di solito molto meno: venti layer in fila moltiplicano numeri piccoli e i primi layer smettono di imparare.
- **Operazioni non derivabili.** `argmax` e gli arrotondamenti interrompono il grafo. Il codice funziona, il gradiente è zero.

## Esercizio: Estendi il motore: exp, log, potenze

Il motore qui sotto conosce solo somma e prodotto. Aggiungi `exp`, `log` e potenze costanti, ciascuna con la propria derivata locale, poi costruisci una sigmoide usando quelle. I test confrontano ogni gradiente con le differenze finite, lo stesso controllo che dovresti usare sul tuo codice.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 5
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Aggiungi a `Value` le operazioni `exp`, `log` e la potenza, poi esprimi una sigmoide usando solo quelle. **È fatto quando** ogni operazione supera il confronto con le differenze finite in almeno cinque punti scelti a caso.

## Controlla di aver capito

**1. Perché in backward si scrive `grad +=` e non `grad =`?**

- **A.** Per velocità
- **B.** Una variabile usata più volte riceve contributi da ogni percorso
- **C.** Per evitare overflow

<details>
<summary>Risposta</summary>

**B.** La regola della catena somma i contributi di tutti i percorsi che portano all'uscita.

</details>

**2. La loss oscilla e poi diventa NaN. Prima mossa?**

- **A.** Aggiungere layer
- **B.** Più epoche
- **C.** Ridurre il learning rate

<details>
<summary>Risposta</summary>

**C.** Passi troppo lunghi scavalcano il minimo e rimbalzano sempre più in alto.

</details>

## Per approfondire

- [Andrej Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [PyTorch: Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)

---

[← 4. Geometria della fotocamera](../../01-seeing-like-a-machine/04-camera-geometry/README.it.md) &nbsp;·&nbsp; [6. Una rete neurale completa in NumPy →](../06-neural-network/README.it.md)
