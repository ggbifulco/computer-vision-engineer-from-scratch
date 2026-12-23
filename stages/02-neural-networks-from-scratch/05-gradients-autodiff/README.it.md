[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Gradienti e autodiff da zero

Un motore di differenziazione automatica in 50 righe, basato sullo stesso principio di PyTorch.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff)

## A cosa serve

Durante il training ti fai la stessa domanda milioni di volte: se tocco questo peso, la loss sale o scende? E di quanto? L'autodiff risponde per tutti i pesi insieme, a un costo di poche volte superiore a quello del forward. Una volta che ne hai scritto uno, nessun framework ti sembrerà più misterioso.

## Come funziona

Ogni operazione elementare conosce la propria derivata locale. Durante il forward tieni traccia di quale operazione ha prodotto ogni valore, e così costruisci un grafo. Poi lo percorri al contrario: ogni nodo moltiplica il gradiente che riceve per la propria derivata locale e passa il risultato ai suoi input. È la chain rule, applicata un nodo alla volta.

A quel punto entra in gioco la gradient descent: `peso -= learning_rate * gradiente`. Il learning rate è la lunghezza del passo: se è troppo piccolo non arrivi mai, se è troppo grande il training diverge.

## Scriviamo il codice

Scriviamo il motore completo, lo verifichiamo con le differenze finite e lo usiamo per trovare i parametri di una retta.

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

Per eseguirlo: `python learn.py run 5`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
autodiff 0.646774   finite differences 0.646774
w=3.000  c=1.000  loss=2.66e-31
```

## In produzione

PyTorch fa la stessa cosa, ma su tensori invece che su singoli numeri e con derivate scritte in C++ e CUDA. Per aggiornare i pesi quasi nessuno usa la gradient descent semplice: AdamW tiene una media mobile dei gradienti e adatta il passo a ogni parametro. Il confronto con le differenze finite resta comunque il test da fare ogni volta che scrivi un'operazione custom, e in PyTorch lo trovi già pronto in `torch.autograd.gradcheck`.

## Errori tipici

- **Gradienti non azzerati.** Si accumulano da uno step all'altro. In PyTorch è il classico `zero_grad()` dimenticato.
- **Vanishing gradient.** La derivata di `tanh` arriva al massimo a 1 e di solito è molto più bassa. Con venti layer in fila moltiplichi tanti numeri piccoli, e i primi layer smettono di imparare.
- **Operazioni non derivabili.** `argmax` e gli arrotondamenti interrompono il grafo: il codice gira, ma il gradiente è zero.

## Esercizio: Estendere l'autodiff: exp, log e potenze

Il motore qui sotto conosce solo somma e prodotto. Aggiungi `exp`, `log` e le potenze con esponente costante, ognuna con la sua derivata locale, poi usale per costruire una sigmoide. I test confrontano ogni gradiente con le differenze finite: è lo stesso controllo che dovresti fare sul tuo codice.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 5
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Aggiungi a `Value` le operazioni `exp`, `log` e l'elevamento a potenza, poi scrivi una sigmoide usando solo quelle. **Hai finito quando** ogni operazione supera il confronto con le differenze finite in almeno cinque punti scelti a caso.

## Mettiti alla prova

**1. Perché nel backward si scrive `grad +=` e non `grad =`?**

- **A.** Per andare più veloci
- **B.** Perché una variabile usata più volte riceve un contributo da ogni percorso
- **C.** Per evitare l'overflow

<details>
<summary>Risposta</summary>

**B.** La chain rule somma i contributi di tutti i percorsi che portano all'output.

</details>

**2. La loss oscilla e poi diventa NaN. Qual è la prima cosa da provare?**

- **A.** Aggiungere layer
- **B.** Aumentare le epoche
- **C.** Abbassare il learning rate

<details>
<summary>Risposta</summary>

**C.** Se i passi sono troppo lunghi, l'optimizer scavalca il minimo e rimbalza sempre più in alto.

</details>

## Per approfondire

- [Andrej Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [PyTorch: Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)

---

[← 4. La geometria della fotocamera](../../01-seeing-like-a-machine/04-camera-geometry/README.it.md) &nbsp;·&nbsp; [6. Una rete neurale completa in NumPy →](../06-neural-network/README.it.md)
