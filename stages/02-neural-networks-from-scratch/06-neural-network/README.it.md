[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Una rete neurale completa in NumPy

Forward, backpropagation e training su dati non lineari, senza usare framework.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network)

## A cosa serve

Un modello lineare separa i dati con una retta, ma nella realtà una retta basta di rado. Una rete neurale impara prima a deformare lo spazio e poi a tracciare la retta nello spazio deformato. Scriverne una a mano, almeno una volta, ti dà le basi per capire davvero CNN e transformer.

## Come funziona

Un layer fa due cose: applica una trasformazione affine `z = xW + b` e poi una funzione non lineare, per esempio `ReLU(z) = max(0, z)`. Quando metti più layer in fila, ognuno lavora sulle feature prodotte da quello precedente.

Il backward ripercorre la stessa strada al contrario. Per un layer lineare bastano tre formule: il gradiente dei pesi è `xᵀ · g`, quello dei bias è la somma di `g` sul batch, quello da passare al layer precedente è `g · Wᵀ`. Se usi softmax e cross-entropy, il gradiente di partenza è sorprendentemente semplice: `probabilità - risposta giusta`.

## Scriviamo il codice

Lavoriamo su tre spirali intrecciate: un modello lineare non può separarle, mentre una rete con due layer nascosti ci riesce facilmente.

```python
import numpy as np
rng = np.random.default_rng(0)

def spirals(n=200, k=3):
    X, y = [], []
    for c in range(k):
        r = np.linspace(0.05, 1, n)
        t = 4 * r + c * 2 * np.pi / k + rng.normal(0, 0.15, n)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)]); y += [c] * n
    return np.concatenate(X), np.array(y)

class MLP:
    def __init__(self, sizes):
        # He init keeps the variance stable through ReLU layers
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.inputs = []                        # what each layer saw, needed by backward
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            self.inputs.append(x)
            x = x @ W + b
            if i < len(self.W) - 1: x = np.maximum(0, x)
        return x                                # logits (batch, classes)

    def step(self, x, y, lr):
        z = self.forward(x)
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
        for i in reversed(range(len(self.W))):
            x_in = self.inputs[i]
            g_prev = (g @ self.W[i].T) * (x_in > 0) if i > 0 else None
            self.W[i] -= lr * x_in.T @ g
            self.b[i] -= lr * g.sum(0)
            g = g_prev
        return loss

X, y = spirals()
order = rng.permutation(len(X)); X, y = X[order], y[order]
Xtr, ytr, Xte, yte = X[:480], y[:480], X[480:], y[480:]

for name, sizes in {"linear": [2, 3], "2 hidden layers": [2, 64, 64, 3]}.items():
    net = MLP(sizes)
    for epoch in range(400):
        for i in range(0, len(Xtr), 64):
            loss = net.step(Xtr[i:i+64], ytr[i:i+64], lr=0.2)
    acc = (net.forward(Xte).argmax(1) == yte).mean()
    print(f"{name:16s} test accuracy {acc:.2f}")
```

Per eseguirlo: `python learn.py run 6`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
linear           test accuracy 0.58
2 hidden layers  test accuracy 1.00
```

## In produzione

In PyTorch questa classe diventa un `nn.Sequential` di tre righe. A te restano le scelte: quante unità usare, quanta regolarizzazione, quando fermare il training. Se lavori con dati tabellari, prima di una rete prova il gradient boosting, che spesso va meglio con meno fatica. Le reti danno il massimo quando l'input è grezzo: pixel, audio, testo.

## Errori tipici

- **Input non scalati.** Se una feature va da 0 a 1 e un'altra da 0 a 100.000, la gradient descent procede a zigzag. Standardizza i dati usando media e deviazione standard calcolate solo sul training set.
- **ReLU morte.** Con un learning rate troppo alto alcuni neuroni finiscono stabilmente nella zona negativa e non si attivano più.
- **Overfitting.** Se l'accuracy è perfetta sul training set e mediocre sul test set, ti servono più dati, un po' di weight decay o un modello più piccolo.

## Esercizio: Una backpropagation verificata nei numeri

Calcola a mano la loss e i gradienti di una rete ReLU a due layer con regolarizzazione L2. Con un segno sbagliato la rete impara "quasi" lo stesso, quindi i test non guardano l'accuracy: confrontano ogni gradiente con le differenze finite.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 6
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Usa la stessa classe per riconoscere cifre scritte a mano (`sklearn.datasets.load_digits`). **Hai finito quando** superi il 95% su un test set che non hai mai usato per scegliere gli iperparametri e hai disegnato le curve di loss di training e validation.

## Mettiti alla prova

**1. Cosa succede se togli tutte le attivazioni non lineari da una rete profonda?**

- **A.** Diventa equivalente a un solo layer lineare
- **B.** Impara più in fretta
- **C.** Va in overflow

<details>
<summary>Risposta</summary>

**A.** Il prodotto di più matrici è ancora una matrice, quindi la profondità non aggiunge nulla.

</details>

**2. Perché non si inizializzano tutti i pesi a zero?**

- **A.** Perché la loss sarebbe negativa
- **B.** Perché i neuroni di un layer riceverebbero lo stesso gradiente e resterebbero identici
- **C.** Perché servirebbe più memoria

<details>
<summary>Risposta</summary>

**B.** Se non rompi la simmetria, cento neuroni valgono quanto uno.

</details>

## Per approfondire

- [Neural Networks and Deep Learning, Michael Nielsen](http://neuralnetworksanddeeplearning.com/)
- [TensorFlow Playground](https://playground.tensorflow.org/)

---

[← 5. Gradienti e autodiff da zero](../05-gradients-autodiff/README.it.md) &nbsp;·&nbsp; [7. Il training loop in PyTorch, riga per riga →](../07-pytorch-training-loop/README.it.md)
