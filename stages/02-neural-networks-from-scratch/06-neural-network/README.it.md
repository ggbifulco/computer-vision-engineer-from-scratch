[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Una rete neurale completa in NumPy

Forward, backprop e addestramento su dati non lineari, senza framework.

[English](README.md) · Italiano &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network)

## Perché ti serve

Un modello lineare separa i dati con una riga dritta. Il mondo raramente collabora. Una rete neurale impara prima a deformare lo spazio, poi traccia la riga dritta in quello spazio deformato. Scriverla una volta a mano ti dà il modello mentale con cui leggerai CNN e transformer.

## Come funziona

Un layer fa due cose: una trasformazione affine `z = xW + b` e una non linearità, per esempio `ReLU(z) = max(0, z)`. Impilandone diversi, ognuno lavora sulle feature inventate dal precedente.

Il backward segue lo stesso percorso al contrario. Per un layer lineare bastano tre formule: il gradiente dei pesi è `xᵀ · g`, quello dei bias è la somma di `g` sul batch, quello da passare indietro è `g · Wᵀ`. Con softmax e cross-entropy il gradiente iniziale è sorprendentemente semplice: `probabilità - risposta giusta`.

## Costruiscilo

Tre spirali intrecciate: impossibili per un modello lineare, facili per una rete con due layer nascosti.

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

Eseguilo: `python learn.py run 6`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
linear           test accuracy 0.58
2 hidden layers  test accuracy 1.00
```

## In produzione

In PyTorch questa classe è tre righe di `nn.Sequential`. Quello che resta tuo sono le scelte: quante unità, quanta regolarizzazione, quando fermarsi. Sui dati tabellari, prima di una rete, prova un gradient boosting: spesso vince con meno lavoro. Le reti danno il meglio quando l'ingresso è grezzo, come pixel, audio o testo.

## Dove si rompe

- **Ingressi non scalati.** Una feature tra 0 e 1 accanto a una tra 0 e 100.000 rende la discesa del gradiente uno zigzag. Standardizza usando media e deviazione del solo training set.
- **ReLU morte.** Con un learning rate troppo alto alcuni neuroni finiscono sempre in zona negativa e non si riprendono più.
- **Memorizzare invece di imparare.** Accuratezza perfetta in training e mediocre in test: servono più dati, weight decay o un modello più piccolo.

## Esercizio: Una backpropagation che puoi dimostrare corretta

Calcola a mano loss e gradienti di una rete ReLU a due strati con regolarizzazione L2. Un errore di segno qui "quasi" si addestra lo stesso, quindi i test non guardano l'accuratezza: confrontano ogni gradiente con le differenze finite.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 6
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Addestra la stessa classe su un dataset di cifre scritte a mano (`sklearn.datasets.load_digits`). **È fatto quando** superi il 95% su un test set mai usato per scegliere gli iperparametri e hai disegnato le curve di loss di training e validazione.

## Controlla di aver capito

**1. Cosa succede se togli tutte le attivazioni non lineari da una rete profonda?**

- **A.** Diventa equivalente a un solo layer lineare
- **B.** Impara più in fretta
- **C.** Va in overflow

<details>
<summary>Risposta</summary>

**A.** Il prodotto di matrici è una matrice: la profondità non aggiunge nulla.

</details>

**2. Perché non inizializzare tutti i pesi a zero?**

- **A.** La loss sarebbe negativa
- **B.** I neuroni di un layer riceverebbero lo stesso gradiente e resterebbero identici
- **C.** Serve più memoria

<details>
<summary>Risposta</summary>

**B.** Senza rompere la simmetria, cento neuroni valgono come uno.

</details>

## Per approfondire

- [Neural Networks and Deep Learning, Michael Nielsen](http://neuralnetworksanddeeplearning.com/)
- [TensorFlow Playground](https://playground.tensorflow.org/)

---

[← 5. Gradienti e autodiff da zero](../05-gradients-autodiff/README.it.md) &nbsp;·&nbsp; [7. Il training loop in PyTorch, riga per riga →](../07-pytorch-training-loop/README.it.md)
