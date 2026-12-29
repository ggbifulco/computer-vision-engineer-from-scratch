[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# La tua prima rete neurale completa

Metti insieme tutto il modulo: matrici, softmax, cross-entropy, backpropagation e mini-batch. Con il solo NumPy costruisci una rete che separa tre spirali intrecciate.

[English](README.md) · Italiano &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/14-neural-network/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/neural-network)

## A cosa serve

Hai tutti i pezzi sul tavolo. Sai moltiplicare matrici, trasformare punteggi in probabilità, misurare quanto sono sbagliate, calcolare i gradienti e usarli per fare un passo. In questa lezione **li monti**.

Il problema è questo. Ci sono tre gruppi di punti, disposti su tre spirali che si avvolgono l'una nell'altra. Dato un punto nuovo, a quale spirale appartiene? Per una persona, guardando il disegno, è facile. Per il classificatore della prima lezione è impossibile: divide il piano con delle rette, e nessuna retta segue una spirale. Infatti si ferma al 55% di risposte giuste.

La rete che scriverai ne azzecca il **99,8%**, su punti che non ha mai visto. Sono circa ottanta righe, solo NumPy, senza nessuna libreria di deep learning. È anche una rete vera, non un giocattolo che le somiglia soltanto. Gli stessi layer, la stessa loss e lo stesso ciclo di training si trovano dentro i modelli linguistici, dove cambiano soprattutto le dimensioni.

In questa lezione vedrai:

- perché tra un layer e l'altro serve una funzione non lineare, e che cosa succede senza;
- come seguire i numeri attraverso una rete, e come far tornare indietro i gradienti con le matrici;
- come scegliere i pesi iniziali, e perché quelli sbagliati impediscono di imparare;
- come riconoscere un modello che sta imparando a memoria invece di capire.

Ti servono tutte le lezioni del modulo. Se un passaggio non ti torna, è il momento giusto per rileggere quella che lo spiega.

## Come funziona

### Un neurone, un layer, una rete

Un **neurone** riceve dei numeri, moltiplica ognuno per un peso, somma, aggiunge un bias e applica una funzione. È un prodotto scalare più un passaggio finale:

$$
h = f(\mathbf{x} \cdot \mathbf{w} + b)
$$

Un **layer** è un gruppo di neuroni che guardano gli stessi ingressi, ognuno con i propri pesi. Se metti i pesi di ogni neurone in una colonna ottieni una matrice $W$, e tutto il layer diventa un solo prodotto tra matrici:

$$
\mathbf{h} = f(\mathbf{x}\,W + \mathbf{b})
$$

Una **rete** è una fila di layer, dove l'uscita di uno è l'ingresso del successivo:

![Una rete con due ingressi, tre neuroni nascosti e due uscite](figures/network.it.svg)

*Ogni linea è un peso. I numeri sono quelli dell'esempio qui sotto: il terzo neurone nascosto è spento.*

I layer in mezzo si chiamano **nascosti** (*hidden*), perché i loro valori non sono né dati né risposte. Una rete fatta così, con tutti i neuroni di un layer collegati a tutti quelli del successivo, si chiama **MLP**, *multi-layer perceptron*.

### Seguire i numeri

Facciamo passare l'esempio $\mathbf{x} = [1, 2]$ nella rete della figura, con questi pesi:

$$
W_1 = \begin{bmatrix} 1 & -1 & 0{,}5 \\ 0{,}5 & 1 & -1 \end{bmatrix} \qquad \mathbf{b}_1 = [0,\ -0{,}5,\ 1] \qquad W_2 = \begin{bmatrix} 1 & -1 \\ 0{,}5 & 1 \\ -1 & 2 \end{bmatrix}
$$

**Primo layer.** Ogni neurone calcola la propria somma pesata:

- $1 \cdot 1 + 2 \cdot 0{,}5 + 0 = 2$
- $1 \cdot (-1) + 2 \cdot 1 - 0{,}5 = 0{,}5$
- $1 \cdot 0{,}5 + 2 \cdot (-1) + 1 = -0{,}5$

**Attivazione.** La funzione $f$ si chiama **funzione di attivazione**. La più usata è la **ReLU**, che lascia passare i positivi e mette a zero i negativi: $\max(0, z)$. Si ottiene $[2,\ 0{,}5,\ 0]$. Il terzo neurone è spento, e per questo esempio non conta.

**Secondo layer.** $2 \cdot 1 + 0{,}5 \cdot 0{,}5 = 2{,}25$ e $2 \cdot (-1) + 0{,}5 \cdot 1 = -1{,}5$. Sono i **logit**, i punteggi delle due classi. Qui niente ReLU: un punteggio può essere negativo.

**Softmax.** I logit diventano probabilità: 97,7% e 2,3%. La rete è piuttosto sicura che sia la prima classe.

### Perché serve la funzione di attivazione

Che cosa succede se togli la ReLU? Due layer diventano $\mathbf{x}\,W_1\,W_2$. Ma $W_1 W_2$ è un prodotto tra matrici, e il risultato è una matrice sola:

$$
(\mathbf{x}\,W_1)\,W_2 = \mathbf{x}\,(W_1 W_2) = \mathbf{x}\,W
$$

Puoi mettere in fila cento layer: senza una funzione in mezzo, equivalgono a uno. E un layer solo sa disegnare unicamente confini dritti.

La ReLU spezza questa catena. Ogni neurone aggiunge una **piega**, nel punto in cui passa da spento ad acceso. Sommando tante linee con una piega si può costruire qualsiasi forma:

![Tre neuroni con ReLU e la loro somma](figures/bend.it.svg)

*Tre neuroni, tre pieghe: la somma sale, scende e risale. Con decine di neuroni la linea spezzata segue qualunque curva.*

È il contenuto di un risultato famoso, il **teorema di approssimazione universale**: con abbastanza neuroni nascosti, una rete può avvicinarsi quanto vuoi a qualsiasi funzione continua (su un intervallo limitato). Dice che i pesi giusti esistono. Non dice come trovarli: a quello pensa il training.

E perché usare più layer, se ne basta uno molto grande? Perché ogni layer lavora sulle forme costruite dal precedente. In una rete che riconosce le foto, i primi layer trovano i bordi, quelli in mezzo combinano i bordi in occhi e ruote, gli ultimi mettono insieme volti e automobili. Costruire a livelli richiede di solito molti meno neuroni.

### Tanti esempi insieme

Come nella prima lezione, si mettono gli esempi in una matrice $X$, uno per riga. Le formule restano identiche. Con un batch di 32 punti e layer da 64 neuroni, le shape sono:

| Passaggio | Operazione | Shape del risultato |
|---|---|--:|
| ingresso | $X$ | 32 × 2 |
| primo layer nascosto | $H_1 = \text{ReLU}(X W_1 + b_1)$ | 32 × 64 |
| secondo layer nascosto | $H_2 = \text{ReLU}(H_1 W_2 + b_2)$ | 32 × 64 |
| logit | $Z = H_2 W_3 + b_3$ | 32 × 3 |

Quando scrivi una rete, tieni una tabella come questa accanto al codice. Trova la maggior parte degli errori prima ancora di eseguirlo.

### Tornare indietro con le matrici

Il tuo autograd lavorava su un numero alla volta. Qui scriviamo il backward direttamente sulle matrici: le regole sono le stesse, ma il computer è molto più veloce.

**Si parte dai logit.** Nella lezione sulla cross-entropy hai trovato il gradiente più comodo del machine learning, probabilità meno risposta giusta. Con $n$ esempi, dove $P$ sono le probabilità e $Y$ le risposte in formato one-hot:

$$
\delta = \frac{P - Y}{n}
$$

$\delta$ ("delta") ha la stessa shape dei logit e dice, per ogni esempio e ogni classe, come vorremmo cambiare il punteggio.

**Gradiente dei pesi.** Un layer calcola $Z = H W + b$. Il peso $W_{jk}$ collega il neurone $j$ all'uscita $k$, e il suo effetto è proporzionale al valore del neurone $j$. Si moltiplica quindi quel valore per il delta di $k$, e si somma su tutti gli esempi. In forma di matrici:

$$
\frac{\partial L}{\partial W} = H^{\top} \delta \qquad\qquad \frac{\partial L}{\partial b} = \sum_{\text{esempi}} \delta
$$

$H^{\top}$ è la trasposta, con righe e colonne scambiate. Un trucco per non sbagliare: **il gradiente ha sempre la stessa shape dei pesi**. Se $H$ è 32 × 64 e $\delta$ è 32 × 3, l'unico modo per ottenere 64 × 3 è $H^{\top}\delta$.

**Passare al layer precedente.** Il delta attraversa i pesi al contrario, poi la ReLU, che lascia passare il gradiente solo dove il neurone era acceso:

$$
\delta_{\text{prima}} = (\delta\,W^{\top}) \odot [H > 0]
$$

$\odot$ è il prodotto elemento per elemento, e $[H > 0]$ vale 1 dove il neurone era positivo e 0 altrove. Poi si ricomincia: gradiente dei pesi, passaggio indietro, e così via fino all'ingresso.

### Da dove partire: i pesi iniziali

I pesi iniziali devono essere casuali, altrimenti tutti i neuroni di un layer restano uguali per sempre. Ma casuali **quanto grandi**? Ogni layer moltiplica i valori per i propri pesi. Se li ingrandisce un po', dopo venti layer sono enormi. Se li rimpicciolisce un po', sono spariti:

![La grandezza dei valori attraverso venti layer](figures/init.it.svg)

*Tre inizializzazioni della stessa rete, con 256 neuroni per layer. Solo quella in mezzo mantiene i valori della stessa grandezza.*

Il valore che mantiene l'equilibrio si può calcolare. In un neurone con $n$ ingressi si sommano $n$ termini casuali, e la varianza di una somma è la somma delle varianze: cresce $n$ volte. La ReLU spegne circa metà dei valori, e dimezza il risultato. Per compensare, la deviazione standard dei pesi deve essere:

$$
\sigma = \sqrt{\frac{2}{n}}
$$

Si chiama **inizializzazione di He**, dal nome del ricercatore che l'ha proposta. I bias invece possono partire da zero, perché a rendere diversi i neuroni bastano i pesi.

### Imparare o ricordare a memoria

Uno studente può capire la materia, oppure imparare a memoria le risposte degli esercizi dell'anno scorso. Su quegli esercizi prendono entrambi il massimo. La differenza si vede solo con domande nuove.

Con una rete è lo stesso. Per questo si tengono da parte dei dati che **non partecipano al training**, il **test set**. La capacità di funzionare su dati nuovi si chiama **generalizzazione**, e quando un modello va molto meglio sui dati di training che su quelli nuovi si parla di **overfitting**.

![Le due curve della loss si separano](figures/overfitting.it.svg)

*Stessa rete, ma con soli 90 punti molto rumorosi. La loss di training continua a scendere, quella di test tocca il minimo e poi risale.*

All'inizio le due curve scendono insieme: la rete sta imparando la forma generale. Poi si separano, perché comincia a inseguire i singoli punti, errori compresi. Fermarsi nel momento in cui la curva di test è più bassa si chiama **early stopping**.

In un progetto serio i gruppi sono tre. Se usi il test set per decidere quando fermarti, l'hai usato per scegliere, e il suo punteggio diventa ottimista (ricordi il più fortunato tra venti, nella lezione di statistica?). Per le scelte si usa quindi un terzo gruppo, il **validation set**, e il test set si guarda una volta sola, alla fine.

## Scriviamo il codice

### Passo 1: un forward con i numeri della spiegazione

Prima di costruire la rete vera, controlliamo i conti fatti a mano.

```python
import numpy as np

def relu(z):
    return np.maximum(0, z)

x = np.array([[1.0, 2.0]])                                # one example, two numbers
W1 = np.array([[1.0, -1.0, 0.5], [0.5, 1.0, -1.0]])       # 2 inputs -> 3 neurons
b1 = np.array([0.0, -0.5, 1.0])
W2 = np.array([[1.0, -1.0], [0.5, 1.0], [-1.0, 2.0]])     # 3 neurons -> 2 classes

z1 = x @ W1 + b1
h1 = relu(z1)
logits = h1 @ W2
probs = np.exp(logits) / np.exp(logits).sum()
print("weighted sums", z1)
print("after ReLU   ", h1)
print("logits       ", logits)
print("probabilities", probs.round(3))
```
```text
weighted sums [[ 2.   0.5 -0.5]]
after ReLU    [[2.  0.5 0. ]]
logits        [[ 2.25 -1.5 ]]
probabilities [[0.977 0.023]]
```

### Passo 2: le tre spirali

Ogni punto di una spirale ha una distanza dal centro (`radius`) e un angolo che cresce insieme alla distanza. Le tre classi partono da angoli diversi, e `noise` aggiunge un po' di disordine. `sin` e `cos` trasformano angolo e distanza in due coordinate. Creiamo due gruppi con seed diversi: uno per il training, uno per il test.

```python
def spirals(per_class=200, classes=3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for c in range(classes):
        radius = np.linspace(0.05, 1, per_class)
        angle = radius * 4 + c * 2 * np.pi / classes + rng.normal(0, noise, per_class)
        points.append(np.column_stack([radius * np.sin(angle), radius * np.cos(angle)]))
        labels.append(np.full(per_class, c))
    return np.concatenate(points), np.concatenate(labels)

X_train, y_train = spirals(seed=0)
X_test, y_test = spirals(seed=1)
print("training:", X_train.shape, " test:", X_test.shape, " classes:", np.unique(y_train))
```
```text
training: (600, 2)  test: (600, 2)  classes: [0 1 2]
```

### Passo 3: la rete

`MLP([2, 64, 64, 3])` crea una rete con due ingressi, due layer nascosti da 64 neuroni e tre uscite. I pesi iniziali seguono la regola $\sqrt{2/n}$. Il metodo `forward` applica i layer uno dopo l'altro e conserva i valori intermedi in `self.h`, perché il backward ne avrà bisogno.

```python
class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        pairs = list(zip(sizes, sizes[1:]))               # e.g. (2, 64), (64, 64), (64, 3)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in pairs]
        self.b = [np.zeros(b) for a, b in pairs]

    def forward(self, X):
        self.h = [X]                                      # keep every layer: backward needs them
        for W, b in zip(self.W[:-1], self.b[:-1]):
            self.h.append(relu(self.h[-1] @ W + b))
        return self.h[-1] @ self.W[-1] + self.b[-1]       # no ReLU on the last layer

    def parameters(self):
        return self.W + self.b

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(logits, y):
    return -np.log(softmax(logits)[np.arange(len(y)), y]).mean()

net = MLP([2, 64, 64, 3])
print("weights to train:", sum(p.size for p in net.parameters()))
start_loss = cross_entropy(net.forward(X_train), y_train)
print(f"loss before training {start_loss:.3f}   ln(3) = {np.log(3):.3f}")
```
```text
weights to train: 4547
loss before training 1.194   ln(3) = 1.099
```

4.547 pesi: $2 \cdot 64 + 64$, più $64 \cdot 64 + 64$, più $64 \cdot 3 + 3$. La loss iniziale è vicina a $\ln 3$, come deve essere per una rete che non sa ancora niente e ha tre classi tra cui scegliere. È il controllo che non costa niente, imparato nella lezione sulla cross-entropy.

### Passo 4: il backward, con la verifica

La funzione segue le tre formule, dall'ultimo layer al primo. `insert(0, …)` mette ogni gradiente in cima alla lista, così alla fine sono nello stesso ordine dei pesi. Poi il gradient check: su una rete piccola spostiamo ogni peso, uno alla volta, e confrontiamo.

```python
def backward(net, logits, y):
    n = len(y)
    delta = softmax(logits)
    delta[np.arange(n), y] -= 1                           # probabilities minus right answer
    delta /= n
    dW, db = [], []
    for layer in reversed(range(len(net.W))):
        dW.insert(0, net.h[layer].T @ delta)
        db.insert(0, delta.sum(axis=0))
        delta = (delta @ net.W[layer].T) * (net.h[layer] > 0)   # weights, then ReLU
    return dW + db

small = MLP([2, 5, 4, 3])
X, y = X_train[::60], y_train[::60]
grads = backward(small, small.forward(X), y)
worst = 0
for p, g in zip(small.parameters(), grads):
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + 1e-5; up = cross_entropy(small.forward(X), y)
        p[i] = old - 1e-5; down = cross_entropy(small.forward(X), y)
        p[i] = old
        worst = max(worst, abs((up - down) / 2e-5 - g[i]))
print("largest difference from the measured gradient:", f"{worst:.1e}")
```
```text
largest difference from the measured gradient: 2.3e-11
```

Una differenza dell'ordine di $10^{-11}$: il backward è giusto. Non saltare mai questo controllo quando scrivi un backward a mano. Una rete con un gradiente leggermente sbagliato spesso impara lo stesso, solo peggio, e potresti non accorgertene mai.

### Passo 5: il training

A ogni epoca si mescolano gli esempi con `rng.permutation` e si procede a gruppi di 32. Alleniamo due modelli con lo stesso codice: uno senza layer nascosti (`[2, 3]`), che è il classificatore lineare, e la rete completa.

```python
def accuracy(net, X, y):
    return (net.forward(X).argmax(axis=1) == y).mean()

def train(net, X, y, X_new, y_new, epochs=200, batch_size=32, lr=0.1):
    rng, history = np.random.default_rng(0), []
    for epoch in range(epochs):
        order = rng.permutation(len(X))                   # a new random order every time
        for start in range(0, len(X), batch_size):
            pick = order[start:start + batch_size]
            grads = backward(net, net.forward(X[pick]), y[pick])
            for p, g in zip(net.parameters(), grads):
                p -= lr * g
        history.append((cross_entropy(net.forward(X), y),
                        cross_entropy(net.forward(X_new), y_new)))
    return history

linear, net = MLP([2, 3]), MLP([2, 64, 64, 3])
train(linear, X_train, y_train, X_test, y_test)
history = train(net, X_train, y_train, X_test, y_test)
for name, m in {"linear": linear, "network": net}.items():
    a, b = accuracy(m, X_train, y_train), accuracy(m, X_test, y_test)
    print(f"{name:8s} training {a:.1%}   test {b:.1%}")
```
```text
linear   training 55.8%   test 55.0%
network  training 100.0%   test 99.8%
```

55% contro 99,8% sui punti mai visti. Guarda che cosa hanno disegnato i due modelli:

![Le regioni di decisione dei due modelli](figures/regions.it.svg)

*Il colore dello sfondo è la risposta del modello in quel punto, più intenso dove è più sicuro. Il modello lineare taglia il piano in tre spicchi, la rete segue le spirali.*

Nessuno ha spiegato alla rete che cos'è una spirale. Ha 128 pieghe a disposizione, e il training le ha messe nei posti giusti.

### Passo 6: vedere l'overfitting

Stessa rete, ma le condizioni sono difficili: solo 30 punti per classe, sparpagliati così tanto che le spirali si mescolano. Misuriamo la loss sui punti di training e su 900 punti nuovi.

```python
X_few, y_few = spirals(per_class=30, noise=0.7, seed=0)    # few and noisy points
X_new, y_new = spirals(per_class=300, noise=0.7, seed=1)

big = MLP([2, 64, 64, 3])
overfit = train(big, X_few, y_few, X_new, y_new, epochs=600)
for epoch in (10, 50, 200, 600):
    seen, new = overfit[epoch - 1]
    print(f"epoch {epoch:3d}   training loss {seen:.3f}   test loss {new:.3f}")

best = min(range(600), key=lambda e: overfit[e][1])
print(f"lowest test loss {overfit[best][1]:.3f}, at epoch {best + 1}")
print(f"at the end: training {accuracy(big, X_few, y_few):.1%}, test {accuracy(big, X_new, y_new):.1%}")
```
```text
epoch  10   training loss 0.781   test loss 0.868
epoch  50   training loss 0.548   test loss 0.714
epoch 200   training loss 0.209   test loss 0.606
epoch 600   training loss 0.106   test loss 0.889
lowest test loss 0.556, at epoch 163
at the end: training 95.6%, test 82.8%
```

Fino all'epoca 163 la rete migliora su entrambi. Poi la loss di training continua a scendere, mentre quella di test sale da 0,556 a 0,889. Alla fine azzecca il 95,6% dei punti che conosce e solo l'82,8% di quelli nuovi. Le ultime 437 epoche non sono state inutili: sono state dannose.

Per eseguirlo: `python learn.py run 14`.

## In produzione

### La stessa rete in PyTorch

Dopo averla scritta a mano, ogni riga ha un significato preciso:

```python
import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),                      # logits: no softmax here
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()            # softmax included

for epoch in range(200):
    for x, y in loader:
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

`nn.Linear(2, 64)` è la tua coppia `W` e `b`. Il backward non c'è, perché ci pensa autograd.

### Come si combatte l'overfitting

In ordine di efficacia, di solito:

1. **più dati**, anche ottenuti modificando quelli che hai, per esempio ruotando le immagini;
2. **early stopping**: conserva i pesi del momento in cui la loss di validation era più bassa;
3. **weight decay**, che hai visto nella lezione precedente;
4. **dropout**: durante il training si spengono a caso alcuni neuroni, così la rete non può affidarsi troppo a nessuno in particolare;
5. **un modello più piccolo**, spesso l'ultima scelta: un modello grande e ben controllato di solito funziona meglio.

### La ricetta quando una rete non impara

Segui quest'ordine, e fermati al primo passo che fallisce:

1. guarda i dati, a mano, con le loro etichette;
2. controlla che la loss iniziale sia vicina a $\ln K$;
3. prova a far imparare a memoria dieci esempi: la loss deve arrivare quasi a zero;
4. allena un modello semplicissimo come riferimento, per esempio uno lineare;
5. solo a questo punto ingrandisci la rete e regola il learning rate.

### Dove porta questa strada

Un modello linguistico è fatto di blocchi, e in ognuno c'è una rete come la tua: due layer lineari con una funzione di attivazione in mezzo. Quello che manca è un meccanismo per far comunicare le parole tra loro, l'**attention**. È l'argomento dei prossimi moduli.

## Errori tipici

**Dimentichi la ReLU tra due layer.** La rete si allena senza errori e si comporta come un modello lineare. Se la tua rete profonda non batte quella senza layer nascosti, controlla qui per prima cosa.

**Metti la ReLU anche sui logit.** Nessuna classe può più avere un punteggio negativo, e quando tutti i punteggi sono negativi diventano zero: il gradiente sparisce.

**Neuroni morti.** Se un learning rate troppo alto spinge un neurone a essere negativo per tutti gli esempi, la ReLU lo spegne, il gradiente è zero e non si riaccende più. Riduci il learning rate, oppure usa varianti come la GELU, che lasciano passare un piccolo segnale anche sotto lo zero.

**Non porti gli ingressi sulla stessa scala.** Se una colonna va da 0 a 1 e un'altra da 0 a 100.000, la seconda domina ogni neurone. Standardizza, e usa media e deviazione standard calcolate **solo sul training set**.

**Giudichi dal training set.** Il 100% di risposte giuste sui dati di training non dice quasi niente. Guarda sempre un gruppo che il modello non ha visto.

**Lasci passare informazioni dal test al training.** Se la stessa foto, o due foto quasi uguali, compaiono in entrambi i gruppi, il punteggio è falso. Si chiama **data leakage**, ed è il motivo più comune per cui un modello perfetto in laboratorio fallisce nel mondo reale.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Neurone | Una somma pesata, più un bias, seguita da una funzione |
| Layer | Un gruppo di neuroni che guardano gli stessi ingressi |
| Layer nascosto | Un layer tra l'ingresso e l'uscita |
| MLP | Una rete in cui ogni neurone è collegato a tutti quelli del layer successivo |
| Funzione di attivazione | La funzione non lineare applicata dopo la somma pesata |
| ReLU | Lascia passare i valori positivi, mette a zero gli altri |
| Logit | I punteggi in uscita, prima della softmax |
| Inizializzazione | La scelta dei pesi di partenza |
| Generalizzazione | La capacità di funzionare su dati mai visti |
| Overfitting | Imparare a memoria i dati di training invece della regola generale |
| Training, validation, test set | I dati per imparare, per scegliere e per il giudizio finale |
| Early stopping | Fermarsi quando la loss sui dati nuovi smette di scendere |
| Dropout | Spegnere a caso alcuni neuroni durante il training |
| Data leakage | Informazioni del test che finiscono nel training |

## Esercizio: Una rete con weight decay, verificata peso per peso

Calcola la loss e i gradienti di una rete con un layer nascosto e la ReLU, come quella della lezione, ma con una novità: alla cross-entropy si aggiunge una penalità per i pesi troppo grandi, metà della somma dei loro quadrati, moltiplicata per un numero che scegli tu. Si chiama **regolarizzazione L2** ed è parente stretta del weight decay. La penalità ha una sua derivata, da sommare al gradiente dei pesi (non a quello dei bias).

Se sbagli un segno o dimentichi un pezzo, spesso la rete impara lo stesso, solo peggio. Per questo i test non guardano le risposte giuste: spostano ogni peso, uno alla volta, e controllano che il tuo gradiente sia quello vero.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 14
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Conta i pesi.** Quanti pesi ha una rete `[784, 128, 10]`, quella tipica per riconoscere cifre scritte a mano? Fai il conto, poi verifica con il codice. *Suggerimento: non dimenticare i bias.*
2. **Senza ReLU.** Togli l'attivazione dal forward e correggi il backward di conseguenza. Quanto fa la rete adesso? Confrontala con quella lineare. *Suggerimento: nel backward sparisce la parte `(net.h[layer] > 0)`.*
3. **Quanto basta?** Allena reti con 4, 8, 16, 32 e 64 neuroni per layer, e traccia l'accuracy sul test set. Da che punto in poi non migliora più? *Suggerimento: usa tre seed per ogni dimensione.*
4. **Early stopping.** Modifica `train` perché conservi una copia dei pesi migliori e si fermi se la loss non migliora per 50 epoche. Usala sul caso del passo 6. Quanto guadagni? *Suggerimento: per copiare i pesi usa `p.copy()`, altrimenti salvi un riferimento che continua a cambiare.*

**Hai finito quando** sai ricostruire a memoria le tre formule del backward, controllandole con le shape, e la tua versione con early stopping batte quella del passo 6 sui punti nuovi.

## Mettiti alla prova

**1. Metti in fila tre layer lineari, senza nessuna funzione tra uno e l'altro. Che cosa ottieni?**

- **A.** Un modello più potente di un layer solo
- **B.** Un modello che equivale a un solo layer lineare
- **C.** Un errore

<details>
<summary>Risposta</summary>

**B.** Il prodotto di tre matrici è ancora una matrice. Senza una funzione non lineare in mezzo, la profondità non aggiunge niente.

</details>

**2. Un layer riceve 64 numeri e ne produce 10. Quanti pesi ha, bias compresi?**

- **A.** 74
- **B.** 640
- **C.** 650

<details>
<summary>Risposta</summary>

**C.** Una matrice 64 × 10, cioè 640 pesi, più un bias per ognuna delle 10 uscite.

</details>

**3. Perché non si possono inizializzare tutti i pesi a zero?**

- **A.** Perché i neuroni di un layer sarebbero tutti uguali, e resterebbero uguali per sempre
- **B.** Perché NumPy non lo permette
- **C.** Perché la loss sarebbe negativa

<details>
<summary>Risposta</summary>

**A.** Stessi pesi, stesso output, stesso gradiente. Il caso serve a rendere i neuroni diversi, così ognuno impara qualcosa di suo.

</details>

**4. La loss di training continua a scendere, quella di test ha ricominciato a salire. Che cosa sta succedendo?**

- **A.** Il learning rate è troppo basso
- **B.** Il modello sta imparando a memoria gli esempi di training
- **C.** Il test set è troppo grande

<details>
<summary>Risposta</summary>

**B.** È l'overfitting. Conviene fermarsi quando la loss di test è più bassa, oppure raccogliere più dati.

</details>

**5. Che cosa fa la ReLU durante il backward?**

- **A.** Azzera tutti i gradienti
- **B.** Raddoppia i gradienti positivi
- **C.** Lascia passare il gradiente dove il neurone era acceso, lo blocca dove era spento

<details>
<summary>Risposta</summary>

**C.** La sua derivata è 1 per i valori positivi e 0 per gli altri. Un neurone spento, per quell'esempio, non impara.

</details>

## Per approfondire

- [TensorFlow Playground (interactive)](https://playground.tensorflow.org/)
- [3Blue1Brown: Neural networks](https://www.3blue1brown.com/topics/neural-networks)
- [CS231n: Putting it together](https://cs231n.github.io/neural-networks-case-study/)
- [Michael Nielsen: Neural Networks and Deep Learning (free book)](http://neuralnetworksanddeeplearning.com/)

---

[← 13. Ottimizzazione: dal gradient descent ad Adam](../13-optimization/README.it.md) &nbsp;·&nbsp; [15. Il training loop in PyTorch →](../15-pytorch-training-loop/README.it.md)
