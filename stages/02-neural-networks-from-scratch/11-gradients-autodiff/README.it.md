[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Backpropagation e autograd da zero

Costruisci in cento righe il motore che calcola i gradienti da solo, lo stesso che sta dentro PyTorch, e lo usi per addestrare la tua prima piccola rete.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-gradients-autodiff/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/gradients-autodiff)

## A cosa serve

Nella lezione sulle derivate hai corretto a mano i pesi di un neurone con un solo ingresso. Tre passaggi, tre derivate locali, una moltiplicazione. Ci hai messo qualche minuto.

Un piccolo modello linguistico ha sette miliardi di pesi. A ogni passo del training serve la derivata della loss rispetto a **ognuno** di loro, e i passi sono centinaia di migliaia. A mano è impossibile. Ma anche il computer, se usasse il metodo più ovvio, non ce la farebbe: provare a spostare un peso alla volta vuol dire eseguire il modello sette miliardi di volte. A un secondo per esecuzione, sono più di **duecento anni per un solo passo**.

Eppure i modelli si addestrano. Il merito è di un algoritmo che calcola tutti i gradienti insieme, in un tempo paragonabile a quello di due o tre esecuzioni del modello. Si chiama **backpropagation**.

L'idea è semplice, e la conosci già: è la chain rule, applicata dalla fine verso l'inizio. La parte sorprendente è un'altra. Un programma può **ricordare da solo** quali operazioni ha fatto e poi ripercorrerle al contrario, senza che nessuno scriva una sola formula. È quello che fa PyTorch quando scrivi `loss.backward()`, e il meccanismo si chiama **autograd**, da *automatic gradient*.

In questa lezione lo costruisci tu. Alla fine avrai:

- una classe `Value` che si comporta come un numero, ma ricorda da dove viene;
- una funzione `backward` che calcola tutti i gradienti;
- una piccola rete neurale, addestrata con il tuo motore, che risolve un problema impossibile per un neurone solo.

Ti serve la lezione su derivate e chain rule. Se non ricordi le frasi "lungo una strada si moltiplica, tra strade diverse si somma", rileggi quella parte: qui diventano codice.

## Come funziona

### Scomporre un calcolo in un grafo

Prendiamo un calcolo qualsiasi:

$$
\text{loss} = (x \cdot y + z)^2
$$

Per eseguirlo il computer fa un'operazione alla volta. Prima $q = x \cdot y$, poi $s = q + z$, infine $\text{loss} = s^2$. Possiamo disegnare ogni valore come una casella e ogni operazione come un cerchio che li collega. Il disegno si chiama **grafo computazionale**.

![Il grafo del calcolo, con valori e gradienti](figures/graph.it.svg)

*In ogni casella il numero blu è il valore, quello arancione il gradiente. I valori si calcolano da sinistra a destra, i gradienti da destra a sinistra.*

Qualunque modello, anche il più grande, è un grafo come questo: tantissimi nodi, ma fatti di poche operazioni semplici. Somme, prodotti, esponenziali, massimi. Se sai che cosa fare con ognuna di queste, sai che cosa fare con tutto il modello.

### Forward: calcolare i valori

Il **forward** è il calcolo normale. Con $x = 2$, $y = -3$ e $z = 4$ si ottiene $q = -6$, $s = -2$, $\text{loss} = 4$. L'unica cosa in più è che **teniamo da parte tutti i valori intermedi**. Tra un momento serviranno.

### Backward: calcolare i gradienti

Il **backward** risponde a una domanda per ogni casella: *se questo valore aumenta di pochissimo, di quanto cambia la loss?* Il numero che risponde è il suo gradiente. Si parte dalla fine, dove la risposta è facile: se la loss aumenta di pochissimo, la loss aumenta della stessa quantità. Quindi il gradiente della loss è **1**.

Poi si torna indietro. A ogni operazione si applica la chain rule: gradiente che arriva da destra, moltiplicato per la derivata locale.

- **Il quadrato.** La derivata di $s^2$ è $2s = -4$. Quindi il gradiente di $s$ è $-4 \cdot 1 = -4$.
- **La somma.** In $s = q + z$, se $q$ aumenta di 1 anche $s$ aumenta di 1. La derivata locale è 1, sia per $q$ sia per $z$. Ricevono entrambi $-4$.
- **Il prodotto.** In $q = x \cdot y$, se $x$ aumenta di 1, $q$ aumenta di $y$. Il gradiente di $x$ è $y \cdot (-4) = 12$, quello di $y$ è $x \cdot (-4) = -8$.

Il gradiente di $x$ vale 12. Controlliamo spostando $x$ da 2 a 2,01: $(2{,}01 \cdot (-3) + 4)^2 = (-2{,}03)^2 = 4{,}1209$. La loss è salita di 0,1209, cioè circa 12 volte 0,01. Funziona.

### Ogni operazione conosce solo se stessa

Guarda che cosa è successo: per calcolare i gradienti nessuna operazione ha avuto bisogno di vedere tutto il grafo. Il prodotto sa solo due cose: i valori dei suoi ingressi, e il gradiente che gli arriva da destra. Bastano poche regole locali:

![Le regole per somma, prodotto e diramazione](figures/rules.it.svg)

*La somma passa il gradiente uguale a tutti. Il prodotto scambia i valori. Quando un valore prende due strade, i gradienti che tornano si sommano.*

La tabella completa per le operazioni che useremo, dove $g$ è il gradiente che arriva all'uscita:

| Operazione | Che cosa passa indietro |
|---|---|
| $c = a + b$ | $g$ ad $a$, $g$ a $b$ |
| $c = a \cdot b$ | $b \cdot g$ ad $a$, $a \cdot g$ a $b$ |
| $c = \tanh(a)$ | $(1 - c^2) \cdot g$ ad $a$ |

$\tanh$, "tangente iperbolica", è una cugina della sigmoid: stessa forma a S, ma con uscite tra −1 e 1 invece che tra 0 e 1. La sua derivata è comoda perché si calcola dal risultato.

Ora si capisce perché bisognava conservare i valori intermedi: per passare indietro il gradiente, il prodotto deve ricordare $a$ e $b$. È anche il motivo per cui **addestrare un modello richiede molta più memoria che usarlo**: durante il training tutti i valori intermedi restano in memoria fino al backward.

### Quando un valore viene usato più volte

In una rete succede di continuo: l'uscita di un neurone entra in tutti i neuroni del layer successivo. In questo caso il valore influenza la loss attraverso più strade, e i contributi si **sommano**:

$$
\frac{\partial\,\text{loss}}{\partial a} = \sum_{\text{strade}} \frac{\partial\,\text{loss}}{\partial c_i} \cdot \frac{\partial c_i}{\partial a}
$$

Nel codice diventa un dettaglio piccolissimo, `+=` al posto di `=`. Dimenticarlo è l'errore più classico di chi scrive un autograd.

### In che ordine tornare indietro

C'è un'ultima difficoltà. Un nodo può passare indietro il proprio gradiente solo quando lo ha ricevuto **tutto**, da tutte le strade. Se parte troppo presto, distribuisce un valore incompleto.

Serve un ordine in cui ogni nodo viene dopo tutti quelli da cui dipende. Si chiama **ordinamento topologico**, un nome complicato per un'idea quotidiana: prima le calze, poi le scarpe. Una volta trovato l'ordine del forward, per il backward basta percorrerlo al contrario.

Per trovarlo si usa una piccola funzione ricorsiva: per mettere in lista un nodo, prima mette in lista quelli da cui è stato calcolato, poi aggiunge lui.

### Perché conviene partire dalla fine

La chain rule si potrebbe applicare anche in avanti, partendo dagli ingressi. Il risultato sarebbe lo stesso, ma non il costo.

Partendo da un ingresso si scopre come **quel** peso influenza tutto il resto. Per un altro peso bisogna ricominciare. Partendo dalla fine si scopre come **tutti** i valori influenzano la loss, in un solo passaggio. Nel training abbiamo miliardi di ingressi (i pesi) e una sola uscita (la loss), quindi conviene partire da quella.

![Il costo dei due metodi al crescere del numero di pesi](figures/cost.it.svg)

*Spostando un peso alla volta il costo cresce con il numero di pesi. Con la backpropagation resta quello di circa tre esecuzioni, qualunque sia la dimensione.*

Il metodo lento però resta utile. Si usa su reti piccole, per controllare che quello veloce non contenga errori. Si chiama **gradient check** e lo hai già usato nella lezione sulle derivate.

### Dal grafo a una rete neurale

Un neurone è una combinazione di operazioni che conosciamo. Moltiplica ogni ingresso per un peso, somma tutto, aggiunge un numero chiamato **bias** e applica una funzione, qui $\tanh$:

$$
y = \tanh(w_1 x_1 + w_2 x_2 + b)
$$

![Un neurone scomposto in operazioni elementari](figures/neuron.it.svg)

*Somme, prodotti e una tanh: se il nostro motore sa fare queste tre cose, sa addestrare un neurone.*

Una rete è un insieme di neuroni in cui le uscite degli uni sono gli ingressi degli altri. Il grafo cresce, le regole no. Costruiremo una rete con due ingressi, quattro neuroni in mezzo e uno alla fine, e le faremo imparare questo compito: **rispondere +1 se i due numeri hanno segno diverso, −1 se hanno lo stesso segno**.

Sembra banale, ma è un problema famoso, noto come **XOR**. Un neurone solo non può risolverlo: divide il piano con una retta, e nessuna retta separa le due coppie di angoli opposti. Con qualche neurone in più, invece, si può.

## Scriviamo il codice

### Passo 1: forward e backward a mano

Prima di automatizzare, scriviamo in codice il calcolo della figura. Ogni riga del backward corrisponde a una riga del forward, letta al contrario.

```python
x, y, z = 2.0, -3.0, 4.0

q = x * y                                    # forward: -6
s = q + z                                    # -2
loss = s ** 2                                # 4

dloss = 1.0                                  # backward: start from the end
ds = 2 * s * dloss
dq, dz = 1.0 * ds, 1.0 * ds                  # a sum passes the gradient on, unchanged
dx, dy = y * dq, x * dq                      # a product swaps the two values
print("loss", loss, "  dx", dx, " dy", dy, " dz", dz)
```
```text
loss 4.0   dx 12.0  dy -8.0  dz -4.0
```

Sono i numeri del grafo. Funziona, ma se cambi la formula devi riscrivere tutto. Vogliamo che il programma ricavi la seconda parte dalla prima.

### Passo 2: un numero che ricorda da dove viene

La classe `Value` contiene un numero e quattro informazioni in più: il gradiente (`grad`, all'inizio zero), i valori da cui è stato calcolato (`parents`), il nome dell'operazione e una funzione, `push_back`, che sa come passare indietro il gradiente.

In Python si può decidere che cosa succede quando si scrive `a + b` tra due oggetti: basta definire il metodo speciale `__add__`. Per il prodotto c'è `__mul__`. Ogni volta che viene eseguita un'operazione creiamo un nuovo `Value`, e ci attacchiamo la funzione per il ritorno. Il grafo **si costruisce da solo** mentre il calcolo procede.

```python
class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents               # the values it was computed from
        self.op = op
        self.push_back = lambda: None        # how to pass the gradient to the parents

    def __repr__(self):
        return f"Value({self.data:.3f}, grad={self.grad:.3f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def push_back():
            self.grad += out.grad
            other.grad += out.grad
        out.push_back = push_back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def push_back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.push_back = push_back
        return out

    __radd__, __rmul__ = __add__, __mul__    # so that 3 + v and 3 * v work too

x, y, z = Value(2), Value(-3), Value(4)
s = x * y + z
loss = s * s
print(loss, " made with", loss.op, " from", loss.parents)
```
```text
Value(4.000, grad=0.000)  made with *  from (Value(-2.000, grad=0.000), Value(-2.000, grad=0.000))
```

La loss vale 4 e sa di essere nata da un prodotto tra $s$ e $s$. Le funzioni `push_back` esistono già, ma nessuno le ha ancora chiamate: tutti i gradienti sono zero.

Nota i `+=`. In `s * s` lo stesso valore è sia `self` sia `other`, quindi riceve due contributi.

### Passo 3: il backward automatico

`sort_graph` produce l'ordine: `visit` aggiunge un nodo alla lista solo dopo tutti i suoi `parents`. `backward` mette a 1 il gradiente dell'ultimo nodo, percorre la lista al contrario e chiama `push_back` su ognuno. Sono quattro righe, e sono il cuore di ogni libreria di deep learning.

```python
def sort_graph(last):
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for parent in v.parents: visit(parent)
            order.append(v)                  # added only after everything it depends on
    visit(last)
    return order

def backward(last):
    last.grad = 1.0
    for v in reversed(sort_graph(last)):
        v.push_back()

backward(loss)
print("values, in order:", [v.data for v in sort_graph(loss)])
print("dx", x.grad, " dy", y.grad, " dz", z.grad)
```
```text
values, in order: [2.0, -3.0, -6.0, 4.0, -2.0, 4.0]
dx 12.0  dy -8.0  dz -4.0
```

Stessi gradienti del passo 1, ma stavolta **non abbiamo scritto nessuna derivata** per questa formula. Cambiala come vuoi, purché usi somme e prodotti, e continuerà a funzionare.

### Passo 4: aggiungere la tanh e controllare

Aggiungiamo una nuova operazione: basta dire come si calcola e come passa indietro il gradiente. Poi facciamo un gradient check su un'espressione in cui `a` compare tre volte, il caso in cui è più facile sbagliare.

```python
import math

def tanh(v):
    t = math.tanh(v.data)
    out = Value(t, (v,), "tanh")
    def push_back():
        v.grad += (1 - t * t) * out.grad
    out.push_back = push_back
    return out

def expression(a, b):
    return tanh(a * b + a) * a               # a is used three times

a, b = Value(0.5), Value(-0.3)
backward(expression(a, b))

h = 1e-6
up = expression(Value(0.5 + h), Value(-0.3)).data
down = expression(Value(0.5 - h), Value(-0.3)).data
print(f"autograd {a.grad:.8f}   measured {(up - down) / (2 * h):.8f}")
```
```text
autograd 0.64677357   measured 0.64677357
```

Otto cifre decimali uguali. Prova a cambiare un `+=` in `=` e rilancia: vedrai i due numeri separarsi.

### Passo 5: neuroni e rete

Un `Neuron` crea un peso casuale per ogni ingresso e un bias. Il metodo speciale `__call__` permette di usare un oggetto come se fosse una funzione: `net(x)`. La `Network` ha un layer nascosto (*hidden*, cioè in mezzo tra ingresso e uscita) e un neurone finale. `parameters()` raccoglie tutti i pesi, per poterli aggiornare.

```python
import random
random.seed(1)

class Neuron:
    def __init__(self, inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(inputs)]
        self.b = Value(0)
    def __call__(self, x):
        return tanh(sum((w * xi for w, xi in zip(self.w, x)), self.b))
    def parameters(self):
        return self.w + [self.b]

class Network:
    def __init__(self, inputs, hidden):
        self.hidden = [Neuron(inputs) for _ in range(hidden)]
        self.output = Neuron(hidden)
    def __call__(self, x):
        return self.output([neuron(x) for neuron in self.hidden])
    def parameters(self):
        return [p for n in self.hidden + [self.output] for p in n.parameters()]

net = Network(inputs=2, hidden=4)
print("weights to train:", len(net.parameters()))
```
```text
weights to train: 17
```

Diciassette pesi: ognuno dei 4 neuroni nascosti ha 2 pesi e un bias (12 in tutto), quello finale ha 4 pesi e un bias.

### Passo 6: il training

Ecco il ciclo che troverai in ogni programma di training, dal più piccolo al più grande:

1. **forward**: calcola le risposte e la loss, qui la media dei quadrati degli errori;
2. **azzera** i gradienti del passo precedente;
3. **backward**: calcola quelli nuovi;
4. **aggiorna**: sposta ogni peso di un passettino contro il suo gradiente.

```python
points = [([-1, -1], -1), ([-1, 1], 1), ([1, -1], 1), ([1, 1], -1)]   # 1 if the two signs differ

history = []
for step in range(201):
    loss = Value(0)
    for x, target in points:
        error = net(x) + (-target)
        loss = loss + error * error * 0.25
    for p in net.parameters(): p.grad = 0.0        # forget the previous step
    backward(loss)
    for p in net.parameters(): p.data -= 0.2 * p.grad
    history.append(loss.data)
    if step in (0, 20, 50, 200): print(f"step {step:3d}  loss {loss.data:.4f}")

print("answers:", [round(net(x).data, 2) for x, _ in points], " wanted:", [t for _, t in points])
print("nodes in the graph of one loss:", len(sort_graph(loss)))
```
```text
step   0  loss 1.0195
step  20  loss 0.1236
step  50  loss 0.0321
step 200  loss 0.0053
answers: [-0.93, 0.92, 0.92, -0.94]  wanted: [-1, 1, 1, -1]
nodes in the graph of one loss: 190
```

La loss scende da 1,02 a 0,005, e le risposte sono vicinissime a quelle volute. Il grafo di una sola loss ha 190 nodi, e il tuo motore li percorre tutti senza che tu debba pensarci.

![Le risposte della rete su tutto il piano, e la curva della loss](figures/xor.it.svg)

*A sinistra, la risposta della rete per ogni coppia di numeri: blu verso +1, arancione verso −1. Ha imparato a disegnare una fascia, che nessun neurone solo potrebbe produrre.*

Fermati un momento su questo risultato. Nessuno ha detto alla rete di disegnare una fascia. Le abbiamo dato quattro esempi e un modo per correggersi, e la forma è venuta fuori da sola.

Per eseguirlo: `python learn.py run 11`.

## In produzione

### Lo stesso calcolo in PyTorch

Confronta con il tuo codice. `requires_grad=True` dice di ricordare le operazioni, cioè di costruire il grafo:

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(-3.0, requires_grad=True)
z = torch.tensor(4.0, requires_grad=True)

loss = (x * y + z) ** 2
loss.backward()
print(x.grad, y.grad, z.grad)     # tensor(12.) tensor(-8.) tensor(-4.)
```

La differenza più grande è che PyTorch lavora su matrici intere. I nodi del suo grafo non sono singoli numeri, ma tabelle con milioni di valori, e ogni operazione gira in parallelo sulla scheda video. Il tuo motore fa gli stessi conti, ma migliaia di volte più lentamente.

### Quando il grafo non serve, spegnilo

Se stai solo usando un modello già addestrato, costruire il grafo spreca memoria e tempo. Metti il codice dentro `with torch.no_grad():` o `torch.inference_mode():`, e PyTorch smette di registrare.

### Quando la memoria non basta

I valori intermedi occupano spesso più spazio dei pesi stessi. Con il **gradient checkpointing** se ne salvano solo alcuni, e gli altri si ricalcolano durante il backward: meno memoria, in cambio di un training più lento.

### Azzerare a volte non conviene

Il fatto che i gradienti si accumulino può tornare utile. Se nella memoria della scheda video entrano solo 8 esempi alla volta ma ne vorresti 32, puoi fare quattro volte forward e backward senza azzerare, e aggiornare i pesi una volta sola. Si chiama **gradient accumulation**. Ricordati di dividere la loss per 4, altrimenti il passo diventa quattro volte più lungo.

## Errori tipici

**Dimentichi di azzerare i gradienti.** Il primo passo va bene, poi la loss oscilla o esplode. In PyTorch la riga che manca è `optimizer.zero_grad()`.

**Scrivi `=` al posto di `+=`.** Con formule semplici funziona tutto. Appena un valore viene usato due volte, il gradiente è sbagliato e non ricevi nessun errore. Solo un gradient check lo scopre.

**Esci dal grafo senza accorgertene.** In PyTorch, se trasformi un tensore in NumPy o ne prendi il valore con `.item()`, ottieni un numero normale che non ricorda più nulla. Se poi lo usi nella loss, i pesi che stanno prima non ricevono gradiente. Il sintomo è `grad` uguale a `None`.

**Fai il gradient check con uno spostamento sbagliato.** Se $h$ è troppo grande la misura è approssimativa, se è troppo piccolo vincono gli errori di arrotondamento. Con numeri a 64 bit, $10^{-5}$ o $10^{-6}$ vanno bene. Con numeri a 32 bit il controllo è poco affidabile.

**Inizializzi tutti i pesi a zero.** I neuroni dello stesso layer partono uguali, ricevono lo stesso gradiente e restano uguali per sempre: è come averne uno solo. I valori iniziali devono essere casuali.

**Confondi backward e aggiornamento.** `loss.backward()` calcola i gradienti ma non tocca i pesi. Se la loss resta identica a ogni passo, forse manca la riga che li sposta.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Grafo computazionale | Il disegno di un calcolo: valori collegati da operazioni |
| Forward | Il calcolo normale, dagli ingressi alla loss |
| Backward | Il percorso al contrario, che calcola i gradienti |
| Backpropagation | La chain rule applicata dalla fine verso l'inizio, riusando i risultati |
| Autograd | Un sistema che registra le operazioni e calcola i gradienti da solo |
| Derivata locale | La derivata di una singola operazione rispetto ai suoi ingressi |
| Ordinamento topologico | Un ordine in cui ogni nodo viene dopo quelli da cui dipende |
| Gradient check | Confrontare il gradiente calcolato con quello misurato |
| Tanh | Una funzione a S con uscite tra −1 e 1 |
| Bias | Il numero che un neurone aggiunge alla somma pesata |
| Layer nascosto | Neuroni che stanno tra l'ingresso e l'uscita |
| XOR | Rispondere "sì" solo quando due ingressi sono diversi |

## Esercizio: Insegnare nuove operazioni al tuo autograd

Il motore qui sotto è quello della lezione, e conosce solo somme e prodotti. Aggiungi tu l'esponenziale, il logaritmo e le potenze con esponente fisso, come `x ** 3`. Per ognuna devi dire due cose: come si calcola il risultato, e come si passa indietro il gradiente. La derivata locale la trovi nella tabella della lezione sulle derivate.

Con questi tre pezzi puoi costruire la sigmoid senza scrivere nessuna derivata nuova: ci pensa il grafo. I test fanno un gradient check su ogni operazione, e controllano anche il caso in cui lo stesso valore viene usato più volte.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Carta e penna.** Disegna il grafo di $f = (a + b) \cdot (b + 1)$ con $a = 2$ e $b = 3$, e calcola i gradienti di $a$ e di $b$. Poi controlla con `Value`. *Suggerimento: $b$ prende due strade.*
2. **Una nuova operazione.** Aggiungi la ReLU: se il valore è positivo passa il gradiente, altrimenti passa zero. Verificala con un gradient check in un punto positivo e in uno negativo. *Suggerimento: copia la struttura di `tanh`.*
3. **Quanti neuroni servono?** Riaddestra la rete XOR con 1, 2, 3 e 8 neuroni nascosti, e con cinque seed diversi per ognuno. Quante volte impara? *Suggerimento: considera "imparato" una loss finale sotto 0,05.*
4. **Rompilo apposta.** Togli la riga che azzera i gradienti e disegna le due curve della loss, con e senza. Descrivi in due frasi che cosa vedi.

**Hai finito quando** sai calcolare a mano i gradienti di un grafo con cinque nodi, e la tua ReLU supera il gradient check.

## Mettiti alla prova

**1. Che cosa fa la backpropagation?**

- **A.** Aggiorna i pesi del modello
- **B.** Calcola il gradiente della loss rispetto a tutti i pesi, partendo dalla fine
- **C.** Prova a spostare un peso alla volta e guarda che cosa succede

<details>
<summary>Risposta</summary>

**B.** Calcola soltanto i gradienti. A spostare i pesi ci pensa poi il gradient descent, che è un passo separato.

</details>

**2. In c = a · b, con a = 5 e b = 3, il gradiente di c vale 2. Quanto vale il gradiente di a?**

- **A.** 10
- **B.** 2
- **C.** 6

<details>
<summary>Risposta</summary>

**C.** In un prodotto ogni fattore riceve il gradiente moltiplicato per il valore dell'altro: 2 · 3 = 6.

</details>

**3. Perché nel codice si scrive grad += e non grad =?**

- **A.** Perché un valore usato più volte riceve un contributo da ogni strada, e i contributi si sommano
- **B.** Perché è più veloce
- **C.** Perché i gradienti sono sempre positivi

<details>
<summary>Risposta</summary>

**A.** Con il semplice = l'ultimo contributo cancellerebbe i precedenti. Con a · a, per esempio, otterresti metà del gradiente giusto.

</details>

**4. Perché bisogna percorrere il grafo in ordine inverso, e non in un ordine qualsiasi?**

- **A.** Per risparmiare memoria
- **B.** Perché un nodo può passare indietro il gradiente solo quando lo ha ricevuto tutto
- **C.** Perché Python lo richiede

<details>
<summary>Risposta</summary>

**B.** Se un nodo partisse prima di aver ricevuto tutti i contributi, passerebbe indietro un valore incompleto.

</details>

**5. Il training non funziona, e scopri di non aver azzerato i gradienti tra un passo e l'altro. Che cosa stava succedendo?**

- **A.** Ogni passo usava la somma di tutti i gradienti calcolati fino a quel momento
- **B.** I pesi non cambiavano mai
- **C.** La loss veniva calcolata due volte

<details>
<summary>Risposta</summary>

**A.** I gradienti si accumulano. In PyTorch vale lo stesso: per questo in ogni training trovi optimizer.zero_grad().

</details>

## Per approfondire

- [Andrej Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [3Blue1Brown: Backpropagation](https://www.3blue1brown.com/lessons/backpropagation)
- [PyTorch: A gentle introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)

---

[← 10. Entropia e cross-entropy: misurare la sorpresa](../10-entropy-cross-entropy/README.it.md) &nbsp;·&nbsp; [12. Ottimizzazione: dal gradient descent ad Adam →](../12-optimization/README.it.md)
