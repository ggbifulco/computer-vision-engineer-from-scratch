[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Derivate, gradienti e chain rule

Come si misura l'effetto di una piccola modifica, e come lo si segue attraverso tante funzioni in fila. È la matematica che permette a un modello di imparare.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-derivatives-chain-rule/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/derivatives-chain-rule)

## A cosa serve

Sei sotto la doccia e l'acqua è troppo fredda. Giri la manopola di un millimetro verso il caldo e senti che cosa succede. Se la temperatura sale un po', continui a girare. Se sale troppo in fretta, torni indietro. Se non cambia niente, provi l'altra manopola.

**Un modello impara nello stesso modo.** Al posto delle manopole ha i pesi, al posto della temperatura ha un numero che misura quanto sta sbagliando, la **loss**. Per ogni peso si fa la stessa domanda: "se ti aumento di pochissimo, l'errore sale o scende? E di quanto?". Poi li sposta tutti di un passettino nella direzione che fa scendere l'errore, e ricomincia.

La risposta a quella domanda si chiama **derivata**. Con la doccia bastano due manopole e un po' di pazienza. Un modello linguistico ha miliardi di pesi, quindi provarli uno alla volta richiederebbe secoli. Serve un modo per calcolare tutte le risposte insieme, ed esiste: si chiama **chain rule**.

In questa lezione imparerai:

- che cos'è una derivata, partendo da qualcosa che conosci: la velocità di un'auto;
- come si calcola, prima misurandola e poi con le regole;
- che cosa cambia quando gli ingressi sono tanti, e perché il **gradiente** indica la salita più ripida;
- come funziona la chain rule, che permette di seguire l'effetto di una modifica attraverso tante funzioni in fila.

Alla fine calcolerai a mano come correggere i pesi di un piccolo neurone, e lo vedrai imparare. Nelle lezioni successive lascerai fare questo lavoro al computer, ma dopo averlo fatto una volta con le tue mani saprai che cosa succede quando scrivi `loss.backward()`.

Ti servono le lezioni sui vettori e sulle funzioni. In particolare ricorda che la **pendenza** di una retta dice di quanto sale l'uscita quando l'ingresso aumenta di 1.

## Come funziona

### Dalla velocità media alla velocità in un istante

Fai 100 km in due ore: la tua velocità media è 50 km/h. Ma il tachimetro non ha segnato 50 per tutto il viaggio: in autostrada diceva 120, al semaforo 0. Come fa il tachimetro a sapere la velocità **in questo preciso momento**, se per misurare una velocità bisogna percorrere un po' di strada?

L'idea è usare un intervallo sempre più corto. Quanta strada hai fatto nell'ultimo minuto? Nell'ultimo secondo? Nell'ultimo decimo di secondo? Man mano che l'intervallo si accorcia, la media si avvicina a un valore preciso: la velocità istantanea.

Con una funzione qualsiasi si fa lo stesso. Prendiamo $f(x) = x^2$ e chiediamoci quanto è ripida nel punto $x = 3$. È una curva, quindi la pendenza cambia da un punto all'altro. Però possiamo prendere due punti vicini, $x$ e $x + h$, e calcolare la pendenza della retta che li unisce:

$$
\text{pendenza} = \frac{f(x + h) - f(x)}{h}
$$

Sopra c'è quanto si sale, sotto quanto ci si sposta. Con $h = 2$ si ottiene $\frac{25 - 9}{2} = 8$. Con $h = 1$ si ottiene $\frac{16 - 9}{1} = 7$. Con $h = 0{,}1$ si ottiene 6,1, con $h = 0{,}01$ si ottiene 6,01. Il risultato si avvicina a **6**.

![La retta per due punti diventa la tangente](figures/tangent.it.svg)

*Quando i due punti si avvicinano, la retta che li unisce finisce per toccare la curva in un punto solo: diventa la retta tangente.*

Quel 6 è la **derivata** di $f$ nel punto 3. La definizione completa è:

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

$\lim_{h \to 0}$ si legge "limite per h che tende a zero" e vuol dire: il valore a cui ci si avvicina rendendo $h$ sempre più piccolo. Non si può mettere direttamente $h = 0$, perché si dividerebbe per zero. $f'(x)$ si legge "f primo di x". La troverai scritta anche così:

$$
f'(x) = \frac{df}{dx}
$$

Questa notazione, "de f su de x", ricorda da dove viene: una piccola variazione di $f$ divisa per una piccola variazione di $x$.

### Leggere una derivata

La derivata risponde alla domanda della doccia: **se aumento di pochissimo l'ingresso, di quanto cambia l'uscita?** Se $f'(3) = 6$, aumentando $x$ di 0,01 l'uscita aumenta di circa $6 \cdot 0{,}01 = 0{,}06$. Verifica: $3{,}01^2 = 9{,}0601$, contro 9.

Il segno e la grandezza dicono tutto quello che serve:

- **positiva**: la funzione sale. Per farla scendere bisogna diminuire $x$;
- **negativa**: la funzione scende. Per farla scendere ancora bisogna aumentare $x$;
- **grande**, in positivo o in negativo: una piccola modifica ha un grande effetto;
- **zero**: la funzione in quel punto è piatta.

L'ultimo caso è il più interessante. In cima a una collina e in fondo a una valle il terreno è piatto, quindi **nei punti di massimo e di minimo la derivata vale zero**.

![Una funzione e la sua derivata, una sopra l'altra](figures/function-and-derivative.it.svg)

*Sopra la funzione, sotto la sua derivata. Dove la prima sale la seconda è positiva, dove è piatta la seconda passa per lo zero.*

Attenzione a non confondere i due grafici. Quello sotto non dice quanto vale la funzione, ma quanto è ripida. Nel punto $x = 0$ la funzione vale 0, ma sta scendendo, e infatti la derivata è −1.

### Le regole, senza impararle a memoria

Per trovare la derivata non serve rifare ogni volta il ragionamento con $h$. Facciamolo una volta per $x^2$, con lettere al posto dei numeri:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{x^2 + 2xh + h^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h
$$

Quando $h$ diventa piccolissimo resta $2x$. Quindi la derivata di $x^2$ è $2x$, in qualsiasi punto: in $x = 3$ fa 6, come avevamo trovato. In modo simile si ricavano tutte le altre. Queste sono quelle che incontrerai di continuo:

| Funzione | Derivata | Da ricordare |
|---|---|---|
| un numero fisso, come $5$ | $0$ | una cosa che non cambia ha pendenza zero |
| $a\,x$ | $a$ | la pendenza di una retta è sempre la stessa |
| $x^n$ | $n\,x^{n-1}$ | l'esponente scende davanti e diminuisce di 1 |
| $e^x$ | $e^x$ | l'esponenziale è uguale alla propria pendenza |
| $\ln(x)$ | $\frac{1}{x}$ | cresce sempre più piano |
| $\sigma(x)$, la sigmoid | $\sigma(x)\,(1 - \sigma(x))$ | si calcola dal risultato, senza altri esponenziali |
| $\max(0, x)$, la ReLU | $1$ se $x > 0$, altrimenti $0$ | lascia passare tutto o niente |

La riga di $e^x$ mantiene la promessa della lezione precedente. È il motivo per cui $e$ è la base preferita: nessun'altra ha una derivata così semplice.

Altre due regole servono a combinare le funzioni. La derivata di una **somma** è la somma delle derivate: se il prezzo totale è cibo più bevande, l'aumento totale è l'aumento del cibo più quello delle bevande. Per un **prodotto** si tiene fermo un fattore alla volta:

$$
(f + g)' = f' + g' \qquad\qquad (f \cdot g)' = f' \cdot g + f \cdot g'
$$

Immagina un rettangolo di base $f$ e altezza $g$. Se allunghi di poco la base, l'area cresce di una striscia alta $g$. Se allunghi di poco l'altezza, cresce di una striscia larga $f$. L'aumento totale è la somma delle due strisce.

### Tanti ingressi: le derivate parziali

La doccia ha due manopole, un modello miliardi. Quando una funzione ha più ingressi si chiede la derivata **rispetto a uno alla volta**, tenendo fermi tutti gli altri. Si chiama **derivata parziale** e si scrive con una "d" arrotondata, $\partial$.

Prendiamo una valle descritta da questa formula, dove $x$ e $y$ sono la posizione e $f$ è l'altezza:

$$
f(x, y) = x^2 + 3y^2
$$

Per la derivata rispetto a $x$ si tratta $y$ come un numero qualsiasi. Il pezzo $3y^2$ non cambia, quindi la sua derivata è zero, e resta $2x$. Per quella rispetto a $y$ si fa il contrario:

$$
\frac{\partial f}{\partial x} = 2x \qquad\qquad \frac{\partial f}{\partial y} = 6y
$$

Nel punto $[2, 1]$ valgono 4 e 6. Vuol dire che, da lì, muoversi lungo $y$ fa cambiare l'altezza una volta e mezza più in fretta che muoversi lungo $x$.

### Il gradiente: la freccia della salita

Se metti tutte le derivate parziali in un vettore, ottieni il **gradiente**. Si indica con $\nabla$, un triangolo rovesciato che si legge "nabla":

$$
\nabla f = \left[\frac{\partial f}{\partial x},\ \frac{\partial f}{\partial y}\right] = [2x,\ 6y]
$$

Nel punto $[2, 1]$ il gradiente è $[4, 6]$. È un vettore, quindi si può disegnare come una freccia, e questa freccia ha una proprietà bellissima: **punta sempre nella direzione in cui si sale più in fretta**.

![Le curve di livello di una valle con il gradiente in alcuni punti](figures/gradient.it.svg)

*La valle vista dall'alto. Ogni linea unisce punti alla stessa altezza, come sulle mappe di montagna. Il gradiente è perpendicolare alle linee e punta verso l'alto.*

Perché proprio la salita più ripida? Perché, se fai un passettino $\mathbf{s}$, l'altezza cambia di circa $\nabla f \cdot \mathbf{s}$: è un prodotto scalare. Dalla prima lezione sai che il prodotto scalare è massimo quando i due vettori puntano nella stessa direzione, zero quando sono perpendicolari e negativo quando sono opposti. Quindi:

- un passo **nella direzione** del gradiente fa salire il più possibile;
- un passo **perpendicolare** lascia l'altezza quasi uguale: si cammina lungo una curva di livello;
- un passo nella direzione **opposta** fa scendere il più possibile.

Tutto il training delle reti neurali sta in quest'ultima frase. L'altezza è la loss, la posizione è l'insieme dei pesi. Si calcola il gradiente, si fa un passo nella direzione opposta, si ricomincia. Si chiama **gradient descent**:

$$
\mathbf{w}_{\text{nuovo}} = \mathbf{w} - \eta\,\nabla \text{loss}(\mathbf{w})
$$

La lettera greca $\eta$ ("eta") è il **learning rate**, cioè quanto è lungo il passo. A questo argomento è dedicata un'intera lezione, tra poco.

### La chain rule: seguire l'effetto lungo una catena

Resta un problema. In un modello un peso non agisce direttamente sulla loss: cambia un numero, che entra in una funzione, che entra in un'altra, e così via fino in fondo. Come si calcola la derivata alla fine della catena?

Partiamo da un esempio quotidiano. Lavori a ore: per ogni ora in più guadagni 15 euro. Ogni euro vale 1,10 dollari. Di quanti dollari aumenta il tuo guadagno per ogni ora in più? $15 \cdot 1{,}10 = 16{,}50$. Hai **moltiplicato** i due effetti, senza pensarci.

La chain rule dice esattamente questo. Se $y$ dipende da $u$ e $u$ dipende da $x$:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

Con le funzioni: prendiamo $y = (3x + 1)^2$. Dentro c'è $u = 3x + 1$, fuori c'è $y = u^2$. La derivata del pezzo esterno è $2u$, quella del pezzo interno è 3, quindi:

$$
\frac{dy}{dx} = 2u \cdot 3 = 6\,(3x + 1)
$$

Per $x = 1$ fa 24. Controllo rapido: $4^2 = 16$ e $(3 \cdot 1{,}01 + 1)^2 = 4{,}03^2 = 16{,}2409$. L'aumento è 0,2409 per uno spostamento di 0,01, cioè circa 24.

Se i passaggi sono dieci, si moltiplicano dieci derivate. Ognuna si chiama **derivata locale**, perché riguarda soltanto un passaggio e non ha bisogno di sapere che cosa c'è prima o dopo. È questo a rendere la chain rule così potente: **un calcolo enorme si divide in tanti pezzi banali**.

### Un neurone, dall'inizio alla fine

Applichiamo tutto a un caso vero, il più piccolo possibile. Vogliamo prevedere se uno studente supererà l'esame in base alle ore di studio $x$. Il modello è un neurone con un solo ingresso:

$$
z = w x + b \qquad y = \sigma(z) \qquad \text{loss} = (y - t)^2
$$

$w$ e $b$ sono i pesi da trovare. La sigmoid trasforma $z$ in un numero tra 0 e 1, la probabilità di passare. $t$ è la risposta giusta (*target*): 1 se l'esame è superato. La loss è il quadrato dell'errore.

Lo studente ha studiato $x = 2$ ore ed è passato, quindi $t = 1$. Partiamo con pesi a caso, $w = 0{,}5$ e $b = -2$. Prima si calcolano i valori in avanti, un passaggio alla volta. È il **forward**:

- $z = 0{,}5 \cdot 2 - 2 = -1$
- $y = \sigma(-1) = 0{,}269$
- $\text{loss} = (0{,}269 - 1)^2 = 0{,}534$

Il modello dà solo il 27% di probabilità, ma lo studente è passato: sta sbagliando. Come bisogna cambiare $w$? Si parte dalla fine e si torna indietro, un passaggio alla volta. È il **backward**:

- quanto cambia la loss se cambia $y$? $2(y - t) = 2(0{,}269 - 1) = -1{,}462$
- quanto cambia $y$ se cambia $z$? $y(1 - y) = 0{,}269 \cdot 0{,}731 = 0{,}197$
- quanto cambia $z$ se cambia $w$? $x = 2$

La chain rule dice di moltiplicarli:

$$
\frac{\partial\,\text{loss}}{\partial w} = \frac{\partial\,\text{loss}}{\partial y} \cdot \frac{\partial y}{\partial z} \cdot \frac{\partial z}{\partial w} = -1{,}462 \cdot 0{,}197 \cdot 2 = -0{,}575
$$

![Il neurone come catena di passaggi, con valori e derivate](figures/chain.it.svg)

*Le frecce blu portano avanti i valori, quelle arancioni riportano indietro le derivate.*

Il risultato è negativo: aumentando $w$ la loss scende. È quello che ci aspettavamo, perché lo studente è passato e il modello deve dare più importanza alle ore di studio. Per $b$ l'unica differenza è l'ultimo passaggio, dove $\frac{\partial z}{\partial b} = 1$: si ottiene $-0{,}287$.

Nota un particolare: i primi due fattori sono gli stessi per $w$ e per $b$. Basta calcolarli una volta sola. In una rete con milioni di pesi questo riutilizzo fa risparmiare una quantità enorme di lavoro, e ha un nome, **backpropagation**. La costruirai tra poche lezioni.

### Quando le strade sono più di una

Manca un ultimo caso. Se una variabile influenza il risultato attraverso più strade, i contributi si **sommano**. Se lavori un'ora in più guadagni 15 euro, ma ne spendi 4 per il pranzo: l'effetto totale è $15 - 4 = 11$.

$$
\frac{dy}{dx} = \frac{\partial y}{\partial u}\frac{du}{dx} + \frac{\partial y}{\partial v}\frac{dv}{dx}
$$

Per esempio, in $y = x \cdot x$ la variabile compare due volte. La prima strada contribuisce con $x$, la seconda pure: in tutto $2x$, la derivata di $x^2$ che già conosciamo. La regola da ricordare è breve: **lungo una strada si moltiplica, tra strade diverse si somma**.

## Scriviamo il codice

### Passo 1: avvicinare i due punti

Calcoliamo la pendenza di $x^2$ in 3, con $h$ sempre più piccolo.

```python
def f(x):
    return x ** 2

for h in (1, 0.1, 0.01, 0.0001):
    print(f"h = {h:<7} slope = {(f(3 + h) - f(3)) / h:.4f}")
```
```text
h = 1       slope = 7.0000
h = 0.1     slope = 6.1000
h = 0.01    slope = 6.0100
h = 0.0001  slope = 6.0001
```

Il valore si avvicina a 6, come previsto dalla regola $2x$.

### Passo 2: misurare una derivata e confrontarla con la regola

Invece di $x$ e $x + h$ usiamo due punti ai due lati, $x - h$ e $x + h$. Si chiama **differenza centrale** ed è molto più precisa, perché gli errori a destra e a sinistra quasi si compensano. Ogni voce del dizionario contiene una funzione e la derivata data dalla tabella delle regole.

```python
def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)     # one step on each side of x

import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

rules = {
    "x**3":    (lambda x: x ** 3,  lambda x: 3 * x ** 2),
    "exp(x)":  (math.exp,          math.exp),
    "ln(x)":   (math.log,          lambda x: 1 / x),
    "sigmoid": (sigmoid,           lambda x: sigmoid(x) * (1 - sigmoid(x))),
}
for name, (function, rule) in rules.items():
    print(f"{name:8s} measured {derivative(function, 2):.6f}   rule {rule(2):.6f}")
```
```text
x**3     measured 12.000000   rule 12.000000
exp(x)   measured 7.389056   rule 7.389056
ln(x)    measured 0.500000   rule 0.500000
sigmoid  measured 0.104994   rule 0.104994
```

Le due colonne coincidono. Tieni da parte questo trucco, perché è il modo migliore per scoprire se una derivata calcolata a mano è sbagliata.

### Passo 3: il gradiente

Con più ingressi si ripete la stessa misura spostandone uno alla volta. `step` è un vettore di zeri con un solo valore diverso da zero: quello dell'ingresso che stiamo muovendo.

```python
import numpy as np

def numerical_gradient(f, x, h=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h                            # move one input, keep the others still
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad

def hill(p):
    return p[0] ** 2 + 3 * p[1] ** 2

p = np.array([2.0, 1.0])
print("gradient", numerical_gradient(hill, p).round(4), "  by hand", np.array([2 * p[0], 6 * p[1]]))
```
```text
gradient [4. 6.]   by hand [4. 6.]
```

### Passo 4: verificare la direzione della salita

Partiamo da $[2, 1]$, dove l'altezza è 7, e facciamo un passo lungo 0,01 in cinque direzioni diverse, ruotando ogni volta il gradiente di 45 gradi. Riconosci la matrice di rotazione della lezione sull'algebra lineare.

```python
g = numerical_gradient(hill, p)
g = g / np.linalg.norm(g)
print("height now", hill(p))
for degrees in (0, 45, 90, 135, 180):
    a = np.radians(degrees)
    rotate = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    change = hill(p + 0.01 * rotate @ g) - hill(p)
    print(f"step at {degrees:3d} degrees from the gradient: change {change:+.4f}")
```
```text
height now 7.0
step at   0 degrees from the gradient: change +0.0723
step at  45 degrees from the gradient: change +0.0513
step at  90 degrees from the gradient: change +0.0002
step at 135 degrees from the gradient: change -0.0509
step at 180 degrees from the gradient: change -0.0719
```

La salita massima è a 0 gradi, cioè nella direzione del gradiente. A 90 gradi l'altezza quasi non cambia. A 180 si scende il più possibile. È quello che prevedeva il prodotto scalare.

### Passo 5: forward e backward di un neurone

Ecco il neurone dello studente, con gli stessi numeri calcolati a mano. Prima il forward, poi le derivate locali, poi i prodotti. Nell'ultima riga controlliamo il risultato con il gradiente misurato.

```python
x, target = 2.0, 1.0                           # hours of study, result: passed
w, b = 0.5, -2.0                               # the weights to improve

z = w * x + b                                  # forward: one step at a time
y = sigmoid(z)
loss = (y - target) ** 2
print(f"z = {z:.3f}  y = {y:.3f}  loss = {loss:.3f}")

dloss_dy = 2 * (y - target)                    # local derivatives
dy_dz = y * (1 - y)
dz_dw, dz_db = x, 1.0
dw = dloss_dy * dy_dz * dz_dw                  # chain rule: multiply along the path
db = dloss_dy * dy_dz * dz_db
print(f"dloss/dw = {dw:.4f}  dloss/db = {db:.4f}")

def loss_of(p):
    return (sigmoid(p[0] * x + p[1]) - target) ** 2

print("measured", numerical_gradient(loss_of, np.array([w, b])).round(4))
```
```text
z = -1.000  y = 0.269  loss = 0.534
dloss/dw = -0.5749  dloss/db = -0.2875
measured [-0.5749 -0.2875]
```

### Passo 6: imparare

Ripetiamo il calcolo 200 volte, e ogni volta spostiamo $w$ e $b$ nella direzione opposta alla derivata. Il learning rate qui è 1.

```python
for step in range(1, 201):
    y = sigmoid(w * x + b)
    slope = 2 * (y - target) * y * (1 - y)
    w -= 1.0 * slope * x                       # against the gradient: downhill
    b -= 1.0 * slope
    if step in (1, 10, 200):
        print(f"step {step:3d}: w = {w:.2f}  b = {b:.2f}  loss = {loss_of([w, b]):.4f}")
```
```text
step   1: w = 1.07  b = -1.71  loss = 0.1540
step  10: w = 1.89  b = -1.31  loss = 0.0061
step 200: w = 2.54  b = -0.98  loss = 0.0003
```

Dopo un solo passo la loss passa da 0,534 a 0,154. Dopo 200 è quasi zero: il neurone ha imparato che quello studente è passato.

![La loss scende a ogni passo](figures/descent.it.svg)

*All'inizio scende in fretta, poi sempre più piano: vicino al minimo la pendenza è piccola, quindi anche i passi lo sono.*

Certo, imparare un solo esempio non serve a molto. Ma il procedimento è identico a quello usato per i modelli più grandi del mondo: forward, loss, backward, un passo in discesa.

Per eseguirlo: `python learn.py run 8`.

## In produzione

### Perché non basta misurare

Il metodo del passo 3 funziona sempre, ma per ogni peso bisogna calcolare la funzione due volte. Con un miliardo di pesi servono due miliardi di forward per fare **un solo passo**. La backpropagation ottiene lo stesso gradiente al costo di pochi forward, qualunque sia il numero di pesi. È la differenza tra un calcolo impossibile e uno che dura una frazione di secondo.

| | Misurare ogni derivata | Chain rule all'indietro |
|---|---|---|
| Forward necessari con $n$ pesi | $2n$ | circa 2 o 3 |
| Precisione | approssimata | esatta, a parte gli arrotondamenti |
| Quando si usa | per controllare | per il training |

### Il gradient check

La misura resta preziosa come controllo. Ogni volta che scrivi una derivata a mano, confrontala con la differenza centrale su un esempio piccolo. In PyTorch lo fa `torch.autograd.gradcheck`. Per confrontare due gradienti si guarda l'errore relativo:

$$
\frac{\lVert \mathbf{g}_{\text{calcolato}} - \mathbf{g}_{\text{misurato}} \rVert}{\lVert \mathbf{g}_{\text{calcolato}} \rVert + \lVert \mathbf{g}_{\text{misurato}} \rVert}
$$

Se è sotto $10^{-6}$ va tutto bene. Se supera $10^{-3}$ c'è quasi sicuramente un errore.

### Perché i gradienti spariscono, o esplodono

La chain rule moltiplica una derivata locale per ogni layer. La derivata della sigmoid vale al massimo 0,25. Con 20 layer di fila il gradiente che arriva al primo è moltiplicato al massimo per $0{,}25^{20} \approx 10^{-12}$: praticamente zero, e i primi layer non imparano. È il **vanishing gradient**. Se le derivate locali sono maggiori di 1 succede il contrario, l'**exploding gradient**.

Molte scelte che incontrerai nelle reti moderne servono a tenere quel prodotto vicino a 1: la ReLU, che ha derivata 1 per tutti i numeri positivi, l'inizializzazione dei pesi, la normalizzazione, le connessioni che saltano i layer.

## Errori tipici

**Aggiungi il gradiente invece di toglierlo.** La loss sale a ogni passo. Il gradiente punta verso la salita: per scendere ci vuole il segno meno.

**Usi un $h$ troppo piccolo.** Sembra che più è piccolo, meglio sia, ma non è così. Con $h = 10^{-15}$ i due valori di $f$ sono quasi identici, la loro differenza perde quasi tutte le cifre significative e il risultato diventa casuale. Per la differenza centrale un valore intorno a $10^{-5}$ va bene quasi sempre.

**Dimentichi un pezzo della catena.** La derivata di $(3x + 1)^2$ non è $2(3x + 1)$: manca il 3 che viene dall'interno. È l'errore più comune con la chain rule, e il gradient check lo trova subito.

**Usi i valori già aggiornati.** Se modifichi $w$ e poi calcoli la derivata di $b$ con il nuovo $w$, stai mescolando due momenti diversi. Prima si calcolano tutte le derivate, poi si aggiornano tutti i pesi.

**Pensi che derivata zero significhi "minimo trovato".** Può essere anche un massimo, oppure un punto di sella: piatto, ma con una salita da una parte e una discesa dall'altra, come un passo di montagna.

**Cerchi la derivata dove non c'è.** La ReLU in 0 ha uno spigolo: a sinistra la pendenza è 0, a destra è 1. Le librerie scelgono per convenzione 0, e in pratica non è un problema. Un gradino, invece, è piatto ovunque: la derivata è zero e il modello non riceve nessuna indicazione. Per questo l'accuracy, che cambia a scatti, non si può usare come loss.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Derivata | La pendenza di una funzione in un punto: di quanto cambia l'uscita se l'ingresso cambia di pochissimo |
| Retta tangente | La retta che tocca la curva in un punto e ha la stessa pendenza |
| Limite | Il valore a cui ci si avvicina, anche senza mai raggiungerlo |
| Derivata parziale | La derivata rispetto a un solo ingresso, tenendo fermi gli altri |
| Gradiente | Il vettore di tutte le derivate parziali: punta verso la salita più ripida |
| Curva di livello | Una linea che unisce i punti in cui la funzione ha lo stesso valore |
| Loss | Il numero che misura quanto sbaglia un modello |
| Gradient descent | Ripetere piccoli passi nella direzione opposta al gradiente |
| Learning rate | Quanto è lungo ogni passo |
| Chain rule | Lungo una catena di funzioni le derivate si moltiplicano; tra strade diverse si sommano |
| Derivata locale | La derivata di un singolo passaggio della catena |
| Forward | Il calcolo dei valori, dall'ingresso alla loss |
| Backward | Il calcolo delle derivate, dalla loss verso l'ingresso |
| Gradient check | Il confronto tra un gradiente calcolato e uno misurato |

## Esercizio: Gradienti di un neurone, calcolati e verificati

Nella lezione hai seguito a mano la chain rule per un neurone con un solo ingresso e un solo studente. Qui gli ingressi e gli esempi diventano tanti: ogni riga di `X` è un esempio, ogni colonna un ingresso.

Scrivi prima `numerical_gradient`, che misura il gradiente spostando un numero alla volta. Poi scrivi `neuron_gradients`, che lo calcola con la chain rule. Infine `relative_error`, che confronta i due risultati in modo che funzioni sia con numeri grandi sia con numeri piccolissimi. Quando i primi due coincidono, sai che le tue derivate sono giuste.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 8
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Derivate a mano.** Trova la derivata di $x^3$, di $5x^2 + 2x$ e di $e^{2x}$. *Suggerimento: per l'ultima serve la chain rule, e quello che sta dentro è $2x$.*
2. **Trova il minimo.** Per quale $x$ la funzione $f(x) = x^2 - 6x + 10$ è più bassa? Risolvi con la derivata, poi controlla con la gradient descent partendo da $x = 0$. *Suggerimento: nel minimo la derivata è zero.*
3. **Quale $h$ scegliere?** Misura la derivata di $x^3$ in 2 con $h = 10^{-1}, 10^{-3}, \dots, 10^{-15}$ e disegna l'errore su scala logaritmica. Che forma ha il grafico? *Suggerimento: il valore giusto è 12; usa `plt.loglog`.*
4. **Due studenti.** Aggiungi un secondo studente che ha studiato 0,5 ore e non è passato ($t = 0$). La loss è la media delle due. Quali $w$ e $b$ trova il neurone? *Suggerimento: la derivata di una media è la media delle derivate.*

**Hai finito quando** il gradiente calcolato a mano e quello misurato coincidono anche con due studenti, e sai spiegare a parole tue perché la loss scende sempre più lentamente.

## Mettiti alla prova

**1. La derivata di una funzione in un punto vale −4. Che cosa significa?**

- **A.** Che la funzione in quel punto vale −4
- **B.** Che aumentando di pochissimo l'ingresso, l'uscita diminuisce circa 4 volte tanto
- **C.** Che la funzione ha un minimo in quel punto

<details>
<summary>Risposta</summary>

**B.** La derivata è una pendenza, non un valore. Il segno meno dice che la funzione sta scendendo.

</details>

**2. Quanto vale la derivata nel punto più basso di una valle?**

- **A.** Il valore più piccolo possibile
- **B.** Dipende da quanto è profonda la valle
- **C.** Zero

<details>
<summary>Risposta</summary>

**C.** In fondo alla valle il terreno è piatto: a sinistra scende, a destra sale, nel mezzo la pendenza è zero.

</details>

**3. In che direzione punta il gradiente?**

- **A.** Verso la salita più ripida
- **B.** Verso il minimo
- **C.** Sempre verso l'origine

<details>
<summary>Risposta</summary>

**A.** Per questo durante il training ci si muove nella direzione opposta: si toglie il gradiente, non lo si aggiunge.

</details>

**4. y dipende da u con derivata 3, e u dipende da x con derivata 2. Qual è la derivata di y rispetto a x?**

- **A.** 5
- **B.** 6
- **C.** 1,5

<details>
<summary>Risposta</summary>

**B.** È la chain rule: gli effetti lungo la catena si moltiplicano. Se x aumenta di 1, u aumenta di 2, e y di 3 per ognuno di quei 2.

</details>

**5. La sigmoid riceve in ingresso 10. Perché il gradiente che la attraversa quasi sparisce?**

- **A.** Perché lì la curva è quasi piatta, quindi la sua derivata è vicina a zero
- **B.** Perché 10 è un numero troppo grande per il computer
- **C.** Perché la sigmoid non ha derivata

<details>
<summary>Risposta</summary>

**A.** La chain rule moltiplica per la derivata locale. Se vale quasi zero, tutto quello che c'è prima riceve un segnale minuscolo.

</details>

## Per approfondire

- [3Blue1Brown: Essence of calculus](https://www.3blue1brown.com/topics/calculus)
- [Khan Academy: The gradient](https://www.khanacademy.org/math/multivariable-calculus/multivariable-derivatives/partial-derivative-and-gradient-articles/a/the-gradient)
- [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/)

---

[← 7. Funzioni, esponenziali e logaritmi](../07-functions-exp-log/README.it.md) &nbsp;·&nbsp; [9. Probabilità: ragionare con l'incertezza →](../09-probability-for-ml/README.it.md)
