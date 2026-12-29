[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Vettori, matrici e NumPy

Come si trasformano le cose in numeri, come si misura quanto si somigliano e come si fanno milioni di calcoli in pochi millesimi di secondo.

[English](README.md) · Italiano &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/numpy-vectors)

## A cosa serve

Immagina di voler costruire un sistema che consiglia film. Hai i voti di tante persone e vuoi rispondere a una domanda semplice: **chi ha gusti simili ai miei?** Se trovi una persona che la pensa come te, puoi guardare i film che le sono piaciuti e che tu non hai ancora visto.

Per te rispondere è facile: confronti i voti a occhio. Un computer però non sa che cosa sia un "gusto". Sa fare solo calcoli con i numeri, quindi prima devi rappresentare ogni persona con dei numeri, poi devi trovare un calcolo che dica quanto due persone si somigliano.

Lo stesso problema si ripresenta ovunque nell'intelligenza artificiale. Per riconoscere un volto si confrontano due foto. Per rispondere a una domanda, un chatbot cerca i documenti che parlano dello stesso argomento. In tutti i casi si fanno due cose: si trasforma l'oggetto in un elenco di numeri e si lavora su quei numeri.

![Una cifra scritta a mano e la tabella di numeri che la rappresenta](figures/image-to-numbers.it.svg)

*Un'immagine vista da te e vista dal computer: ogni quadratino è un numero, da 0 (nero) a 16 (bianco).*

In questa lezione imparerai gli strumenti matematici che servono, partendo da zero: vettori, distanze, prodotto scalare e matrici. Per ognuno vedrai prima l'idea, poi la formula, poi un esempio con numeri piccoli che puoi rifare a mano. Alla fine userai **NumPy**, la libreria Python per il calcolo numerico, per scrivere un programma che riconosce a quale gruppo appartiene un punto che non ha mai visto.

Ti serve solo un po' di Python: liste, cicli `for` e funzioni. Se le formule ti spaventano, sappi che sono soltanto un modo più corto di scrivere un calcolo. Le leggeremo insieme, un simbolo alla volta.

## Come funziona

### Vettori: elenchi ordinati di numeri

Giulia ha dato un voto da 1 a 5 a quattro film: uno d'azione, uno romantico, uno di fantascienza e una commedia. I suoi voti, in quest'ordine, sono 5, 1, 4 e 2. Possiamo scriverli così:

$$
\mathbf{g} = [5,\ 1,\ 4,\ 2]
$$

Questo è un **vettore**: un elenco di numeri in cui l'ordine conta. Il primo numero è sempre il voto al film d'azione, il secondo quello al film romantico e così via. Se scambi due numeri, descrivi una persona diversa. Per convenzione i vettori si scrivono con una lettera minuscola in grassetto, e per indicare un singolo elemento si usa un numerino in basso: $g_1 = 5$ è il primo elemento, $g_2 = 1$ il secondo.

La quantità di numeri in un vettore si chiama **dimensione**. Il vettore di Giulia ha dimensione 4. Nei libri troverai la scrittura $\mathbf{g} \in \mathbb{R}^4$, che si legge "g appartiene a R quattro" e vuol dire proprio questo: g è un elenco di 4 numeri reali.

Un vettore con due numeri si può anche disegnare. Basta leggerli come istruzioni per muoversi: $[3, 4]$ significa "3 passi a destra e 4 in alto". Il risultato è una freccia.

![Il vettore 3, 4 disegnato come una freccia lunga 5](figures/vector.it.svg)

*Il vettore [3, 4]: i due numeri sono i lati di un triangolo rettangolo, la freccia è l'ipotenusa.*

Con 4 numeri il disegno non si può più fare, e a maggior ragione con i 768 numeri con cui molti modelli rappresentano una frase. Ma i calcoli restano identici. Quando un'idea ti sembra astratta, pensala con le frecce in due dimensioni: varrà anche per tutte le altre.

### Quanto è lungo un vettore

Per trovare la lunghezza della freccia $[3, 4]$ basta il teorema di Pitagora: $\sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5$. Se i numeri sono di più, la regola non cambia: li elevi tutti al quadrato, li sommi e fai la radice. Il risultato si chiama **norma** e si indica con due barrette:

$$
\lVert \mathbf{v} \rVert = \sqrt{v_1^2 + v_2^2 + \dots + v_d^2} = \sqrt{\sum_{i=1}^{d} v_i^2}
$$

Il simbolo $\sum$ è la lettera greca sigma e significa "somma". Sotto e sopra c'è scritto da dove si parte e dove si arriva: prendi $v_1^2$, poi $v_2^2$, continua fino a $v_d^2$ e somma tutto. Se sai programmare lo conosci già: è un ciclo `for` che aggiunge un valore alla volta a un totale.

### Quanto sono lontani due vettori

Torniamo ai film. Anche Marco e Sara hanno dato i loro voti:

| | Azione | Romantico | Fantascienza | Commedia |
|---|--:|--:|--:|--:|
| Giulia | 5 | 1 | 4 | 2 |
| Marco | 4 | 2 | 5 | 3 |
| Sara | 1 | 5 | 2 | 5 |

A occhio, Giulia somiglia a Marco e non a Sara. Per farlo dire a un calcolo, prendi le differenze tra i voti e misura quanto è lungo il vettore che ottieni. Questa è la **distanza euclidea**:

$$
d(\mathbf{a}, \mathbf{b}) = \lVert \mathbf{a} - \mathbf{b} \rVert = \sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}
$$

Facciamo il conto a mano per Giulia e Marco. Le differenze sono $5-4=1$, $1-2=-1$, $4-5=-1$ e $2-3=-1$. I quadrati valgono tutti 1, la somma è 4 e la radice è **2**. Tra Giulia e Sara le differenze sono 4, −4, 2 e −3: i quadrati sono 16, 16, 4 e 9, la somma è 45 e la radice è circa **6,71**. La distanza tra Giulia e Sara è più del triplo, proprio come ci aspettavamo.

Perché elevare al quadrato? Per due motivi. Senza quadrati, una differenza di +4 e una di −4 si annullerebbero, e due persone con gusti opposti sembrerebbero uguali. Inoltre il quadrato fa pesare di più le differenze grandi: un disaccordo di 4 punti conta 16 volte un disaccordo di 1.

### Il prodotto scalare

Il secondo strumento è il **prodotto scalare**: moltiplichi i numeri nella stessa posizione e sommi i risultati.

$$
\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + a_2 b_2 + \dots + a_d b_d = \sum_{i=1}^{d} a_i b_i
$$

Lo usi già ogni volta che fai la spesa. Se compri 2 pani, 1 bottiglia di latte e 3 mele, che costano 1, 4 e 2 euro, il totale è $2 \cdot 1 + 1 \cdot 4 + 3 \cdot 2 = 12$ euro. Hai appena calcolato il prodotto scalare tra il vettore delle quantità e quello dei prezzi.

Il risultato è un numero solo, e il suo segno dice qualcosa sulla direzione delle due frecce. Se puntano più o meno dalla stessa parte è positivo. Se sono perpendicolari è zero. Se puntano in direzioni opposte è negativo.

![Tre coppie di frecce con prodotto scalare positivo, nullo e negativo](figures/dot-product.it.svg)

*Il segno del prodotto scalare dipende dall'angolo tra i due vettori.*

Il legame con l'angolo $\theta$ è preciso, ed è scritto in questa formula:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta
$$

Il **coseno**, scritto $\cos\theta$, è un numero che dipende solo dall'angolo: vale 1 se le frecce hanno la stessa direzione (0 gradi), 0 se sono perpendicolari (90 gradi) e −1 se sono opposte (180 gradi). Per calcolarlo basta dividere il prodotto scalare per le due norme:

$$
\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

Usato per confrontare due vettori, questo numero si chiama **cosine similarity**. Dividendo per le due norme si elimina l'effetto della lunghezza e resta soltanto la direzione. Per Giulia e Marco il prodotto scalare è $20 + 2 + 20 + 6 = 48$, le norme sono circa 6,78 e 7,35, quindi il coseno è circa 0,96. Per Giulia e Sara è 0,56. Il verdetto è lo stesso della distanza. La cosine similarity tornerà spesso nel percorso, perché è il modo più comune per confrontare il significato di due testi.

### Matrici: tante righe insieme

Se metti i vettori di Giulia, Marco e Sara uno sotto l'altro, ottieni una griglia di numeri: una **matrice**. Si indica con una lettera maiuscola.

$$
V = \begin{bmatrix} 5 & 1 & 4 & 2 \\ 4 & 2 & 5 & 3 \\ 1 & 5 & 2 & 5 \end{bmatrix}
$$

Questa matrice ha 3 righe e 4 colonne, quindi la sua **shape** è `(3, 4)`: prima le righe, poi le colonne. Nel machine learning vale quasi sempre la stessa convenzione: ogni riga è un esempio (una persona, una foto, una casa) e ogni colonna è una caratteristica di quell'esempio, chiamata **feature**.

In NumPy vettori e matrici sono entrambi **array**, cioè griglie di numeri con una, due o più direzioni. Ogni direzione si chiama **asse**. In una matrice l'asse 0 scorre le righe e l'asse 1 scorre le colonne. Quando chiedi una somma o una media, devi dire lungo quale asse calcolarla:

![La matrice dei voti con le medie calcolate lungo i due assi](figures/axes.it.svg)

*Con `axis=1` ottieni una media per persona, con `axis=0` una media per film.*

All'inizio è facile confondersi. C'è una regola che aiuta: **l'asse che indichi è quello che sparisce**. La shape di partenza è `(3, 4)`. Se scrivi `axis=1` elimini il 4 e restano 3 numeri, uno per persona. Se scrivi `axis=0` elimini il 3 e ne restano 4, uno per film.

### Moltiplicare due matrici

Torniamo alla spesa. Adesso i carrelli sono due e i negozi anche, e vogliamo sapere quanto costa ogni carrello in ogni negozio. Servono quattro prodotti scalari: primo carrello con i prezzi del primo negozio, primo carrello con quelli del secondo, e così via. Il **prodotto tra matrici** li calcola tutti insieme:

$$
\underbrace{\begin{bmatrix} 2 & 1 & 3 \\ 0 & 4 & 1 \end{bmatrix}}_{\text{carrelli } (2,\,3)}
\underbrace{\begin{bmatrix} 1 & 2 \\ 4 & 3 \\ 2 & 1 \end{bmatrix}}_{\text{prezzi } (3,\,2)}
= \underbrace{\begin{bmatrix} 12 & 10 \\ 18 & 13 \end{bmatrix}}_{\text{costi } (2,\,2)}
$$

![Una riga della prima matrice e una colonna della seconda producono una casella del risultato](figures/matmul.it.svg)

*Ogni casella del risultato è il prodotto scalare tra una riga della prima matrice e una colonna della seconda: 2·2 + 1·3 + 3·1 = 10.*

In generale, l'elemento nella riga $i$ e nella colonna $j$ del risultato è:

$$
C_{ij} = \sum_{k} A_{ik} \, B_{kj}
$$

Da qui nasce la regola sulle dimensioni. Per fare il prodotto scalare, la riga e la colonna devono avere la stessa lunghezza, quindi il numero di colonne della prima matrice deve essere uguale al numero di righe della seconda:

$$
(n,\ d) \times (d,\ k) \rightarrow (n,\ k)
$$

I due numeri interni devono coincidere e spariscono, quelli esterni danno la shape del risultato. È il controllo che farai più spesso in assoluto quando leggerai il codice di una rete neurale.

In Python i due tipi di moltiplicazione hanno simboli diversi. `A @ B` è il prodotto tra matrici appena visto. `A * B` moltiplica invece ogni numero con quello nella stessa posizione, senza sommare niente. Sono operazioni diverse, e scambiarle è uno degli errori più comuni.

### Broadcasting: quando le dimensioni non coincidono

C'è chi dà voti alti a tutto e chi è sempre severo. Per confrontare i gusti in modo equo conviene togliere a ogni voto la media della persona che l'ha dato. Dopo questa operazione un numero positivo vuol dire "mi è piaciuto più del solito", uno negativo "meno del solito".

I voti hanno shape `(3, 4)`. Le medie sono 3, una per persona. Come si fa a sottrarre 3 numeri da una tabella che ne ha 12? Si scrivono le medie in colonna, con shape `(3, 1)`, e NumPy ripete da solo quella colonna per tutti e 4 i film:

![La colonna delle medie viene ripetuta quattro volte e sottratta ai voti](figures/broadcasting.it.svg)

*Broadcasting: la colonna `(3, 1)` si comporta come se fosse una tabella `(3, 4)`.*

Questo meccanismo si chiama **broadcasting**. Per sapere se due shape sono compatibili, scrivile una sotto l'altra allineandole a destra e confronta i numeri a coppie. Ogni coppia va bene se i due numeri sono uguali oppure se uno dei due è 1. Se una shape è più corta, i posti vuoti a sinistra valgono 1.

| Prima shape | Seconda shape | Risultato |
|---|---|---|
| `(3, 4)` | `(3, 1)` | `(3, 4)`: la colonna si ripete |
| `(3, 4)` | `(4,)` | `(3, 4)`: la riga si ripete |
| `(3, 4)` | `(3,)` | errore: da destra si confrontano 4 e 3 |

L'ultimo caso è quello che capita davvero. `voti.mean(axis=1)` restituisce le medie con shape `(3,)`, e la sottrazione fallisce. Con `voti.mean(axis=1, keepdims=True)` l'asse eliminato resta al suo posto con dimensione 1, la shape diventa `(3, 1)` e il calcolo funziona.

## Scriviamo il codice

Adesso trasformiamo le formule in codice. Partiamo da Python puro, così vedi che dentro non c'è nessuna magia, poi passiamo a NumPy e misuriamo quanto si guadagna. I passi vanno eseguiti in ordine, perché ognuno usa quello che è stato definito prima.

### Passo 1: prodotto scalare, norma e distanza in Python puro

Tre funzioni, una riga ciascuna. `zip` scorre due liste insieme e restituisce le coppie di numeri nella stessa posizione. La norma si ottiene dal prodotto scalare di un vettore con sé stesso, perché $\mathbf{v} \cdot \mathbf{v} = v_1^2 + v_2^2 + \dots$, e la distanza è la norma delle differenze.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return math.sqrt(dot(v, v))

def distance(a, b):
    return norm([x - y for x, y in zip(a, b)])

# ratings: action, romance, sci-fi, comedy
giulia, marco, sara = [5, 1, 4, 2], [4, 2, 5, 3], [1, 5, 2, 5]
print("giulia-marco", round(distance(giulia, marco), 2))
print("giulia-sara ", round(distance(giulia, sara), 2))
```
```text
giulia-marco 2.0
giulia-sara  6.71
```

Sono gli stessi numeri che abbiamo trovato a mano.

### Passo 2: le stesse operazioni con NumPy

Con NumPy le funzioni non servono più, perché le operazioni si scrivono direttamente sugli array. `ratings` è la matrice dei voti. `ratings[0]` è la prima riga, cioè Giulia. Per il prodotto scalare si usa `@`, per la norma `np.linalg.norm`. L'ultima parte sottrae a ogni persona la sua media, con il broadcasting.

```python
import numpy as np

ratings = np.array([giulia, marco, sara], dtype=float)
print("shape", ratings.shape)
print("average per person", ratings.mean(axis=1))
print("average per film  ", ratings.mean(axis=0).round(2))

g, m, s = ratings
cosine = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("dot", g @ m, "  distance", np.linalg.norm(g - m))
print("cosine giulia-marco", cosine(g, m).round(2), "  giulia-sara", cosine(g, s).round(2))

centred = ratings - ratings.mean(axis=1, keepdims=True)   # (3, 4) - (3, 1)
print(centred)
```
```text
shape (3, 4)
average per person [3.   3.5  3.25]
average per film   [3.33 2.67 3.67 3.33]
dot 48.0   distance 2.0
cosine giulia-marco 0.96   giulia-sara 0.56
[[ 2.   -2.    1.   -1.  ]
 [ 0.5  -1.5   1.5  -0.5 ]
 [-2.25  1.75 -1.25  1.75]]
```

Guarda i segni nell'ultima tabella. Giulia e Marco hanno valori positivi e negativi negli stessi film, Sara li ha esattamente al contrario. Tolta la media, la differenza di gusti salta all'occhio.

### Passo 3: tutte le distanze con due cicli

Con tre persone il problema è banale. Un servizio reale ne ha migliaia, e per trovare la più simile bisogna calcolare tantissime distanze. Creiamo due gruppi di punti casuali, 500 e 400, ognuno descritto da 16 numeri, e calcoliamo la distanza tra tutte le coppie nel modo più diretto: un ciclo dentro l'altro.

```python
from time import perf_counter

rng = np.random.default_rng(0)
A = rng.normal(size=(500, 16))   # 500 points, 16 numbers each
B = rng.normal(size=(400, 16))   # 400 points, 16 numbers each

def dist_loop(A, B):
    out = np.empty((len(A), len(B)))
    for i in range(len(A)):
        for j in range(len(B)):
            out[i, j] = np.sqrt(((A[i] - B[j]) ** 2).sum())
    return out

start = perf_counter()
slow = dist_loop(A, B)
print("distances", slow.shape, f"  loop {perf_counter() - start:.3f} s")
```
```text
distances (500, 400)   loop 0.597 s
```

Il risultato è una matrice con 200.000 distanze: nella riga $i$ e nella colonna $j$ c'è quella tra il punto $i$ di `A` e il punto $j$ di `B`. Ci vuole circa mezzo secondo. Sembra poco, ma con dieci volte più punti in entrambi i gruppi le coppie diventano cento volte tante, e si passa a circa un minuto.

### Passo 4: tutte le distanze senza cicli

Facciamo lo stesso calcolo con il broadcasting. Vogliamo confrontare ogni riga di `A` con ogni riga di `B`, ma `(500, 16)` e `(400, 16)` non sono compatibili. La soluzione è aggiungere un asse di dimensione 1, che in NumPy si fa scrivendo `None` tra le parentesi quadre:

- `A[:, None, :]` ha shape `(500, 1, 16)`;
- `B[None, :, :]` ha shape `(1, 400, 16)`;
- la loro differenza ha shape `(500, 400, 16)`: 16 differenze per ogni coppia di punti.

A quel punto si eleva al quadrato e si somma lungo l'ultimo asse (`axis=-1` significa proprio "l'ultimo"). L'asse da 16 sparisce e resta una distanza per coppia.

```python
def dist_vec(A, B):
    diff = A[:, None, :] - B[None, :, :]       # (500, 400, 16)
    return np.sqrt((diff ** 2).sum(axis=-1))   # (500, 400)

start = perf_counter()
fast = dist_vec(A, B)
print(f"vectorised {perf_counter() - start:.3f} s")
assert np.allclose(slow, fast)                 # same numbers, up to rounding
```
```text
vectorised 0.018 s
```

I risultati sono identici, ma il tempo è circa 30 volte più basso. Scrivere un calcolo in questo modo, su interi array invece che un numero alla volta, si dice **vettorizzare**.

![Tempo impiegato dalle due versioni al crescere del numero di punti](figures/timing.it.svg)

*Tempi misurati su un portatile. Più punti ci sono, più conviene evitare i cicli.*

### Passo 5: riconoscere a quale gruppo appartiene un punto

Ora usiamo le distanze per costruire un vero classificatore. Abbiamo 400 punti di cui conosciamo già il gruppo: 200 appartengono al gruppo 0 e 200 al gruppo 1. Quando arriva un punto nuovo, cerchiamo il più vicino tra quelli noti e rispondiamo con il suo gruppo. Questo metodo si chiama **nearest neighbour**, cioè "vicino più prossimo".

Per ogni punto nuovo, `argmin(axis=1)` restituisce la posizione della distanza più piccola nella sua riga. Con `labels[closest]` si legge il gruppo dei punti trovati, tutti in una volta.

```python
def predict(new, known, labels):
    closest = dist_vec(new, known).argmin(axis=1)
    return labels[closest]

known = np.concatenate([rng.normal(-1, 1, (200, 2)), rng.normal(1, 1, (200, 2))])
labels = np.repeat([0, 1], 200)
new = np.concatenate([rng.normal(-1, 1, (50, 2)), rng.normal(1, 1, (50, 2))])
truth = np.repeat([0, 1], 50)

guess = predict(new, known, labels)
print("correct:", (guess == truth).sum(), "out of", len(new))
```
```text
correct: 86 out of 100
```

Il programma indovina 86 volte su 100. Se avesse risposto a caso ne avrebbe indovinate circa 50. Il grafico mostra perché non arriva a 100: i due gruppi in parte si sovrappongono e, nella zona in mezzo, il punto più vicino può appartenere al gruppo sbagliato.

![I due gruppi di punti e gli errori del classificatore](figures/nearest.it.svg)

*I cerchi bianchi segnano i 14 errori: si trovano quasi tutti dove i due gruppi si mescolano.*

### Passo 6: il collegamento con le reti neurali

L'ultimo passo serve a farti vedere dove porta tutto questo. Una rete neurale è fatta di **layer**, cioè strati, e il più comune esegue un solo calcolo:

$$
Y = XW + \mathbf{b}
$$

$X$ contiene i dati, una riga per esempio. $W$ è una matrice di numeri chiamati **pesi**, che la rete modifica mentre impara. $\mathbf{b}$ è un vettore che si somma a ogni riga, e lo fa con il broadcasting. Non c'è niente che tu non abbia già visto.

```python
X = ratings                      # (3, 4): 3 people, 4 ratings each
W = rng.normal(size=(4, 2))      # (4, 2): from 4 numbers to 2
b = np.array([0.5, -0.5])        # (2,): added to every row
Y = X @ W + b
print("from", X.shape, "to", Y.shape)
```
```text
from (3, 4) to (3, 2)
```

Il layer ha preso 3 persone descritte da 4 numeri e ne ha restituito una nuova descrizione con 2 numeri. Qui i pesi sono casuali, quindi quei numeri non significano ancora niente. Nelle prossime lezioni scoprirai come fa una rete a trovare i pesi giusti da sola.

Per eseguirlo: `python learn.py run 1`.

## In produzione

### Perché NumPy è così veloce

Una lista Python può contenere oggetti di qualsiasi tipo, sparsi nella memoria. A ogni passo del ciclo Python deve trovare l'oggetto, controllare di che tipo è e scegliere l'operazione giusta. Un array NumPy contiene invece numeri tutti dello stesso tipo, uno accanto all'altro. Il ciclo c'è ancora, ma è scritto in C, non deve controllare niente e il processore riesce a elaborare più numeri in un colpo solo.

### Il prezzo da pagare: la memoria

`dist_vec` è veloce, ma salva tutte le differenze. Quanta memoria serve? Si moltiplicano le dimensioni e poi si moltiplica per 8, perché ogni numero decimale occupa 8 byte:

$$
500 \times 400 \times 16 \times 8 = 25{.}600{.}000 \text{ byte} \approx 26 \text{ MB}
$$

Con 100.000 punti per gruppo lo stesso conto dà 1.280 GB, e nessun computer normale ha tanta memoria. Per fortuna si possono evitare le differenze, usando il quadrato di un binomio che si studia a scuola, $(a-b)^2 = a^2 - 2ab + b^2$. Vale anche per i vettori:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\mathbf{a} \cdot \mathbf{b}
$$

A destra ci sono solo due norme e un prodotto scalare, e tutti i prodotti scalari si ottengono con una sola moltiplicazione tra matrici, `A @ B.T`. La `.T` indica la **trasposta**, cioè la matrice con righe e colonne scambiate: serve a far coincidere i due numeri interni, `(n, d) @ (d, m)`. L'array a tre dimensioni non viene mai creato. Se anche la matrice delle distanze è troppo grande, si dividono i dati in blocchi e se ne calcola uno alla volta.

### Dove ritroverai queste operazioni

- **Ricerca per significato.** I database vettoriali trovano i testi più simili a una domanda confrontando vettori, spesso con la cosine similarity.
- **PyTorch.** I suoi *tensori* sono array con le stesse regole su shape, assi e broadcasting. In più possono essere elaborati da una GPU, un processore che esegue migliaia di calcoli in parallelo.
- **Modelli linguistici.** Un LLM, cioè un modello come quelli che stanno dietro ai chatbot, passa la maggior parte del tempo a moltiplicare matrici.

## Errori tipici

**Il risultato è sbagliato, ma non c'è nessun errore.** Se le shape sono compatibili per caso, NumPy fa comunque il calcolo. Sottraendo una colonna `(3, 1)` da un array `(3,)` non ottieni 3 numeri, ma una tabella `(3, 3)`. Quando un risultato non ti convince, per prima cosa stampa le shape.

**Hai usato `*` al posto di `@`.** Con due matrici quadrate funzionano entrambi e danno una matrice delle stesse dimensioni, ma i numeri sono diversi. Chiediti sempre se vuoi moltiplicare casella per casella o fare dei prodotti scalari.

**Modifichi un array e ne cambia anche un altro.** Se scrivi `prima = voti[0]`, non crei una copia: `prima` guarda gli stessi numeri di `voti`, e se modifichi l'una cambia anche l'altra. Quando ti serve una copia vera, scrivi `voti[0].copy()`.

**I colori di una foto danno somme assurde.** I pixel di solito sono salvati come `uint8`, un tipo di numero che va da 0 a 255 e poi ricomincia da zero, come un contachilometri. Per questo `200 + 100` fa 44. Prima di fare calcoli, converti l'array con `.astype(float)`.

**Una feature pesa molto più delle altre.** Se descrivi una persona con l'età in anni e il reddito in euro, una differenza di 1.000 euro schiaccia una differenza di 40 anni, e la distanza finisce per guardare solo il reddito. Prima di calcolare le distanze porta tutte le colonne sulla stessa scala: togli a ognuna la sua media e dividi per la **deviazione standard**, che misura quanto i valori si allontanano in genere dalla media. In NumPy si scrive `(X - X.mean(axis=0)) / X.std(axis=0)`.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Vettore | Un elenco ordinato di numeri che descrive qualcosa |
| Dimensione | Quanti numeri contiene un vettore |
| Norma | La lunghezza di un vettore |
| Distanza euclidea | La norma della differenza tra due vettori: più è piccola, più si somigliano |
| Prodotto scalare | La somma dei prodotti tra gli elementi nella stessa posizione |
| Cosine similarity | Il prodotto scalare diviso per le due norme: confronta solo la direzione |
| Matrice | Una griglia di numeri con righe e colonne |
| Array | Il tipo di dato con cui NumPy rappresenta vettori, matrici e griglie con più assi |
| Shape | Le dimensioni di un array, per esempio `(3, 4)` |
| Asse | Una delle direzioni di un array: 0 per le righe, 1 per le colonne |
| Feature | Una caratteristica misurabile di un esempio, di solito una colonna |
| Broadcasting | La regola con cui NumPy ripete gli assi di dimensione 1 per far coincidere due shape |
| Vettorizzare | Scrivere un calcolo su interi array invece che con un ciclo |
| Trasposta | La matrice con righe e colonne scambiate |

## Esercizio: Trovare i punti più vicini usando poca memoria

Nella lezione, `dist_vec` salva tutte le differenze tra i punti: con 5.000 punti per parte, descritti da 128 numeri ciascuno, servirebbero circa 25 GB di memoria. Riscrivi il calcolo con la formula `|a-b|² = |a|² + |b|² - 2a·b`, che non ha bisogno di salvarle. Poi trova i punti più vicini a ciascun punto, senza mettere in ordine tutte le distanze.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 1
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Gli esercizi vanno dal più semplice al più impegnativo. Prova prima da solo e leggi il suggerimento soltanto se ti blocchi.

1. **Con carta e penna.** Calcola la norma di $[2, 3, 6]$ e il prodotto scalare tra $[1, 0, 2]$ e $[3, 5, -1]$. Poi controlla con NumPy. *Suggerimento: i risultati sono due numeri interi.*
2. **Indovina la shape.** `X` ha shape `(10, 3)`. Prima di eseguire il codice, scrivi la shape di `X.T`, `X @ X.T`, `X.T @ X`, `X.mean(axis=0)` e `X - X.mean(axis=0)`. *Suggerimento: per i prodotti confronta i due numeri interni.*
3. **Consiglia un film.** Aggiungi alla tabella altre tre persone, i cui voti inventi tu, e due film nuovi. Scrivi una funzione `consiglia(persona)` che trova chi ha i gusti più simili e restituisce il film che gli è piaciuto di più. *Suggerimento: la distanza di una persona da sé stessa è 0, quindi va esclusa.*
4. **Più vicini, meno errori.** Modifica `predict` in modo che guardi i 5 punti più vicini e risponda con il gruppo più frequente. Gli errori diminuiscono? Prova anche con 1, 15 e 51. *Suggerimento: `argsort(axis=1)[:, :5]` restituisce le posizioni delle 5 distanze più piccole.*

**Hai finito quando** sai dire la shape di ogni risultato prima di eseguire il codice e hai una piccola tabella con gli errori del classificatore per 1, 5, 15 e 51 vicini.

## Mettiti alla prova

**1. Che cosa misura la distanza tra i vettori dei voti di due persone?**

- **A.** Quanti film hanno visto in tutto
- **B.** Quanto sono diversi i loro gusti
- **C.** Quale delle due dà voti più alti

<details>
<summary>Risposta</summary>

**B.** La distanza parte dalle differenze tra i voti, film per film. Più i voti si somigliano, più la distanza si avvicina a zero.

</details>

**2. Il prodotto scalare tra due vettori vale 0. Che cosa significa?**

- **A.** Che i vettori sono uguali
- **B.** Che i vettori puntano in direzioni opposte
- **C.** Che i vettori sono perpendicolari

<details>
<summary>Risposta</summary>

**C.** Il segno del prodotto scalare dipende dall'angolo: è positivo sotto i 90 gradi, negativo sopra e nullo a 90 gradi esatti.

</details>

**3. Una tabella ha shape (100, 3): 100 studenti e 3 materie. Come ottieni la media di ogni studente?**

- **A.** voti.mean(axis=1)
- **B.** voti.mean(axis=0)
- **C.** voti.mean()

<details>
<summary>Risposta</summary>

**A.** L'asse che indichi è quello che sparisce. Se togli le materie (asse 1) restano 100 numeri, uno per studente.

</details>

**4. Quale prodotto tra matrici si può fare?**

- **A.** (3, 4) @ (3, 4)
- **B.** (4, 2) @ (3, 4)
- **C.** (3, 4) @ (4, 2)

<details>
<summary>Risposta</summary>

**C.** I due numeri interni devono coincidere: 4 e 4. Quelli esterni danno la shape del risultato, (3, 2).

</details>

**5. Vuoi togliere a ogni persona la sua media e scrivi voti - voti.mean(axis=1). In quale caso il codice non dà errore, pur essendo sbagliato?**

- **A.** Quando i voti sono numeri interi
- **B.** Mai, dà sempre errore
- **C.** Quando le persone sono tante quanti i film

<details>
<summary>Risposta</summary>

**C.** Con 4 persone e 4 film le dimensioni coincidono per caso, e NumPy toglie le medie alle colonne invece che alle righe. Con keepdims=True non succede.

</details>

## Per approfondire

- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)
- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)

---

[2. Algebra lineare: che cosa fa una matrice →](../02-linear-algebra/README.it.md)
