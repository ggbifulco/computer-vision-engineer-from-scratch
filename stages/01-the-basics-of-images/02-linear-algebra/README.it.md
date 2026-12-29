[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Algebra lineare: che cosa fa una matrice

Una matrice trasforma i vettori: li allunga, li ruota, li schiaccia. Capire come lo fa ti serve per leggere qualsiasi modello, e anche per comprimere una foto.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/02-linear-algebra/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/linear-algebra)

## A cosa serve

Nella lezione precedente hai moltiplicato matrici: righe per colonne, un prodotto scalare alla volta. Sai fare il calcolo, ma forse ti è rimasta una domanda: **a che cosa serve, in fondo, quella griglia di numeri?**

La risposta breve è che una matrice è una macchina che trasforma vettori. Le dai un vettore, te ne restituisce un altro. E lo fa in un modo molto ordinato: può allungare, ruotare, inclinare o schiacciare lo spazio, ma non può piegarlo. Una volta che impari a "vedere" che cosa fa una matrice, molte cose che sembravano formule diventano immagini.

Conviene imparare a farlo perché nei modelli di intelligenza artificiale le matrici sono dappertutto:

- ogni layer di una rete neurale contiene una matrice, e fare training vuol dire trovare i suoi numeri;
- un modello linguistico ne contiene centinaia, con miliardi di numeri in tutto;
- le tecniche per rendere i modelli più leggeri, o per adattarli ai tuoi dati spendendo poco, si basano sul fatto che molte matrici contengono meno informazione di quanta ne potrebbero contenere.

In questa lezione partirai dai disegni in due dimensioni e arriverai a comprimere una fotografia. Dopo aver scritto la matrice dei pixel come prodotto di due matrici molto più piccole, la foto resterà riconoscibile con l'8% dei numeri. È la stessa idea che sta alla base di LoRA, il metodo più usato per adattare un LLM, che incontrerai più avanti nel percorso.

Ti serve quello che hai visto nella prima lezione: vettori, norma, prodotto scalare e prodotto tra matrici. Non dovrai mai invertire una matrice a mano: quello lo fa il computer. A te serve capire che cosa sta succedendo.

## Come funziona

### Una matrice prende un vettore e ne restituisce un altro

Prendiamo una matrice 2×2 e moltiplichiamola per un vettore con due numeri:

$$
\begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 3 \\ 4 \end{bmatrix} = \begin{bmatrix} 2 \cdot 3 + 0 \cdot 4 \\ 0 \cdot 3 + 1 \cdot 4 \end{bmatrix} = \begin{bmatrix} 6 \\ 4 \end{bmatrix}
$$

Il vettore $[3, 4]$ è diventato $[6, 4]$: la parte orizzontale è raddoppiata, quella verticale è rimasta uguale. Se fai lo stesso con tutti i punti di un disegno, il disegno si allarga del doppio. Quei quattro numeri descrivono quindi un'azione precisa: "allarga tutto del doppio in orizzontale".

In questa lezione scriviamo i vettori in colonna, come si fa nei libri, e la matrice sta a sinistra: $A\mathbf{v}$. Nella lezione scorsa i dati stavano nelle righe e la matrice dei pesi a destra, $XW$. È la stessa operazione, scritta in due modi: cambia soltanto se i vettori sono disposti in riga o in colonna.

### Il segreto è nelle colonne

Come si fa a capire che cosa fa una matrice senza provarla su mille punti? Basta guardare che fine fanno due vettori soltanto: $[1, 0]$, un passo a destra, e $[0, 1]$, un passo in alto. Si chiamano **vettori della base**, perché con loro si costruiscono tutti gli altri: $[3, 4]$ è 3 volte il primo più 4 volte il secondo.

Moltiplica una matrice per $[1, 0]$ e ottieni la sua prima colonna. Moltiplicala per $[0, 1]$ e ottieni la seconda:

$$
\begin{bmatrix} a & c \\ b & d \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} a \\ b \end{bmatrix}
\qquad
\begin{bmatrix} a & c \\ b & d \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} c \\ d \end{bmatrix}
$$

Quindi **le colonne di una matrice sono i punti in cui finiscono i vettori della base**. Tutto il resto segue da lì. Se $[3, 4]$ era "3 volte il primo più 4 volte il secondo", dopo la trasformazione sarà 3 volte la prima colonna più 4 volte la seconda:

$$
A\mathbf{v} = v_1 \cdot (\text{prima colonna}) + v_2 \cdot (\text{seconda colonna})
$$

Una somma di questo tipo, in cui ogni vettore viene moltiplicato per un numero e poi si somma tutto, si chiama **combinazione lineare**. Il vettore dice quanto prendere di ogni colonna. Tieni a mente questa lettura, perché è la più utile che esista: ti servirà anche con matrici da 768 colonne, dove i disegni non bastano più.

![Il quadrato unitario prima e dopo tre trasformazioni](figures/transform.it.svg)

*La freccia blu mostra dove finisce [1, 0], quella arancione dove finisce [0, 1]. Sono le due colonne della matrice.*

Guarda i quattro disegni. Nell'allungamento la freccia blu raddoppia. Nella rotazione tutte e due girano di 30 gradi, restando lunghe 1. Nella proiezione la freccia arancione si riduce a un punto: tutto il piano viene schiacciato su una linea.

Per la rotazione la matrice si scrive con seno e coseno. Un punto che sta a distanza 1 dall'origine, con un angolo $\theta$ rispetto all'asse orizzontale, ha coordinate $[\cos\theta, \sin\theta]$: il coseno è la parte orizzontale, il seno quella verticale. Se ruotiamo la base di $\theta$, il primo vettore finisce lì, il secondo un quarto di giro più avanti:

$$
R = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
$$

### Due trasformazioni di fila

Se applichi prima una matrice $A$ e poi una matrice $B$, il risultato finale si può ottenere con una sola matrice, il loro prodotto:

$$
B(A\mathbf{v}) = (BA)\mathbf{v}
$$

Ecco a che cosa serve davvero il prodotto tra matrici: **mette due trasformazioni in una**. Si legge da destra a sinistra, perché la matrice più vicina al vettore agisce per prima.

L'ordine conta. Se prima allunghi e poi ruoti, ottieni un rettangolo girato. Se prima ruoti e poi allunghi in orizzontale, il quadrato si deforma e gli angoli non sono più retti:

![Le due composizioni danno forme diverse](figures/order.it.svg)

*Stesse trasformazioni, ordine diverso, risultati diversi: BA e AB non sono la stessa matrice.*

Con i numeri normali $3 \cdot 5 = 5 \cdot 3$. Con le matrici, in generale, no. È una delle poche regole dell'aritmetica che qui non valgono.

C'è una conseguenza importante per le reti neurali. Se metti in fila cento matrici, il loro prodotto è ancora una matrice sola: cento trasformazioni di questo tipo valgono quanto una. Per ottenere qualcosa di più potente, tra una matrice e l'altra bisogna inserire un'operazione di tipo diverso. Le reti neurali fanno proprio questo, e vedrai come nella prossima lezione.

### Tornare indietro: identità, inversa e determinante

La matrice che non fa niente si chiama **identità** e si indica con $I$. Ha 1 sulla diagonale e 0 altrove, così ogni vettore della base resta dov'è:

$$
I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \qquad I\mathbf{v} = \mathbf{v}
$$

L'**inversa** di $A$, scritta $A^{-1}$, è la matrice che annulla quello che ha fatto $A$: applicate una dopo l'altra riportano tutto al punto di partenza, cioè $A^{-1}A = I$. L'inversa di "raddoppia" è "dimezza", quella di "ruota di 30 gradi a sinistra" è "ruota di 30 gradi a destra".

Non tutte le trasformazioni, però, si possono annullare. Se proietti un oggetto su un muro ottieni un'ombra, e dall'ombra non puoi ricostruire l'oggetto: tanti oggetti diversi hanno la stessa ombra. Le matrici che schiacciano lo spazio si comportano così, e non hanno un'inversa.

Per saperlo in anticipo c'è il **determinante**, un numero che dice di quanto cambiano le aree:

$$
\det \begin{bmatrix} a & c \\ b & d \end{bmatrix} = ad - bc
$$

- Se vale 2, le aree raddoppiano. È il caso dell'allungamento: $2 \cdot 1 - 0 \cdot 0 = 2$.
- Se vale 1, le aree restano uguali. È il caso delle rotazioni.
- Se vale 0, il quadrato è diventato una linea o un punto. L'inversa non esiste.
- Se è negativo, la figura è stata anche ribaltata, come allo specchio.

### Risolvere un sistema di equazioni

Ecco un uso pratico dell'inversa. Lunedì al bar hai preso 2 caffè e 1 cornetto e hai speso 4 euro. Martedì 1 caffè e 3 cornetti, 5,50 euro. Quanto costa un caffè? E un cornetto? Chiamiamo $x$ e $y$ i due prezzi:

$$
\begin{cases} 2x + y = 4 \\ x + 3y = 5{,}5 \end{cases}
\qquad\text{cioè}\qquad
\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 4 \\ 5{,}5 \end{bmatrix}
$$

È un'equazione della forma $A\mathbf{x} = \mathbf{b}$. Conosci la trasformazione $A$ e il punto di arrivo $\mathbf{b}$, e cerchi il punto di partenza $\mathbf{x}$: bisogna percorrere la trasformazione al contrario, $\mathbf{x} = A^{-1}\mathbf{b}$.

Ogni equazione, da sola, è una retta: tutte le coppie di prezzi compatibili con lo scontrino di quel giorno. La soluzione è il punto in cui le rette si incrociano.

![Le due rette degli scontrini si incrociano in un solo punto](figures/system.it.svg)

*Un caffè costa 1,30 euro e un cornetto 1,40: è l'unica coppia che va bene per entrambi i giorni.*

Adesso immagina che martedì tu abbia preso esattamente il doppio di lunedì: 4 caffè, 2 cornetti, 8 euro. Il secondo scontrino non aggiunge niente, perché dice la stessa cosa del primo. Le due rette coincidono, le soluzioni sono infinite e il determinante è $2 \cdot 2 - 4 \cdot 1 = 0$. Ritroverai questo problema nei dati veri, quando due colonne di una tabella contengono la stessa informazione, per esempio la temperatura in gradi Celsius e in gradi Fahrenheit.

### Il rango: quanta informazione c'è davvero

Il **rango** di una matrice dice quante righe portano davvero un'informazione nuova. Scorri le righe una alla volta e conta solo quelle che non si possono ottenere combinando le precedenti: quel conteggio è il rango. Ogni volta che una riga è una copia, un multiplo o una somma di altre righe, il rango non aumenta. Vale anche per le colonne, e il risultato è sempre lo stesso numero.

- La matrice dei due scontrini diversi ha rango 2: due informazioni vere.
- Quella con lo scontrino raddoppiato ha rango 1: due righe, ma una sola informazione.

Dal punto di vista geometrico, il rango è il numero di direzioni che sopravvivono alla trasformazione. Se in due dimensioni il rango è 1, tutto il piano è finito su una retta.

Il bello è che una matrice di rango basso si può scrivere in modo compatto. Se tutte le righe sono multipli della stessa riga, basta salvare quella riga e un numero per ogni multiplo. Una matrice 1000×1000 ha un milione di numeri, ma se il rango è 1 ne bastano 2.000.

### La proiezione: quanto di un vettore va in una direzione

Hai già visto l'ombra di un oggetto su un muro. Con i vettori si può calcolare l'ombra di $\mathbf{v}$ su una direzione qualsiasi. Indichiamo la direzione con $\mathbf{d}$, un vettore di lunghezza 1. La **proiezione** di $\mathbf{v}$ su $\mathbf{d}$ è:

$$
\text{proiezione} = (\mathbf{v} \cdot \mathbf{d})\,\mathbf{d}
$$

Il prodotto scalare $\mathbf{v} \cdot \mathbf{d}$ dice quanti passi fare lungo $\mathbf{d}$. Poi si moltiplica $\mathbf{d}$ per quel numero di passi. Con $\mathbf{v} = [4, 2]$ e $\mathbf{d} = [0{,}6;\ 0{,}8]$ i passi sono $4 \cdot 0{,}6 + 2 \cdot 0{,}8 = 4$ e la proiezione è $[2{,}4;\ 3{,}2]$.

![Un vettore scomposto in proiezione e resto](figures/projection.it.svg)

*Quello che manca per arrivare a v è perpendicolare alla direzione scelta.*

Il pezzo che resta, $\mathbf{v}$ meno la proiezione, è sempre perpendicolare a $\mathbf{d}$. Significa che la proiezione è il punto della retta **più vicino** a $\mathbf{v}$: se devi descrivere un vettore usando una sola direzione, non puoi fare di meglio. Tieni a mente questa frase, perché tra poco ci servirà per comprimere una foto.

### Autovettori: le direzioni che non cambiano

Quando applichi una matrice, quasi tutti i vettori cambiano sia lunghezza sia direzione. Alcuni, però, restano sulla stessa retta: si allungano o si accorciano soltanto. Si chiamano **autovettori** (in inglese *eigenvectors*), e il numero per cui vengono moltiplicati è l'**autovalore**, indicato con la lettera greca $\lambda$ ("lambda"):

$$
A\mathbf{v} = \lambda \mathbf{v}
$$

Verifichiamolo con la matrice $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. Il vettore $[1, 1]$ diventa $[3, 3]$: stessa direzione, lunghezza tripla, quindi l'autovalore è 3. Il vettore $[-1, 1]$ diventa $[-1, 1]$: non è cambiato, quindi l'autovalore è 1. Invece $[1, 0]$ diventa $[2, 1]$, che punta altrove: non è un autovettore.

![Gli autovettori restano sulla stessa retta](figures/eigen.it.svg)

*La stessa matrice applicata a quattro vettori: due cambiano solo lunghezza, gli altri due cambiano anche direzione.*

A che cosa servono? A capire che cosa succede quando una trasformazione **si ripete molte volte**. Facciamo un esempio. In una regione vivono 900.000 persone: 300.000 in città e 600.000 in campagna. Ogni anno il 10% di chi vive in città si trasferisce in campagna, e il 20% di chi vive in campagna si trasferisce in città. Come andrà a finire?

$$
\begin{bmatrix} \text{città} \\ \text{campagna} \end{bmatrix}_{\text{anno dopo}} = \begin{bmatrix} 0{,}9 & 0{,}2 \\ 0{,}1 & 0{,}8 \end{bmatrix} \begin{bmatrix} \text{città} \\ \text{campagna} \end{bmatrix}
$$

Ogni anno si moltiplica di nuovo per la stessa matrice. Questa matrice ha autovalori 1 e 0,7. Tutto quello che sta nella direzione con autovalore 0,7 si riduce del 30% ogni anno, e dopo un po' sparisce. Quello che sta nella direzione con autovalore 1 non cambia mai. Alla fine resta solo l'autovettore con autovalore 1: 600.000 persone in città e 300.000 in campagna.

![Le due popolazioni si stabilizzano](figures/steady.it.svg)

*Ripetendo la stessa trasformazione, il sistema si ferma sull'autovettore con autovalore 1.*

Lo stesso ragionamento spiega un problema classico delle reti neurali molto profonde. Se un segnale attraversa cento layer e ognuno lo moltiplica per 0,7, alla fine ne resta $0{,}7^{100}$, cioè praticamente niente. Se lo moltiplica per 1,3, esplode. Ci torneremo quando parleremo di training.

### La SVD: scomporre qualsiasi matrice

Gli autovettori funzionano bene con le matrici quadrate, ma le tabelle di dati di solito non lo sono. Lo strumento che vale per tutte è la **SVD**, *singular value decomposition*. Dice che qualsiasi matrice si può scrivere come somma di pezzi semplicissimi, ordinati dal più importante al meno importante:

$$
M = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^\top + \sigma_2 \mathbf{u}_2 \mathbf{v}_2^\top + \sigma_3 \mathbf{u}_3 \mathbf{v}_3^\top + \dots
$$

Leggiamola con calma. $\mathbf{u}_1$ è una colonna di numeri, uno per ogni riga di $M$. $\mathbf{v}_1^\top$ è una riga di numeri, uno per ogni colonna di $M$ (la $\top$ è il simbolo della trasposta: il vettore viene messo in riga). Moltiplicando una colonna per una riga si ottiene una tabella intera, in cui ogni casella è il prodotto di due numeri. Una tabella così ha rango 1, la più semplice che esista. Infine $\sigma_1$ ("sigma") è un numero positivo, il **valore singolare**, che dice quanto pesa quel pezzo.

L'esempio più chiaro sono i film. Sei persone hanno dato i voti a sei film, tre di fantascienza e tre romantici. In teoria la tabella contiene 36 numeri indipendenti. In pratica, se conosci i gusti di una persona e il genere di un film, il voto lo indovini quasi sempre: bastano un numero per persona ("quanto le piace la fantascienza rispetto ai film romantici") e un numero per film ("quanto è di fantascienza").

![La tabella dei voti come prodotto tra una colonna e una riga](figures/svd.it.svg)

*Il primo pezzo della SVD: un numero per persona e uno per film spiegano quasi tutta la tabella (i voti sono confrontati con il voto medio).*

Nessuno ha detto alla SVD che esistono i generi. Li ha trovati da sola, cercando il modo migliore di riassumere la tabella con una colonna e una riga. I sistemi di raccomandazione sono nati da questa idea.

### Tenere solo i pezzi importanti

I pezzi della SVD sono in ordine di importanza. Se tieni i primi $k$ e butti via gli altri, ottieni una matrice di rango $k$. Un teorema garantisce che nessun'altra matrice di rango $k$ assomiglia di più all'originale. Si chiama **approssimazione di rango basso**:

$$
M \approx U_k\, S_k\, V_k^\top
$$

$U_k$ contiene le prime $k$ colonne $\mathbf{u}$, $V_k$ le prime $k$ colonne $\mathbf{v}$ e $S_k$ i primi $k$ valori singolari. Per una matrice con $n$ righe e $m$ colonne non servono più $n \cdot m$ numeri, ma $k \cdot (n + m + 1)$. Se $k$ è piccolo, il risparmio è enorme.

Una foto in bianco e nero è una matrice, quindi si può comprimere allo stesso modo:

![La stessa foto ricostruita con 5, 20 e 60 pezzi](figures/photo.it.svg)

*Sotto ogni foto: quanti pezzi sono stati tenuti e quanti numeri servono rispetto all'originale. Foto di danielbuechele, licenza CC BY 2.0, convertita in bianco e nero.*

Con 5 pezzi si intuisce appena un edificio. Con 20 si riconosce la pagoda, usando l'8% dei numeri. Con 60 bisogna guardare con attenzione per notare la differenza.

## Scriviamo il codice

Rifacciamo tutto in NumPy, nello stesso ordine: prima le trasformazioni nel piano, poi i sistemi, le proiezioni, gli autovettori e infine la SVD.

### Passo 1: trasformare un quadrato

Un quadrato è descritto dai suoi quattro angoli. Applichiamo a ogni angolo la matrice che allunga e quella che ruota di 30 gradi. `np.radians` serve a convertire i gradi in radianti, l'unità di misura degli angoli che usa NumPy.

```python
import numpy as np

square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])   # one corner per row

stretch = np.array([[2, 0],
                    [0, 1]])
angle = np.radians(30)
rotate = np.array([[np.cos(angle), -np.sin(angle)],
                   [np.sin(angle),  np.cos(angle)]])

print("stretched corners\n", np.array([stretch @ corner for corner in square]))
print("rotated corners\n", np.array([rotate @ corner for corner in square]).round(2))
```
```text
stretched corners
 [[0 0]
 [2 0]
 [2 1]
 [0 1]]
rotated corners
 [[ 0.    0.  ]
 [ 0.87  0.5 ]
 [ 0.37  1.37]
 [-0.5   0.87]]
```

Controlla la seconda riga della tabella "stretched": l'angolo $[1, 0]$ è finito in $[2, 0]$, che è proprio la prima colonna della matrice. Nella rotazione è finito in $[0{,}87;\ 0{,}5]$, cioè $[\cos 30^\circ, \sin 30^\circ]$.

### Passo 2: comporre due trasformazioni

Con `@` mettiamo le due trasformazioni in una sola matrice, nei due ordini possibili. Poi calcoliamo i determinanti.

```python
first_stretch = rotate @ stretch      # read from right to left: stretch, then rotate
first_rotate = stretch @ rotate       # rotate, then stretch
print("stretch, then rotate\n", first_stretch.round(2))
print("rotate, then stretch\n", first_rotate.round(2))
print("same matrix?", np.allclose(first_stretch, first_rotate))
for name, M in {"stretch": stretch, "rotate": rotate, "both": first_stretch}.items():
    print(f"determinant of {name}: {np.linalg.det(M):.2f}")
```
```text
stretch, then rotate
 [[ 1.73 -0.5 ]
 [ 1.    0.87]]
rotate, then stretch
 [[ 1.73 -1.  ]
 [ 0.5   0.87]]
same matrix? False
determinant of stretch: 2.00
determinant of rotate: 1.00
determinant of both: 2.00
```

Le due matrici sono diverse, come nel disegno. I determinanti invece si moltiplicano: l'allungamento raddoppia le aree, la rotazione le lascia uguali, insieme le raddoppiano ($2 \cdot 1 = 2$).

### Passo 3: risolvere il sistema del bar

`np.linalg.solve(A, b)` trova $\mathbf{x}$ in modo che $A\mathbf{x} = \mathbf{b}$. Poi proviamo con i due scontrini che dicono la stessa cosa. Il blocco `try`/`except` serve a catturare l'errore e a stamparlo, invece di interrompere il programma.

```python
A = np.array([[2, 1],                 # Monday: 2 coffees, 1 croissant
              [1, 3]])                # Tuesday: 1 coffee, 3 croissants
b = np.array([4.0, 5.5])              # what you paid

prices = np.linalg.solve(A, b)
print("coffee", prices[0].round(2), " croissant", prices[1].round(2), " check", A @ prices)

same_info = np.array([[2, 1],
                      [4, 2]])        # the second day is just the first one, doubled
print("rank", np.linalg.matrix_rank(A), "and", np.linalg.matrix_rank(same_info))
try:
    np.linalg.solve(same_info, np.array([4.0, 8.0]))
except np.linalg.LinAlgError as error:
    print("error:", error)
```
```text
coffee 1.3  croissant 1.4  check [4.  5.5]
rank 2 and 1
error: Singular matrix
```

Nel primo caso i prezzi sono 1,30 e 1,40 euro, e la verifica `A @ prices` restituisce proprio le somme degli scontrini. Nel secondo il rango è 1 e NumPy si rifiuta di rispondere: *singular matrix* vuol dire "matrice che non si può invertire".

### Passo 4: proiettare un vettore

Una riga per la proiezione, una per il resto. Dividere $[3, 4]$ per 5, la sua lunghezza, serve a ottenere una direzione di lunghezza 1.

```python
v = np.array([4.0, 2.0])
d = np.array([3.0, 4.0]) / 5          # a direction: a vector of length 1

along = (v @ d) * d
rest = v - along
print("along", along, " rest", rest, " perpendicular?", np.isclose(rest @ d, 0))
```
```text
along [2.4 3.2]  rest [ 1.6 -1.2]  perpendicular? True
```

Usiamo `np.isclose` invece di `== 0` perché i numeri decimali al computer hanno piccoli errori di arrotondamento: un risultato come 0,0000000000000002 va considerato zero.

### Passo 5: far passare trent'anni

Applichiamo la matrice dei trasferimenti un anno alla volta. Poi chiediamo a NumPy autovalori e autovettori con `np.linalg.eig`, che restituisce gli autovettori come colonne. Quello che ci interessa è associato all'autovalore più grande. Dividendolo per la sua somma otteniamo le quote di popolazione.

```python
#            from city, from countryside
move = np.array([[0.9, 0.2],          # to the city
                 [0.1, 0.8]])         # to the countryside
people = np.array([300.0, 600.0])     # thousands: city, countryside
for year in range(1, 31):
    people = move @ people
    if year in (1, 5, 10, 30): print("year", year, people.round(1))

values, vectors = np.linalg.eig(move)
steady = vectors[:, values.argmax()]
print("eigenvalues", values.round(2), " steady shares", (steady / steady.sum()).round(3))
```
```text
year 1 [390. 510.]
year 5 [549.6 350.4]
year 10 [591.5 308.5]
year 30 [600. 300.]
eigenvalues [1.  0.7]  steady shares [0.667 0.333]
```

Dopo trent'anni di simulazione due terzi delle persone vivono in città. L'autovettore dà la stessa risposta senza simulare nulla.

### Passo 6: scoprire i gusti con la SVD

`np.linalg.svd` restituisce tre oggetti: `U` con i vettori $\mathbf{u}$ nelle colonne, `S` con i valori singolari e `Vt` con i vettori $\mathbf{v}$ già disposti in riga. Prima togliamo il voto medio, così i numeri positivi significano "piace più della media". Alla fine ricostruiamo la tabella usando soltanto il primo pezzo.

```python
films = ["Alien", "Dune", "Matrix", "Amelie", "Titanic", "La La Land"]
ratings = np.array([[5, 4, 5, 1, 1, 1],
                    [4, 5, 4, 1, 2, 1],
                    [5, 5, 4, 2, 1, 1],
                    [1, 1, 2, 5, 4, 5],
                    [2, 1, 1, 4, 5, 5],
                    [1, 2, 1, 5, 5, 4]], dtype=float)

centred = ratings - ratings.mean()
U, S, Vt = np.linalg.svd(centred, full_matrices=False)
print("singular values", S.round(2))
print("first direction over the films:")
for film, weight in zip(films, Vt[0]): print(f"  {film:11s}{weight:6.2f}")

one = S[0] * np.outer(U[:, 0], Vt[0]) + ratings.mean()   # rebuilt from a single direction
print("rebuilt first row", one[0].round(1), " real", ratings[0])
```
```text
singular values [10.03  1.89  1.49  1.1   0.51  0.04]
first direction over the films:
  Alien       -0.41
  Dune        -0.40
  Matrix      -0.37
  Amelie       0.41
  Titanic      0.41
  La La Land   0.45
rebuilt first row [4.8 4.8 4.6 1.1 1.1 0.9]  real [5. 4. 5. 1. 1. 1.]
```

Il primo valore singolare è 10, il secondo meno di 2: c'è una direzione che conta molto più delle altre. Guarda i pesi dei film. I tre di fantascienza sono tutti negativi, i tre romantici tutti positivi. Quale gruppo sia positivo non ha importanza, perché si può cambiare segno a $\mathbf{u}$ e a $\mathbf{v}$ insieme senza cambiare il loro prodotto. Conta che i due gruppi siano separati.

Con quel solo pezzo, i voti della prima persona vengono ricostruiti con un errore massimo di 0,8.

### Passo 7: comprimere una foto

L'ultimo passo usa una foto inclusa in scikit-learn, una libreria Python per il machine learning. `convert("L")` la trasforma in bianco e nero. Poi ricostruiamo l'immagine con 5, 20 e 60 pezzi. La scrittura `U[:, :k] * S[:k]` moltiplica ogni colonna per il suo valore singolare, con il broadcasting.

```python
from PIL import Image
from sklearn.datasets import load_sample_image

photo = np.asarray(Image.fromarray(load_sample_image("china.jpg")).convert("L"), dtype=float)
U, S, Vt = np.linalg.svd(photo, full_matrices=False)
print("photo", photo.shape, " numbers", photo.size)
for k in (5, 20, 60):
    small = (U[:, :k] * S[:k]) @ Vt[:k]
    error = np.linalg.norm(photo - small) / np.linalg.norm(photo)
    kept = k * (photo.shape[0] + photo.shape[1] + 1)
    print(f"rank {k:3d}: error {error:.1%}, numbers {kept} ({kept / photo.size:.0%})")
```
```text
photo (427, 640)  numbers 273280
rank   5: error 18.7%, numbers 5340 (2%)
rank  20: error 13.9%, numbers 21360 (8%)
rank  60: error 9.7%, numbers 64080 (23%)
```

L'errore è la norma della differenza tra le due immagini, divisa per la norma dell'originale. Con 20 pezzi si perde il 14%, ma si risparmia il 92% dei numeri.

Per eseguirlo: `python learn.py run 2`.

## In produzione

### LoRA: adattare un modello enorme con poche risorse

Supponi di voler adattare un LLM ai documenti della tua azienda. Una delle sue matrici di pesi, $W$, potrebbe avere 4.096 righe e 4.096 colonne: quasi 17 milioni di numeri, e nel modello ce ne sono centinaia. Modificarli tutti richiede molta memoria.

LoRA parte da un'osservazione: la *correzione* da applicare a $W$ di solito ha rango basso. Allora si lascia $W$ com'è e si impara solo la correzione, scritta come prodotto di due matrici strette:

$$
W_{\text{nuova}} = W + BA, \qquad B: (4096,\ 8), \quad A: (8,\ 4096)
$$

I numeri da imparare passano da 16.777.216 a 65.536, lo 0,4%. Costruirai LoRA con le tue mani nella lezione sul fine-tuning.

### La PCA

La **PCA** (*principal component analysis*) è la SVD applicata a una tabella di dati a cui è stata tolta la media di ogni colonna. Trova le direzioni lungo cui i dati variano di più. Si usa per ridurre 300 colonne a 20 prima di addestrare un modello, o a 2 per poter disegnare i dati.

### Non calcolare mai l'inversa

La formula dice $\mathbf{x} = A^{-1}\mathbf{b}$, ma nel codice non si scrive quasi mai `np.linalg.inv(A) @ b`. `np.linalg.solve(A, b)` arriva allo stesso risultato in modo più veloce e più preciso. Se le equazioni sono più delle incognite, come succede con i dati veri, una soluzione esatta di solito non esiste: `np.linalg.lstsq` trova quella che sbaglia di meno.

### Le matrici mal condizionate

Tra "si può invertire" e "non si può invertire" c'è una zona grigia. Se due colonne sono *quasi* uguali, il determinante è quasi zero e il problema diventa instabile: cambi di pochissimo i dati di partenza e la soluzione cambia moltissimo. Per accorgertene basta guardare il **numero di condizionamento**, il rapporto tra il valore singolare più grande e il più piccolo. Lo calcoli con `np.linalg.cond(A)`: valori vicini a 1 sono ottimi, sopra il miliardo c'è da preoccuparsi.

## Errori tipici

**Applichi le trasformazioni nell'ordine sbagliato.** Con i vettori in colonna, `B @ A @ v` applica prima `A`. Se il risultato ti sembra strano, prova su un vettore semplice come $[1, 0]$ e segui che cosa succede passo per passo.

**Confondi righe e colonne.** `np.linalg.eig` mette gli autovettori nelle colonne, `np.linalg.svd` restituisce `Vt` con i vettori nelle righe. Se scrivi `vectors[0]` per prendere il primo autovettore, ottieni numeri che non c'entrano niente: serve `vectors[:, 0]`.

**Ti aspetti lo stesso segno su ogni computer.** Se $\mathbf{v}$ è un autovettore, lo è anche $-\mathbf{v}$. Due versioni della stessa libreria possono restituire segni opposti, e nessuna delle due sbaglia. Nei test confronta i valori assoluti oppure il prodotto ricostruito.

**Usi la SVD senza togliere la media.** La prima direzione finisce per descrivere "tutti i numeri sono intorno a 3" invece delle differenze tra i dati. Se ti interessano le differenze, togli prima la media.

**Controlli se il determinante è zero con `==`.** Con i numeri decimali quasi mai viene zero esatto. E un determinante piccolo non basta per dire che c'è un problema: se dividi tutti i numeri della matrice per 10, il determinante cala, ma la matrice si inverte bene come prima. Usa il numero di condizionamento o `np.linalg.matrix_rank`.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Trasformazione lineare | Quello che fa una matrice ai vettori: li allunga, li ruota, li inclina o li schiaccia, senza piegare le linee |
| Base | I vettori con cui si costruiscono tutti gli altri, come [1, 0] e [0, 1] |
| Combinazione lineare | Una somma di vettori, ognuno moltiplicato per un numero |
| Identità | La matrice che lascia tutto com'è |
| Inversa | La matrice che annulla l'effetto di un'altra |
| Determinante | Di quanto cambiano le aree; se è 0 la trasformazione non si può annullare |
| Rango | Quante righe (o colonne) portano informazione nuova |
| Proiezione | L'"ombra" di un vettore su una direzione: il punto più vicino che si può raggiungere |
| Autovettore | Un vettore che dopo la trasformazione resta sulla stessa retta |
| Autovalore | Il numero per cui viene moltiplicato un autovettore |
| SVD | La scomposizione di una matrice in pezzi di rango 1, dal più importante al meno importante |
| Valore singolare | Il peso di ciascun pezzo della SVD |
| Rango basso | Una matrice che si può scrivere come prodotto di due matrici strette |
| PCA | La SVD di dati a cui è stata tolta la media: trova le direzioni in cui variano di più |

## Esercizio: Trovare la direzione principale a forza di moltiplicare

Nella lezione hai usato `np.linalg.svd` per scomporre una matrice in direzioni, dalla più importante alla meno importante. Qui la direzione più importante la trovi da solo, con un'idea sorprendente: prendi un vettore a caso e continua a moltiplicarlo per la matrice e per la sua trasposta. A ogni giro la direzione più forte cresce più delle altre, e dopo un po' resta solo quella. Si chiama **metodo delle potenze** (*power iteration*).

Trovata la prima, la togli dalla matrice e ricominci per trovare la seconda, e così via. Alla fine scrivi una funzione che sceglie quante direzioni tenere in base all'energia che vuoi conservare, cioè alla somma dei quadrati dei valori singolari. Ricordati di riportare il vettore a lunghezza 1 a ogni giro, altrimenti i numeri diventano enormi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 2
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Leggi le colonne.** Senza fare calcoli, di' che cosa fanno queste matrici: $\begin{bmatrix} 3 & 0 \\ 0 & 3 \end{bmatrix}$, $\begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}$, $\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$. Poi controlla con il quadrato del passo 1. *Suggerimento: disegna su un foglio dove finiscono [1, 0] e [0, 1].*
2. **Trova i prezzi.** Al mercato 3 kg di mele e 2 kg di pere costano 12 euro; 1 kg di mele e 4 kg di pere costano 14 euro. Quanto costano al chilo? *Suggerimento: scrivi la matrice dei chili e il vettore delle spese.*
3. **Tre città.** Aggiungi una terza zona alla simulazione dei trasferimenti e inventa le percentuali. Dove si stabilizza la popolazione? *Suggerimento: ogni colonna deve avere somma 1, altrimenti qualcuno sparisce.*
4. **Comprimi una tua foto.** Carica un'immagine con `Image.open("foto.jpg")` e ricostruiscila con diversi valori di $k$. Fai una tabella con l'errore e la quantità di numeri salvati. *Suggerimento: se la foto è grande, riducila prima a circa 600 pixel di larghezza, altrimenti la SVD impiega molto.*

**Hai finito quando** sai dire, guardando le colonne di una matrice 2×2, che cosa farà a un quadrato, e hai trovato il valore più piccolo di $k$ con cui la tua foto è ancora riconoscibile.

## Mettiti alla prova

**1. Che cosa contiene la prima colonna di una matrice 2×2?**

- **A.** Il punto in cui finisce il vettore [1, 0] dopo la trasformazione
- **B.** La lunghezza del vettore trasformato
- **C.** L'angolo di rotazione

<details>
<summary>Risposta</summary>

**A.** Moltiplicare per [1, 0] vuol dire prendere una volta la prima colonna e zero volte la seconda: resta la prima colonna.

</details>

**2. Una matrice ha determinante 0. Che cosa succede allo spazio?**

- **A.** Resta com'era
- **B.** Viene ruotato senza cambiare area
- **C.** Viene schiacciato, e non si può più tornare indietro

<details>
<summary>Risposta</summary>

**C.** Il determinante dice di quanto cambiano le aree. Se vale 0, il quadrato è diventato una linea o un punto: punti diversi finiscono nello stesso posto e l'informazione è persa.

</details>

**3. Hai due ricette per lo stesso problema: BA e AB. Sono uguali?**

- **A.** Sì, sempre
- **B.** In generale no: conta l'ordine delle trasformazioni
- **C.** Sì, se le matrici sono quadrate

<details>
<summary>Risposta</summary>

**B.** Allungare e poi ruotare non è come ruotare e poi allungare. Nel prodotto BA si applica prima A, poi B.

</details>

**4. Che cos'ha di speciale un autovettore di una matrice?**

- **A.** Ha sempre lunghezza zero
- **B.** Dopo la trasformazione resta sulla stessa direzione: cambia solo la lunghezza
- **C.** È sempre perpendicolare a tutti gli altri vettori

<details>
<summary>Risposta</summary>

**B.** L'autovalore dice di quanto si allunga o si accorcia. Con autovalore 1 il vettore resta identico.

</details>

**5. Quanti numeri servono per salvare una matrice 1000×1000 di rango 8, scritta come prodotto di due matrici strette?**

- **A.** 1.000.000
- **B.** 8.000
- **C.** 16.000

<details>
<summary>Risposta</summary>

**C.** Bastano una matrice 1000×8 e una 8×1000: 8.000 numeri ciascuna, invece di un milione.

</details>

## Per approfondire

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [Mathematics for Machine Learning (free book)](https://mml-book.github.io/)
- [Immersive Linear Algebra (interactive book)](https://immersivemath.com/ila/index.html)

---

[← 1. Vettori, matrici e NumPy](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Come una macchina vede un'immagine →](../03-image-fundamentals/README.it.md)
