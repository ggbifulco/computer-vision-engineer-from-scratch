[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Funzioni, esponenziali e logaritmi

Che cos'è una funzione, perché le cose che raddoppiano ci ingannano, a che cosa servono i logaritmi e come fa un modello a trasformare punteggi in probabilità.

[English](README.md) · Italiano &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-functions-exp-log/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/functions-exp-log)

## A cosa serve

Quando chiedi qualcosa a un chatbot, il modello non sceglie subito una parola. Assegna un punteggio a ognuna delle decine di migliaia di parole che conosce, per esempio 2 a "gatto", 1 a "cane" e −1 a "pesce". Poi trasforma quei punteggi in percentuali: gatto 71%, cane 26%, pesce 4%. Solo a quel punto ne sceglie una.

**Come si passa da punteggi qualsiasi, anche negativi, a percentuali che sommano a 100?** La risposta usa tre strumenti che trovi in quasi ogni formula del machine learning: le funzioni, gli esponenziali e i logaritmi.

Forse li hai già incontrati a scuola e li ricordi come regole da imparare a memoria. Qui li riprendiamo da capo, partendo dal motivo per cui esistono:

- una **funzione** è un modo per dire "se mi dai questo, ti restituisco quello". Un modello di intelligenza artificiale è una funzione, solo molto grande;
- un **esponenziale** descrive le cose che si moltiplicano: gli interessi in banca, un contagio, un foglio piegato in due;
- un **logaritmo** fa il percorso inverso, e serve a rendere maneggevoli numeri troppo grandi o troppo piccoli.

Vedrai anche un problema molto concreto. Se provi a calcolare la probabilità di un testo di 200 parole nel modo più ovvio, il computer ti risponde **zero**. Non per un errore nel codice: il numero è così piccolo che non riesce a rappresentarlo. I logaritmi lo risolvono in una riga.

Ti serve solo la lezione sui vettori. Alla fine avrai scritto la **softmax**, la funzione che trasforma punteggi in probabilità e che chiude quasi tutti i modelli che incontrerai, compreso il GPT che costruirai nel prossimo modulo.

## Come funziona

### Che cos'è una funzione

Una corsa in taxi costa 3 euro fissi più 1,50 euro per ogni chilometro. Se fai 2 km paghi 6 euro, se ne fai 10 paghi 18. A ogni distanza corrisponde un prezzo, e uno solo. Questa corrispondenza è una **funzione**, e si scrive così:

$$
f(x) = 3 + 1{,}5\,x
$$

$f$ è il nome della funzione, $x$ è quello che le dai in ingresso (i chilometri) e $f(x)$, che si legge "effe di x", è quello che ottieni in uscita (il prezzo). $f(2) = 6$ vuol dire "se l'ingresso è 2, l'uscita è 6". È la stessa cosa di una funzione in Python: `def f(x): return 3 + 1.5 * x`.

Una funzione può avere più ingressi: il prezzo di una casa dipende da metri quadri, piano e zona. E può avere più uscite. Un modello che riconosce animali prende migliaia di numeri (i pixel) e ne restituisce tre (i punteggi di gatto, cane e pesce). Cambiano le dimensioni, ma l'idea non cambia: **entra qualcosa, esce qualcosa, e a parità di ingresso l'uscita è sempre la stessa**.

### Leggere un grafico

Il modo più rapido per capire una funzione è disegnarla. In orizzontale metti gli ingressi, in verticale le uscite, e per ogni ingresso segni un punto. Per il taxi i punti si dispongono su una retta:

![Il prezzo del taxi al variare dei chilometri](figures/slope.it.svg)

*Due chilometri in più costano sempre 3 euro in più, da qualunque punto si parta.*

I due numeri della formula si vedono nel disegno:

- **3** è il punto da cui parte la retta, cioè il prezzo a 0 km. Nel machine learning si chiama **bias**;
- **1,5** è la **pendenza**: di quanto sale il prezzo per ogni chilometro in più. Si calcola dividendo quanto si sale per quanto ci si sposta, $3 / 2 = 1{,}5$. Nel machine learning si chiama **peso** (*weight*).

Se la pendenza è positiva la retta sale, se è negativa scende, se è zero è piatta. Ricordati questa parola, perché la prossima lezione parla soltanto di pendenze.

Un layer di una rete neurale fa la stessa cosa con tanti numeri insieme, $X W + \mathbf{b}$: le matrici fanno da pendenza, il vettore $\mathbf{b}$ da punto di partenza.

### Mettere una funzione dentro un'altra

Oggi il taxi fa il 20% di sconto. Il prezzo scontato è un'altra funzione, $g(x) = 0{,}8\,x$. Per sapere quanto paghi per 10 km applichi prima $f$ e poi $g$:

$$
g(f(10)) = g(18) = 14{,}4
$$

Si chiama **composizione**: l'uscita di una funzione diventa l'ingresso della successiva. Come per le matrici, si legge da dentro verso fuori, e l'ordine conta. $f(g(10))$ significa "sconto sui chilometri, poi calcolo il prezzo" e fa 15, non 14,4.

Un modello di deep learning è proprio questo: decine o centinaia di funzioni semplici, una dentro l'altra. "Deep" vuol dire che sono tante. La **chain rule**, che vedrai nella prossima lezione, serve a capire come una modifica alla prima funzione si ripercuote fino all'ultima.

### Le cose che si moltiplicano: l'esponenziale

Prendi un foglio di carta spesso un decimo di millimetro e piegalo in due. Lo spessore raddoppia: 0,2 mm. Piegalo ancora: 0,4 mm. Se potessi continuare, dopo quante pieghe arriverebbe alla Luna?

Ogni piega moltiplica per 2 lo spessore precedente. Dopo $n$ pieghe hai moltiplicato per 2 un numero $n$ di volte, e si scrive così:

$$
\text{spessore}(n) = 0{,}1 \cdot 2^n \text{ mm}
$$

Il numero 2 si chiama **base**, la $n$ in alto si chiama **esponente**. Una funzione in cui l'ingresso sta nell'esponente è una **funzione esponenziale**.

La risposta alla domanda è 42. Dopo 10 pieghe sei a 10 centimetri, dopo 20 a 105 metri, dopo 42 hai superato i 384.000 km che ci separano dalla Luna. Quasi tutti rispondono un numero molto più alto, perché siamo abituati alle cose che crescono *sommando* qualcosa, come il prezzo del taxi. Le cose che crescono *moltiplicando* sembrano ferme per un po', poi esplodono:

![Confronto tra una retta, un quadrato e un esponenziale](figures/growth.it.svg)

*Fino a x = 5 le tre curve sembrano simili. Poi l'esponenziale stacca tutte le altre.*

Alcune regole degli esponenti ti serviranno spesso. Non c'è bisogno di impararle a memoria, perché si ricavano contando le moltiplicazioni:

- $2^3 \cdot 2^4 = 2^{7}$: tre moltiplicazioni per 2 più altre quattro fanno sette;
- $2^0 = 1$: se non hai ancora piegato il foglio, lo spessore è quello di partenza, moltiplicato per 1;
- $2^{-1} = \frac{1}{2}$: un esponente negativo vuol dire tornare indietro, cioè dividere. Quindi $2^{-3} = \frac{1}{8}$.

L'ultima regola ha una conseguenza importante: **un esponenziale non è mai negativo e non è mai zero**. Se l'esponente è molto negativo il risultato diventa piccolissimo, ma resta positivo. Ci servirà per trasformare punteggi negativi in percentuali.

### Il numero e

In quasi tutte le formule la base non è 2 ma un numero che si indica con $e$ e vale circa 2,718. Sembra strano, ma nasce da una domanda semplice.

Depositi 1 euro in una banca generosissima, che paga il 100% di interessi all'anno. Dopo un anno hai 2 euro. E se la banca ti desse il 50% ogni sei mesi? Dopo sei mesi avresti 1,50, e dopo un anno $1{,}50 \cdot 1{,}50 = 2{,}25$ euro: di più, perché anche gli interessi producono interessi. Con un accredito al mese arrivi a 2,61, con uno al giorno a 2,71. Se gli accrediti sono sempre più frequenti il risultato cresce sempre meno e si avvicina a un limite preciso:

$$
e = 2{,}71828\ldots
$$

$e$ è quindi il risultato di una crescita **continua**, in cui ogni istante aggiunge qualcosa in proporzione a quello che c'è già. La funzione $e^x$ si scrive anche $\exp(x)$ ed è quella che trovi in tutte le librerie. È stata scelta come base per un motivo pratico: la sua pendenza in ogni punto è uguale al suo valore, e questo semplifica moltissimo i calcoli. Lo vedrai con i tuoi occhi nella prossima lezione.

### Il logaritmo: la domanda al contrario

L'esponenziale risponde a: "se piego 10 volte, quanto diventa spesso?". Il **logaritmo** risponde alla domanda inversa: "**quante volte** devo piegare per arrivare a un certo spessore?".

$$
2^3 = 8 \quad\Longleftrightarrow\quad \log_2(8) = 3
$$

Si legge "logaritmo in base 2 di 8", e fa 3 perché bisogna moltiplicare per 2 tre volte. Altri esempi:

- $\log_{10}(1000) = 3$, perché $10 \cdot 10 \cdot 10 = 1000$. In base 10, il logaritmo dice più o meno quante cifre ha un numero;
- $\log_2(1) = 0$, perché per arrivare a 1 non devi moltiplicare nemmeno una volta;
- $\log_2(\frac{1}{4}) = -2$, perché per arrivare a un quarto devi dividere per 2 due volte.

Quando la base è $e$ si parla di **logaritmo naturale** e si scrive $\ln$. Attenzione: nel codice e negli articoli di machine learning si scrive semplicemente `log`, e si intende quasi sempre quello naturale.

Esponenziale e logaritmo si annullano a vicenda, come "raddoppia" e "dimezza": $\ln(e^x) = x$. Per questo i loro grafici sono uno lo specchio dell'altro.

![I grafici di esponenziale e logaritmo](figures/mirror.it.svg)

*L'esponenziale passa per (0, 1), il logaritmo per (1, 0). La linea tratteggiata è lo specchio.*

Dal grafico si leggono due cose. Il logaritmo cresce sempre più lentamente: per passare da 1 a 2 in verticale devi andare molto più lontano in orizzontale. Inoltre esiste solo per numeri positivi e, quando ci si avvicina a zero, precipita verso il basso. Nessuna quantità di moltiplicazioni per 2 può dare un risultato pari a zero, quindi $\log(0)$ non esiste.

### Il superpotere dei logaritmi: i prodotti diventano somme

Moltiplicare per 8 e poi per 4 vuol dire raddoppiare 3 volte e poi altre 2: in tutto 5. In formule:

$$
\log(a \cdot b) = \log(a) + \log(b)
$$

Dalla stessa idea seguono altre due regole:

$$
\log\left(\frac{a}{b}\right) = \log(a) - \log(b) \qquad\qquad \log(a^n) = n \cdot \log(a)
$$

La prima regola è il motivo per cui i logaritmi sono ovunque nel machine learning. Un modello linguistico assegna una probabilità a ogni parola, e la probabilità di un testo intero è il **prodotto** di tutte. Se ogni parola ha probabilità 0,01, un testo di 200 parole ha probabilità $0{,}01^{200} = 10^{-400}$: uno zero, una virgola e altri 399 zeri prima di arrivare a un 1. Il numero più piccolo che un computer riesce a rappresentare normalmente è circa $10^{-324}$, quindi tutto quello che sta sotto diventa 0. Questo problema si chiama **underflow**.

Con i logaritmi il prodotto diventa una somma: $200 \cdot \ln(0{,}01) \approx -921$. È un numero normalissimo. E siccome il logaritmo cresce sempre, il testo con la probabilità più alta è anche quello con il logaritmo più alto: per confrontare due testi non perdi niente.

### La scala logaritmica

Torniamo al foglio di carta e disegniamo lo spessore a ogni piega. Nel grafico normale si vede soltanto l'ultima parte: tutto quello che succede prima è schiacciato sullo zero. Se invece sull'asse verticale ogni tacca **moltiplica** per 100 invece di sommare una quantità fissa, l'esponenziale diventa una retta:

![Lo stesso esponenziale su asse normale e su asse logaritmico](figures/logscale.it.svg)

*Stessi dati, due assi diversi. A destra si leggono anche i valori piccoli.*

Si chiama **scala logaritmica**. La troverai nei grafici delle loss, in quelli che mostrano come migliorano i modelli all'aumentare dei dati, e quando cercherai il learning rate giusto provando 0,1, 0,01 e 0,001. Prima di interpretare un grafico, guarda sempre che scala usa: una retta su scala logaritmica è una crescita esponenziale.

### Tre funzioni che danno potere alle reti

Nella lezione sull'algebra lineare hai visto che cento matrici di fila valgono quanto una sola. Per uscire da questo limite, dopo ogni matrice si applica a ciascun numero una funzione che **non è una retta**. Si chiama **funzione di attivazione**. Le tre più note sono queste:

$$
\text{ReLU}(x) = \max(0, x) \qquad \sigma(x) = \frac{1}{1 + e^{-x}} \qquad \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

![I grafici di ReLU, sigmoid e tanh](figures/activations.it.svg)

*Tre modi di piegare una retta. Attenzione: gli assi verticali hanno scale diverse.*

- La **ReLU** lascia passare i numeri positivi e trasforma in zero quelli negativi. È la più semplice, e una delle più usate.
- La **sigmoid** schiaccia qualsiasi numero tra 0 e 1. Con $x = 0$ dà 0,5, con $x$ grande si avvicina a 1, con $x$ molto negativo si avvicina a 0. È perfetta per rispondere a domande sì/no: "quanto è probabile che questa email sia spam?".
- La **tanh** ha la stessa forma, ma va da −1 a 1.

Per capire la sigmoid, prova con numeri facili. Se $x$ è molto grande, $e^{-x}$ è quasi zero e resta $\frac{1}{1 + 0} = 1$. Se $x = 0$, $e^0 = 1$ e resta $\frac{1}{1 + 1} = 0{,}5$.

### La softmax: da punteggi a probabilità

Eccoci alla domanda iniziale. Il modello ha dato 2 a "gatto", 1 a "cane" e −1 a "pesce". Punteggi di questo tipo si chiamano **logit**: possono essere negativi e non sommano a niente di particolare. Vogliamo delle probabilità, cioè numeri positivi che sommano a 1.

Si fa in due mosse:

1. **Rendere tutto positivo**, con l'esponenziale. $e^2 \approx 7{,}39$, $e^1 \approx 2{,}72$, $e^{-1} \approx 0{,}37$. L'ordine resta lo stesso e non ci sono più numeri negativi.
2. **Dividere per il totale**, che è $10{,}48$. Si ottiene 0,705, 0,259 e 0,035: la somma fa 1, a parte gli arrotondamenti.

Questa è la **softmax**. Il punteggio della classe $i$ si indica con $z_i$:

$$
\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Perché non dividere direttamente i punteggi per la loro somma? Perché con i numeri negativi non funziona: $2 + 1 - 1 = 2$, e "pesce" avrebbe probabilità $-0{,}5$, che non significa niente.

La softmax ha una proprietà utile: **contano solo le differenze tra i punteggi**. Se aggiungi 1000 a tutti, le probabilità non cambiano, perché $e^{z + 1000} = e^z \cdot e^{1000}$ e il fattore $e^{1000}$ compare sia sopra sia sotto la frazione. Ci tornerà utile nel codice.

### La temperatura

Quando usi un LLM trovi spesso un parametro chiamato `temperature`. È semplicemente un numero $T$ per cui si dividono i punteggi prima della softmax:

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

Se $T$ è minore di 1 le differenze tra i punteggi aumentano, e la parola favorita prende quasi tutto. Se $T$ è maggiore di 1 le differenze si riducono, e anche le parole meno probabili hanno una possibilità:

![Le probabilità di gatto, cane e pesce con tre temperature](figures/temperature.it.svg)

*Stessi punteggi (2, 1 e −1), tre temperature. Più è bassa, più il modello punta sulla favorita.*

Con una temperatura bassa le risposte sono prevedibili, utili quando estrai dati da un documento. Con una temperatura alta sono più varie, utili quando cerchi idee. La "creatività" di un chatbot, in fondo, è una divisione.

## Scriviamo il codice

Riprendiamo gli stessi esempi in Python. Le prime parti usano solo la libreria standard, le ultime NumPy.

### Passo 1: funzioni e composizione

Una funzione matematica diventa una `def`, e comporre due funzioni vuol dire scrivere una chiamata dentro l'altra.

```python
def taxi(km):
    return 3 + 1.5 * km               # 3 euros to start, 1.50 for each km

def discount(price):
    return 0.8 * price                # 20% off

for km in (0, 2, 10):
    print(km, "km:", taxi(km), "euros, with discount", round(discount(taxi(km)), 2))
print("other order:", taxi(discount(10)))
```
```text
0 km: 3.0 euros, with discount 2.4
2 km: 6.0 euros, with discount 4.8
10 km: 18.0 euros, with discount 14.4
other order: 15.0
```

Scambiando l'ordine il prezzo per 10 km passa da 14,40 a 15 euro.

### Passo 2: la crescita esponenziale e il numero e

In Python l'elevamento a potenza si scrive `**`. Il secondo ciclo rifà il ragionamento della banca: se gli interessi vengono accreditati $n$ volte all'anno, ogni volta si moltiplica per $1 + \frac{1}{n}$.

```python
thickness = 0.1                       # a sheet of paper, in millimetres
for folds in (1, 5, 10, 20, 42):
    print(f"{folds:2d} folds: {thickness * 2 ** folds / 1000:,.4f} m")

for times in (1, 12, 365, 1_000_000):
    print(f"interest added {times:>9,} times a year: 1 euro becomes {(1 + 1 / times) ** times:.5f}")
```
```text
 1 folds: 0.0002 m
 5 folds: 0.0032 m
10 folds: 0.1024 m
20 folds: 104.8576 m
42 folds: 439,804,651.1104 m
interest added         1 times a year: 1 euro becomes 2.00000
interest added        12 times a year: 1 euro becomes 2.61304
interest added       365 times a year: 1 euro becomes 2.71457
interest added 1,000,000 times a year: 1 euro becomes 2.71828
```

Con 42 pieghe si arriva a circa 440 milioni di metri, cioè 440.000 km: la Luna è alle spalle. E con un milione di accrediti l'euro iniziale diventa 2,71828, il numero $e$.

### Passo 3: i logaritmi

`math.log` è il logaritmo naturale. Per le altre basi più usate ci sono `math.log2` e `math.log10`. Nell'ultima riga il logaritmo risponde alla domanda sulla Luna: si divide la distanza (384.400.000 metri) per lo spessore del foglio (0,0001 metri) e si chiede quante volte bisogna raddoppiare. `math.ceil` arrotonda per eccesso.

```python
import math

print("log2(8) =", math.log2(8))
print("log10(1000) =", math.log10(1000))
print("ln(3 * 5)   =", round(math.log(3 * 5), 4))
print("ln 3 + ln 5 =", round(math.log(3) + math.log(5), 4))
print("folds to reach the Moon:", math.ceil(math.log2(384_400_000 / 0.0001)))
```
```text
log2(8) = 3.0
log10(1000) = 3.0
ln(3 * 5)   = 2.7081
ln 3 + ln 5 = 2.7081
folds to reach the Moon: 42
```

### Passo 4: il prodotto che diventa zero

Duecento parole, ognuna con probabilità 1%. Calcoliamo la probabilità totale nei due modi: moltiplicando e sommando i logaritmi.

```python
probabilities = [0.01] * 200          # 200 words, each with probability 1%

product = 1.0
for p in probabilities:
    product *= p
log_sum = sum(math.log(p) for p in probabilities)
print("product:", product)
print("sum of logs:", round(log_sum, 2), "  that is 10 to the power", round(log_sum / math.log(10)))
```
```text
product: 0.0
sum of logs: -921.03   that is 10 to the power -400
```

Il primo risultato è zero: abbiamo perso tutta l'informazione, e due testi diversi sarebbero indistinguibili. Il secondo è −921,03. Dividendolo per $\ln(10)$ si passa alla base 10, e si ritrova l'esponente giusto: $10^{-400}$.

### Passo 5: le funzioni di attivazione

Le funzioni di NumPy lavorano su un array intero, senza cicli. `np.maximum(0, x)` confronta ogni elemento con zero e tiene il più grande dei due.

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("relu   ", relu(x))
print("sigmoid", sigmoid(x).round(3))
print("tanh   ", np.tanh(x).round(3))
```
```text
relu    [0. 0. 0. 1. 4.]
sigmoid [0.018 0.269 0.5   0.731 0.982]
tanh    [-0.999 -0.762  0.     0.762  0.999]
```

Confronta le righe con i grafici: la ReLU azzera i negativi, la sigmoid parte vicino a 0 e arriva vicino a 1, la tanh va da −1 a 1 ed è simmetrica.

### Passo 6: la softmax, scritta bene

C'è un'insidia. `np.exp(1000)` è un numero talmente grande che il computer risponde `inf`, infinito, e una divisione tra infiniti dà `nan` ("not a number"). È l'**overflow**, il problema opposto all'underflow. La soluzione sfrutta la proprietà vista prima: contano solo le differenze, quindi possiamo sottrarre a tutti il punteggio più alto. Dopo la sottrazione il massimo vale 0 e $e^0 = 1$: nessun numero può più esplodere.

```python
def softmax(scores, temperature=1.0):
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max()                   # same result, but exp() can no longer overflow
    e = np.exp(z)
    return e / e.sum()

scores = [2.0, 1.0, -1.0]             # cat, dog, fish
for t in (0.5, 1.0, 3.0):
    print(f"temperature {t}:", softmax(scores, t).round(3))
print("huge scores:", softmax([1002.0, 1001.0, 999.0]).round(3))
```
```text
temperature 0.5: [0.879 0.119 0.002]
temperature 1.0: [0.705 0.259 0.035]
temperature 3.0: [0.48  0.344 0.176]
huge scores: [0.705 0.259 0.035]
```

La riga con temperatura 1 è quella che abbiamo calcolato a mano. Nell'ultima, i punteggi 1002, 1001 e 999 hanno le stesse differenze di 2, 1 e −1, e infatti danno le stesse probabilità. Senza la sottrazione avremmo ottenuto tre `nan`.

Per eseguirlo: `python learn.py run 7`.

## In produzione

### Lavorare sempre con i logaritmi

Nel codice vero le probabilità quasi non compaiono: si usano i loro logaritmi, chiamati **log-probability** o *logprob*. Le API di diversi LLM possono restituirli insieme alla risposta. Una logprob vicina a 0 significa che il modello era quasi certo di quella parola ($e^0 = 1$), una pari a −5 che le dava meno dell'1% ($e^{-5} \approx 0{,}007$). Sommandole ottieni la logprob dell'intera frase, e puoi usarla per capire quali risposte ricontrollare.

### log-softmax e logsumexp

Se ti serve il logaritmo di una softmax, non calcolare prima la softmax e poi il logaritmo: una probabilità piccolissima verrebbe arrotondata a zero e $\log(0)$ darebbe meno infinito. Si semplifica prima la formula:

$$
\log \text{softmax}(\mathbf{z})_i = z_i - \log \sum_j e^{z_j}
$$

Il secondo pezzo ha un nome, *logsumexp*, e una versione stabile in tutte le librerie: `scipy.special.logsumexp`, `torch.logsumexp`, `torch.log_softmax`. Nell'esercizio la scriverai da solo.

### float32, float16 e i limiti dei numeri

Python usa numeri a 64 bit, che arrivano fino a circa $10^{308}$. Le reti neurali, per risparmiare memoria, usano numeri a 32 o a 16 bit. In `float16` il massimo è 65.504, e $e^{12}$ è già troppo grande: l'overflow che nei tuoi esperimenti non vedi mai può comparire appena passi alla GPU. È uno dei motivi per cui un training si interrompe con una loss `nan`.

### Il learning rate si cerca su scala logaritmica

Quando devi scegliere un valore di cui non conosci nemmeno l'ordine di grandezza, non provare 0,1, 0,2, 0,3. Prova 0,1, 0,01, 0,001, 0,0001: passi uguali su scala logaritmica. In NumPy li genera `np.logspace(-4, -1, 4)`.

## Errori tipici

**Calcoli il logaritmo di zero.** `np.log(0)` restituisce `-inf` con un avviso, `math.log(0)` dà errore. Succede quando una probabilità è stata arrotondata a zero. Non risolvere aggiungendo un numerino a caso: lavora direttamente con i logit e con `log_softmax`.

**Applichi la softmax due volte.** Molte funzioni di loss, come `CrossEntropyLoss` di PyTorch, la contengono già. Se la applichi anche tu le probabilità si appiattiscono, il modello impara lentamente e non compare nessun errore.

**Confondi le basi.** `np.log` è in base $e$, `np.log2` in base 2, e sulla calcolatrice il tasto "log" di solito è in base 10. Se un risultato è sbagliato sempre dello stesso fattore, circa 0,693 oppure 2,303, hai usato la base sbagliata.

**Fai la softmax sull'asse sbagliato.** Con un batch di shape `(32, 3)`, 32 esempi e 3 classi, la somma deve essere 1 su ogni riga, quindi serve `axis=-1`. Se sommi lungo l'asse 0, i 32 esempi entrano in competizione tra loro. Controlla sempre con `p.sum(axis=-1)`.

**Imposti la temperatura a zero.** Dividere per zero non si può. Le API che accettano `temperature=0` in realtà usano un caso speciale: scelgono sempre la parola con il punteggio più alto.

**Sottovaluti una crescita esponenziale.** Se ogni chiamata a un agente ne genera altre tre, dopo cinque livelli sono 243 chiamate, e dopo dieci quasi 60.000. Metti sempre un limite esplicito.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Funzione | Una regola che a ogni ingresso associa una sola uscita |
| Pendenza | Di quanto cambia l'uscita quando l'ingresso aumenta di 1 |
| Bias | Il valore da cui parte la funzione quando l'ingresso è zero |
| Composizione | Usare l'uscita di una funzione come ingresso di un'altra |
| Esponenziale | Una funzione che a ogni passo moltiplica per lo stesso numero |
| Numero e | Circa 2,718: la base più usata per esponenziali e logaritmi |
| Logaritmo | Quante volte bisogna moltiplicare la base per arrivare a un numero |
| Scala logaritmica | Un asse in cui ogni tacca moltiplica invece di sommare |
| Underflow | Un numero così piccolo che il computer lo arrotonda a zero |
| Overflow | Un numero così grande che il computer lo tratta come infinito |
| Funzione di attivazione | La funzione non lineare applicata dopo ogni matrice in una rete neurale |
| Logit | Il punteggio grezzo che un modello assegna a una classe o a una parola |
| Softmax | La funzione che trasforma i logit in probabilità |
| Temperatura | Il numero per cui si dividono i logit, per rendere la scelta più prevedibile o più varia |

## Esercizio: Softmax e sigmoid che reggono qualsiasi numero

Nella lezione hai visto che `np.exp(1000)` dà infinito e che da lì in poi ogni conto diventa `nan`. Qui scrivi quattro funzioni che funzionano anche con numeri enormi: la sigmoid, il logaritmo di una somma di esponenziali, il logaritmo della softmax e la softmax con temperatura.

Parti da `logsumexp`: porta fuori il valore più grande, e quello che resta dentro l'esponenziale non può più esplodere. Le altre due funzioni della softmax si scrivono in una riga, se la riusi. I test provano numeri normali, numeri come 1.000 e −1.000, e matrici con una riga per esempio.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 7
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mente.** Quanto fanno $\log_2(64)$, $\log_{10}(0{,}001)$ e $\ln(e^5)$? *Suggerimento: per ognuno chiediti "quante volte devo moltiplicare, o dividere, per la base?".*
2. **Quando raddoppia?** Un investimento rende il 5% all'anno. Dopo quanti anni raddoppia? Trova la risposta con un ciclo `while`, poi con un logaritmo. *Suggerimento: cerca $n$ tale che $1{,}05^n = 2$, poi applica il logaritmo a entrambi i lati.*
3. **Softmax a mano.** Calcola la softmax di $[0, 0, 0]$ e di $[1, 0]$ con la calcolatrice, poi confronta con la tua funzione. Che cosa noti nel primo caso? *Suggerimento: $e^0 = 1$.*
4. **La temperatura in azione.** Scegli 5 parole e assegna a ognuna un punteggio. Estrai 1.000 parole con `rng.choice(parole, p=softmax(punteggi, t))` per $T$ pari a 0,3, 1 e 2, e conta quante volte esce ognuna. *Suggerimento: per contare usa `collections.Counter`.*

**Hai finito quando** sai spiegare a parole tue perché si sommano i logaritmi invece di moltiplicare le probabilità e hai una tabella con i conteggi per le tre temperature.

## Mettiti alla prova

**1. In f(x) = 3 + 1,5x, che cosa indica 1,5?**

- **A.** Il valore della funzione quando x vale 0
- **B.** Di quanto cresce il risultato quando x aumenta di 1
- **C.** Il valore massimo della funzione

<details>
<summary>Risposta</summary>

**B.** È la pendenza della retta. Il valore in x = 0 è l'altro numero, 3.

</details>

**2. Quanto fa log₂(32)?**

- **A.** 5
- **B.** 16
- **C.** 64

<details>
<summary>Risposta</summary>

**A.** Il logaritmo risponde alla domanda: quante volte devo moltiplicare per 2, partendo da 1, per arrivare a 32? Cinque: 2, 4, 8, 16, 32.

</details>

**3. Perché si sommano i logaritmi delle probabilità invece di moltiplicare le probabilità?**

- **A.** Perché il risultato è più preciso di una probabilità
- **B.** Perché il prodotto di tanti numeri piccoli diventa così piccolo che il computer lo arrotonda a zero
- **C.** Perché i logaritmi sono sempre positivi

<details>
<summary>Risposta</summary>

**B.** Si chiama underflow. Il logaritmo trasforma il prodotto in una somma, che resta un numero gestibile.

</details>

**4. Aggiungi 10 a tutti i punteggi e ricalcoli la softmax. Che cosa succede?**

- **A.** Tutte le probabilità aumentano
- **B.** La classe più probabile arriva quasi a 1
- **C.** Niente: le probabilità restano le stesse

<details>
<summary>Risposta</summary>

**C.** Contano solo le differenze tra i punteggi. Per questo si può sottrarre il massimo prima di calcolare l'esponenziale.

</details>

**5. Vuoi che un LLM dia risposte più prevedibili. Che cosa fai alla temperatura?**

- **A.** La abbasso
- **B.** La alzo
- **C.** Non c'entra

<details>
<summary>Risposta</summary>

**A.** Dividere i punteggi per un numero minore di 1 aumenta le differenze, quindi la parola favorita riceve quasi tutta la probabilità.

</details>

## Per approfondire

- [3Blue1Brown: Logarithm fundamentals](https://www.3blue1brown.com/lessons/ldm-logarithms)
- [Khan Academy: Exponential and logarithmic functions](https://www.khanacademy.org/math/algebra2/x2ec2f6f830c9fb89:logs)
- [NumPy: Mathematical functions](https://numpy.org/doc/stable/reference/routines.math.html)

---

[← 6. Git, ambienti e test: lavorare senza paura di rompere tutto](../../01-the-basics-of-images/06-git-testing/README.it.md) &nbsp;·&nbsp; [8. Derivate, gradienti e chain rule →](../08-derivatives-chain-rule/README.it.md)
