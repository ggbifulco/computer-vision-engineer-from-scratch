[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Entropia e cross-entropy: misurare la sorpresa

Quanto ci sorprende un evento, quanto è incerta una situazione e quanto costa fare previsioni sbagliate. Da qui nasce la loss usata per addestrare quasi tutti i modelli.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-entropy-cross-entropy/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/entropy-cross-entropy)

## A cosa serve

Due app di previsioni del tempo. La prima dice "domani pioggia, 90%", la seconda "domani pioggia, 60%". Il giorno dopo piove. Avevano ragione tutte e due, ma la prima meritava più punti. E se non fosse piovuto? La prima avrebbe sbagliato in modo molto più grave, perché era quasi certa.

**Come si dà un voto a una previsione fatta di probabilità?** Contare le risposte giuste non basta: "90%" e "60%" risultano uguali. Serve un voto che tenga conto della sicurezza. Deve premiare chi è sicuro e ha ragione, e punire duramente chi è sicuro e ha torto.

Questo voto esiste, si chiama **cross-entropy**, ed è la loss con cui si addestrano quasi tutti i classificatori e **tutti** i modelli linguistici più noti. Quando leggi che un LLM "impara a prevedere la parola successiva", il numero che cerca di abbassare è questo.

La sua formula è cortissima, ma se la prendi così com'è sembra piovuta dal cielo. In realtà nasce da un'idea molto concreta, che risale agli anni Quaranta e a un problema di telecomunicazioni: quanti segnali servono per trasmettere un messaggio? La risposta di Claude Shannon è diventata la **teoria dell'informazione**, e parte da una parola che usiamo tutti: *sorpresa*.

In questa lezione vedrai:

- come misurare la sorpresa di un evento;
- che cos'è l'**entropia**, cioè la sorpresa media;
- che cosa succede quando le tue previsioni non corrispondono alla realtà: la **cross-entropy** e la **divergenza KL**;
- perché questa è la loss giusta per un classificatore, e perché il suo gradiente è sorprendentemente semplice;
- che cos'è la **perplexity**, il numero con cui si confrontano i modelli linguistici.

Ti servono le lezioni sui logaritmi, sulla probabilità e sulle derivate.

## Come funziona

### Misurare la sorpresa

Un amico ti dice: "stamattina è sorto il sole". Non hai imparato niente. Ti dice: "ha nevicato a luglio". Adesso sì che ti ha detto qualcosa. **Meno un evento è probabile, più informazione porta.**

Vogliamo un numero che misuri questa sorpresa. Deve rispettare tre condizioni ragionevoli:

- un evento certo, con probabilità 1, ha sorpresa 0;
- più la probabilità è bassa, più la sorpresa è alta;
- la sorpresa di due eventi indipendenti è la **somma** delle due sorprese. Se escono testa e poi testa, ti sei sorpreso due volte.

L'ultima condizione è quella decisiva. Le probabilità di eventi indipendenti si *moltiplicano*, mentre le sorprese si devono *sommare*. Conosci già l'unica funzione che trasforma prodotti in somme: il logaritmo. La sorpresa di un evento con probabilità $p$ è:

$$
I(p) = \log_2 \frac{1}{p} = -\log_2 p
$$

Con la base 2, l'unità di misura è il **bit**. Un bit è la sorpresa di una moneta onesta, $\log_2 2 = 1$. Una carta di cuori, probabilità $\frac{1}{4}$, vale 2 bit. Un evento da uno su mille, circa 10 bit.

![La sorpresa in funzione della probabilità](figures/surprise.it.svg)

*Vicino a 1 la sorpresa è quasi zero. Quando la probabilità si avvicina a zero, cresce senza limiti.*

C'è un altro modo di leggere questi bit: sono le **domande sì/no** che servono per scoprire che cosa è successo. Per indovinare il seme di una carta ne bastano due: "è rossa?", poi "è cuori?". Due domande, due bit.

### L'entropia: la sorpresa media

Un singolo evento ha una sorpresa. Una situazione intera, come "che tempo farà domani", ha una sorpresa **media**: si moltiplica la sorpresa di ogni risultato per la sua probabilità e si somma. È un valore atteso, e si chiama **entropia**:

$$
H(p) = \sum_i p_i \log_2 \frac{1}{p_i} = -\sum_i p_i \log_2 p_i
$$

Con una moneta onesta si ottiene $0{,}5 \cdot 1 + 0{,}5 \cdot 1 = 1$ bit. Con una moneta truccata, che fa testa 9 volte su 10, si ottiene:

$$
0{,}9 \cdot 0{,}152 + 0{,}1 \cdot 3{,}322 \approx 0{,}47 \text{ bit}
$$

È meno della metà. Quando esce croce la sorpresa è grande, ma capita di rado. Quasi sempre esce testa, e te lo aspettavi già.

![L'entropia di una moneta al variare della probabilità di testa](figures/coin.it.svg)

*L'entropia è massima quando tutto è ugualmente probabile, e zero quando il risultato è certo.*

L'entropia misura quindi quanto una situazione è **incerta**, cioè difficile da prevedere. Se ci sono $K$ possibilità, il valore massimo è $\log_2 K$ e si raggiunge quando sono tutte ugualmente probabili. Un dado onesto ha entropia $\log_2 6 \approx 2{,}58$ bit.

### Un codice per risparmiare messaggi

Perché "misurare" l'informazione? Ecco il problema da cui è nato tutto. Una stazione meteo in montagna trasmette ogni giorno il tempo usando solo 0 e 1. Ci sono quattro possibilità, quindi con due cifre ce la caviamo: 00, 01, 10, 11. Due bit al giorno.

Supponiamo però che il sole ci sia un giorno su due, le nuvole uno su quattro, pioggia e neve uno su otto ciascuna. Conviene dare un codice **corto** a quello che succede spesso e uno lungo a quello che succede di rado:

![Un codice che assegna parole corte agli eventi frequenti](figures/code.it.svg)

*Leggi un bit alla volta: a ogni 0 arrivi a una risposta, a ogni 1 prosegui. Non c'è mai ambiguità.*

Quanti bit servono in media?

$$
\tfrac{1}{2} \cdot 1 + \tfrac{1}{4} \cdot 2 + \tfrac{1}{8} \cdot 3 + \tfrac{1}{8} \cdot 3 = 1{,}75
$$

Meno di 2. Ora guarda le lunghezze: 1, 2, 3 e 3 bit, cioè esattamente $\log_2 \frac{1}{p}$ di ogni evento, la sua sorpresa. La media è l'entropia. Shannon ha dimostrato che **nessun codice può scendere sotto l'entropia**: è la quantità minima di bit necessaria per raccontare quello che succede. I formati di compressione, come lo ZIP, sfruttano lo stesso principio.

### La cross-entropy: usare il codice sbagliato

Adesso spostiamo la stazione meteo nel deserto, ma dimentichiamoci di cambiare codice. Il codice era pensato per certe probabilità, che chiamiamo $q$, ma la realtà ne segue altre, $p$. Gli eventi che accadono davvero hanno frequenza $p_i$ e lunghezza $\log_2 \frac{1}{q_i}$. In media servono:

$$
H(p, q) = \sum_i p_i \log_2 \frac{1}{q_i} = -\sum_i p_i \log_2 q_i
$$

Questa è la **cross-entropy**: la sorpresa media di chi si aspetta $q$ mentre la realtà è $p$. Nella formula $p$ sta fuori dal logaritmo e $q$ dentro. Fuori c'è quello che **succede**, dentro quello che **ti aspettavi**.

Nel nostro caso $q$ sono le previsioni di un modello e $p$ è la realtà. Più le previsioni sono lontane dalla realtà, più la cross-entropy è alta.

### La divergenza KL: quanto costa sbagliare

Nemmeno un modello perfetto può azzerare la cross-entropy, se la realtà è incerta: un dado resta imprevedibile per chiunque. Il minimo è l'entropia $H(p)$. Quello che paghi in più, per colpa di previsioni sbagliate, si chiama **divergenza KL** (da Kullback e Leibler):

$$
D_{KL}(p \,\|\, q) = H(p, q) - H(p) = \sum_i p_i \log_2 \frac{p_i}{q_i}
$$

![Tre previsioni confrontate con la realtà](figures/forecasts.it.svg)

*Chi prevede bene non spreca niente. Chi si aspetta neve in un posto soleggiato spreca quasi un bit al giorno.*

La divergenza KL non è mai negativa, e vale zero solo se $q$ è identica a $p$. Attenzione: non è una vera distanza, perché $D_{KL}(p\,\|\,q)$ e $D_{KL}(q\,\|\,p)$ in generale sono diverse. Aspettarsi il sole quando nevica non costa quanto aspettarsi la neve quando c'è il sole.

Durante il training $p$ è fissata dai dati, quindi $H(p)$ non cambia. Per questo **abbassare la cross-entropy e abbassare la divergenza KL sono la stessa cosa**: in entrambi i casi avvicini le previsioni del modello alla realtà.

### Da formula generale a loss di un classificatore

In un problema di classificazione la realtà è semplice: questa foto è un gatto, punto. La distribuzione $p$ è 1 sulla classe giusta e 0 su tutte le altre: $[1, 0, 0]$. Si chiama codifica **one-hot**. Nella somma sopravvive un solo termine, e la cross-entropy diventa:

$$
\text{loss} = -\ln q_{\text{giusta}}
$$

Tutto qui: **il logaritmo, cambiato di segno, della probabilità che il modello ha dato alla risposta giusta**. (Nel machine learning si usa il logaritmo naturale invece di quello in base 2. Cambia solo l'unità di misura, che si chiama *nat*: 1 bit vale circa 0,69 nat.)

![La loss in funzione della probabilità data alla risposta giusta](figures/loss.it.svg)

*Tre esempi: sicuro e ha ragione, non ne ha idea, sicuro e sbaglia.*

Rileggi la curva pensando alle due app del meteo:

- se il modello dà 0,96 alla risposta giusta, la loss è 0,036: quasi perfetto;
- se dà $\frac{1}{3}$ a ognuna delle tre classi, la loss è 1,1: "non lo so";
- se dà 0,002 alla risposta giusta, la loss è 6: era sicuro, e aveva torto.

Il voto che cercavamo ha esattamente questa forma.

### Lo stesso risultato, partendo dalla maximum likelihood

Nella lezione sulla probabilità hai scelto i parametri di una moneta che rendevano più probabili i lanci osservati. Facciamo lo stesso con un classificatore. La probabilità di indovinare tutte le etichette è il prodotto delle probabilità date alle risposte giuste. Passiamo al logaritmo, cambiamo segno e dividiamo per il numero di esempi:

$$
-\frac{1}{n}\sum_{i=1}^{n} \ln q_{\text{giusta}}^{(i)}
$$

È la cross-entropy media. **Minimizzare la cross-entropy e massimizzare la likelihood sono la stessa cosa.** Due strade diverse, una che parte dai codici e una dalle monete, arrivano alla stessa formula. È un buon segno: vuol dire che non è una scelta arbitraria.

### Il gradiente più comodo del machine learning

Un modello produce dei logit $\mathbf{z}$, la softmax li trasforma in probabilità $\mathbf{q}$, la cross-entropy confronta $\mathbf{q}$ con la risposta giusta. Per addestrarlo serve la derivata della loss rispetto ai logit. Usiamo la formula semplificata del logaritmo della softmax:

$$
\text{loss} = -\ln q_{\text{giusta}} = -z_{\text{giusta}} + \ln \sum_j e^{z_j}
$$

Deriviamo rispetto a un logit qualsiasi, $z_i$. Il primo pezzo dà $-1$ se $i$ è la classe giusta, altrimenti 0. Per il secondo serve la chain rule: la derivata di $\ln(u)$ è $\frac{1}{u}$, e quella di $\sum_j e^{z_j}$ rispetto a $z_i$ è $e^{z_i}$. Moltiplicando si ottiene $\frac{e^{z_i}}{\sum_j e^{z_j}}$, che è proprio la softmax $q_i$. In tutto:

$$
\frac{\partial\,\text{loss}}{\partial z_i} = q_i - p_i
$$

**Probabilità previste meno risposta giusta.** Se il modello dà 0,7 a "gatto" e la risposta è gatto, il gradiente su quel logit è $0{,}7 - 1 = -0{,}3$: va alzato. Se dà 0,2 a "cane", è $+0{,}2$: va abbassato. Più l'errore è grande, più la spinta è forte.

Non è un dettaglio. Nella lezione sulle derivate hai visto che la sigmoid, quando satura, ha derivata quasi zero. Con l'errore al quadrato, un modello sicuro e in errore riceverebbe una correzione minuscola proprio quando ne ha più bisogno. Con la cross-entropy il logaritmo cancella l'effetto dell'esponenziale, e la correzione resta piena.

### La perplexity

Come si dice se un modello linguistico è bravo? Gli si fa leggere un testo che non ha mai visto e si calcola la cross-entropy media sulla parola successiva. Il numero che si ottiene, per esempio 2,2, non dice molto a occhio. Se ne fa allora l'esponenziale:

$$
\text{perplexity} = e^{H(p, q)}
$$

Si legge in modo intuitivo: il modello è incerto **come se dovesse scegliere tra quel numero di parole ugualmente probabili**. Se non sa niente e ha un vocabolario di 9 parole, la perplexity è 9. Se fosse certo e avesse sempre ragione, sarebbe 1.

![La perplexity di tre piccoli modelli linguistici](figures/perplexity.it.svg)

*Tre modelli sullo stesso testo, che scriverai tra poco. Guardare la parola precedente aiuta moltissimo.*

## Scriviamo il codice

### Passo 1: la sorpresa in bit

Una funzione di una riga e cinque eventi, dal certo al rarissimo.

```python
import numpy as np

def surprise(p):
    return np.log2(1 / p)                 # in bits

events = {"certain": 1, "heads": 1/2, "a card of hearts": 1/4, "a six": 1/6, "one in a thousand": 1/1000}
for event, p in events.items():
    print(f"{event:18s} p = {p:.3f}   surprise {surprise(p):5.2f} bits")
```
```text
certain            p = 1.000   surprise  0.00 bits
heads              p = 0.500   surprise  1.00 bits
a card of hearts   p = 0.250   surprise  2.00 bits
a six              p = 0.167   surprise  2.58 bits
one in a thousand  p = 0.001   surprise  9.97 bits
```

### Passo 2: l'entropia

`p[p > 0]` tiene solo le probabilità maggiori di zero. Un evento impossibile non contribuisce, ma $\log_2 0$ non esiste e rovinerebbe tutto il calcolo.

```python
def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                          # what never happens adds nothing
    return -(p * np.log2(p)).sum()

print("fair coin       ", entropy([0.5, 0.5]))
print("rigged coin     ", entropy([0.9, 0.1]).round(3))
print("always heads    ", abs(entropy([1.0, 0.0])))
print("fair die        ", entropy(np.full(6, 1 / 6)).round(3))
print("weather, 4 kinds", entropy([1/2, 1/4, 1/8, 1/8]))
```
```text
fair coin        1.0
rigged coin      0.469
always heads     0.0
fair die         2.585
weather, 4 kinds 1.75
```

Moneta onesta 1 bit, truccata 0,47, sempre testa 0: più il risultato è prevedibile, meno entropia c'è. Per il meteo si trova 1,75, come calcolato a mano.

### Passo 3: il codice della stazione meteo

Mandiamo 10.000 giorni di messaggi con il codice a lunghezza variabile e contiamo i bit usati.

```python
rng = np.random.default_rng(0)
codes = {"sun": "0", "cloud": "10", "rain": "110", "snow": "111"}
days = rng.choice(list(codes), size=10_000, p=[1/2, 1/4, 1/8, 1/8])
message = "".join(codes[d] for d in days)
print("first days:", *days[:5], "->", "".join(codes[d] for d in days[:5]))
print("bits per day:", len(message) / len(days), "  with 2 fixed bits: 2.0")
```
```text
first days: cloud sun sun sun rain -> 10000110
bits per day: 1.7515   with 2 fixed bits: 2.0
```

In media servono 1,75 bit al giorno, contro i 2 del codice fisso: il 12,5% in meno, senza perdere niente. Prova a decodificare `10000110` leggendo il disegno ad albero: ritrovi nuvole, sole, sole, sole, pioggia.

### Passo 4: cross-entropy e divergenza KL

Confrontiamo la realtà con tre previsioni diverse.

```python
def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return -(p[p > 0] * np.log2(q[p > 0])).sum()

real = [1/2, 1/4, 1/8, 1/8]
forecasts = {"perfect": real, "all equal": [1/4] * 4, "expects snow": [1/8, 1/8, 1/4, 1/2]}
for name, forecast in forecasts.items():
    ce = cross_entropy(real, forecast)
    print(f"{name:13s} cross-entropy {ce:.3f}   wasted (KL) {ce - entropy(real):.3f}")
```
```text
perfect       cross-entropy 1.750   wasted (KL) 0.000
all equal     cross-entropy 2.000   wasted (KL) 0.250
expects snow  cross-entropy 2.625   wasted (KL) 0.875
```

La previsione perfetta raggiunge il minimo, 1,75. Le altre due pagano un extra, che è la divergenza KL.

### Passo 5: la loss di un classificatore

Si parte dai logit, non dalle probabilità. `log_softmax` è la versione stabile che hai incontrato nella lezione sui logaritmi. La scrittura `[np.arange(3), target]` prende, per ogni riga, il valore nella colonna della classe giusta.

```python
def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

logits = np.array([[4.0, 0.0, 0.0],       # sure, and right
                   [0.0, 0.0, 0.0],       # no idea
                   [0.0, 6.0, 0.0]])      # sure, and wrong
target = np.array([0, 0, 0])              # the right class is always the first

loss = -log_softmax(logits)[np.arange(3), target]
print("loss of each example:", loss.round(3), "  mean", loss.mean().round(3))
```
```text
loss of each example: [0.036 1.099 6.005]   mean 2.38
```

Osserva la media: 2,38. Su tre esempi, uno solo sicuro e sbagliato vale 6 e da solo pesa più degli altri due messi insieme.

### Passo 6: il gradiente, verificato

Applichiamo la regola "probabilità meno risposta giusta" e la confrontiamo con la misura fatta spostando un logit alla volta, la tecnica della lezione sulle derivate. Si divide per il numero di esempi perché la loss è una media. `np.ndindex` scorre tutte le posizioni della matrice.

```python
def mean_loss(z):
    return -log_softmax(z)[np.arange(len(z)), target].mean()

gradient = np.exp(log_softmax(logits))
gradient[np.arange(3), target] -= 1       # probabilities minus right answer
gradient /= len(logits)

h, measured = 1e-5, np.zeros_like(logits)
for i in np.ndindex(logits.shape):
    step = np.zeros_like(logits); step[i] = h
    measured[i] = (mean_loss(logits + step) - mean_loss(logits - step)) / (2 * h)
print("largest difference:", f"{np.abs(gradient - measured).max():.1e}")
print("gradient of the wrong answer:", gradient[2].round(3))
```
```text
largest difference: 7.6e-12
gradient of the wrong answer: [-0.333  0.332  0.001]
```

La differenza massima è nell'ordine di $10^{-11}$: la formula è giusta. Nell'ultima riga il primo valore è negativo, quindi il logit della classe giusta va alzato, e il secondo è positivo: quello della classe scelta per errore va abbassato.

### Passo 7: tre piccoli modelli linguistici

Il testo contiene 9 parole diverse. Il primo modello non sa niente e dà a tutte la stessa probabilità. Il secondo conosce la frequenza di ogni parola. Il terzo, un **bigramma**, guarda la parola precedente e conta che cosa viene dopo di solito. `zip(words, words[1:])` crea le coppie di parole consecutive.

```python
from collections import Counter

text = ("the cat sleeps on the sofa and the dog sleeps on the floor "
        "the cat eats and the dog eats and the cat sleeps ") * 3
words = text.split()
count, pairs = Counter(words), Counter(zip(words, words[1:]))
V = len(count)

models = {
    "all words equal":      lambda a, b: 1 / V,
    "word frequency":       lambda a, b: count[b] / len(words),
    "given the word before": lambda a, b: pairs[a, b] / count[a],
}
for name, model in models.items():
    loss = -np.mean([np.log(model(a, b)) for a, b in zip(words, words[1:])])
    print(f"{name:22s} cross-entropy {loss:.3f}   perplexity {np.exp(loss):.2f}")
```
```text
all words equal        cross-entropy 2.197   perplexity 9.00
word frequency         cross-entropy 2.036   perplexity 7.66
given the word before  cross-entropy 0.594   perplexity 1.81
```

Si passa da 9 a 7,66 e poi a 1,81: con il bigramma il modello è incerto, in media, tra meno di due parole. Un LLM fa lo stesso lavoro, ma guarda migliaia di parole precedenti invece di una sola.

Qui però stiamo barando un po': misuriamo i modelli sullo stesso testo che hanno usato per contare. Su un testo nuovo il bigramma incontrerebbe coppie mai viste, con probabilità zero e perplexity infinita. Per questo la misura si fa sempre su un testo tenuto da parte.

Per eseguirlo: `python learn.py run 11`.

## In produzione

### Passa i logit, non le probabilità

Nelle librerie la softmax è già dentro la loss. In PyTorch si scrive così:

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[4.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
target = torch.tensor([0, 0])
loss = F.cross_entropy(logits, target)      # softmax + logarithm + mean, in a stable way
```

Se passi delle probabilità invece dei logit, la softmax viene applicata due volte. Il codice funziona, la loss scende, ma il modello impara male e non ricevi nessun avviso.

### Il controllo che non costa niente

Prima di lanciare un training lungo, guarda la loss iniziale. Con $K$ classi e un modello appena creato deve essere vicina a $\ln K$:

| Classi | Loss iniziale attesa |
|--:|--:|
| 2 | 0,69 |
| 10 | 2,30 |
| 1.000 | 6,91 |
| 50.000 (il vocabolario di un LLM) | 10,82 |

Se parte da 25, i pesi iniziali sono troppo grandi oppure le etichette sono sbagliate. Se dopo mille passi è ancora ferma a $\ln K$, il modello non sta imparando niente.

### Label smoothing

Con le etichette one-hot il modello viene premiato se spinge la probabilità della classe giusta sempre più vicino a 1, all'infinito. Diventa troppo sicuro di sé. Il **label smoothing** usa come obiettivo 0,9 sulla classe giusta e distribuisce il resto sulle altre. In PyTorch basta `label_smoothing=0.1`.

### Distillazione: imparare da un modello più grande

Un modello grande che guarda la foto di un gatto dice "gatto 85%, lince 12%, cane 3%". Quelle percentuali contengono più informazione della sola etichetta "gatto", perché dicono anche che cosa gli somiglia. Se addestri un modello piccolo ad avvicinarsi a quella distribuzione, minimizzando la divergenza KL, impara meglio che dalle sole etichette. Si chiama **distillazione**, ed è uno dei modi con cui si ottengono modelli piccoli e capaci.

## Errori tipici

**Applichi la softmax prima di `cross_entropy`.** È l'errore più frequente, e il più subdolo. Se l'ultimo layer del tuo modello è una softmax e poi usi `F.cross_entropy`, togli la softmax.

**Calcoli il logaritmo di una probabilità arrotondata a zero.** La loss diventa `inf` o `nan`. Lavora sui logit con `log_softmax`, invece di aggiungere un $10^{-9}$ dentro il logaritmo.

**Scambi $p$ e $q$.** $H(p, q)$ e $H(q, p)$ sono numeri diversi. La realtà sta fuori dal logaritmo, la previsione dentro.

**Confronti loss calcolate in modo diverso.** Una perplexity misurata sulle parole non è confrontabile con una misurata su pezzi di parola o su caratteri. E una loss in bit è più alta di una in nat, a parità di modello. Prima di dire che un modello è migliore, controlla che testo, vocabolario e unità siano gli stessi.

**Credi che una loss più bassa significhi sempre più risposte giuste.** Loss e accuracy possono muoversi in direzioni opposte. Se il modello diventa molto sicuro su pochi errori, la loss sale anche se il numero di risposte giuste non cambia. Guardale tutte e due.

**Cerchi di arrivare a loss zero.** Se i dati contengono incertezza vera, non è possibile: dopo "buon" può venire "giorno", ma anche "appetito". Una loss vicina a zero su dati simili significa che il modello li ha imparati a memoria.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Informazione (sorpresa) | Il logaritmo di 1/p: più un evento è raro, più è alta |
| Bit | L'unità di misura con il logaritmo in base 2: una domanda sì/no |
| Nat | La stessa unità con il logaritmo naturale; 1 bit vale circa 0,69 nat |
| Entropia | La sorpresa media: quanto è difficile prevedere un risultato |
| Cross-entropy | La sorpresa media di chi si aspetta q mentre la realtà è p |
| Divergenza KL | Quanto si paga in più, rispetto al minimo, per aver previsto male |
| One-hot | Un vettore con 1 sulla classe giusta e 0 sulle altre |
| Loss | Il numero che il training cerca di abbassare |
| Perplexity | L'esponenziale della cross-entropy: tra quante parole è indeciso il modello |
| Bigramma | Un modello che prevede una parola guardando solo la precedente |
| Label smoothing | Addestrare con obiettivi un po' meno netti di 0 e 1 |
| Distillazione | Addestrare un modello piccolo a imitare le probabilità di uno grande |

## Esercizio: Dare il voto a chi prevede

Scrivi le misure viste nella lezione, dalla più semplice alla più usata: l'entropia di una distribuzione, la divergenza KL tra due distribuzioni, la cross-entropy di un classificatore e la perplexity di un modello linguistico.

I casi delicati sono due. Una probabilità uguale a zero non deve produrre `nan`: se un evento non accade mai non contribuisce al risultato, se invece accade e il modello lo riteneva impossibile la divergenza è infinita. E la cross-entropy deve partire dai logit, non dalle probabilità, così resta corretta anche con punteggi enormi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Le venti domande.** Con venti domande sì/no, tra quanti oggetti diversi puoi riconoscere quello giusto, se ogni domanda divide a metà le possibilità? *Suggerimento: ogni domanda vale un bit.*
2. **Dai il voto alle app.** L'app A ha previsto pioggia al 90%, 80% e 70% in tre giorni in cui è piovuto davvero. L'app B 60%, 60% e 60%. Calcola la cross-entropy media di ciascuna. Poi aggiungi un quarto giorno senza pioggia, in cui A aveva detto 95% e B 60%. Chi vince adesso? *Suggerimento: nel quarto giorno la risposta giusta è "niente pioggia", quindi A le aveva dato il 5%.*
3. **L'entropia della tua lingua.** Prendi un testo lungo e calcola l'entropia della distribuzione delle lettere. Confrontala con $\log_2 26$. *Suggerimento: usa `Counter`, e considera solo le lettere minuscole.*
4. **Un bigramma che regge i testi nuovi.** Dividi un testo a metà. Conta le coppie sulla prima parte, con lo smoothing della lezione sulla probabilità, e misura la perplexity sulla seconda. *Suggerimento: la formula è (conteggio della coppia + 1) / (conteggio della parola + dimensione del vocabolario).*

**Hai finito quando** sai spiegare perché la loss di un modello che non sa niente vale $\ln K$, e il tuo bigramma dà una perplexity finita su un testo che non ha mai visto.

## Mettiti alla prova

**1. Quale di questi eventi porta più informazione?**

- **A.** Domani sorge il sole
- **B.** Lanci una moneta ed esce testa
- **C.** Il tuo numero esce alla lotteria

<details>
<summary>Risposta</summary>

**C.** L'informazione è la sorpresa: più un evento è improbabile, più ti dice qualcosa di nuovo. Il sole che sorge non ti dice niente.

</details>

**2. Quale moneta ha l'entropia più alta?**

- **A.** Quella onesta, 50 e 50
- **B.** Quella truccata, 90 e 10
- **C.** Quella che fa sempre testa

<details>
<summary>Risposta</summary>

**A.** L'entropia misura quanto è difficile prevedere il risultato. Con la moneta onesta non c'è nessun modo di indovinare meglio che a caso.

</details>

**3. La cross-entropy tra la realtà e le previsioni di un modello non può mai essere…**

- **A.** più alta dell'entropia della realtà
- **B.** più bassa dell'entropia della realtà
- **C.** uguale all'entropia della realtà

<details>
<summary>Risposta</summary>

**B.** L'entropia è il minimo possibile, raggiunto solo da un modello perfetto. Quello che si paga in più è la divergenza KL.

</details>

**4. Hai 10 classi e un modello appena creato, con pesi casuali. Che loss ti aspetti all'inizio del training?**

- **A.** 0
- **B.** Circa 2,3
- **C.** Circa 10

<details>
<summary>Risposta</summary>

**B.** Se il modello non sa niente, dà circa 1/10 a ogni classe, e −ln(1/10) ≈ 2,30. Se parte molto più in alto, c'è un errore.

</details>

**5. Un modello linguistico ha perplexity 20. Che cosa significa?**

- **A.** Che sbaglia 20 parole su 100
- **B.** Che conosce 20 parole
- **C.** Che in media è incerto come se dovesse scegliere tra 20 parole ugualmente probabili

<details>
<summary>Risposta</summary>

**C.** La perplexity è l'esponenziale della cross-entropy. Più è bassa, meglio il modello prevede il testo.

</details>

## Per approfondire

- [Christopher Olah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)
- [3Blue1Brown: Solving Wordle using information theory](https://www.3blue1brown.com/lessons/wordle)
- [MacKay: Information Theory, Inference, and Learning Algorithms (free book)](https://www.inference.org.uk/itila/book.html)

---

[← 10. Statistica: capire se un risultato è vero o è un caso](../10-statistics-for-ml/README.it.md) &nbsp;·&nbsp; [12. Backpropagation e autograd da zero →](../12-gradients-autodiff/README.it.md)
