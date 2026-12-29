[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Probabilità: ragionare con l'incertezza

Distribuzioni, valore atteso, probabilità condizionata e teorema di Bayes, fino a scrivere un filtro antispam e a capire come un LLM sceglie la parola successiva.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/09-probability-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/probability-for-ml)

## A cosa serve

Fai un test per una malattia che colpisce l'1% delle persone. Il test è buono: riconosce 90 malati su 100, e tra i sani sbaglia solo 9 volte su 100. Il risultato è positivo. **Quanto è probabile che tu sia davvero malato?**

Quasi tutti rispondono "intorno al 90%". La risposta giusta è **meno del 10%**. Non è un trucco: è quello che succede davvero, e tra poco lo vedrai contando le persone una per una.

Il nostro istinto con le probabilità funziona male. I modelli di intelligenza artificiale, però, parlano solo questa lingua:

- un classificatore di immagini non dice "gatto", dice "gatto al 73%";
- un filtro antispam decide in base alla probabilità che un messaggio sia indesiderato;
- un modello linguistico, a ogni passo, calcola quanto è probabile ciascuna delle parole che potrebbero seguire, e ne estrae una.

Se non sai leggere queste percentuali rischi di fidarti troppo di un modello, o di buttare via quello giusto. Inoltre quasi tutte le formule usate per addestrare un modello nascono da una domanda di probabilità: "quali parametri rendono più plausibili i dati che ho visto?".

In questa lezione parti dal lancio di un dado e arrivi a scrivere un piccolo filtro antispam che impara da sei messaggi. Lungo la strada incontrerai le distribuzioni, il valore atteso, la probabilità condizionata e il teorema di Bayes.

Ti servono la lezione sui vettori e quella sui logaritmi: ricordi che il logaritmo trasforma i prodotti in somme? Qui lo userai sul serio.

## Come funziona

### Che cos'è una probabilità

La probabilità è un numero tra 0 e 1 che dice quanto ci aspettiamo che un evento accada. 0 vuol dire "impossibile", 1 "certo", 0,5 "una volta su due". Spesso la scriviamo in percentuale: 0,25 e 25% sono la stessa cosa.

Un modo concreto per capirla è la **frequenza**. Dire che con un dado la probabilità di fare sei è $\frac{1}{6}$ significa che, lanciandolo tantissime volte, uscirà sei circa una volta su sei. "Tantissime" è la parola importante: con dieci lanci può succedere di tutto.

![La quota di sei al crescere del numero di lanci](figures/frequency.it.svg)

*Un dado simulato al computer. All'inizio la quota oscilla parecchio, poi si avvicina a 1/6. L'asse orizzontale è logaritmico.*

Questo comportamento si chiama **legge dei grandi numeri**. Attenzione a che cosa *non* dice. Se escono cinque "testa" di fila, la moneta non deve recuperare con delle "croce": al sesto lancio la probabilità è ancora il 50%. La serie iniziale non viene compensata, viene soltanto diluita da migliaia di lanci successivi.

Due regole valgono sempre:

- se elenchi tutti i risultati possibili, le loro probabilità **sommano a 1**, perché qualcosa deve pur succedere;
- la probabilità che un evento **non** accada è 1 meno quella che accada. Se piove con probabilità 0,3, non piove con probabilità 0,7.

### Le distribuzioni

Una **variabile casuale** è un numero che dipende dal caso, come il risultato di un dado. La sua **distribuzione** è l'elenco dei valori possibili con le rispettive probabilità. Per un dado è semplicissima: sei valori, tutti con $\frac{1}{6}$. Se invece lanci due dadi e li sommi, alcuni totali sono più facili di altri. Il 7 si ottiene in sei modi (1+6, 2+5, 3+4 e viceversa), il 2 in uno solo:

![Distribuzione di un dado e della somma di due dadi](figures/dice.it.svg)

*L'altezza di ogni barra è la probabilità di quel risultato. In ogni grafico le barre sommano a 1.*

L'output della softmax, che hai scritto nella lezione su esponenziali e logaritmi, è una distribuzione: tante classi, ognuna con la propria probabilità, che in tutto fanno 1.

### Valore atteso e varianza

Se lanci un dado molte volte, quanto fa in media? Si moltiplica ogni valore per la sua probabilità e si somma. Il risultato si chiama **valore atteso** e si indica con $E[X]$:

$$
E[X] = \sum_x x \cdot P(x) = 1 \cdot \tfrac{1}{6} + 2 \cdot \tfrac{1}{6} + \dots + 6 \cdot \tfrac{1}{6} = 3{,}5
$$

Hai riconosciuto il prodotto scalare? È proprio quello, tra il vettore dei valori e quello delle probabilità. Nota che 3,5 non è un risultato possibile per un dado: è la media su tanti lanci, non una previsione sul singolo lancio.

Il valore atteso serve a prendere decisioni. Un gratta e vinci costa 5 euro e fa vincere 100 euro con probabilità 0,02. In media incassi $100 \cdot 0{,}02 = 2$ euro: a ogni biglietto perdi 3 euro.

La media però non racconta tutto. Due corrieri che consegnano in media in 25 minuti sono molto diversi, se uno è sempre puntuale e l'altro oscilla tra 10 e 45. Per misurare quanto i valori si allontanano dalla media, che di solito si indica con $\mu$ ("mu"), si usa la **varianza**:

$$
\text{Var}(X) = E\left[(X - \mu)^2\right] \qquad\qquad \sigma = \sqrt{\text{Var}(X)}
$$

Si prende la distanza di ogni valore dalla media, la si eleva al quadrato e si fa la media di questi quadrati. La radice, $\sigma$ ("sigma"), è la **deviazione standard**, ed è più comoda perché ha la stessa unità di misura dei dati: minuti, euro, centimetri. (Sì, è la stessa lettera usata per la sigmoid. Si capisce dal contesto.)

### La distribuzione normale

Molte grandezze si comportano nello stesso modo: tanti valori vicini alla media, pochi lontani, e una caduta simmetrica dai due lati. L'altezza delle persone è un esempio. Questa forma a campana si chiama **distribuzione normale**, o gaussiana, ed è descritta da due soli numeri, la media $\mu$ e la deviazione standard $\sigma$:

$$
p(x) = \frac{1}{\sigma\sqrt{2\pi}}\; e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

Non serve ricordarla. Guarda soltanto com'è fatta: l'esponente contiene la distanza dalla media al quadrato, con il segno meno. Più ci si allontana, più l'esponente è negativo e più $e$ elevato a quel numero si avvicina a zero. Il pezzo davanti serve solo a far sì che il totale faccia 1.

![Una curva a campana con le percentuali](figures/normal.it.svg)

*Altezze con media 170 cm e deviazione standard 8 cm: il 68% delle persone è tra 162 e 178, il 95% tra 154 e 186.*

La regola pratica è **68-95-99,7**: circa il 68% dei valori sta entro una deviazione standard dalla media, il 95% entro due, il 99,7% entro tre. Quando qualcuno dice che un valore è "a cinque sigma", intende che è quasi impossibile che sia successo per caso.

C'è una differenza rispetto al dado. L'altezza può assumere infiniti valori, quindi la probabilità di essere alti *esattamente* 170,000 cm è zero. Per le grandezze continue si chiede sempre la probabilità di un **intervallo**, cioè l'area sotto la curva. L'altezza della curva si chiama **densità**, e può anche superare 1.

La userai per scegliere i pesi iniziali di una rete: si estraggono da una normale con media zero e una deviazione standard piccola.

### Probabilità condizionata: che cosa cambia se so qualcosa in più

La probabilità che oggi piova è, diciamo, il 20%. Se però guardi fuori e vedi nuvole nere, sale al 70%. Il mondo non è cambiato: è cambiato quello che sai. La **probabilità condizionata** si scrive con una barra verticale, che si legge "sapendo che":

$$
P(\text{pioggia} \mid \text{nuvole}) = \frac{P(\text{pioggia e nuvole})}{P(\text{nuvole})}
$$

Restringi l'attenzione ai soli giorni nuvolosi, e tra quelli conti quanti sono piovosi.

Un modello linguistico calcola proprio questo: la probabilità della prossima parola **sapendo** quelle precedenti.

![Le probabilità delle parole che completano una frase](figures/next-word.it.svg)

*P(parola | "il gatto dorme sul"): cambiando la frase, cambia tutta la distribuzione.*

Se sapere una cosa non cambia la probabilità dell'altra, i due eventi sono **indipendenti**. È il caso di due lanci di moneta. Solo per eventi indipendenti si possono moltiplicare direttamente le probabilità: due teste di fila hanno probabilità $0{,}5 \cdot 0{,}5 = 0{,}25$.

Attenzione all'ordine: $P(A \mid B)$ e $P(B \mid A)$ sono cose diverse. La probabilità di avere quattro zampe sapendo di essere un gatto è quasi 1. Quella di essere un gatto sapendo di avere quattro zampe è molto più bassa, perché ci sono anche cani, cavalli e tavoli.

### Il teorema di Bayes, contando le persone

Torniamo al test medico. Conosci la probabilità che il test sia positivo se sei malato: 90%. Ma a te interessa l'inverso: la probabilità di essere malato se il test è positivo. Prima di usare formule, immaginiamo **1.000 persone**:

- l'1% è malato: **10 persone**. Il test ne riconosce il 90%, cioè **9**;
- le altre **990** sono sane. Il test sbaglia sul 9% di loro, cioè su circa **89**.

I positivi in tutto sono $9 + 89 = 98$, e solo 9 sono malati. La risposta è $\frac{9}{98} \approx 9\%$.

![Mille persone, colorate in base alla malattia e al test](figures/bayes.it.svg)

*Se risulti positivo sei uno dei punti colorati. Quasi tutti sono arancioni: sani.*

Il punto è che i sani sono tantissimi. Anche una piccola percentuale di errori su un gruppo enorme produce più positivi di quasi tutti i malati messi insieme.

Il **teorema di Bayes** è lo stesso ragionamento scritto con i simboli:

$$
P(\text{malato} \mid \text{positivo}) = \frac{P(\text{positivo} \mid \text{malato}) \cdot P(\text{malato})}{P(\text{positivo})} = \frac{0{,}90 \cdot 0{,}01}{0{,}90 \cdot 0{,}01 + 0{,}09 \cdot 0{,}99} \approx 0{,}092
$$

Ogni pezzo ha un nome:

- $P(\text{malato}) = 0{,}01$ è la **prior**: quello che pensavi prima di vedere il risultato;
- $P(\text{positivo} \mid \text{malato}) = 0{,}90$ è la **likelihood**, in italiano *verosimiglianza*: quanto il risultato è compatibile con la malattia;
- $P(\text{malato} \mid \text{positivo}) = 0{,}092$ è la **posterior**: quello che pensi dopo.

La posterior di oggi diventa la prior di domani. Se ripeti il test con un metodo indipendente e risulta di nuovo positivo, riparti dal 9,2% e arrivi al 50%. Bayes è la regola per **aggiornare un'opinione quando arriva una nuova informazione**, e spiega perché un'affermazione straordinaria richiede prove straordinarie: se la prior è minuscola, una sola prova non basta.

### Maximum likelihood: scegliere la spiegazione più plausibile

Trovi una moneta e la lanci dieci volte: esce 7 volte testa e 3 volte croce. Qual è la sua probabilità $p$ di fare testa? Non puoi saperlo con certezza, ma puoi chiederti, per ogni valore possibile, quanto sarebbe probabile ottenere proprio quei lanci:

$$
L(p) = p^7 \cdot (1 - p)^3
$$

Questa funzione è la likelihood di $p$. Con $p = 0{,}5$ fa circa 0,00098, con $p = 0{,}9$ fa 0,00048, con $p = 0{,}7$ fa 0,0022, il valore più alto di tutti.

![La likelihood di p dopo sette teste e tre croci](figures/likelihood.it.svg)

*Il valore più plausibile è 0,7, ma anche 0,6 e 0,8 lo sono quasi altrettanto: dieci lanci sono pochi.*

Scegliere il valore che rende la likelihood più alta si chiama **maximum likelihood**. È la domanda che ti eri fatto all'inizio: quali parametri rendono più plausibili i dati che ho visto? Una rete neurale fa la stessa cosa, con miliardi di parametri al posto di uno solo. Tra due lezioni vedrai che minimizzare la cross-entropy, la loss più usata, è esattamente questo.

In pratica si massimizza il **logaritmo** della likelihood, per i motivi che conosci: i prodotti diventano somme e non c'è underflow. Il punto di massimo resta lo stesso.

$$
\log L(p) = 7 \log(p) + 3 \log(1 - p)
$$

### Naive Bayes: un filtro antispam con conteggi e logaritmi

Mettiamo insieme tutto. Vuoi sapere se un messaggio è spam in base alle parole che contiene. Bayes dice:

$$
P(\text{spam} \mid \text{parole}) \propto P(\text{spam}) \cdot P(\text{parole} \mid \text{spam})
$$

Il simbolo $\propto$ si legge "è proporzionale a": tralasciamo il denominatore, che è uguale per "spam" e per "normale", e alla fine dividiamo per il totale.

Il pezzo difficile è $P(\text{parole} \mid \text{spam})$: non vedrai mai due volte lo stesso messaggio, quindi non puoi contare quanto è frequente. Si fa allora un'ipotesi semplificatrice: le parole sono indipendenti tra loro. Così basta moltiplicare la probabilità di ogni parola:

$$
P(\text{parole} \mid \text{spam}) \approx \prod_i P(\text{parola}_i \mid \text{spam})
$$

Il simbolo $\prod$, una P greca, è come $\sum$, ma con le moltiplicazioni. L'ipotesi è falsa ("New" e "York" non sono certo indipendenti), e per questo il metodo si chiama *naive*, ingenuo. Eppure funziona sorprendentemente bene, perché per decidere non serve la probabilità esatta: basta che la categoria giusta abbia il valore più alto.

La probabilità di una parola si stima contando. C'è una trappola: se la parola "pranzo" non compare in nessuno spam, la sua probabilità è zero, e uno zero annulla l'intero prodotto. Il rimedio è fingere di aver visto ogni parola del vocabolario una volta in più. Si chiama **Laplace smoothing**:

$$
P(\text{parola} \mid \text{spam}) = \frac{\text{volte in cui compare nello spam} + 1}{\text{parole totali nello spam} + \text{parole nel vocabolario}}
$$

Infine, come al solito, si sommano i logaritmi invece di moltiplicare le probabilità.

## Scriviamo il codice

### Passo 1: lanciare un dado centomila volte

`rng.integers(1, 7)` estrae numeri interi da 1 a 6 (l'estremo destro è escluso). `rolls[:n] == 6` produce una lista di vero e falso, e la sua media è la quota di "vero", perché vero vale 1 e falso 0. È un trucco che userai spessissimo.

```python
import numpy as np
rng = np.random.default_rng(0)

rolls = rng.integers(1, 7, size=100_000)          # a die: whole numbers from 1 to 6
for n in (10, 100, 1000, 100_000):
    print(f"after {n:>7,} rolls: share of sixes {(rolls[:n] == 6).mean():.3f}")

values, p = np.arange(1, 7), np.full(6, 1 / 6)
mean = (values * p).sum()
variance = ((values - mean) ** 2 * p).sum()
print(f"formula:  mean {mean:.2f}, standard deviation {variance ** 0.5:.2f}")
print(f"measured: mean {rolls.mean():.2f}, standard deviation {rolls.std():.2f}")
```
```text
after      10 rolls: share of sixes 0.100
after     100 rolls: share of sixes 0.160
after   1,000 rolls: share of sixes 0.174
after 100,000 rolls: share of sixes 0.165
formula:  mean 3.50, standard deviation 1.71
measured: mean 3.50, standard deviation 1.71
```

Dopo 10 lanci la quota di sei è il 10%, dopo 100.000 è 16,5%, molto vicina a $\frac{1}{6} \approx 16{,}7\%$. Media e deviazione standard misurate coincidono con quelle calcolate dalla formula.

### Passo 2: il test medico, con la formula e con la simulazione

La funzione `bayes` applica la formula. Poi la controlliamo con un milione di persone simulate: a ognuna assegniamo a caso la malattia e il risultato del test. `np.where(ill, a, b)` prende il valore da `a` per i malati e da `b` per i sani.

```python
def bayes(prior, sensitivity, false_alarm):
    positive = sensitivity * prior + false_alarm * (1 - prior)   # every way to test positive
    return sensitivity * prior / positive

print(f"formula: {bayes(0.01, 0.90, 0.09):.3f}")

people = 1_000_000
ill = rng.random(people) < 0.01
positive = np.where(ill, rng.random(people) < 0.90, rng.random(people) < 0.09)
print(f"simulation: {ill[positive].mean():.3f}")

second = bayes(bayes(0.01, 0.90, 0.09), 0.90, 0.09)                # a second positive test
print(f"after a second positive test: {second:.3f}")
```
```text
formula: 0.092
simulation: 0.092
after a second positive test: 0.503
```

Formula e simulazione danno lo stesso 9,2%. Un secondo test positivo porta la probabilità a circa il 50%. Questo vale solo se gli errori dei due test sono indipendenti: ripetere lo stesso test, con lo stesso difetto, non aggiunge quasi niente.

Quando una formula di probabilità non ti convince, simula. Bastano poche righe, e il computer non ha pregiudizi.

### Passo 3: la regola 68-95-99,7

`rng.normal` estrae numeri da una distribuzione normale. `np.abs` è il valore assoluto, cioè la distanza dalla media senza il segno.

```python
heights = rng.normal(loc=170, scale=8, size=100_000)   # mean 170 cm, standard deviation 8
for k in (1, 2, 3):
    inside = np.abs(heights - 170) < k * 8
    print(f"within {k} standard deviations: {inside.mean():.1%}")
```
```text
within 1 standard deviations: 68.2%
within 2 standard deviations: 95.4%
within 3 standard deviations: 99.7%
```

### Passo 4: trovare la moneta più plausibile

Proviamo 99 valori di $p$, da 0,01 a 0,99, e per ognuno calcoliamo la log-likelihood. `flips.sum()` conta le teste, `(1 - flips).sum()` le croci.

```python
flips = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0, 1])                   # 7 heads, 3 tails
guesses = np.linspace(0.01, 0.99, 99)

log_likelihood = flips.sum() * np.log(guesses) + (1 - flips).sum() * np.log(1 - guesses)
print("most plausible p:", guesses[log_likelihood.argmax()].round(2))
for p in (0.5, 0.7, 0.9):
    print(f"p = {p}: these ten flips have probability {p ** 7 * (1 - p) ** 3:.6f}")
```
```text
most plausible p: 0.7
p = 0.5: these ten flips have probability 0.000977
p = 0.7: these ten flips have probability 0.002224
p = 0.9: these ten flips have probability 0.000478
```

Vince 0,7, la quota di teste osservata. Le probabilità della seconda parte sono piccolissime anche per il valore migliore, ed è normale: ogni sequenza precisa di dieci lanci è rara. Conta solo il confronto.

### Passo 5: il filtro antispam

Sei messaggi, tre spam e tre normali. `Counter` conta quante volte compare ogni parola. `word_probabilities` applica la formula con lo smoothing. Per classificare un testo si sommano i logaritmi per le due categorie. Alla fine serve passare da due somme di logaritmi a una probabilità: si può fare con la sigmoid della differenza, che è quello che fa l'ultima riga della funzione.

```python
from collections import Counter

spam = ["win a free prize", "free prize now", "win money now"]
normal = ["meeting now", "lunch at noon", "free for lunch"]
vocabulary = {w for text in spam + normal for w in text.split()}

def word_probabilities(texts):
    counts = Counter(w for text in texts for w in text.split())
    total = sum(counts.values()) + len(vocabulary)   # +1 for each word of the vocabulary
    return {w: (counts[w] + 1) / total for w in vocabulary}

p_spam, p_normal = word_probabilities(spam), word_probabilities(normal)
print("P(free | spam)   =", round(p_spam["free"], 3))
print("P(free | normal) =", round(p_normal["free"], 3))

def spam_probability(text):
    known = [w for w in text.split() if w in vocabulary]
    s = np.log(0.5) + sum(np.log(p_spam[w]) for w in known)        # log(prior) + sum of logs
    n = np.log(0.5) + sum(np.log(p_normal[w]) for w in known)
    return 1 / (1 + np.exp(n - s))

for text in ("free money", "lunch meeting", "free lunch"):
    print(f"{text:14s} spam with probability {spam_probability(text):.2f}")
```
```text
P(free | spam)   = 0.143
P(free | normal) = 0.105
free money     spam with probability 0.71
lunch meeting  spam with probability 0.12
free lunch     spam with probability 0.29
```

"free money" è probabilmente spam (71%), "lunch meeting" no (12%). Il terzo caso è il più interessante: "free" compare più spesso nello spam, ma "lunch" pesa di più dalla parte opposta, e il totale dà 29%. Il filtro mette insieme più indizi, ed è proprio quello che non sa fare chi cerca una lista di parole proibite.

### Passo 6: scegliere la parola successiva

Un modello ha calcolato le probabilità di quattro parole. Ha due possibilità: prendere sempre la più probabile, o **estrarne** una a caso rispettando le probabilità.

```python
words = ["floor", "sofa", "roof", "moon"]                          # "the cat sleeps on the ..."
p = np.array([0.35, 0.45, 0.15, 0.05])

drawn = rng.choice(words, size=10_000, p=p)
print("always the most likely:", words[p.argmax()])
print("first ten draws:", " ".join(drawn[:10]))
print({w: round(float((drawn == w).mean()), 3) for w in words})
```
```text
always the most likely: sofa
first ten draws: floor floor floor floor sofa sofa sofa floor sofa floor
{'floor': 0.351, 'sofa': 0.454, 'roof': 0.146, 'moon': 0.049}
```

Estraendo 10.000 volte, ogni parola esce con la frequenza che le spetta. Ecco perché, se fai due volte la stessa domanda a un chatbot, spesso ricevi due risposte diverse: a ogni parola c'è un'estrazione.

Per eseguirlo: `python learn.py run 9`.

## In produzione

### La frequenza di base decide tutto

Stai costruendo un modello che segnala le transazioni fraudolente, una ogni 1.000. Il modello ne riconosce il 95% e sbaglia solo sull'1% di quelle regolari. Con 100.000 transazioni al giorno ottieni 95 frodi vere e 999 falsi allarmi: solo una segnalazione su undici o dodici è giusta. Prima di mettere online un modello fai sempre questo conto, con la frequenza **reale** dell'evento. In un dataset di prova bilanciato, metà e metà, lo stesso modello sembra quasi perfetto.

### Le probabilità di una rete non sono sempre affidabili

Se un modello dice "90%" su mille casi, ha ragione circa 900 volte? Dovrebbe, e in quel caso si dice che è **calibrato**. Molte reti neurali però sono troppo sicure di sé, e un LLM che risponde "sono sicuro al 95%" sta scrivendo una frase plausibile, non riportando un calcolo. Se usi una probabilità per decidere, per esempio se far controllare una risposta da una persona, verifica prima la calibrazione sui tuoi dati.

### Il seme casuale

`np.random.default_rng(0)` fissa il punto di partenza del generatore di numeri casuali, il **seed**: con lo stesso seed ottieni gli stessi numeri ogni volta, e un esperimento diventa ripetibile. Attenzione, però: se un risultato è buono con il seed 0 e pessimo con il seed 1, non è un buon risultato. Provane sempre più di uno.

### Naive Bayes serve ancora

È vecchio, ma si addestra in pochi millisecondi, funziona con pochi dati e si può spiegare a chiunque. Prima di pagare un LLM per classificare messaggi, misura quanto va bene lui. In scikit-learn lo trovi in `sklearn.naive_bayes.MultinomialNB`.

## Errori tipici

**Scambi P(A | B) con P(B | A).** "Il 90% dei malati è positivo" non significa "il 90% dei positivi è malato". È l'errore del test medico, e lo fanno anche i professionisti. Quando hai un dubbio, immagina 1.000 persone e conta.

**Ti aspetti che il caso si compensi.** Dopo cinque "rosso" alla roulette, il "nero" non è più probabile. Ogni giro riparte da zero.

**Moltiplichi le probabilità di eventi legati tra loro.** Se due server sono nella stessa sala, la probabilità che si guastino insieme non è il prodotto delle due: se salta la corrente si fermano entrambi. Il prodotto vale solo per eventi indipendenti.

**Lasci una probabilità a zero.** "Non è mai successo nei miei dati" non vuol dire "è impossibile". Una sola parola nuova azzera un intero messaggio. Usa lo smoothing.

**Prendi il valore atteso per il valore più comune.** In media un dado fa 3,5, che non esce mai. E se nove clienti su dieci spendono 10 euro e uno ne spende 1.000, la spesa media è 109 euro: non descrive nessuno.

**Usi troppi pochi dati per stimare una frequenza.** Tre successi su tre tentativi non significano probabilità 100%. Quanto ci si può fidare di una stima è l'argomento della prossima lezione.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Probabilità | Un numero tra 0 e 1 che dice quanto ci si aspetta che un evento accada |
| Distribuzione | L'elenco dei risultati possibili con le loro probabilità, che sommano a 1 |
| Valore atteso | La media su tantissime prove |
| Varianza | La media dei quadrati delle distanze dalla media |
| Deviazione standard | La radice della varianza: di quanto i valori si allontanano in genere dalla media |
| Distribuzione normale | La curva a campana, descritta da media e deviazione standard |
| Probabilità condizionata | La probabilità di un evento sapendo che ne è accaduto un altro |
| Eventi indipendenti | Eventi in cui sapere qualcosa dell'uno non cambia la probabilità dell'altro |
| Prior | Quello che si pensa prima di vedere i dati |
| Likelihood | Quanto sono probabili i dati osservati, se un'ipotesi è vera |
| Posterior | Quello che si pensa dopo aver visto i dati |
| Maximum likelihood | Scegliere i parametri che rendono più probabili i dati osservati |
| Naive Bayes | Un classificatore che tratta le parole come indipendenti tra loro |
| Smoothing | Aggiungere un piccolo conteggio a tutto, per non avere probabilità zero |
| Seed | Il numero che rende ripetibile una sequenza casuale |

## Esercizio: Un filtro antispam completo

Il filtro della lezione stava in poche righe e aveva sei messaggi. Qui lo trasformi in un classificatore vero, che impara da qualsiasi elenco di testi con le loro etichette e funziona con quante categorie vuoi. Dentro ci sono solo conteggi e logaritmi.

Attento a due trappole viste nella lezione. Una parola mai incontrata in una categoria darebbe probabilità zero e cancellerebbe tutto il resto: serve lo smoothing. E in un messaggio lungo il prodotto di tante probabilità piccole diventa zero per il computer: per questo si sommano i logaritmi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 9
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Due dadi.** Qual è la probabilità di fare almeno un sei lanciando due dadi? Calcolala, poi verificala con una simulazione. *Suggerimento: è più facile calcolare la probabilità di non farne nessuno.*
2. **Il controllo antifrode.** Una frode ogni 500 pagamenti, il modello ne riconosce l'80% e sbaglia sul 2% di quelli regolari. Se un pagamento viene segnalato, quanto è probabile che sia una frode? *Suggerimento: riusa la funzione `bayes`, ma prima prova a contare su 10.000 pagamenti.*
3. **Quanto conviene?** Un'azienda paga 0,02 euro a chiamata per un LLM che risolve il problema nel 90% dei casi. Quando non ci riesce, interviene una persona che costa 3 euro. Qual è il costo medio per richiesta? E con un modello da 0,10 euro che riesce nel 97% dei casi? *Suggerimento: è un valore atteso.*
4. **Le parole che contano.** Usa il codice del passo 5 su almeno venti messaggi scritti da te. Quali sono le cinque parole che spingono di più verso lo spam? *Suggerimento: ordina le parole in base a $\log P(\text{parola} \mid \text{spam}) - \log P(\text{parola} \mid \text{normale})$.*

**Hai finito quando** sai spiegare a un amico, senza formule, perché un test positivo può voler dire "probabilmente sei sano", e il tuo filtro classifica bene almeno 8 messaggi nuovi su 10.

## Mettiti alla prova

**1. Un test riconosce il 99% dei malati e sbaglia sull'1% dei sani. La malattia colpisce 1 persona su 10.000. Risulti positivo: quanto è probabile che tu sia malato?**

- **A.** Circa il 99%
- **B.** Circa il 50%
- **C.** Circa l'1%

<details>
<summary>Risposta</summary>

**C.** Su 10.000 persone c'è un solo malato, ma tra i 9.999 sani il test sbaglia circa 100 volte. I positivi sono circa 101, e uno solo è malato.

</details>

**2. Lanci una moneta onesta e per cinque volte esce testa. Quanto è probabile che esca testa anche la sesta?**

- **A.** Meno del 50%, perché ora tocca a croce
- **B.** Il 50%
- **C.** Più del 50%, perché è una serie fortunata

<details>
<summary>Risposta</summary>

**B.** I lanci sono indipendenti: la moneta non ricorda che cosa è successo prima.

</details>

**3. Che cosa vuol dire scegliere i parametri con la maximum likelihood?**

- **A.** Scegliere i parametri che rendono più probabili i dati osservati
- **B.** Scegliere i parametri più semplici
- **C.** Scegliere i parametri che danno sempre probabilità 1

<details>
<summary>Risposta</summary>

**A.** Con 7 teste su 10 lanci, il valore che rende quei lanci più probabili è p = 0,7.

</details>

**4. In naive Bayes, perché si aggiunge 1 al conteggio di ogni parola?**

- **A.** Per rendere il calcolo più veloce
- **B.** Per far sommare le probabilità a 2
- **C.** Perché una parola mai vista in una categoria, da sola, annullerebbe tutto il prodotto

<details>
<summary>Risposta</summary>

**C.** Una probabilità zero moltiplicata per qualsiasi cosa dà zero. Lo smoothing lascia sempre una piccola possibilità.

</details>

**5. In una distribuzione normale con media 100 e deviazione standard 15, dove si trova circa il 95% dei valori?**

- **A.** Tra 70 e 130
- **B.** Tra 85 e 115
- **C.** Tra 95 e 105

<details>
<summary>Risposta</summary>

**A.** Il 95% circa sta entro due deviazioni standard dalla media: 100 ± 30.

</details>

## Per approfondire

- [Seeing Theory (interactive)](https://seeing-theory.brown.edu/)
- [3Blue1Brown: Bayes theorem](https://www.3blue1brown.com/lessons/bayes-theorem)
- [Introduction to Probability, Blitzstein and Hwang (free online)](https://projects.iq.harvard.edu/stat110/home)

---

[← 8. Derivate, gradienti e chain rule](../08-derivatives-chain-rule/README.it.md) &nbsp;·&nbsp; [10. Statistica: capire se un risultato è vero o è un caso →](../10-statistics-for-ml/README.it.md)
