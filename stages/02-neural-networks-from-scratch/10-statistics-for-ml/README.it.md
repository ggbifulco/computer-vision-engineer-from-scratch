[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Statistica: capire se un risultato è vero o è un caso

Media e mediana, variabilità, correlazione, intervalli di confidenza. E la domanda che ti farai sempre: il nuovo modello è davvero migliore, o ha avuto fortuna?

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/10-statistics-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/statistics-for-ml)

## A cosa serve

Hai cambiato il prompt del tuo chatbot. Prima rispondeva bene a 239 domande di prova su 300, adesso a 245. Il 79,7% contro l'81,7%: due punti in più. **Lo pubblichi?**

Dipende. Se rifacessi il test con altre 300 domande, il risultato potrebbe ribaltarsi. Magari il nuovo prompt è davvero migliore. Magari è identico, e ha solo incontrato domande un po' più adatte a lui. Il numero, da solo, non lo dice.

Chi costruisce sistemi di intelligenza artificiale si trova davanti a questa domanda ogni settimana: un modello nuovo, un prompt diverso, una versione più economica. Sbagliare in un senso significa buttare via un miglioramento vero. Sbagliare nell'altro significa inseguire il rumore, e dopo sei mesi di "miglioramenti" ritrovarsi al punto di partenza.

La **statistica** è l'insieme degli strumenti per ragionare in questi casi: descrivere tanti numeri con pochi, e capire **quanto ci si può fidare** di quello che si è misurato. In questa lezione imparerai:

- a riassumere dei dati senza farti ingannare dalla media;
- a misurare quanto sono sparpagliati;
- a capire se due cose sono legate, e che cosa *non* puoi concludere quando lo sono;
- a calcolare un **intervallo di confidenza**, cioè a dire "tra 80 e 90" invece di "85";
- a confrontare due modelli in modo onesto.

Alla fine tornerai sui due prompt e saprai che cosa rispondere. Ti serve la lezione sulla probabilità, in particolare la media, la deviazione standard e la curva a campana.

## Come funziona

### Media e mediana

Sette persone lavorano in una piccola azienda. Sei guadagnano tra 1.400 e 1.800 euro al mese, il titolare 9.000. Lo stipendio **medio** è 2.643 euro:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i = \frac{1400 + 1500 + \dots + 9000}{7} \approx 2643
$$

$\bar{x}$ si legge "x segnato" ed è il simbolo della media calcolata sui dati. Il conto è giusto, ma il numero è fuorviante: nessuno in quell'azienda guadagna qualcosa di simile.

La **mediana** funziona in un altro modo. Metti i valori in ordine e prendi quello che sta nel mezzo: metà sono più piccoli, metà più grandi. Qui è 1.600 euro, uno stipendio che esiste davvero.

![Gli stipendi con la media e la mediana](figures/mean-median.it.svg)

*Un solo stipendio molto alto trascina la media a destra. La mediana non se ne accorge.*

Un valore molto lontano da tutti gli altri si chiama **outlier**. La media ne risente, la mediana no. Come regola pratica, calcola sempre tutte e due: se sono vicine i dati sono abbastanza simmetrici, se sono lontane vai a guardare perché.

La mediana è un caso particolare di **percentile**. Il 95° percentile è il valore sotto cui si trova il 95% dei dati. Si usa molto per i tempi di risposta: "il 95° percentile è 3 secondi" vuol dire che 95 richieste su 100 finiscono entro 3 secondi. La media, qui, nasconderebbe proprio gli utenti che aspettano di più.

### Quanto sono sparpagliati i dati

Due corrieri consegnano in media in 25 minuti. Il primo ci mette sempre tra 24 e 26, il secondo a volte 10 e a volte 45. Se aspetti a casa, la differenza la senti eccome.

![Due corrieri con la stessa media](figures/spread.it.svg)

*Stessa media (la linea arancione), variabilità molto diversa (la fascia, larga una deviazione standard per lato).*

La misura è la **deviazione standard**, che hai incontrato nella lezione sulla probabilità. Quando la calcoli su dei dati, la formula è questa:

$$
s = \sqrt{\frac{1}{n - 1}\sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

Perché si divide per $n - 1$ e non per $n$? Perché la media $\bar{x}$ è calcolata sugli stessi dati, quindi è sempre un po' più vicina a loro di quanto lo sia la vera media di tutte le consegne possibili. Le distanze risultano leggermente troppo piccole, e dividere per un numero più piccolo compensa. Con molti dati la differenza è trascurabile.

Una volta che hai media e deviazione standard puoi **standardizzare**, cioè esprimere ogni valore come "quante deviazioni standard sopra o sotto la media":

$$
z = \frac{x - \bar{x}}{s}
$$

Così diventano confrontabili grandezze diverse, come l'età in anni e il reddito in euro. È la soluzione a un problema che avevi incontrato nella prima lezione, quando una colonna con numeri grandi dominava il calcolo delle distanze.

### Due grandezze insieme: la correlazione

Chi studia di più prende voti più alti? Per rispondere si disegna un punto per ogni studente, con le ore in orizzontale e il voto in verticale. Se i punti si dispongono lungo una linea che sale, c'è un legame. Il **coefficiente di correlazione** $r$ lo riassume con un numero tra −1 e 1:

$$
r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2}\ \sqrt{\sum_i (y_i - \bar{y})^2}}
$$

Sembra complicata, ma la conosci già: togli la media ai due vettori, fai il prodotto scalare e dividi per le due norme. È la **cosine similarity** della prima lezione, applicata a dati a cui è stata tolta la media.

- $r$ vicino a 1: quando una sale, sale anche l'altra;
- $r$ vicino a −1: quando una sale, l'altra scende;
- $r$ vicino a 0: nessun legame *a forma di retta*.

![Tre coppie di grandezze con la loro correlazione](figures/correlation.it.svg)

*A sinistra un legame forte. Al centro nessun legame. A destra un legame perfetto, che la correlazione non vede.*

Il terzo grafico è un avvertimento. $x^2$ dipende completamente da $x$, eppure $r = 0$, perché la discesa a sinistra e la salita a destra si annullano. Prima di fidarti di un numero, guarda i punti.

C'è poi la trappola più famosa. **Correlazione non vuol dire causa.** D'estate aumentano sia i gelati venduti sia gli annegamenti. I gelati non fanno annegare nessuno: è il caldo che fa crescere entrambi. Una correlazione può nascere da una terza causa nascosta, o dal semplice caso. Per dimostrare che A causa B bisogna intervenire: cambiare A di proposito, a caso, su metà dei casi, e vedere che cosa succede a B. È quello che fa un A/B test.

### Il campione e tutto il resto

Le tue 300 domande di prova non sono tutte le domande che gli utenti faranno. Sono un **campione**, un piccolo gruppo estratto da una **popolazione** molto più grande che non puoi vedere per intero. A te interessa l'accuracy vera, quella sulla popolazione. Puoi misurare solo quella sul campione.

La prima condizione è che il campione sia **rappresentativo**. Se hai scritto tu tutte le domande, somigliano al tuo modo di scrivere e non a quello degli utenti. Nessuna formula può rimediare a un campione sbagliato: diecimila domande scelte male sono peggio di cento scelte bene.

Anche con un campione perfetto, però, resta il caso. Immagina un modello che risponde bene esattamente all'80% delle domande possibili. Se lo provi su 50 domande, a volte ne azzeccherà 43, a volte 36. La misura balla. Quanto?

### L'errore standard

Facciamo un esperimento che nella realtà nessuno può permettersi: ripetiamo il test 10.000 volte, ogni volta con domande diverse, e guardiamo come si distribuiscono i risultati.

![Le misure si concentrano man mano che il test set cresce](figures/sampling.it.svg)

*Lo stesso modello, con accuracy vera 80%, misurato con test set di tre dimensioni diverse.*

Con 50 domande si può ottenere di tutto, da 68% a 90%. Con 1.000 quasi tutte le misure cadono tra 77,5% e 82,5%. E le curve hanno la forma a campana. Non è una coincidenza: quando si fa la media di tanti valori indipendenti, il risultato segue sempre più da vicino una distribuzione normale, anche se i singoli valori non la seguono affatto (qui sono solo "giusto" o "sbagliato"). È il **teorema del limite centrale**, il motivo per cui la campana si trova ovunque.

La deviazione standard di queste misure si chiama **errore standard**, e si calcola senza ripetere niente. Per una media e per una percentuale $p$ vale:

$$
\text{SE} = \frac{s}{\sqrt{n}} \qquad\qquad \text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

Con $p = 0{,}8$ e $n = 200$ si ottiene $\sqrt{0{,}16 / 200} \approx 0{,}028$, cioè 2,8 punti percentuali.

Guarda la radice quadrata, perché contiene una brutta notizia: per **dimezzare** l'incertezza servono **quattro volte** più dati. Per dividerla per dieci ne servono cento volte tanti.

### Gli intervalli di confidenza

Invece di dire "l'accuracy è 85%", conviene dire "è 85%, e il valore vero sta plausibilmente tra 80% e 90%". Per la regola 68-95-99,7, il 95% delle misure cade entro circa due errori standard dal valore vero. Quindi:

$$
\text{intervallo al 95\%} \approx p \pm 1{,}96 \cdot \text{SE}
$$

Che cosa significa "al 95%"? Se ripetessi tutto l'esperimento cento volte, costruendo ogni volta un intervallo, circa 95 conterrebbero il valore vero. È una garanzia sul **metodo**, non su un singolo intervallo: il tuo potrebbe essere uno dei cinque sfortunati.

Tieni a mente questi ordini di grandezza, per un'accuracy intorno all'80%:

| Domande nel test | Intervallo, più o meno |
|--:|--:|
| 50 | ± 11 punti |
| 200 | ± 5,5 punti |
| 1.000 | ± 2,5 punti |
| 5.000 | ± 1,1 punti |

Con 50 domande, chi festeggia un miglioramento di 2 punti sta festeggiando il caso.

### Il bootstrap: un intervallo per qualsiasi cosa

La formula funziona per medie e percentuali. E per la mediana, per il 95° percentile, per una metrica inventata da te? C'è un trucco che funziona quasi sempre, il **bootstrap**.

L'idea è questa. Non puoi estrarre altri campioni dalla popolazione, ma il tuo campione le somiglia. Allora estrai nuovi campioni **dal tuo campione**: 300 domande a caso tra le tue 300, *con ripetizione*. Alcune usciranno due o tre volte, altre mai. Calcoli la metrica, e ripeti 10.000 volte. Alla fine prendi l'intervallo che contiene il 95% centrale dei risultati, dal percentile 2,5 al 97,5.

Sono cinque righe di codice, nessuna formula da ricordare, e funziona per quasi tutte le metriche che userai.

### Confrontare due modelli

Torniamo ai prompt. A è al 79,7%, B all'81,7%. I loro intervalli si sovrappongono parecchio. Verrebbe da dire "non si può sapere", ma c'è un modo migliore di guardare gli stessi dati.

I due modelli hanno risposto **alle stesse domande**. Alcune sono facili per tutti, altre difficili per tutti. Se guardi domanda per domanda chi ha risposto bene, la difficoltà si cancella e resta solo quello che ti interessa: la differenza. Per ogni domanda scrivi +1 se ha ragione solo B, −1 se ha ragione solo A, 0 se il risultato è uguale. Poi calcoli l'intervallo di questa differenza. Si chiama **confronto appaiato**.

![Gli intervalli dei due modelli e quello della loro differenza](figures/comparison.it.svg)

*L'intervallo della differenza è molto più stretto di quelli dei singoli modelli, ma comprende ancora lo zero.*

L'intervallo va da circa −0,3 a +4,3 punti. **Contiene lo zero**: i dati sono compatibili con un miglioramento di 4 punti, ma anche con nessun miglioramento. La risposta onesta è: "B sembra migliore, ma con 300 domande non posso esserne certo. Me ne servono di più".

### Il p-value, spiegato con le etichette scambiate

C'è un secondo modo di farsi la stessa domanda. Supponiamo che i due prompt siano identici, e che la differenza sia puro caso. Allora per ogni domanda potrei scambiare le etichette "A" e "B" con il lancio di una moneta, e non cambierebbe niente di importante. Lo faccio 10.000 volte e guardo quanto spesso ottengo, per caso, una differenza grande almeno come quella osservata.

![Le differenze ottenute scambiando i modelli a caso](figures/chance.it.svg)

*Se i due prompt fossero uguali, una differenza di 2 punti o più in un senso o nell'altro capiterebbe circa 15 volte su 100.*

Quella quota è il **p-value**, qui 0,15. Dice quanto sarebbero comuni dati come i tuoi **se non ci fosse nessuna differenza**. Per convenzione, sotto 0,05 si parla di risultato *statisticamente significativo*. Due errori da evitare:

- il p-value **non** è la probabilità che i due modelli siano uguali;
- "significativo" **non** vuol dire "importante". Con un milione di domande, anche una differenza di 0,1 punti diventa significativa, e magari non interessa a nessuno.

Per questo conviene guardare prima l'intervallo: dice sia se c'è una differenza, sia quanto è grande.

## Scriviamo il codice

### Passo 1: media e mediana

`salaries[:-1]` prende tutti gli elementi tranne l'ultimo, cioè il titolare.

```python
import numpy as np
rng = np.random.default_rng(0)

salaries = np.array([1400, 1500, 1500, 1600, 1700, 1800, 9000])    # euros per month
print("mean", salaries.mean().round(0), "  median", np.median(salaries))
print("without the boss: mean", salaries[:-1].mean().round(0), "  median", np.median(salaries[:-1]))
```
```text
mean 2643.0   median 1600.0
without the boss: mean 1583.0   median 1550.0
```

Togliendo una sola persona la media scende di oltre 1.000 euro. La mediana si sposta di 50.

### Passo 2: variabilità e standardizzazione

`ddof=1` dice a NumPy di dividere per $n - 1$. Senza, divide per $n$. Nella seconda parte togliamo la media ai redditi e dividiamo per la deviazione standard.

```python
steady = np.array([24, 25, 26, 25, 25])                            # delivery times in minutes
erratic = np.array([10, 45, 15, 40, 15])
for name, times in {"steady": steady, "erratic": erratic}.items():
    print(f"{name:8s} mean {times.mean():.0f}, standard deviation {times.std(ddof=1):.1f}")

ages, incomes = np.array([25, 40, 55]), np.array([1500, 2800, 2300])
standardised = (incomes - incomes.mean()) / incomes.std()
print("incomes on a common scale:", standardised.round(2))
```
```text
steady   mean 25, standard deviation 0.7
erratic  mean 25, standard deviation 16.2
incomes on a common scale: [-1.31  1.12  0.19]
```

La media è la stessa, la deviazione standard passa da 0,7 a 16,2 minuti. I redditi standardizzati si leggono così: il primo è 1,31 deviazioni standard sotto la media, il secondo 1,12 sopra.

### Passo 3: la correlazione

Creiamo dati finti, così sappiamo già la verità: il voto dipende dalle ore di studio più un po' di caso, il numero di scarpe non c'entra niente. `np.corrcoef` restituisce una tabella 2×2 con tutte le combinazioni, e quella che interessa è in posizione `[0, 1]`.

```python
hours = rng.uniform(0, 10, 200)
grade = 4 + 0.5 * hours + rng.normal(0, 0.8, 200)
shoes = rng.normal(41, 2, 200)
print("hours and grade:", np.corrcoef(hours, grade)[0, 1].round(2))
print("shoes and grade:", np.corrcoef(shoes, grade)[0, 1].round(2))

x = np.linspace(-3, 3, 200)
print("x and x squared:", abs(np.corrcoef(x, x ** 2)[0, 1].round(2)))
```
```text
hours and grade: 0.87
shoes and grade: 0.03
x and x squared: 0.0
```

Le scarpe danno 0,03, non esattamente zero: con dati veri il caso lascia sempre una piccola traccia.

### Passo 4: quanto balla una misura

`rng.binomial(n, p)` conta quante risposte giuste dà un modello con accuracy $p$ su $n$ domande. Lo ripetiamo 10.000 volte per ogni dimensione del test set. `np.quantile` calcola i percentili.

```python
true_accuracy = 0.80
for n in (50, 200, 1000, 5000):
    measured = rng.binomial(n, true_accuracy, size=10_000) / n     # 10,000 test sets of size n
    low, high = np.quantile(measured, [0.025, 0.975])
    formula = np.sqrt(true_accuracy * (1 - true_accuracy) / n)
    print(f"n = {n:4d}: usually between {low:.3f} and {high:.3f}, "
          f"standard error {measured.std():.4f}, formula {formula:.4f}")
```
```text
n =   50: usually between 0.680 and 0.900, standard error 0.0567, formula 0.0566
n =  200: usually between 0.745 and 0.855, standard error 0.0286, formula 0.0283
n = 1000: usually between 0.775 and 0.824, standard error 0.0126, formula 0.0126
n = 5000: usually between 0.789 and 0.811, standard error 0.0056, formula 0.0057
```

L'errore standard misurato e quello della formula coincidono. Da 50 a 200 domande sono quattro volte tante, e infatti l'errore si dimezza: da 5,7 a 2,9 punti.

### Passo 5: il bootstrap

`rng.integers(0, n, size=(repeats, n))` crea 10.000 righe, e ogni riga contiene $n$ posizioni estratte a caso, con ripetizione. `values[picks]` legge i valori in quelle posizioni tutti insieme, e la media lungo l'asse 1 dà un risultato per ogni ripetizione.

```python
def bootstrap_interval(values, repeats=10_000):
    n = len(values)
    picks = rng.integers(0, n, size=(repeats, n))                  # draw n rows, with repetition
    means = values[picks].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])

correct = rng.random(200) < 0.83                                   # one True or False per question
low, high = bootstrap_interval(correct)
print(f"accuracy {correct.mean():.3f}, 95% interval from {low:.3f} to {high:.3f}")
```
```text
accuracy 0.850, 95% interval from 0.800 to 0.900
```

Il modello simulato ha un'accuracy vera dell'83%. Su queste 200 domande ha ottenuto l'85%, e l'intervallo da 80% a 90% contiene il valore vero. Dire "85%" e basta sarebbe stato un po' troppo ottimista.

### Passo 6: confrontare A e B

Simuliamo due modelli che rispondono alle stesse 300 domande, alcune più difficili di altre. B spesso si comporta come A, e in media è leggermente migliore. Poi calcoliamo l'intervallo della differenza e il p-value scambiando le etichette: moltiplicare per −1 la differenza di una domanda equivale a scambiare A e B su quella domanda.

```python
n = 300
hard = rng.random(n)                                               # how hard each question is
a_right = rng.random(n) < 0.95 - 0.3 * hard                        # model A
b_right = np.where(rng.random(n) < 0.8, a_right, rng.random(n) < 0.98 - 0.15 * hard)   # model B
print(f"A {a_right.mean():.3f}   B {b_right.mean():.3f}")

difference = b_right.astype(float) - a_right                       # +1, 0 or -1 for each question
low, high = bootstrap_interval(difference)
print(f"B - A = {difference.mean():+.3f}, 95% interval from {low:+.3f} to {high:+.3f}")

flips = rng.choice([-1, 1], size=(10_000, n))                      # swap the two models at random
by_chance = (flips * difference).mean(axis=1)
print("p-value:", (np.abs(by_chance) >= abs(difference.mean())).mean())
```
```text
A 0.797   B 0.817
B - A = +0.020, 95% interval from -0.003 to +0.043
p-value: 0.1521
```

Noi sappiamo che B è davvero migliore, perché l'abbiamo costruito così. I dati però non bastano a dimostrarlo: l'intervallo comprende lo zero e il p-value è 0,15. Ecco perché "non significativo" non vuol dire "uguale". Vuol dire **"non lo so ancora"**.

### Passo 7: il migliore tra tanti è anche il più fortunato

Venti modelli che rispondono a caso, con probabilità 50%, su 200 domande sì/no. Prendiamo il migliore, e ripetiamo 2.000 volte.

```python
best = [(rng.random((20, 200)) < 0.5).mean(axis=1).max() for _ in range(2000)]
print(f"20 models that guess at random: the best one scores {np.mean(best):.3f} on average")
```
```text
20 models that guess at random: the best one scores 0.566 on average
```

Il "migliore" sembra avere un'accuracy del 56,6%, ma tira a indovinare come gli altri. Più tentativi fai, più il vincitore è gonfiato.

Per eseguirlo: `python learn.py run 10`.

## In produzione

### Quante domande servono?

Prima di costruire un test, chiediti quale differenza ti interessa vedere. Per confrontare due modelli con accuracy $p$ intorno all'80% su domande diverse, una stima approssimativa è:

$$
n \approx \frac{16\, p\,(1 - p)}{d^2}
$$

dove $d$ è la differenza che vuoi riconoscere. Per 5 punti servono circa 1.000 domande per modello, per 2 punti circa 6.400. Se i due modelli rispondono alle stesse domande, il confronto appaiato ne richiede molte meno.

### Riportare i risultati in modo onesto

Una riga ben fatta contiene quattro cose: la metrica, l'intervallo, il numero di esempi e la differenza rispetto alla versione precedente. Per esempio: *"accuracy 81,7% (intervallo 77–86%, 300 domande), +2,0 punti rispetto alla versione attuale (da −0,3 a +4,3)"*. Chi legge può decidere da solo se fidarsi.

### Separare la scelta dalla misura

Se provi molti prompt, usa due gruppi di domande. Sul primo scegli, sul secondo misuri il vincitore una volta sola. È lo stesso principio della divisione tra validation set e test set, che incontrerai quando addestrerai i primi modelli.

### Anche il modello ha la sua variabilità

Un LLM con temperatura maggiore di zero può rispondere in modo diverso alla stessa domanda. In questo caso le fonti di incertezza sono due: le domande e le estrazioni. Fai rispondere il modello più volte e, nel bootstrap, estrai le *domande*, non le singole risposte: le risposte alla stessa domanda si somigliano, e trattarle come indipendenti rende l'intervallo troppo stretto.

## Errori tipici

**Guardi solo la media.** Una latenza media di 1 secondo può nascondere un utente su venti che ne aspetta 15. Aggiungi sempre la mediana e un percentile alto.

**Confronti due intervalli a occhio.** Se gli intervalli di A e B si sovrappongono, non puoi concludere che siano uguali. Calcola l'intervallo della **differenza**.

**Smetti di raccogliere dati appena il risultato ti piace.** Se controlli il p-value ogni giorno e ti fermi la prima volta che scende sotto 0,05, prima o poi succederà, anche tra due modelli identici. Decidi prima quanti esempi raccogliere.

**Leggi "non significativo" come "non c'è differenza".** Spesso significa solo che i dati sono pochi. L'intervallo lo rende evidente: se va da −10 a +12 punti, non hai imparato quasi niente.

**Scambi una correlazione per una causa.** Gli utenti che usano una certa funzione restano più a lungo, ma forse la usano perché erano già i più interessati. Per saperlo serve un esperimento.

**Conti come indipendenti dati che non lo sono.** Mille frasi prese da tre documenti non valgono mille frasi prese da mille documenti. Nel bootstrap estrai i documenti interi.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Media | La somma dei valori divisa per quanti sono |
| Mediana | Il valore che sta nel mezzo quando li metti in ordine |
| Outlier | Un valore molto lontano da tutti gli altri |
| Percentile | Il valore sotto cui si trova una certa percentuale dei dati |
| Deviazione standard | Di quanto i valori si allontanano in genere dalla media |
| Standardizzare | Esprimere un valore in deviazioni standard dalla media |
| Correlazione | Quanto due grandezze si muovono insieme lungo una retta, da −1 a 1 |
| Campione | I dati che hai a disposizione |
| Popolazione | Tutti i casi possibili, di cui il campione è una piccola parte |
| Errore standard | Di quanto varierebbe una misura ripetendola con altri dati |
| Teorema del limite centrale | La media di tanti valori indipendenti segue una distribuzione normale |
| Intervallo di confidenza | Una fascia di valori plausibili per la quantità vera |
| Bootstrap | Stimare l'incertezza estraendo nuovi campioni dal proprio campione |
| Confronto appaiato | Confrontare due modelli sugli stessi esempi, uno per uno |
| p-value | Quanto sarebbe comune una differenza così grande se fosse solo caso |

## Esercizio: Un confronto onesto tra due modelli

Due modelli hanno risposto alle stesse domande. Per ognuna hai 1 se la risposta è giusta e 0 se è sbagliata. Qui costruisci gli strumenti per dire quale è migliore, e quanto puoi esserne sicuro.

Servono tre funzioni. `bootstrap_interval` calcola un intervallo per qualsiasi metrica: la media, la mediana, un percentile. `paired_p_value` scambia a caso le etichette dei due modelli e conta quante volte la differenza è grande almeno come quella osservata. `questions_needed` dice quante domande servono per ottenere un intervallo abbastanza stretto. I test controllano anche che lo stesso seed dia sempre lo stesso risultato.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 10
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **I tuoi dati.** Prendi venti numeri dalla tua vita, per esempio i minuti di schermo degli ultimi venti giorni. Calcola media, mediana e deviazione standard. Media e mediana sono vicine? *Suggerimento: se non lo sono, cerca un giorno fuori dal comune.*
2. **Quanto ti fidi?** Un modello risponde bene a 45 domande su 50. Calcola l'intervallo al 95% con la formula e con il bootstrap. *Suggerimento: per il bootstrap crea un array con 45 uno e 5 zero.*
3. **Servono più domande.** Ripeti il passo 6 con `n` pari a 1.000 e a 3.000. Da quale dimensione in poi l'intervallo della differenza non comprende più lo zero? *Suggerimento: prova anche con seed diversi, perché la risposta cambia.*
4. **Un intervallo per la mediana.** Modifica `bootstrap_interval` in modo che accetti una funzione qualsiasi, come `np.median`, e usalo sul 95° percentile di una lista di tempi di risposta. *Suggerimento: passa la funzione come parametro e chiamala con `axis=1`.*

**Hai finito quando** sai scrivere una riga che riporta il confronto tra A e B con intervallo e numero di domande, e sai dire quante ne servirebbero per essere sicuri di 2 punti di differenza.

## Mettiti alla prova

**1. In un'azienda il titolare guadagna molto più di tutti. Quale numero descrive meglio lo stipendio tipico?**

- **A.** La media
- **B.** La mediana
- **C.** La somma

<details>
<summary>Risposta</summary>

**B.** La mediana è il valore che sta nel mezzo, quindi un solo stipendio enorme non la sposta. La media invece sale.

</details>

**2. Due variabili hanno correlazione 0. Che cosa puoi concludere?**

- **A.** Che non c'è nessun legame tra loro
- **B.** Che una causa l'altra
- **C.** Solo che non c'è un legame a forma di retta

<details>
<summary>Risposta</summary>

**C.** x e x² hanno correlazione zero su valori simmetrici, eppure la seconda dipende interamente dalla prima. Guarda sempre il grafico.

</details>

**3. Vuoi dimezzare l'incertezza su un'accuracy. Quanti esempi servono?**

- **A.** Il doppio
- **B.** Quattro volte tanti
- **C.** Dieci in più

<details>
<summary>Risposta</summary>

**B.** L'errore standard è diviso per la radice di n: per dividerlo per 2 bisogna moltiplicare n per 4.

</details>

**4. L'intervallo al 95% della differenza tra due modelli va da −0,3 a +4,3 punti. Che cosa dici al tuo capo?**

- **A.** Che i due modelli sono identici
- **B.** Che il nuovo è sicuramente migliore
- **C.** Che il nuovo sembra migliore, ma servono più esempi per esserne certi

<details>
<summary>Risposta</summary>

**C.** Lo zero è dentro l'intervallo, quindi una differenza nulla è ancora compatibile con i dati. Non è una prova che siano uguali.

</details>

**5. Provi 20 prompt sullo stesso test set e scegli il migliore. Perché il suo punteggio è troppo ottimista?**

- **A.** Perché scegliendo il massimo scegli anche il più fortunato
- **B.** Perché 20 prompt sono pochi
- **C.** Perché i prompt consumano token

<details>
<summary>Risposta</summary>

**A.** Una parte del punteggio è fortuna, e scegliere il migliore premia la fortuna. Rimisuralo su esempi che non hai usato per scegliere.

</details>

## Per approfondire

- [Think Stats, Allen Downey (free book)](https://allendowney.github.io/ThinkStats/)
- [StatQuest: Statistics fundamentals](https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9)
- [scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

---

[← 9. Probabilità: ragionare con l'incertezza](../09-probability-for-ml/README.it.md) &nbsp;·&nbsp; [11. Entropia e cross-entropy: misurare la sorpresa →](../11-entropy-cross-entropy/README.it.md)
