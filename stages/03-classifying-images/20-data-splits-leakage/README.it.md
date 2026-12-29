[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Dividere i dati ed evitare il leakage

Un modello può prendere 100% nei tuoi test e fallire il primo giorno di lavoro. Impari a dividere i dati in modo onesto e a scovare le informazioni che non dovevano esserci.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/20-data-splits-leakage/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/data-splits-leakage)

## A cosa serve

Uno studente prende 30 a un esame. Bravissimo. Poi scopri che aveva visto le domande il giorno prima. Quel 30 non dice più niente su quanto sa.

Con i modelli succede di continuo, e quasi mai per cattiva fede. Provi il modello, ottieni un risultato splendido, lo presenti, lo metti in produzione. Dopo due settimane qualcuno ti chiama: sbaglia una volta su due. Che cosa è successo? Nell'esame c'erano informazioni che nel lavoro vero non ci sono. Si chiama **data leakage**, letteralmente "fuga di dati".

È l'errore più costoso di questo mestiere, perché ha l'aspetto di un successo. Un modello pessimo lo scopri subito, un modello "perfetto" lo scopri tardi.

In questa lezione useremo un trucco: dati in cui **non c'è niente da imparare**, perché la risposta è una moneta lanciata in aria. Nessun modello onesto può superare il 50%. Ogni volta che vedrai un numero più alto saprai che il metodo sta barando. Imparerai:

- a che cosa servono training, validation e test;
- a scegliere come dividere: per persona, nel tempo, in proporzione;
- a usare la **cross-validation**, quando i dati sono pochi;
- a riconoscere i modi più comuni in cui l'informazione passa da una parte all'altra.

## Come funziona

### Perché serve un esame

Un modello può imparare in due modi: capendo la regola oppure imparando a memoria gli esempi. Sugli esempi già visti i due modi danno lo stesso risultato, cioè ottimo. La differenza si vede solo su esempi **nuovi**.

Per questo si mette da parte una fetta di dati che il modello non vede durante l'addestramento. Quel punteggio stima quanto andrà bene domani, sui casi veri.

### Tre gruppi, non due

Se provi dieci modelli e tieni quello che va meglio sull'esame, stai usando l'esame per **scegliere**. Serve quindi un terzo gruppo:

![I tre gruppi di dati e il loro compito](figures/three-sets.it.svg)

*Le proporzioni sono indicative: con milioni di esempi bastano pochi punti percentuali per validation e test.*

- **Training set**: gli esempi da cui il modello impara.
- **Validation set**: gli esempi su cui confronti le alternative: quale modello, quali feature, quale soglia.
- **Test set**: l'esame finale. Lo usi una volta sola, quando hai già deciso tutto.

Perché tanta severità sull'"una volta sola"? Perché scegliere il migliore premia anche la fortuna. Immagina 500 persone che tirano una moneta per rispondere a 200 domande. In media ne indovinano metà, ma la più fortunata arriva intorno al 60%. Non sa niente: è solo la migliore di tante.

![Il miglior punteggio cresce con il numero di tentativi](figures/luck.it.svg)

*Tutti questi modelli rispondono a caso. Più ne provi, più il migliore sembra bravo.*

C'è anche una formula utile per capire quanto può oscillare un punteggio. Se l'accuracy vera è $p$ e il test ha $n$ esempi, l'oscillazione tipica è:

$$
\text{errore standard} = \sqrt{\frac{p\,(1-p)}{n}}
$$

Con $p = 0{,}5$ e $n = 200$ viene $\sqrt{0{,}25/200} \approx 0{,}035$, cioè 3,5 punti. Un modello all'85% e uno all'87% su 200 esempi, quindi, possono essere bravi uguale.

### La domanda da cui partire

Come si dividono i dati? Non c'è una risposta unica, ma c'è una domanda che funziona sempre: **che cosa sarà nuovo quando il modello lavorerà davvero?** L'esame deve essere nuovo nello stesso modo.

| Che cosa sarà nuovo | Come dividi |
|---|---|
| Solo l'esempio, simile agli altri | A caso |
| La persona, il negozio, la macchina | Per **gruppo**: ogni gruppo sta tutto da una parte |
| Il momento | Per **tempo**: prima il training, dopo il test |
| Una classe è rara | A caso, ma in modo **stratificato**: ogni parte ha la stessa percentuale di casi rari |

### Dividere per gruppo

Hai 600 radiografie di 60 pazienti, dieci a testa. Se le mescoli a caso, quasi tutti i pazienti finiscono da entrambe le parti. Il modello può imparare che *quella* cassa toracica appartiene a una persona malata, senza capire niente della malattia.

![Divisione per esame e per paziente](figures/patients.it.svg)

*Ogni riga è un paziente, ogni quadrato un esame. A destra i pazienti P3 e P7 sono del tutto sconosciuti al modello.*

### Dividere nel tempo

Con dati che cambiano giorno dopo giorno c'è un problema simile. Se il test è fatto di giorni pescati a caso, ognuno ha accanto il giorno prima e quello dopo, già visti. Basta copiare il vicino. Ma quando il modello lavorerà, il "giorno dopo" non esisterà ancora.

![Giorni a caso e ultimi giorni](figures/time.it.svg)

*In alto i giorni di test sono circondati da giorni noti. In basso il modello deve davvero guardare avanti.*

### La cross-validation: quando i dati sono pochi

Con 300 esempi, metterne da parte 60 crea due problemi: impari da meno dati e misuri su pochissimi. La **cross-validation** risolve entrambi. Dividi i dati in 5 parti (in inglese *fold*). A turno, ogni parte fa da esame e le altre quattro da training. Alla fine fai la media:

$$
\text{punteggio} = \frac{1}{k}\sum_{i=1}^{k} s_i
$$

dove $k$ è il numero di parti e $s_i$ il punteggio del giro $i$.

![I cinque giri della cross-validation](figures/folds.it.svg)

*Alla fine ogni esempio è stato usato una volta come esame e quattro volte per imparare.*

La cross-validation prende il posto della validation, non del test: anche qui scegli il migliore, quindi anche qui la fortuna conta.

### I tre leakage più comuni

**1. La preparazione dei dati ha visto l'esame.** Calcoli la media di una colonna, scegli le feature migliori o riempi i valori mancanti usando *tutti* i dati, e solo dopo dividi. Quei calcoli contengono già informazioni sul test. La regola: prima dividi, poi impari qualsiasi cosa, comprese medie e scelte.

**2. Duplicati.** La stessa foto ritagliata, lo stesso annuncio ripubblicato, lo stesso cliente con due codici. Se una copia sta nel training e una nel test, l'esame contiene una domanda già vista.

**3. Informazioni dal futuro.** È il più insidioso. Una colonna esiste nella tabella di oggi, ma nel momento in cui avresti dovuto fare la previsione era vuota.

![Le informazioni valide e quelle che arrivano dopo](figures/timeline.it.svg)

*Per prevedere chi se ne andrà puoi usare i reclami. Il modulo di chiusura no: chi l'ha compilato se n'è già andato.*

## Scriviamo il codice

### Passo 1: imparare a memoria

Il nostro modello è il più semplice possibile: per ogni esempio nuovo cerca il più simile tra quelli noti e ne copia la risposta. Si chiama **nearest neighbour**, "il vicino più prossimo". La riga con `[:, None]` confronta ogni esempio con tutti gli altri in un colpo solo, grazie al broadcasting.

Le risposte in `y` sono lanci di moneta: non c'è nulla da capire.

```python
import numpy as np
rng = np.random.default_rng(0)

def nearest(Xtr, ytr, X):                                  # copy the most similar example
    d = ((X[:, None] - Xtr[None]) ** 2).sum(-1)
    return ytr[d.argmin(1)]

X = rng.normal(size=(400, 10))
y = rng.integers(0, 2, 400)                                # a coin flip: there is nothing to learn
tr, te = slice(0, 300), slice(300, 400)
print(f"right answers on known data {(nearest(X[tr], y[tr], X[tr]) == y[tr]).mean():.0%}")
print(f"right answers on new data   {(nearest(X[tr], y[tr], X[te]) == y[te]).mean():.0%}")
```
```text
right answers on known data 100%
right answers on new data   47%
```

Sui dati noti è perfetto: il più simile a un esempio è l'esempio stesso. Sui dati nuovi vale quanto una moneta. Se avessi guardato solo la prima riga avresti pensato a un capolavoro.

### Passo 2: il più fortunato di 500

Adesso i "modelli" sono 500 e rispondono tutti a caso. Teniamo il migliore sulla validation e lo rimettiamo alla prova sul test, dove naturalmente risponde di nuovo a caso.

```python
validation, test = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
guesses = rng.integers(0, 2, (500, 200))                   # 500 "models" that answer at random
on_validation = (guesses == validation).mean(1)
winner = on_validation.argmax()
print(f"the best of 500 on validation: {on_validation[winner]:.1%}")
print(f"the same model on the test:    {(rng.integers(0, 2, 200) == test).mean():.1%}")
```
```text
the best of 500 on validation: 60.5%
the same model on the test:    46.5%
```

Oltre il 60% sulla validation, sotto il 50% sul test. È il motivo per cui il punteggio del modello scelto va sempre misurato di nuovo, su dati che non hanno partecipato alla scelta.

### Passo 3: riconoscere la persona invece della malattia

Ogni paziente ha un "corpo" fatto di 20 numeri, e ogni esame è quel corpo più un po' di rumore. La malattia è di nuovo una moneta, lanciata una volta per paziente. Ripetiamo la prova 50 volte e facciamo la media.

```python
people = np.repeat(np.arange(60), 10)                      # 60 patients, 10 scans each
body = rng.normal(size=(60, 20))                           # every patient has a recognisable body
scans = body[people] + 0.3 * rng.normal(size=(600, 20))

by_scan, by_patient = [], []
for _ in range(50):
    illness = rng.integers(0, 2, 60)[people]               # again a coin flip, one per patient
    new_scans = rng.random(600) < 0.25
    new_people = np.isin(people, rng.choice(60, 15, replace=False))
    for new, scores in ((new_scans, by_scan), (new_people, by_patient)):
        guess = nearest(scans[~new], illness[~new], scans[new])
        scores.append((guess == illness[new]).mean())
print(f"split by scan:    {np.mean(by_scan):.0%}")
print(f"split by patient: {np.mean(by_patient):.0%}")
```
```text
split by scan:    100%
split by patient: 51%
```

Con la divisione per esame il modello prende **100%** su un problema impossibile. Trova un'altra radiografia dello stesso paziente e copia la diagnosi. Con la divisione per paziente si torna alla verità: 51%, cioè niente.

Questo errore si trova anche in articoli scientifici pubblicati. Il segnale tipico è una frase come "abbiamo diviso le immagini a caso", quando le persone sono meno delle immagini.

### Passo 4: giorni a caso o giorni futuri

Una domanda che cresce e cala a passi casuali, un po' ogni giorno. Il modello prevede copiando il giorno noto più vicino. L'errore è la distanza media tra previsione e realtà.

```python
days = np.arange(600)
demand = np.cumsum(rng.normal(size=600))                   # it wanders, a little every day

def error(train, test):                                    # predict with the closest known day
    closest = np.abs(days[test][:, None] - days[train][None]).argmin(1)
    return np.abs(demand[test] - demand[train][closest]).mean()

shuffled = rng.permutation(600)
print(f"random days:         average error {error(shuffled[:480], shuffled[480:]):.2f}")
print(f"the last 120 days:   average error {error(days[:480], days[480:]):.2f}")
```
```text
random days:         average error 0.76
the last 120 days:   average error 8.91
```

Lo stesso modello, gli stessi dati: con la divisione sbagliata l'errore sembra **quasi 12 volte** più piccolo. Se il tuo compito è prevedere il futuro, solo la seconda riga è la verità.

### Passo 5: scegliere le colonne guardando le risposte

Ottanta esempi e 3.000 colonne di puro rumore. `pick` tiene le 20 colonne che più somigliano alla risposta. Tra 3.000 colonne casuali, qualcuna le somiglia per forza, per caso.

`cross_validate` fa la cross-validation in otto giri. L'unica differenza è **quando** si scelgono le colonne: una volta sola su tutti i dati, oppure in ogni giro, usando solo la parte di training.

```python
def pick(X, y, k=20):                                      # the k columns most linked to the answer
    return np.abs((X - X.mean(0)).T @ (y - y.mean())).argsort()[-k:]

def cross_validate(X, y, choose_inside, folds=8):
    parts, all_data = np.array_split(rng.permutation(len(y)), folds), pick(X, y)
    scores = []
    for part in parts:                                     # each part is the exam once
        rest = np.setdiff1d(np.arange(len(y)), part)
        cols = pick(X[rest], y[rest]) if choose_inside else all_data
        guess = nearest(X[np.ix_(rest, cols)], y[rest], X[np.ix_(part, cols)])
        scores.append((guess == y[part]).mean())
    return np.mean(scores)

for name, inside in {"chosen on all the data": False, "chosen in each round  ": True}.items():
    scores = [cross_validate(rng.normal(size=(80, 3000)), rng.integers(0, 2, 80), inside)
              for _ in range(20)]
    print(f"columns {name}: {np.mean(scores):.0%}")
```
```text
columns chosen on all the data: 79%
columns chosen in each round  : 50%
```

79% contro 50%, e la verità è 50%. La cross-validation era scritta bene, ma la scelta delle colonne aveva già letto le risposte di ogni parte. Una scelta fatta guardando i dati è **addestramento**, anche se non hai chiamato `fit`.

### Passo 6: quanto oscilla un punteggio

Finalmente dati in cui c'è qualcosa da imparare. Ripetiamo 200 volte l'esperimento, ogni volta con 300 esempi nuovi. Confrontiamo una sola divisione con cinque giri di cross-validation.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

single, five = [], []
for _ in range(200):
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)   # now there is something to learn
    single.append(LogisticRegression().fit(X[60:], y[60:]).score(X[:60], y[:60]))
    five.append(cross_val_score(LogisticRegression(), X, y, cv=5).mean())
print(f"one split:  average {np.mean(single):.3f}, typical swing {np.std(single):.3f}")
print(f"five folds: average {np.mean(five):.3f}, typical swing {np.std(five):.3f}")
```
```text
one split:  average 0.745, typical swing 0.056
five folds: average 0.744, typical swing 0.028
```

La media è la stessa, circa 74%, ma con una sola divisione il risultato oscilla il doppio: 5,6 punti contro 2,8. La formula di prima ci aveva avvisato: con 60 esempi viene $\sqrt{0{,}74 \cdot 0{,}26 / 60} \approx 0{,}056$.

### Passo 7: un controllo che dura un minuto

Per ogni colonna misuriamo quanto bene, **da sola**, distingue chi se n'è andato da chi è rimasto. `separation` confronta tutte le coppie: 0,5 vuol dire che la colonna è inutile, 1 che separa perfettamente. È la ROC AUC, che studieremo nella prossima lezione.

```python
n = 1000
left = (rng.random(n) < 0.2).astype(int)                   # did the customer leave?
table = {"months as a customer": rng.normal(24, 8, n) - 6 * left,
         "complaints": rng.poisson(1 + 1.2 * left),
         "days since closing form": np.where(left == 1, rng.integers(1, 30, n), 0),
         "favourite colour": rng.integers(0, 5, n)}

def separation(x, y):                                      # 0.5: useless alone, 1: perfect alone
    pairs = x[y == 1][:, None] - x[y == 0][None]
    auc = (pairs > 0).mean() + (pairs == 0).mean() / 2
    return max(auc, 1 - auc)

for name, column in table.items():
    s = separation(column, left)
    print(f"{name:24s} {s:.2f}" + ("   <- too good, ask when it is written" if s > 0.95 else ""))
```
```text
months as a customer     0.72
complaints               0.79
days since closing form  1.00   <- too good, ask when it is written
favourite colour         0.51
```

I reclami arrivano a 0,79: utili e credibili. I giorni dal modulo di chiusura arrivano a 1,00. Nessun comportamento umano è così prevedibile. Quando vedi un numero del genere, la domanda è: *in che momento qualcuno scrive questo valore?*

Per eseguirlo: `python learn.py run 20`.

## In produzione

### Con scikit-learn

Le divisioni della tabella esistono già pronte. La **pipeline** unisce preparazione e modello in un oggetto solo: in ogni giro viene riaddestrata tutta, quindi medie e scelte non vedono mai l'esame.

```python
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), SelectKBest(k=20), LogisticRegression())

cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))  # rare class
cross_val_score(model, X, y, cv=GroupKFold(5), groups=patient_id)                  # new people
cross_val_score(model, X, y, cv=TimeSeriesSplit(5, gap=7))                         # the future
```

`gap=7` lascia una settimana vuota tra training e test. Serve quando la risposta si conosce in ritardo: se oggi vuoi sapere chi non pagherà entro 7 giorni, degli ultimi 7 giorni non conosci ancora l'esito.

### Un gruppo può nascondersi

I gruppi non sono sempre persone. Chiediti che cosa hanno in comune gli esempi:

- foto scattate nella stessa sessione, con la stessa luce;
- messaggi della stessa conversazione;
- prodotti dello stesso lotto, misure dello stesso sensore;
- pagine dello stesso sito, articoli della stessa agenzia.

Se nel lavoro vero arriveranno sessioni, lotti o siti nuovi, anche l'esame deve averne.

### Con le foto e i video

Le immagini ingannano più delle tabelle, perché due file diversi possono essere quasi la stessa foto:

- i **frame vicini** di un video sono quasi identici. Dividi per video, mai per frame;
- **dieci foto dello stesso pezzo**, girato di poco, vanno tutte dalla stessa parte;
- le **copie fatte con la data augmentation** si creano dopo la divisione, e solo nel training;
- lo **sfondo** può fare la spia. Se tutte le foto dei pezzi rotti vengono dallo stesso tavolo, il modello impara il tavolo.

Per trovare i quasi duplicati fai descrivere ogni foto da una rete già addestrata, che la trasforma in una lista di numeri (**embedding**), e controlla le coppie più simili tra training e test. Ne basta guardare una cinquantina per capire se c'è un problema.

### La scheda delle feature

Per ogni colonna scrivi tre cose: da dove arriva, **quando** diventa disponibile, chi la aggiorna. È un lavoro noioso, di un'ora, ed è il miglior rilevatore di leakage che esista. Attenzione alle colonne che vengono corrette in seguito: il valore che leggi oggi può essere diverso da quello che c'era quel giorno.

### Salva la divisione

Insieme al modello conserva l'elenco degli identificativi di ogni gruppo di dati. Se fra tre mesi vorrai confrontare un modello nuovo con quello vecchio, dovranno fare lo stesso esame. Un metodo semplice e stabile è decidere la parte con una funzione di hash sull'identificativo: lo stesso cliente finisce sempre dalla stessa parte, anche quando arrivano dati nuovi.

### Il test si consuma

Ogni volta che guardi il risultato sul test e poi cambi qualcosa, il test diventa un po' più una validation. Tieni un registro di quante volte lo hai usato. Dopo qualche decina di sguardi conviene raccoglierne uno nuovo.

## Errori tipici

**Standardizzi prima di dividere.** Media e deviazione standard calcolate su tutto contengono anche il test. Con tanti dati l'effetto è minuscolo, con pochi no. La pipeline risolve il problema senza pensarci.

**Copi i casi rari prima di dividere.** Se duplichi gli esempi rari e poi mescoli, la stessa riga sta nel training e nel test. Prima dividi, poi copi solo nel training.

**Togli i duplicati identici e ti fermi lì.** Una foto ridimensionata o un testo con una virgola in più non sono identici, ma per il modello sì. Cerca le somiglianze: con gli embedding è facile.

**Confondi "il modello è bravo" con "l'esame è facile".** Se tutti i modelli che provi superano il 95%, anche il più semplice, guarda l'esame prima dei modelli.

**Usi la cross-validation casuale su dati nel tempo.** La maggior parte delle funzioni mescola senza chiedere. Per il tempo usa `TimeSeriesSplit` o la walk-forward validation: addestri fino a un certo giorno, provi sui giorni dopo, sposti il giorno in avanti e ripeti.

**Trovi un leakage e correggi solo quello.** Di solito non viaggiano da soli. Dopo la correzione rifai il controllo del passo 7 da capo.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Training set | Gli esempi da cui il modello impara |
| Validation set | Gli esempi su cui si scelgono modello, feature e soglia |
| Test set | L'esame finale, da usare una volta sola |
| Data leakage | Informazioni nell'esame che nel lavoro vero non ci sarebbero |
| Cross-validation | Far fare da esame, a turno, a ogni parte dei dati |
| Fold | Una delle parti della cross-validation |
| Divisione per gruppo | Tutti gli esempi della stessa persona stanno da una parte sola |
| Divisione stratificata | Ogni parte ha la stessa percentuale di ciascuna classe |
| Errore standard | Quanto oscilla di solito una misura se la ripeti su altri dati |
| Nearest neighbour | Il modello che copia la risposta dell'esempio più simile |
| Pipeline | Preparazione e modello uniti in un oggetto solo |
| Hash | Una funzione che trasforma un testo in un numero, sempre lo stesso |

## Esercizio: Dividere per gruppo e nel tempo

Due divisioni oneste da scrivere a mano.

- **`group_folds`** assegna a ogni riga un numero di parte, da 0 a `k - 1`. Tutte le righe di un gruppo, per esempio un paziente, devono finire nella stessa parte, e le parti devono avere più o meno lo stesso numero di righe. Il metodo è quello dei traslochi: prendi i gruppi dal più grande al più piccolo e metti ognuno nella parte più vuota. *Suggerimento: `np.unique` con `return_inverse` e `return_counts` ti dà quasi tutto.*
- **`time_folds`** crea finestre di test una dopo l'altra, sempre nel futuro. C'è una complicazione vera: la risposta di una riga si conosce solo dopo `horizon` giorni, come un prestito di cui sai l'esito alla scadenza. Nel training puoi mettere solo righe la cui risposta era già nota all'inizio della finestra. *Suggerimento: la condizione è `times + horizon <= start`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un modello ha un'accuracy dell'80% su 100 esempi. Quanto vale l'errore standard? E su 10.000? *Suggerimento: $0{,}8 \cdot 0{,}2 = 0{,}16$.*
2. **Più tentativi.** Nel passo 2 prova 10, 100 e 10.000 modelli casuali. Come cresce il punteggio del migliore? E se la validation avesse 2.000 domande invece di 200? *Suggerimento: cambia solo le dimensioni di `guesses` e `validation`.*
3. **Un paziente meno riconoscibile.** Nel passo 3 aumenta il rumore da 0,3 a 1, 2 e 4. Quando sparisce il vantaggio della divisione sbagliata? *Suggerimento: più rumore c'è, meno due esami della stessa persona si somigliano.*
4. **Il gruppo nascosto.** Pensa a un modello che riconosce le recensioni false. Quali gruppi possono finire da entrambe le parti? Scrivine almeno tre. *Suggerimento: chi scrive, su che cosa, quando.*

**Hai finito quando** hai preso un notebook pubblico con risultati eccellenti e hai trovato un leakage, mostrando il punteggio prima e dopo, oppure hai documentato sei controlli che non hanno trovato nulla.

## Mettiti alla prova

**1. Hai provato 200 modelli sulla validation e tieni il migliore, che fa 91%. Che cosa ti aspetti sul test?**

- **A.** Un risultato probabilmente un po' più basso, perché il migliore è stato anche fortunato
- **B.** Esattamente 91%
- **C.** Un risultato più alto, perché è il modello migliore

<details>
<summary>Risposta</summary>

**A.** Scegliere il massimo tra tanti punteggi premia anche la fortuna. Nella lezione, 500 modelli che rispondono a caso arrivano al 60,5%.

</details>

**2. Un modello legge radiografie. Ogni paziente ne ha dieci. Come dividi i dati?**

- **A.** A caso, radiografia per radiografia
- **B.** Mettendo tutte le radiografie di un paziente dalla stessa parte
- **C.** Mettendo cinque radiografie di ogni paziente in ciascuna parte

<details>
<summary>Risposta</summary>

**B.** Il modello lavorerà su pazienti nuovi, quindi l'esame deve contenere pazienti nuovi. Altrimenti può riconoscere la persona invece della malattia.

</details>

**3. Vuoi prevedere le vendite della prossima settimana. Perché non dividi i giorni a caso?**

- **A.** Perché i giorni sono troppo pochi
- **B.** Perché la libreria non lo permette
- **C.** Perché ogni giorno di test avrebbe accanto giorni già visti, mentre il futuro vero non ne ha

<details>
<summary>Risposta</summary>

**C.** Indovinare un giorno tra ieri e domani è facile. Nel nostro esempio l'errore passa da 0,76 a 8,91 quando l'esame è davvero nel futuro.

</details>

**4. Scegli le 20 colonne migliori usando tutti i dati, poi fai la cross-validation. Che cosa succede?**

- **A.** Niente, la cross-validation protegge da tutto
- **B.** Il punteggio è gonfiato, perché le risposte dell'esame hanno già influenzato la scelta
- **C.** Il punteggio è troppo basso

<details>
<summary>Risposta</summary>

**B.** Con dati casuali si arriva al 79% invece del 50%. Tutto ciò che impara dai dati va rifatto dentro ogni giro.

</details>

**5. Una sola colonna, da sola, distingue alla perfezione chi se ne va da chi resta. Qual è la prima cosa da fare?**

- **A.** Festeggiare e mandare il modello in produzione
- **B.** Cancellarla subito senza guardarla
- **C.** Chiedere quando e da chi viene scritta, rispetto al momento della previsione

<details>
<summary>Risposta</summary>

**C.** Spesso è compilata dopo l'evento, come la data di chiusura del conto. A volte però è legittima: per questo si controlla prima di toglierla.

</details>

## Per approfondire

- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/)

---

[← 19. Transfer learning: partire da una rete che sa già guardare](../19-transfer-learning/README.it.md) &nbsp;·&nbsp; [21. Precision, recall e le altre metriche →](../21-classification-metrics/README.it.md)
