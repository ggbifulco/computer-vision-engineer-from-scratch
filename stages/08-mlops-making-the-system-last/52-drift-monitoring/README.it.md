[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# Drift: accorgersi che il mondo è cambiato

Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/52-drift-monitoring/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring)

## A cosa serve

Marzo 2020. Con il lockdown cambiano di colpo gli acquisti, i viaggi, gli orari. Molti modelli che prevedevano le vendite cominciano a sbagliare nel giro di pochi giorni. Nessuno ha toccato il codice. È cambiata la gente.

Di solito succede più lentamente. I clienti di un'app sono un po' più anziani di un anno fa. I prezzi salgono. Un nuovo tipo di truffa sostituisce il vecchio. Il modello continua a rispondere, sicuro come il primo giorno, sulla base di un mondo che non esiste più. Questo si chiama **drift**, "deriva".

La difficoltà è che spesso non puoi misurare gli errori. Per sapere se un prestito andrà a finire male bisogna aspettare mesi. Devi accorgerti del problema **prima** di conoscere le risposte giuste.

In questa lezione imparerai:

- i tre tipi di drift, e perché uno solo è innocuo più spesso degli altri;
- a misurare quanto una distribuzione si è spostata;
- a costruire allarmi che la gente non impara a ignorare;
- a stimare l'accuracy senza le risposte;
- che cosa fare quando l'allarme suona.

## Come funziona

### Tre modi di cambiare

Chiamiamo $x$ i dati in ingresso (il cliente) e $y$ la risposta (è una frode oppure no).

![Quattro mondi visti dallo stesso modello](figures/kinds.it.svg)

*La linea tratteggiata è la regola imparata dal modello. Punti rossi: frodi. Il modello funziona se i rossi stanno a destra della linea.*

- **Data drift**: cambia $P(x)$, cioè **chi** arriva. I clienti sono più anziani, ma a parità di cliente la risposta è la stessa. La regola vale ancora. Può essere innocuo, o portare il modello in zone che conosce poco.
- **Label drift**: cambia $P(y)$, cioè **quanto spesso** succede. Più frodi in generale. L'ordine dei rischi resta buono, ma le probabilità sono troppo basse.
- **Concept drift**: cambia $P(y \mid x)$, cioè **la regola**. Lo stesso cliente, con gli stessi dati, oggi si comporta in un altro modo. È il più pericoloso.

$P(y \mid x)$ si legge "probabilità di $y$ sapendo $x$": l'hai incontrata nella lezione sulla probabilità.

### Quanto si è spostata una feature

Serve un numero che confronti due distribuzioni. Il più usato in azienda è il **PSI** (*population stability index*). Dividi i valori del training in dieci intervalli che contengono ognuno il 10% dei dati, e guarda quanti valori di oggi cadono in ciascuno.

![La stessa feature nel training e oggi](figures/psi.it.svg)

*Se le barre blu e gialle avessero la stessa altezza, il PSI sarebbe zero.*

Per ogni intervallo $i$, con $p_i$ la quota nel training e $q_i$ quella di oggi:

$$
\text{PSI} = \sum_i (q_i - p_i) \, \ln \frac{q_i}{p_i}
$$

Un esempio con un intervallo solo: nel training contiene il 10% dei dati, oggi il 20%. Il suo contributo è $(0{,}2 - 0{,}1) \cdot \ln 2 \approx 0{,}07$. I due fattori hanno sempre lo stesso segno, quindi ogni differenza **aggiunge** e niente si compensa.

| PSI | Lettura abituale |
|---|---|
| Sotto 0,1 | Quasi uguale |
| Tra 0,1 e 0,25 | Da guardare |
| Sopra 0,25 | Cambiamento forte |

Sono convenzioni, non leggi. Con pochi dati al giorno il PSI sale anche per puro caso, come vedrai.

### Un allarme che qualcuno ascolta

Con 50 feature controllate ogni giorno, qualcuna supererà la soglia per caso. Dopo due settimane di falsi allarmi nessuno guarda più le notifiche, ed è come non averle. Due filtri aiutano:

- una soglia sulla **dimensione** del cambiamento, non sul p-value;
- la **persistenza**: si avvisa solo se dura diversi giorni.

![Un episodio isolato e un cambiamento duraturo](figures/monitor.it.svg)

*Il giorno 9 era una festa. Dal giorno 22 è cambiato qualcosa davvero.*

### Quando le singole feature non bastano

Età e reddito possono avere ognuna la stessa distribuzione di prima, ma combinarsi in modo diverso.

![Due feature uguali da sole, diverse insieme](figures/pair.it.svg)

*Guardando un asse alla volta non noteresti niente.*

L'idea per scoprirlo è bella: si addestra un secondo modello a rispondere alla domanda **"questa riga è vecchia o nuova?"**. Se non ci riesce (AUC intorno a 0,5), i due periodi sono indistinguibili. Se ci riesce, qualcosa è cambiato, e le feature che usa dicono che cosa. Si chiama **domain classifier**.

### Stimare l'accuracy senza le risposte

Se un modello ben calibrato dice "80%", ha ragione circa 8 volte su 10. Allora la sua accuracy attesa si può calcolare dalle sole probabilità:

$$
\widehat{\text{accuracy}} = \frac{1}{n} \sum_{i=1}^{n} \max(p_i, \; 1 - p_i)
$$

Per ogni caso si prende la probabilità della risposta scelta, poi si fa la media. Funziona se cambiano i clienti. **Non** funziona se cambiano le regole, perché allora le probabilità stesse sono sbagliate.

![Accuracy stimata e accuracy reale](figures/expected.it.svg)

*Nelle prime due situazioni la stima è buona. Nelle altre il modello è troppo ottimista su se stesso.*

## Scriviamo il codice

### Passo 1: quattro mondi

Una fabbrica di dati con tre manopole: `age` sposta i clienti, `risk` aumenta le frodi, `sign` rovescia la regola. L'età è standardizzata: 0 è la media di prima. Il modello viene addestrato una volta sola, nel primo mondo.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(0)

def world(n, age=0.0, risk=0.0, sign=1):                   # two features and one answer
    X = rng.normal([age, 0], 1, (n, 2))
    p = 1 / (1 + np.exp(-(1.5 * sign * X[:, 0] + X[:, 1] + risk)))
    return X, (rng.random(n) < p).astype(int)

X, y = world(8000)
model = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X, y)
worlds = {"same as before": {}, "older customers": {"age": 1.5}, "more frauds": {"risk": 1.5},
          "rules reversed": {"sign": -1}}
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    print(f"{name:15s} age {Xn[:, 0].mean():+.1f}   frauds {yn.mean():.0%}   "
          f"accuracy {model.score(Xn, yn):.0%}")
```
```text
same as before  age -0.0   frauds 50%   accuracy 75%
older customers age +1.5   frauds 82%   accuracy 85%
more frauds     age -0.0   frauds 73%   accuracy 69%
rules reversed  age +0.0   frauds 49%   accuracy 42%
```

- **Clienti più anziani**: i dati sono molto diversi, eppure l'accuracy **sale** all'85%. I nuovi clienti sono casi più facili. Un allarme sui dati avrebbe suonato per una buona notizia.
- **Più frodi**: scende al 69%, perché il modello sottovaluta il rischio.
- **Regole rovesciate**: 42%, peggio che tirare una moneta. E guarda la prima colonna: l'età media è **identica** a prima. Nessun controllo sui dati in ingresso lo scoprirebbe.

### Passo 2: il PSI

`np.quantile` trova i confini dei dieci intervalli sui dati del training. `np.clip(..., 1e-4, None)` evita il logaritmo di zero quando un intervallo è vuoto.

```python
def shares(values, edges):                                 # how many values fall into each bin
    return np.histogram(values, np.r_[-np.inf, edges, np.inf])[0] / len(values)

def psi(reference, new, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    p, q = (np.clip(shares(v, edges), 1e-4, None) for v in (reference, new))
    return ((q - p) * np.log(q / p)).sum()

reference = rng.normal(0, 1, 20_000)
quarters = np.quantile(reference, [0.25, 0.5, 0.75])
print("shares:", shares(rng.normal(0.5, 1, 20_000), quarters).round(2))
for shift in (0, 0.1, 0.3, 0.5, 1.0):
    print(f"moved by {shift:.1f}: PSI {psi(reference, rng.normal(shift, 1, 20_000)):.3f}")
```
```text
shares: [0.12 0.19 0.26 0.43]
moved by 0.0: PSI 0.001
moved by 0.1: PSI 0.011
moved by 0.3: PSI 0.085
moved by 0.5: PSI 0.251
moved by 1.0: PSI 0.933
```

La prima riga mostra l'idea con quattro intervalli: nel training contenevano il 25% ciascuno, dopo lo spostamento diventano 12, 19, 26 e 43%. Più in basso, il PSI cresce con lo spostamento: con 0,3 deviazioni standard è 0,085, con 0,5 supera 0,25.

### Passo 3: la trappola del p-value

Uno spostamento minuscolo, 0,03 deviazioni standard, sempre lo stesso. Cambia solo il numero di righe. `ks_2samp` è un test classico, di **Kolmogorov-Smirnov**: misura la distanza massima (`gap`) tra le due distribuzioni cumulative.

```python
from scipy.stats import ks_2samp

print("   rows   p-value    gap    PSI")
for n in (500, 5000, 200_000):                             # the same tiny change, 0.03
    a, b = rng.normal(0, 1, n), rng.normal(0.03, 1, n)
    test = ks_2samp(a, b)
    print(f"{n:7d}   {test.pvalue:.0e}  {test.statistic:.3f}  {psi(a, b):.3f}")
```
```text
   rows   p-value    gap    PSI
    500   1e-01  0.076  0.057
   5000   3e-02  0.029  0.006
 200000   1e-18  0.015  0.001
```

Il p-value passa da 0,1 a 0,000000000000000001. Il mondo non è cambiato di più: abbiamo solo contato più righe. PSI e distanza, invece, dicono la verità: con molti dati **scendono**, perché il rumore sparisce e resta un cambiamento insignificante.

Con 500 righe invece il PSI è 0,057 quasi tutto per colpa del caso. Tienilo a mente per il prossimo passo.

### Passo 4: falsi allarmi

Due mesi in cui **non cambia nulla**: 50 feature, 300 clienti al giorno. Contiamo gli allarmi con quattro regole diverse.

```python
days, features = 60, 50                                    # nothing changes for two months
quiet = np.array([[psi(reference[:2000], rng.normal(0, 1, 300)) for _ in range(features)]
                  for _ in range(days)])
print(f"PSI of features that did not change: {quiet.mean():.3f}, highest {quiet.max():.3f}")

def alarms(values, limit, in_a_row):                       # one alarm when the streak is complete
    streak, total = np.zeros(values.shape[1], int), 0
    for day in values:
        streak = np.where(day > limit, streak + 1, 0)
        total += (streak == in_a_row).sum()
    return total

for limit, in_a_row in ((0.05, 1), (0.05, 3), (0.1, 1), (0.1, 3)):
    print(f"limit {limit}, {in_a_row} days in a row: {alarms(quiet, limit, in_a_row)} false alarms")
```
```text
PSI of features that did not change: 0.033, highest 0.117
limit 0.05, 1 days in a row: 350 false alarms
limit 0.05, 3 days in a row: 4 false alarms
limit 0.1, 1 days in a row: 4 false alarms
limit 0.1, 3 days in a row: 0 false alarms
```

Con soglia 0,05 e un solo giorno arrivano 350 allarmi, quasi sei al giorno, tutti falsi. Chiedendo tre giorni di fila scendono a 4. Con soglia 0,1 e tre giorni, zero.

Il metodo conta più dei numeri: **prendi un periodo tranquillo del passato, prova le regole e scegli quella che avrebbe taciuto**. Le soglie copiate da un articolo non conoscono i tuoi dati.

### Passo 5: vecchio o nuovo?

Due feature molto legate. Nel secondo caso il legame si rovescia, ma ognuna, da sola, resta uguale.

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

def pair(n, link):                                         # two features that move together
    a = rng.normal(size=n)
    return np.c_[a, link * a + np.sqrt(1 - link ** 2) * rng.normal(size=n)]

def can_tell(old, new):                                    # a model that guesses "old or new?"
    X, y = np.vstack([old, new]), np.r_[np.zeros(len(old)), np.ones(len(new))]
    guess = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    p = cross_val_predict(guess, X, y, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

old = pair(3000, 0.9)
for name, new in {"nothing changed": pair(3000, 0.9), "link reversed": pair(3000, -0.9)}.items():
    print(f"{name:15s} PSI {psi(old[:, 0], new[:, 0]):.2f} and {psi(old[:, 1], new[:, 1]):.2f}, "
          f"old or new? AUC {can_tell(old, new):.2f}")
```
```text
nothing changed PSI 0.00 and 0.01, old or new? AUC 0.49
link reversed   PSI 0.00 and 0.01, old or new? AUC 0.94
```

PSI zero in entrambi i casi. Il domain classifier invece passa da 0,49 (indovina a caso) a **0,94**: distingue benissimo il vecchio dal nuovo. `cross_val_predict` fa in modo che ogni riga sia giudicata da un modello che non l'ha mai vista, altrimenti sembrerebbe bravo solo per averle imparate a memoria.

### Passo 6: l'accuracy stimata

Una regressione logistica, le cui probabilità qui sono affidabili. "Expected" si calcola senza guardare le risposte.

```python
from sklearn.linear_model import LogisticRegression

calm = LogisticRegression().fit(X, y)                      # its probabilities are reliable
print("                 expected   real")
for name, change in worlds.items():
    Xn, yn = world(4000, **change)
    p = calm.predict_proba(Xn)[:, 1]
    expected = np.maximum(p, 1 - p).mean()                 # no answers needed
    print(f"{name:15s}  {expected:7.0%}  {calm.score(Xn, yn):6.0%}")
```
```text
                 expected   real
same as before       77%     75%
older customers      85%     86%
more frauds          77%     70%
rules reversed       77%     42%
```

Con i clienti più anziani la stima è quasi perfetta: 85% contro 86%. Con più frodi è ottimista, 77 contro 70. Con le regole rovesciate è **completamente cieca**: 77% dichiarato, 42% reale.

Conclusione pratica: serve sempre un piccolo flusso di risposte vere. Anche solo 100 casi alla settimana, controllati da una persona.

### Passo 7: riaddestrare, ma su che cosa?

Le regole sono cambiate un mese fa. Abbiamo 8.000 casi vecchi e quelli nuovi raccolti dopo.

```python
Xt, yt = world(4000, sign=-1)                              # the rules changed a month ago
for name, (Xs, ys) in {"no retraining": (X, y), "only the last 300": world(300, sign=-1),
                       "only the last 3000": world(3000, sign=-1)}.items():
    m = LogisticRegression().fit(Xs, ys)
    print(f"{name:20s} accuracy {m.score(Xt, yt):.0%}")
new = world(300, sign=-1)
m = LogisticRegression().fit(np.vstack([X, new[0]]), np.r_[y, new[1]])
print(f"{'all, old and new':20s} accuracy {m.score(Xt, yt):.0%}")
```
```text
no retraining        accuracy 42%
only the last 300    accuracy 76%
only the last 3000   accuracy 76%
all, old and new     accuracy 42%
```

Trecento casi nuovi bastano per tornare al 76%. Aggiungerli agli 8.000 vecchi non serve a **niente**: restano una minoranza, e il modello continua a credere al passato. "Più dati è meglio" vale solo se raccontano lo stesso mondo.

È un caso estremo, perché qui la regola si è rovesciata del tutto. Quando il cambiamento è parziale, i dati vecchi servono ancora: di solito si dà più peso a quelli recenti e si confrontano le due strade sugli ultimi giorni.

Per eseguirlo: `python learn.py run 52`.

## In produzione

### Che cosa guardare, e quando lo sai

![Quanto bisogna aspettare per ogni misura](figures/delay.it.svg)

*Le misure più utili sono le più lente. Le più veloci dicono solo che qualcosa è cambiato.*

| Livello | Esempi | Chi interviene |
|---|---|---|
| Servizio | Errori, tempi di risposta | Chi gestisce i sistemi, subito |
| Dati | Valori mancanti, categorie nuove, PSI | Chi si occupa dei dati, in giornata |
| Risposte | Probabilità media, percentuale di "sì" | Chi si occupa del modello, in giornata |
| Risultati | Accuracy vera, soldi risparmiati | Tutta la squadra, ogni settimana |

La distribuzione delle **risposte** è il primo grafico da costruire: è un numero solo, disponibile subito, e reagisce a quasi tutti i problemi. Se il modello bloccava il 2% dei pagamenti e oggi ne blocca l'8%, non importa quale sia la causa: qualcuno deve guardare.

### L'allarme suona. E adesso?

Prima di riaddestrare, in quest'ordine:

1. **È un guasto?** La maggior parte dei drift improvvisi è un dato rotto: un campo rinominato, un'unità cambiata, un'app aggiornata. Controlla la data dell'ultimo rilascio.
2. **È stagionale?** Dicembre somiglia al dicembre scorso, non a novembre. Confronta con lo stesso periodo dell'anno prima.
3. **Fa danni?** Misura l'accuracy su un campione recente con risposte vere. Se tiene, annota e vai avanti.
4. **Solo ora, riaddestra**: su dati recenti, e pubblica il modello nuovo solo se batte quello in uso su un esame di dati freschi (è il **quality gate**).
5. **Se non puoi aspettare**, torna a una regola semplice o fai decidere le persone sui casi dubbi.

Riaddestrare automaticamente a ogni allarme è pericoloso: se i dati sono rotti, addestri un modello sulla spazzatura.

### Il modello cambia il mondo che osserva

Se il modello blocca un pagamento, non saprai mai se era davvero una frode. Il mese dopo i dati contengono solo ciò che il modello ha lasciato passare, e il nuovo modello impara dalle scelte del vecchio. È un **feedback loop**. Il rimedio è lasciare passare una piccola quota casuale, per esempio lo 0,5% dei casi a basso importo, e usarla per misurare.

### Strumenti

**Evidently** calcola queste statistiche e produce pagine già pronte: un buon inizio quando le feature sono tante. SageMaker e Vertex AI offrono controlli simili per i modelli che ospitano. Il conto di base, però, sono le dieci righe che hai scritto: comincia da quelle, su tre feature e sulle risposte.

## Errori tipici

**Il riferimento è sbagliato.** Confronti oggi con il training di due anni fa: tutto risulta cambiato, sempre. Usa un periodo recente in cui il modello funzionava bene.

**Allarmi su ogni feature allo stesso modo.** Una feature che il modello quasi non usa può cambiare quanto vuole. Concentrati sulle dieci più importanti.

**Una media che nasconde un gruppo.** L'accuracy totale tiene, ma nei clienti di un paese è crollata. Controlla i gruppi principali uno per uno.

**Una categoria mai vista.** Arriva "pagamento con orologio". Il modello la tratta come sconosciuta e il PSI, costruito sulle categorie vecchie, non se ne accorge. Conta quante volte compaiono valori nuovi.

**Non salvi le richieste.** Quando arriva il dubbio vorresti confrontare i dati di oggi con quelli di tre mesi fa, ma non esistono. Comincia a registrare dal primo giorno.

**Scambi lo skew per drift.** Se il problema c'è dal giorno del rilascio, il mondo non c'entra: le feature sono calcolate in un modo per il training e in un altro in produzione. Si chiama **training-serving skew**, e si corregge nel codice.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Drift | Un cambiamento nel tempo dei dati o delle regole |
| Data drift | Cambia chi arriva, non la regola |
| Label drift | Cambia quanto spesso succede la cosa da prevedere |
| Concept drift | Cambia la regola: stessi dati, risposta diversa |
| PSI | Un numero che dice quanto due distribuzioni sono diverse |
| Test di Kolmogorov-Smirnov | Un test basato sulla distanza massima tra due distribuzioni |
| Domain classifier | Un modello che prova a distinguere dati vecchi e nuovi |
| Accuracy attesa | L'accuracy stimata dalle probabilità, senza risposte |
| Feedback loop | Il modello influenza i dati con cui verrà riaddestrato |
| Periodo di riferimento | I dati "normali" con cui si confrontano quelli di oggi |

## Esercizio: Un allarme che nessuno impara a ignorare

- **`ks`** misura quanto sono diversi due gruppi di valori con la statistica di Kolmogorov-Smirnov. Per ogni valore chiediti: quale percentuale del primo gruppo sta sotto? E del secondo? La statistica è la differenza più grande che trovi. *Suggerimento: ordina i due gruppi e usa `np.searchsorted(..., side="right")` diviso per la lunghezza.*
- **`ks_threshold`** dice oltre quale differenza il caso non basta più come spiegazione. Se controlli 200 feature, devi essere 200 volte più severo con ognuna: è la correzione di Bonferroni. *Suggerimento: la formula è scritta nel codice; `alpha` va diviso per `tests`.*
- **`Monitor.check`** riceve i dati di oggi e restituisce le feature per cui dare l'allarme. Lo spostamento deve superare sia la soglia statistica sia `min_gap`, e durare `days` controlli di fila. L'allarme suona **una volta sola** per episodio, un giorno tranquillo azzera il conto e una feature assente lo lascia com'è. *Suggerimento: avvisa quando il conto è uguale a `days`, non quando lo supera.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 52
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Tre intervalli: nel training 50%, 30% e 20%, oggi 40%, 30% e 30%. Calcola il PSI. *Suggerimento: $-0{,}1 \cdot \ln 0{,}8 \approx 0{,}022$, poi 0, poi $0{,}1 \cdot \ln 1{,}5 \approx 0{,}041$. In tutto 0,063.*
2. **Categorie.** Scrivi una versione di `psi` per una feature con valori come "carta", "bonifico", "contanti". Che cosa fai con un valore mai visto? *Suggerimento: un intervallo per ogni categoria, più uno chiamato "altro".*
3. **Allarme in ritardo.** Nel passo 4 aggiungi uno spostamento di 0,3 a una feature dal giorno 30. Dopo quanti giorni suona ognuna delle quattro regole? *Suggerimento: meno falsi allarmi vuol dire anche accorgersene più tardi.*
4. **Dati vecchi con un peso.** Nel passo 7 allena su tutto, ma con `sample_weight` 1 per i nuovi e 0,02 per i vecchi. *Suggerimento: `np.r_[np.full(len(X), 0.02), np.ones(300)]`.*

**Hai finito quando** hai un controllo quotidiano su tre feature e sulle risposte che tace per un mese di dati tranquilli e suona entro tre giorni quando un amico modifica i dati di nascosto.

## Mettiti alla prova

**1. I clienti sono in media più anziani di quelli del training. Il modello è diventato peggiore?**

- **A.** Sì, sempre
- **B.** No, mai
- **C.** Non per forza: bisogna misurarlo. Nella lezione l'accuracy addirittura sale

<details>
<summary>Risposta</summary>

**C.** Dati diversi non vuol dire errori in più. Conta se la regola imparata vale ancora per i clienti di oggi.

</details>

**2. Con 200.000 righe al giorno, un test statistico trova un cambiamento con p-value minuscolo. Che cosa controlli?**

- **A.** Quanto è grande il cambiamento
- **B.** Niente, è un'emergenza
- **C.** Se il computer funziona

<details>
<summary>Risposta</summary>

**A.** Con tantissimi dati qualunque inezia diventa significativa. Il p-value dice se c'è, non se è importante.

</details>

**3. Perché aspettare tre giorni di fila sopra la soglia prima di avvisare?**

- **A.** Per risparmiare energia
- **B.** Perché un giorno strano capita spesso per caso, tre di fila quasi mai
- **C.** Perché i dati arrivano ogni tre giorni

<details>
<summary>Risposta</summary>

**B.** Nella lezione i falsi allarmi scendono da 350 a 4. Un sistema che grida sempre viene ignorato.

</details>

**4. Ogni feature, da sola, è identica a prima. Può esserci drift?**

- **A.** No, per definizione
- **B.** Sì, può essere cambiato il modo in cui si combinano
- **C.** Solo se i dati sono pochi

<details>
<summary>Risposta</summary>

**B.** Un modello che prova a distinguere dati vecchi e nuovi lo scopre: nella lezione arriva a un'AUC di 0,94.

</details>

**5. Quale drift non puoi vedere guardando solo i dati in ingresso?**

- **A.** Quello delle età
- **B.** Quello dei valori mancanti
- **C.** Quello delle regole: stessi clienti, ma comportamento diverso

<details>
<summary>Risposta</summary>

**C.** È il concept drift. Per scoprirlo servono le risposte vere, anche solo su un piccolo campione.

</details>

## Per approfondire

- [Evidently: Quickstart ML](https://docs.evidentlyai.com/quickstart_ml)
- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

---

[← 51. Le basi del cloud: permessi, reti, segreti e costi](../51-cloud-basics/README.it.md) &nbsp;·&nbsp; [53. MLOps: tenere in vita un modello per anni →](../53-mlops/README.it.md)
