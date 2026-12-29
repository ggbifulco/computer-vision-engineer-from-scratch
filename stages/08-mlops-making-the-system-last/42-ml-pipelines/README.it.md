[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# Pipeline di training: dal notebook a un processo affidabile

Un modello va riaddestrato ogni mese, da qualcuno che non sei tu. Trasformi il notebook in sette passi che controllano i dati, si fermano se qualcosa non torna e pubblicano solo modelli migliori.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/42-ml-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/ml-pipelines)

## A cosa serve

Hai addestrato un modello che prevede quali clienti stanno per disdire l'abbonamento. Funziona, e l'azienda lo usa. Un mese dopo ti chiedono di aggiornarlo con i dati nuovi. Riapri il notebook: le celle vanno eseguite in un ordine che non ricordi, il file dei dati si chiama `dati_finale_v3_ok.csv`, e una riga dice "cambiare qui a mano".

Ci riesci lo stesso, in un pomeriggio. Poi arriva il mese dopo. Poi vai in ferie.

Una **pipeline** è lo stesso lavoro trasformato in una sequenza di passi che si avvia con un comando solo e dà sempre lo stesso risultato. Non rende il modello più intelligente. Fa tre cose che un notebook non fa:

- si **ferma** quando i dati sono rotti, invece di imparare da spazzatura;
- **confronta** il modello nuovo con quello in uso e tiene il migliore;
- **annota** che cosa ha prodotto e come rifarlo.

In questa lezione ne costruisci una completa, con le stesse idee che trovi negli strumenti usati in azienda.

## Come funziona

### Sette passi, due uscite di sicurezza

![I sette passi della pipeline](figures/flow.it.svg)

*Se i dati sono rotti ci si ferma subito. Se il modello nuovo non è migliore, resta quello vecchio.*

Ogni passo riceve qualcosa e produce qualcosa. Questa regola, che sembra banale, è quella che conta di più: un passo non deve dipendere da variabili rimaste in memoria o da file modificati a mano. Così puoi rieseguirlo da solo, provarlo, sostituirlo.

Un insieme di passi collegati da "prima questo, poi quello", senza giri chiusi, si chiama **DAG** (*directed acyclic graph*, grafo orientato senza cicli). È la parola che troverai in tutti gli strumenti.

### Il contratto sui dati

I dati arrivano da altri: un gestionale, un sito, un'altra squadra. Un giorno qualcuno cambia un'unità di misura, e nessuno ti avvisa. Il **contratto** è l'elenco di ciò che ti aspetti: quali colonne, con quali valori, quante righe, quanti valori mancanti al massimo.

![Età in anni ed età in mesi](figures/contract.it.svg)

*Se un sistema comincia a scrivere l'età in mesi, quasi tutti i valori escono dall'intervallo ammesso.*

Una regola non rispettata **ferma** la pipeline. Sembra severo, ma il modello del mese scorso è ancora lì che lavora: usarlo per un giorno in più costa molto meno che sostituirlo con uno addestrato su dati sbagliati.

### Un esame che non cambia

Per confrontare modelli addestrati in mesi diversi serve un gruppo di clienti che nessuno dei due ha mai visto. Se lo scegli a caso ogni volta, chi era nell'esame a gennaio finisce nel training a febbraio, e i confronti non valgono più.

La soluzione è far decidere al **codice cliente**. Una funzione **hash** trasforma un testo in un numero enorme che sembra casuale, ma è sempre lo stesso per lo stesso testo. Dividi per 5 e guardi il resto:

$$
\text{gruppo}(c) = \text{hash}(c) \bmod 5
$$

$\bmod 5$ è il resto della divisione per 5: vale 0, 1, 2, 3 o 4. Chi ha 0 va nell'esame, circa un cliente su cinque.

![I clienti divisi in cinque gruppi](figures/buckets.it.svg)

*I clienti nuovi trovano il loro posto senza spostare nessuno.*

### Il cancello

L'ultimo passo prima di pubblicare è una condizione, il **quality gate**:

$$
\text{pubblica se} \quad s_{\text{nuovo}} > s_{\text{in uso}} + \delta
$$

$s$ è il punteggio sullo **stesso** esame, e $\delta$ (delta) il miglioramento minimo che vale il disturbo. Senza $\delta$ cambieresti modello per differenze dovute al caso.

![Tre modelli davanti al cancello](figures/gate.it.svg)

*Il terzo modello è identico al secondo: non c'è motivo di sostituirlo.*

### Rifare solo il necessario

Preparare i dati può richiedere ore. Se cambi solo un'impostazione del modello, è inutile ripartire da zero. Molti strumenti calcolano un'**impronta** di ogni passo: codice, impostazioni e dati in ingresso. Se l'impronta è uguale a quella dell'ultima volta, riusano il risultato salvato. Si chiama **caching**.

![Che cosa viene rieseguito dopo una modifica](figures/cache.it.svg)

*Parametri nuovi: dati e controlli restano validi, training ed esame si rifanno.*

## Scriviamo il codice

### Passo 1: caricare e riconoscere i dati

`load` fa finta di essere una query al database aziendale: 6.000 clienti con età, telefonate all'assistenza, bolletta e piano. `fingerprint` riassume tutta la tabella in dieci caratteri.

```python
import hashlib
import numpy as np, pandas as pd

def load(month=0, n=6000):                                 # stands for a database query
    rng = np.random.default_rng(month)
    d = pd.DataFrame({"customer": np.arange(n), "age": rng.integers(18, 90, n),
                      "calls": rng.poisson(1.5, n), "bill": rng.normal(40, 12, n).round(2),
                      "plan": rng.choice(["basic", "family", "pro"], n)})
    score = 0.9 * d["calls"] - 0.03 * d["age"] + (d["plan"] == "basic") - 1.2
    d["left"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return d

def fingerprint(d):                                        # a short code that identifies the data
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:10]

data = load()
print(data.head(3).to_string(index=False))
changed = data.copy()
changed.loc[0, "age"] += 1
print("same data:", fingerprint(load()) == fingerprint(data),
      "  one value changed:", fingerprint(changed) == fingerprint(data))
```
```text
 customer  age  calls  bill   plan  left
        0   79      0 37.97 family     0
        1   63      1 48.07  basic     0
        2   54      1 51.43  basic     0
same data: True   one value changed: False
```

Basta cambiare **un solo valore** su migliaia e l'impronta è diversa. Se tra un anno due persone hanno la stessa impronta, stanno guardando gli stessi dati. SHA-256 è l'algoritmo che la calcola; `[:10]` tiene i primi dieci caratteri, sufficienti per distinguere le versioni.

### Passo 2: il controllo

Una funzione che restituisce l'elenco dei problemi. Vuoto vuol dire "tutto bene".

```python
RULES = {"age": (16, 110), "calls": (0, 100), "bill": (-50, 500)}
PLANS = {"basic", "family", "pro"}

def check(d):
    problems = [f"column '{c}' is missing" for c in [*RULES, "plan", "left"] if c not in d]
    if problems:
        return problems
    for c, (low, high) in RULES.items():
        outside = (~d[c].dropna().between(low, high)).sum()
        if outside:
            problems.append(f"{c}: {outside} values outside {low}-{high}")
    for c, share in d.isna().mean().items():
        if share > 0.05:
            problems.append(f"{c}: {share:.0%} missing")
    if set(d["plan"].dropna()) - PLANS:
        problems.append(f"plan: unknown {sorted(set(d['plan'].dropna()) - PLANS)}")
    if len(d) < 1000:
        problems.append(f"only {len(d)} rows")
    return problems

print("good data:", check(data))
print("in months:", check(data.assign(age=data["age"] * 12)))
print("half gone:", check(data.assign(bill=data["bill"].where(data.index % 2 == 0))))
print("new name: ", check(data.rename(columns={"calls": "n_calls"})))
```
```text
good data: []
in months: ['age: 6000 values outside 16-110']
half gone: ['bill: 50% missing']
new name:  ["column 'calls' is missing"]
```

Tre guasti che capitano davvero: unità cambiata, metà dei valori spariti, colonna rinominata. In tutti e tre i casi il messaggio dice **che cosa** non va e **quanto**. "Dati non validi" non aiuterebbe chi deve intervenire alle otto di mattina.

`~` davanti a una condizione vuol dire "non". `between(low, high)` è vero per i valori compresi nell'intervallo.

### Passo 3: chi va all'esame

`int(..., 16)` trasforma l'hash, scritto in base 16, in un numero intero. `% 5` è il resto della divisione.

```python
def exam(d):                                               # True for the customers of the exam
    code = d["customer"].map(lambda c: int(hashlib.sha256(str(c).encode()).hexdigest(), 16) % 5)
    return code == 0

more = load(n=9000)                                        # a year later: 3,000 new customers
shuffled = np.random.default_rng(0).permutation(9000) < 1800
print(f"exam: {exam(data).mean():.1%} of the customers")
print("with the hash, who changed side:", (exam(data) != exam(more)[:6000]).sum())
before = np.random.default_rng(0).permutation(6000) < 1200
print("with a random split:            ", (before != shuffled[:6000]).sum())
```
```text
exam: 20.3% of the customers
with the hash, who changed side: 0
with a random split:             1901
```

Nell'esame finisce il 20,3% dei clienti. Quando ne arrivano altri 3.000, con l'hash **nessuno** dei vecchi cambia gruppo. Con una divisione casuale lo fanno 1.901 su 6.000, anche se il seed è lo stesso: la lunghezza della lista è cambiata, e con lei tutto il mescolamento.

### Passo 4: addestrare ed esaminare

La preparazione delle colonne sta **dentro** il modello: così in produzione si ripete identica, senza riscriverla. Il punteggio è l'average precision, adatta quando la classe interessante è la meno numerosa.

```python
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

INPUTS = ["age", "calls", "bill", "plan"]

def train(d, params):
    prepare = make_column_transformer(
        (SimpleImputer(strategy="median"), ["age", "calls", "bill"]),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["plan"]))
    model = make_pipeline(prepare, HistGradientBoostingClassifier(random_state=0, **params))
    return model.fit(d[INPUTS], d["left"])

def evaluate(model, d):
    return average_precision_score(d["left"], model.predict_proba(d[INPUTS])[:, 1])

side = exam(data)
first, second = (evaluate(train(data[~side], {"max_iter": 60}), data[side]) for _ in range(2))
print(f"{first:.4f} and {second:.4f}: trained twice, same result: {first == second}")
print(f"answering at random: {data[side]['left'].mean():.4f}")
```
```text
0.6129 and 0.6129: trained twice, same result: True
answering at random: 0.2959
```

Due training con gli stessi dati e lo stesso seed danno lo stesso numero, fino alla quarta cifra. È la proprietà che rende possibile tutto il resto: se il risultato cambiasse da solo, non sapresti mai se è merito della tua modifica.

Il punteggio, 0,613, va confrontato con 0,296, quello di chi risponde a caso.

### Passo 5: salvare e decidere

`decide` fa rifare l'esame **anche al modello in uso**. `save` scrive prima un file provvisorio e poi lo rinomina: `os.replace` è un'operazione che o avviene per intero o non avviene, quindi nessuno potrà mai leggere un modello scritto a metà.

```python
import json, os, pathlib, tempfile
import joblib

store = pathlib.Path(tempfile.mkdtemp())                   # the folder of the approved models

def save(model, sheet):
    temporary = store / "writing.joblib"
    joblib.dump(model, temporary)
    os.replace(temporary, store / "model.joblib")          # all or nothing: never half a file
    (store / "sheet.json").write_text(json.dumps(sheet, indent=1))

def decide(new, d, min_gain=0.002):
    if not (store / "model.joblib").exists():
        return True, "first model"
    old, new = evaluate(joblib.load(store / "model.joblib"), d), evaluate(new, d)
    return new > old + min_gain, f"new {new:.3f}, in production {old:.3f}, same exam"

print(decide(train(data[~side], {"max_iter": 60}), data[side]))
```
```text
(True, 'first model')
```

In produzione non c'è ancora niente, quindi il primo modello passa. Gli altri dovranno guadagnarselo.

### Passo 6: la pipeline intera

`run` mette in fila i passi. Proviamo quattro giornate diverse: un primo modello debole, uno migliore, lo stesso di nuovo, e infine i dati rotti.

```python
def run(d, params):
    problems = check(d)
    if problems:
        return "STOPPED   " + "; ".join(problems)
    side = exam(d)
    model = train(d[~side], params)
    good, reason = decide(model, d[side])
    if not good:
        return "REJECTED  " + reason
    save(model, {"score": round(evaluate(model, d[side]), 4), "params": params,
                 "rows": len(d), "data": fingerprint(d)})
    return "APPROVED  " + reason

print(run(data, {"max_iter": 3}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data.assign(age=data["age"] * 12), {"max_iter": 60}))
print((store / "sheet.json").read_text())
```
```text
APPROVED  first model
APPROVED  new 0.624, in production 0.605, same exam
REJECTED  new 0.624, in production 0.624, same exam
STOPPED   age: 6000 values outside 16-110
{
 "score": 0.6238,
 "params": {
  "max_iter": 60,
  "learning_rate": 0.05
 },
 "rows": 6000,
 "data": "25003b287c"
}
```

Due approvati, uno respinto perché non migliora, uno fermato prima ancora di cominciare. Nessuno ha dovuto guardare un grafico.

Sotto c'è la **scheda** del modello in uso: punteggio, impostazioni, numero di righe, impronta dei dati. In un progetto vero aggiungeresti la versione del codice (il commit di Git), la data e il nome di chi ha lanciato il training.

### Passo 7: rilanciare senza fare danni

Il lunedì notte la pipeline si interrompe a metà, il martedì mattina la rilanci. Che cosa succede alle righe già scritte?

```python
warehouse = []                                             # a table where results are written

def publish(day, rows, append):
    if not append:
        warehouse[:] = [r for r in warehouse if r[0] != day]   # first remove that day
    warehouse.extend((day, r) for r in rows)

for append in (True, False):
    warehouse.clear()
    publish("Monday", range(100), append)
    publish("Monday", range(100), append)                  # it had failed halfway: run it again
    print("adding:      " if append else "overwriting: ", len(warehouse), "rows for 100 customers")
```
```text
adding:       200 rows for 100 customers
overwriting:  100 rows for 100 customers
```

![Aggiungere o sovrascrivere](figures/rerun.it.svg)

*Sovrascrivere la giornata intera rende innocuo un secondo tentativo.*

Un'operazione che puoi ripetere senza cambiare il risultato si chiama **idempotente**. Progetta così ogni passo che scrive qualcosa: prima o poi verrà eseguito due volte.

Per eseguirlo: `python learn.py run 42`.

## In produzione

### Come si comincia da un notebook

Non serve riscrivere tutto in una settimana. Un ordine che funziona:

1. riavvia il notebook ed eseguilo dall'inizio alla fine. Se si rompe, hai trovato la prima dipendenza nascosta;
2. trasforma ogni gruppo di celle in una funzione, con ingressi e uscite espliciti;
3. sposta le funzioni in un file `.py` e tieni nel notebook solo i grafici;
4. aggiungi il controllo sui dati, poi l'esame fisso, poi il cancello;
5. solo alla fine scegli uno strumento per farla partire da sola.

Dopo il punto 3 hai già risolto metà dei problemi.

### Chi la fa partire

Un comando va bene finché lo lanci tu. Poi serve un **orchestratore**: un programma che avvia i passi a orari stabiliti, riprova quelli falliti, avvisa qualcuno e mostra a che punto è ogni esecuzione. Con Prefect la nostra pipeline diventerebbe così:

```python
from prefect import flow, task

@task(retries=3, retry_delay_seconds=60)
def load_customers(month): ...

@task
def check_customers(d):
    problems = check(d)
    if problems:
        raise ValueError("; ".join(problems))          # this run is marked as failed

@flow
def monthly_training(month):
    d = load_customers(month)
    check_customers(d)
    model = train_model(d)
    publish_if_better(model, d)
```

Nota dove sono i tentativi automatici: solo sul caricamento, che può fallire perché la rete è lenta. Riprovare un controllo sui dati non serve, i dati resterebbero rotti.

### Quale strumento

| Strumento | Quando ha senso |
|---|---|
| Uno script e `cron` | Un modello, una persona. Funziona più a lungo di quanto si pensi |
| DVC | Vuoi versioni dei dati e caching, legati a Git |
| Airflow, Prefect, Dagster | Molte pipeline, orari, dipendenze tra squadre |
| SageMaker Pipelines, Vertex AI Pipelines | Sei già su quel cloud e i training richiedono macchine grandi |

Parti dal più semplice. Cambiare orchestratore è facile se i passi sono funzioni pulite, quasi impossibile se la logica è sparsa nelle sue configurazioni.

SageMaker Pipelines ha gli stessi pezzi che hai costruito: un passo di elaborazione, uno di training, uno di valutazione, una **condizione** e la registrazione del modello. Cambiano i nomi, non le idee.

### Quando riaddestrare

- **A calendario**, ogni settimana o ogni mese: prevedibile, facile da spiegare.
- **Quando peggiora**: se una metrica scende sotto una soglia. Serve un monitoraggio, tema di una lezione più avanti.
- **Quando cambia il mondo**: un nuovo prodotto, una nuova legge, un nuovo paese.

Comincia dal calendario. Il cancello impedisce che un training di troppo faccia danni.

### Dove tenere i modelli

La cartella `store` qui è provvisoria. In azienda si usa un **model registry**, un archivio in cui ogni versione ha la sua scheda e un'etichetta mobile indica quella in uso. Tornare indietro vuol dire spostare l'etichetta, non riaddestrare. Lo incontrerai nella prossima lezione con MLflow.

## Errori tipici

**I controlli avvisano ma non fermano.** Un messaggio tra mille righe di log non lo legge nessuno. Se una regola conta, deve bloccare. Se non conta, toglila.

**Regole troppo strette.** Se la pipeline si ferma ogni settimana per niente, qualcuno disattiverà i controlli. Scegli gli intervalli guardando almeno un anno di dati.

**Il modello vecchio con il suo vecchio voto.** Confrontare 0,624 di oggi con 0,619 di un mese fa mescola la qualità dei modelli con la difficoltà dell'esame. Stesso esame per tutti e due.

**L'esame invecchia.** Dopo un anno i clienti dell'esame non somigliano più a quelli attuali. Con l'hash i nuovi clienti ci entrano da soli, ma ricordati di togliere quelli troppo vecchi.

**Passi che si parlano di nascosto.** Il training legge un file che un altro passo ha scritto "per comodità". Funziona finché l'ordine non cambia. Quello che serve si passa in modo esplicito.

**Versioni delle librerie non fissate.** Stesso codice, stessi dati, risultato diverso: qualcuno ha aggiornato scikit-learn. Blocca le versioni e scrivile nella scheda.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Pipeline | Una sequenza di passi che si avvia con un solo comando |
| DAG | I passi e le loro dipendenze, senza giri chiusi |
| Contratto sui dati | L'elenco di ciò che ti aspetti dai dati in arrivo |
| Hash | Una funzione che trasforma un testo in un codice, sempre lo stesso |
| Impronta (fingerprint) | Un codice breve che identifica una versione dei dati |
| Quality gate | La condizione che un modello deve superare per essere pubblicato |
| Caching | Riusare un risultato già calcolato se niente è cambiato |
| Idempotente | Che dà lo stesso risultato anche se eseguito più volte |
| Orchestratore | Il programma che avvia, riprova e sorveglia i passi |
| Model registry | L'archivio dei modelli, con versioni e schede |

## Esercizio: Rieseguire solo quello che è cambiato

Una piccola pipeline che ricorda i risultati già calcolati.

- **`fingerprint`** calcola l'impronta di un passo a partire dal codice della funzione, dai parametri e dalle impronte dei passi precedenti. Se cambia anche solo uno dei tre, l'impronta cambia. *Suggerimento: `inspect.getsource(fn)` dà il testo della funzione, e `json.dumps(..., sort_keys=True)` rende irrilevante l'ordine dei parametri.*
- **`Pipeline.run`** restituisce il risultato di un passo. Se la sua impronta è già in archivio lo rilegge dal disco, altrimenti esegue prima i passi da cui dipende. Aggiunge a `executed` il nome di ogni passo eseguito davvero. *Suggerimento: calcola prima tutte le impronte, senza eseguire niente; solo dopo decidi che cosa serve.*

Due casi da gestire. Se A dipende da B e B da A, la funzione deve sollevare un `ValueError` invece di girare all'infinito. E un passo che si interrompe a metà non deve lasciare un file rovinato: scrivi in un file temporaneo e rinominalo solo alla fine.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 42
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Con `hash(c) mod 10`, quali valori assegneresti a un esame del 30%? Che cosa succede a chi era nell'esame del 10% se in seguito lo allarghi? *Suggerimento: se l'esame del 10% è il gruppo 0, usa 0, 1 e 2: i vecchi restano dentro.*
2. **Una regola in più.** Aggiungi a `check` una regola sulla percentuale di disdette: se è sotto il 10% o sopra il 60% la pipeline si ferma. *Suggerimento: `d["left"].mean()`, ma solo se la colonna esiste.*
3. **Il passo indietro.** Fai in modo che `save` conservi anche il modello precedente, e scrivi una funzione `rollback()`. *Suggerimento: rinomina `model.joblib` in `previous.joblib` prima di scrivere quello nuovo.*
4. **Non peggiorare per nessuno.** Rendi il cancello più severo: il modello nuovo non deve perdere più di 0,03 in nessuno dei tre piani. *Suggerimento: un ciclo su `d["plan"].unique()` che chiama `evaluate` su ogni gruppo.*

**Hai finito quando** un'altra persona scarica il tuo progetto, lancia un solo comando e ottiene lo stesso punteggio, e quando rovini di proposito un file la pipeline si ferma con un messaggio che si capisce.

## Mettiti alla prova

**1. La colonna età arriva in mesi invece che in anni. Che cosa succede senza controlli sui dati?**

- **A.** Python si ferma con un errore
- **B.** Il modello corregge da solo l'unità di misura
- **C.** Il training va a buon fine e il modello nuovo è peggiore, senza nessun avviso

<details>
<summary>Risposta</summary>

**C.** Per il codice 480 è un numero come un altro. Serve una regola che dica quali valori hanno senso.

</details>

**2. Perché dividere i clienti con un hash del codice cliente e non a caso?**

- **A.** Perché così un cliente resta per sempre nello stesso gruppo, anche quando ne arrivano altri
- **B.** Perché l'hash è più veloce
- **C.** Perché i gruppi vengono esattamente uguali

<details>
<summary>Risposta</summary>

**A.** Nella lezione, con la divisione casuale 1.901 clienti su 6.000 cambiano gruppo quando i dati crescono. Con l'hash nessuno.

</details>

**3. Il modello nuovo ha ottenuto 0,624 e quello in produzione, un mese fa, 0,619. Lo pubblichi?**

- **A.** Sì, è più alto
- **B.** Prima fai rifare l'esame a tutti e due, sugli stessi dati di oggi
- **C.** No, mai cambiare un modello che funziona

<details>
<summary>Risposta</summary>

**B.** Due punteggi presi su esami diversi non si confrontano: forse questo mese l'esame era più facile.

</details>

**4. Un passo che scrive i risultati si interrompe a metà e viene rilanciato. Come eviti le righe doppie?**

- **A.** Scrivendo sempre in fondo alla tabella
- **B.** Chiedendo a qualcuno di cancellarle a mano
- **C.** Facendo in modo che riscriva da capo la porzione di quel giorno

<details>
<summary>Risposta</summary>

**C.** Un'operazione idempotente dà lo stesso risultato se la esegui una volta o dieci.

</details>

**5. Che cosa contiene la scheda salvata accanto al modello?**

- **A.** Solo la data
- **B.** Punteggio, impostazioni, impronta dei dati, versione del codice: quello che serve per rifarlo
- **C.** Una copia di tutti i dati

<details>
<summary>Risposta</summary>

**B.** Tra sei mesi qualcuno chiederà perché il modello ha deciso così. Senza scheda non puoi rispondere.

</details>

## Per approfondire

- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [DVC: Data Pipelines](https://dvc.org/doc/start/data-pipelines/data-pipelines)
- [Prefect: Quickstart](https://docs.prefect.io/v3/get-started/quickstart)

---

[← 41. Model serving: mettere un modello a disposizione di un'app](../../07-computer-vision-in-production/41-model-serving/README.it.md) &nbsp;·&nbsp; [43. Esperimenti: tenerne traccia e confrontarli bene →](../43-experiment-tracking/README.it.md)
