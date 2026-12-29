[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# MLOps: tenere in vita un modello per anni

Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/53-mlops/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/mlops)

## A cosa serve

Un'azienda ha un modello che legge le cifre scritte a mano sui moduli. L'ha addestrato una persona, sul suo portatile, due anni fa. Funzionava al 93%. Oggi i clienti si lamentano. Le domande arrivano una dopo l'altra:

- *Con quali dati è stato addestrato?* C'è una cartella che si chiama `dati_finali_v2_ok`.
- *Possiamo rifarlo?* La persona che l'ha fatto ha cambiato lavoro.
- *Quando ha cominciato a peggiorare?* Non lo sa nessuno.
- *Possiamo tornare alla versione di prima?* Quale versione di prima?

Nessuna di queste domande riguarda la matematica del modello. Riguardano tutto quello che gli sta intorno, e si chiama **MLOps**: l'insieme di pratiche per costruire, pubblicare e far durare i modelli. Il nome unisce *machine learning* e *operations*, il lavoro di chi tiene in funzione i sistemi.

Molti pezzi li hai già costruiti: pipeline, registro degli esperimenti, container, CI/CD, controllo del drift. In questa lezione li metti insieme in un ciclo unico, in piccolo, e vedi che cosa succede in due anni di vita di un modello.

## Come funziona

### Tre cose che cambiano

In un programma normale cambia il codice. Se il codice è lo stesso, il programma fa le stesse cose. Con il machine learning le cose che cambiano sono tre:

| Che cosa cambia | Esempio | Che cosa serve |
|---|---|---|
| Il codice | Una nuova trasformazione delle immagini | Git, come sempre |
| I dati | 200 foto in più, un'etichetta corretta | Una versione anche per i dati |
| Il mondo | La camera si sporca, i clienti cambiano | Qualcuno che controlla di continuo |

La terza è la più insidiosa: **un modello peggiora anche se nessuno lo tocca.**

### Il ciclo

![Un modello online è un giro che non si ferma](figures/cycle.it.svg)

*Ogni passaggio lascia una traccia che serve a quello dopo.*

Il punto non è automatizzare tutto. È che ogni passaggio si possa ripetere, controllare e annullare.

### Versionare i dati

Salvare una copia dei dati a ogni modifica costa troppo spazio, e una cartella `v2` non dice che cosa è cambiato. La soluzione è l'**hash**: una funzione che riduce un file, grande quanto vuoi, a un codice breve. Se cambia anche un solo byte, il codice cambia completamente. È l'impronta digitale del file.

Un dataset diventa una lista: nome del file, impronta. L'impronta della lista è la versione del dataset. Con due liste sai subito che cosa è stato aggiunto, tolto o modificato, e i file uguali si conservano una volta sola.

### La ricetta di un modello

Un modello è il risultato di tre ingredienti:

$$\text{modello} = \text{training}(\text{codice},\ \text{dati},\ \text{impostazioni})$$

Se conservi le tre versioni, puoi rifarlo. Se ne manca una, hai un file di pesi che nessuno saprà più spiegare.

### Il registro

Il **model registry** è l'archivio dei modelli pronti, numerati, ognuno con la sua scheda. La parte utile sono gli **alias**, cioè nomi che si possono spostare. L'applicazione chiede sempre `champion`. Oggi `champion` è la versione 1, domani la 3. Se la 3 dà problemi, lo riporti sulla 1 in un secondo, senza ripubblicare l'applicazione.

### Quando riaddestrare

Ci sono tre strategie:

- **a calendario**: ogni mese, ogni sei mesi. Semplice da organizzare;
- **quando arrivano dati**: ogni 5.000 nuove etichette, per esempio;
- **quando un segnale peggiora**: scende la precisione o la sicurezza media del modello.

Riaddestrare ha un costo: qualcuno deve etichettare, qualcosa può andare storto. Lo misuriamo tra poco.

## Scriviamo il codice

### Passo 1: l'impronta di un dataset

Usiamo le piccole foto di cifre di scikit-learn. `stamp` calcola l'impronta con SHA-256 e tiene i primi 8 caratteri. Tra gennaio e febbraio arrivano 200 foto, e qualcuno corregge un'etichetta.

```python
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

def stamp(*things):
    """A short code that changes if even one byte changes"""
    h = hashlib.sha256()
    for t in things:
        is_photo = isinstance(t, np.ndarray)
        h.update(t.tobytes() if is_photo else json.dumps(t, sort_keys=True).encode())
    return h.hexdigest()[:8]

X, y = load_digits(return_X_y=True)
X = X / 16                                                       # 8 x 8 photos of digits
photos = {f"img_{i:04}.png": (X[i], int(y[i])) for i in range(len(X))}

def snapshot(photos):
    """The version of a dataset: one stamp per photo with its label, and one for the whole list"""
    files = {name: stamp(x, label) for name, (x, label) in photos.items()}
    return {"version": stamp(files), "files": files}

def changes(old, new):
    a, b = old["files"], new["files"]
    return {"added": len(b.keys() - a.keys()), "removed": len(a.keys() - b.keys()),
            "modified": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}

january = snapshot({k: v for k, v in photos.items() if k < "img_0600"})
fixed = {k: v for k, v in photos.items() if k < "img_0800"}
fixed["img_0123.png"] = (fixed["img_0123.png"][0], 9)            # someone corrects a label
february = snapshot(fixed)
print("january ", january["version"], len(january["files"]), "photos")
print("february", february["version"], len(february["files"]), "photos", changes(january, february))
```
```text
january  2d3dc430 600 photos
february d0e44e97 800 photos {'added': 200, 'removed': 0, 'modified': ['img_0123.png']}
```

Una sola etichetta corretta su 800, e la vediamo per nome: `img_0123.png`. In una cartella nessuno se ne sarebbe accorto.

### Passo 2: la ricetta e il risultato

`train` restituisce il modello insieme alla sua scheda. Nota `sorted(photos)`: l'ordine dei file può cambiare da un computer all'altro, e con lui il risultato.

```python
def train(photos, C=0.1, seed=0):
    names = sorted(photos)                                       # always in the same order
    x, t = np.stack([photos[n][0] for n in names]), np.array([photos[n][1] for n in names])
    model = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x, t)
    recipe = {"data": snapshot(photos)["version"], "code": "a41f9c",
              "settings": {"C": C, "seed": seed}}
    return model, recipe | {"recipe": stamp(recipe), "weights": stamp(model.coef_.round(6))}

first = {k: v for k, v in photos.items() if k < "img_0600"}
for name, card in (("monday ", train(first)[1]), ("tuesday", train(first)[1]),
                   ("other C", train(first, C=1)[1])):
    print(name, {k: card[k] for k in ("data", "recipe", "weights")})
```
```text
monday  {'data': '2d3dc430', 'recipe': 'df49190e', 'weights': 'a489f91d'}
tuesday {'data': '2d3dc430', 'recipe': 'df49190e', 'weights': 'a489f91d'}
other C {'data': '2d3dc430', 'recipe': 'ff4f1092', 'weights': '7e79f957'}
```

![Stessi ingredienti, stesso modello](figures/recipe.it.svg)

*Lunedì e martedì escono pesi identici. Cambia un'impostazione e cambia tutto.*

Con una regressione logistica i pesi escono uguali fino all'ultima cifra. Con una rete su GPU no: alcune operazioni in parallelo sommano in ordine diverso. In quel caso l'obiettivo realistico è un altro, cioè ottenere **le stesse prestazioni** con gli stessi ingredienti.

### Passo 3: il mondo cambia

Simuliamo una camera che invecchia: ogni mese un po' meno luce, e una macchia che cresce sul lato destro della lente. Il modello è sempre lo stesso.

```python
rng = np.random.default_rng(0)
LAST = 24                                                        # months of life of the product

def camera(month, n=300):
    """Photos of that month: the light gets weaker and a stain grows on the right of the lens"""
    i = rng.choice(len(X), n, replace=False)
    stain = np.tile(np.linspace(0, 1, 8) ** 2, 8) * 0.05 * month
    return X[i] * (1 - 0.02 * month) + stain + rng.normal(0, 0.1, (n, 64)), y[i]

def score(model, month):
    x, t = camera(month, 1000)
    return model.score(x, t)

start = LogisticRegression(C=0.1, max_iter=500).fit(*camera(0, 1000))
by_month = {m: f"{score(start, m):.0%}" for m in (0, 6, 12, 18, 24)}
print("never touched again, right answers by month:", by_month)
```
```text
never touched again, right answers by month: {0: '93%', 6: '93%', 12: '85%', 18: '72%', 24: '56%'}
```

![Un modello che nessuno tocca peggiora da solo](figures/drift.it.svg)

*Per sei mesi non succede niente. È il motivo per cui nessuno controlla.*

### Passo 4: ogni quanto riaddestrare?

Proviamo quattro regole per due anni. Ogni training richiede 1.000 foto nuove con l'etichetta. L'ultima regola è la più interessante: guarda la **sicurezza media** del modello, che si calcola senza etichette, e riaddestra quando scende di 8 punti.

```python
def life(when):
    """Two years with a rule for retraining. Every training costs 1,000 photos to label"""
    model, seen, done, last = start, [], [], 0
    base = start.predict_proba(camera(0)[0]).max(1).mean()       # average confidence when new
    for month in range(1, LAST + 1):
        x, t = camera(month)
        seen.append(model.score(x, t))
        sure = model.predict_proba(x).max(1).mean()              # no labels needed to know this
        if when(month, last, base - sure):
            model = LogisticRegression(C=0.1, max_iter=500).fit(*camera(month, 1000))
            base = model.predict_proba(camera(month)[0]).max(1).mean()
            last = month; done.append(month)
    return np.mean(seen), min(seen), done

rules = {"never": lambda month, last, drop: False,
         "every month": lambda month, last, drop: True,
         "every 6 months": lambda month, last, drop: month - last >= 6,
         "when confidence drops": lambda month, last, drop: drop > 0.08}
two_years = {name: life(rule) for name, rule in rules.items()}
for name, (average, worst, done) in two_years.items():
    print(f"{name:<22} average {average:.1%}, worst month {worst:.0%},",
          f"photos to label {1000 * len(done):,}")
```
```text
never                  average 81.0%, worst month 49%, photos to label 0
every month            average 92.1%, worst month 88%, photos to label 24,000
every 6 months         average 91.9%, worst month 87%, photos to label 4,000
when confidence drops  average 91.6%, worst month 87%, photos to label 3,000
```

![Riaddestrare più spesso costa molto e serve poco](figures/policies.it.svg)

*Tra tre training e ventiquattro c'è mezzo punto di differenza.*

Non fare niente costa caro: nel mese peggiore il modello sbaglia una volta su due. Ma riaddestrare ogni mese costa 24.000 etichette e rende mezzo punto in più di chi riaddestra tre volte. La regola giusta dipende da quanto in fretta cambia il tuo mondo, e lo scopri con una simulazione come questa sui tuoi dati passati.

Attento però alla sicurezza: è un indizio. Un modello può essere sicurissimo e sbagliare, quindi ogni tanto servono comunque etichette vere.

### Passo 5: il ciclo intero, con un incidente

`Registry` numera i modelli, sposta gli alias e scrive un diario. `cycle` fa tutta la catena: addestra, esamina, decide. Alla fine del primo anno arrivano 800 foto nuove, ma chi le ha etichettate ha sbagliato il 70% delle volte. Vediamo se il sistema se ne accorge.

```python
class Registry:
    """Numbered models with their card. Two names move: champion is the one in use"""
    def __init__(self): self.models, self.names, self.diary = {}, {}, []
    def add(self, model, card):
        n = len(self.models) + 1
        self.models[n] = (model, card)
        return n
    def point(self, name, n, why):
        self.diary.append((name, self.names.get(name), n, why))
        self.names[name] = n
    def back(self, name="champion"):
        old = next(before for who, before, _, _ in reversed(self.diary) if who == name)
        self.point(name, old, "rollback")
    def get(self, name="champion"): return self.models[self.names[name]]

def cycle(reg, photos, exam, why):
    """Train, examine, decide: the whole chain, with nobody typing commands"""
    n = reg.add(*train(photos))
    x, t = exam
    new = reg.models[n][0].score(x, t)
    old = reg.get()[0].score(x, t) if "champion" in reg.names else 0
    if new > old + 0.01:
        reg.point("champion", n, why)
        return f"version {n}: {old:.1%} -> {new:.1%}, promoted"
    return f"version {n}: {old:.1%} -> {new:.1%}, refused"

def collect(month, n, prefix, spoiled=0.0):
    x, t = camera(month, n)
    t = np.where(rng.random(n) < spoiled, (t + 1) % 10, t)       # labels written wrong
    return {f"{prefix}_{i:04}.png": (x[i], int(t[i])) for i in range(n)}

reg, data = Registry(), collect(0, 800, "m00")
print(cycle(reg, data, camera(0, 1000), "first release"))
exam = camera(12, 1000)
broken = data | collect(12, 800, "m12", spoiled=0.7)
print(cycle(reg, broken, exam, "one year later"))
data = data | collect(12, 800, "m12")
print(cycle(reg, data, exam, "one year later, labels checked"))
reg.back()
print("in use after the rollback:", reg.names, "|", len(reg.diary), "lines in the diary")
```
```text
version 1: 0.0% -> 92.8%, promoted
version 2: 86.4% -> 81.0%, refused
version 3: 86.4% -> 94.6%, promoted
in use after the rollback: {'champion': 1} | 3 lines in the diary
```

![La versione 2 non è mai arrivata agli utenti](figures/registry.it.svg)

*Il diario racconta chi è stato in uso, quando e perché.*

Il confronto è fatto **sullo stesso esame**, con foto di adesso e etichette controllate. Il modello vecchio, che un anno prima faceva il 92,8%, ora fa l'86,4%. La versione 2 scende all'81% e viene rifiutata. La 3, con le etichette sistemate, arriva al 94,6%.

Se l'esame avesse usato le stesse etichette sbagliate, la versione 2 sarebbe sembrata ottima. **L'esame deve essere indipendente dal training**, anche nelle persone che etichettano.

### Passo 6: da una risposta ai dati, e ritorno

Il **lineage** è la catena che collega dati, codice, modello e risposte. Si percorre in due direzioni.

```python
log = []
sets = {snapshot(d)["version"]: snapshot(d)["files"] for d in (broken, data)}
reg.point("champion", 3, "back to the good one")

def answer(x):
    model, card = reg.get()
    digit = int(model.predict([x])[0])
    out = {"id": len(log) + 1, "version": reg.names["champion"], "digit": digit}
    log.append(out | {"photo": stamp(x)})
    return out

print(answer(camera(12, 1)[0][0]))
card = reg.models[log[-1]["version"]][1]
print("backwards: answer 1 <- version", log[-1]["version"], "<- code", card["code"],
      "<- data", card["data"], f"({len(sets[card['data']])} photos)")
gone = "m12_0007.png"
print("forwards:", gone, "is inside versions",
      [n for n, (_, c) in reg.models.items() if gone in sets.get(c["data"], {})])
```
```text
{'id': 1, 'version': 3, 'digit': 4}
backwards: answer 1 <- version 3 <- code a41f9c <- data 9ff83079 (1600 photos)
forwards: m12_0007.png is inside versions [2, 3]
```

![La catena si percorre nei due sensi](figures/trace.it.svg)

*All'indietro per spiegare, in avanti per sapere chi è coinvolto.*

- **All'indietro:** "perché ha risposto 4 a questo cliente?". Versione 3, codice a41f9c, quelle 1.600 foto.
- **In avanti:** "questa foto va cancellata, dove è finita?". Nelle versioni 2 e 3.

Il prezzo è scrivere una riga per ogni risposta. Nel registro va l'impronta della foto, non la foto: così puoi riconoscerla senza conservarla.

### Passo 7: stiamo migliorando come squadra?

Per ultimo misuriamo il processo. Da quando una versione è pronta, quanto aspetta? Quante pubblicazioni rompono qualcosa? In quanto tempo si rimedia? Sono le domande delle metriche **DORA**, nate per il software normale.

```python
releases = [  # ready on day, online on day, broke something?, hours to fix it
    (0, 9, False, 0), (12, 30, True, 52), (40, 44, False, 0), (50, 51, False, 0),
    (55, 56, True, 1), (60, 60, False, 0), (63, 64, False, 0), (70, 70, False, 0)]
for name, part in (("first four", releases[:4]), ("last four ", releases[4:])):
    wait = np.median([b - a for a, b, _, _ in part])
    broke = [h for _, _, bad, h in part if bad]
    print(f"{name}: one every {(part[-1][1] - part[0][1]) / 3:.0f} days, waiting {wait:.1f} days,",
          f"broken {len(broke) / len(part):.0%}, back in {np.mean(broke):.0f} h")
```
```text
first four: one every 14 days, waiting 6.5 days, broken 25%, back in 52 h
last four : one every 5 days, waiting 0.5 days, broken 25%, back in 1 h
```

Le pubblicazioni che rompono qualcosa sono rimaste una su quattro. Ma adesso si torna indietro in un'ora invece che in due giorni, perché c'è il rollback. Con quattro pubblicazioni per gruppo i numeri sono solo indicativi: guardali come tendenza, su mesi.

Per eseguirlo: `python learn.py run 53`.

## In produzione

### Gli strumenti, un pezzo alla volta

| Pezzo | Strumenti comuni | Il minimo per cominciare |
|---|---|---|
| Versione dei dati | DVC, lakeFS, tabelle con versioni come Delta e Iceberg | Una lista di impronte in Git |
| Esperimenti | MLflow, Weights & Biases | MLflow in locale |
| Registro dei modelli | MLflow, i registri dei cloud | Una cartella numerata più un file con gli alias |
| Pipeline | Airflow, Prefect, Dagster, Kubeflow | Uno script lanciato da un orario fisso |
| Pubblicazione | GitHub Actions, GitLab CI | La stessa cosa |
| Monitoraggio | Prometheus e Grafana, Evidently | Un controllo al giorno e una mail |

Con DVC i file grandi stanno in un archivio, per esempio S3, e in Git finisce solo l'impronta:

```bash
dvc init
dvc add data/photos                    # writes data/photos.dvc: a few lines with the fingerprint
git add data/photos.dvc data/.gitignore
git commit -m "800 photos, label of img_0123 fixed"
dvc push                               # the photos go to the shared storage

git checkout v1.2 && dvc checkout      # code and data as they were in version 1.2
```

Con MLflow gli alias funzionano come i nostri:

```python
import mlflow
from mlflow import MlflowClient

client = MlflowClient()
client.set_registered_model_alias("digits", "champion", 3)       # version 3 is now in use
model = mlflow.pyfunc.load_model("models:/digits@champion")      # what the application asks for
```

### A che livello sei?

Una scala molto usata, proposta da Google, ha tre gradini:

- **Livello 0, tutto a mano.** Notebook, un file di pesi consegnato a chi sviluppa. Pochi aggiornamenti all'anno, nessun controllo dopo la pubblicazione.
- **Livello 1, la pipeline è automatica.** Non si consegna più un modello, ma il processo che lo produce. Il training riparte da solo con dati nuovi.
- **Livello 2, è automatico anche cambiare la pipeline.** Ogni modifica al codice passa da test e CI/CD. Serve a chi ha molti modelli e molte persone.

**Non tutti devono arrivare al livello 2.** Un modello aggiornato due volte l'anno sta benissimo con uno script, un registro e un controllo mensile. Parti dal problema che ti fa più male.

### L'ordine che consiglio

1. Il training parte con **un solo comando**, su un computer pulito.
2. Dati, codice e impostazioni di ogni modello sono scritti da qualche parte.
3. C'è un esame fisso, e un modello nuovo va online solo se lo supera.
4. Sai tornare indietro in cinque minuti, e **l'hai provato**.
5. Un avviso arriva quando la qualità scende.
6. Solo adesso, il training automatico.

Molti fanno il contrario: partono dal punto 6 e pubblicano in automatico modelli che nessuno controlla.

### Chi fa che cosa

Le persone cambiano, i modelli restano. Ogni modello in uso ha bisogno di **un nome di persona** come responsabile, e di una pagina che risponda a poche domande: a che cosa serve, con quali dati è fatto, dove sbaglia, come si spegne, chi si chiama di notte. Quest'ultima parte si chiama **runbook**.

### Un caso, dall'inizio alla fine

L'azienda dei moduli. Il caso e i numeri sono inventati, i passaggi sono quelli tipici.

1. **Prima settimana, l'archeologia.** Si ritrovano metà dei dati. Il modello originale non si può rifare: diventa la versione 1, con una nota onesta.
2. **Seconda settimana, l'esame.** 1.000 moduli recenti, letti da due persone. Il modello in uso fa l'86%, non il 93% scritto nella documentazione.
3. **Terza settimana, un comando solo.** Dati con DVC, esperimenti e registro con MLflow, tutto in un container.
4. **Quarta settimana, il nuovo modello.** 95% sull'esame. Va online per il 10% dei moduli, poi per tutti.
5. **Dopo tre mesi** la sicurezza media scende di colpo. Non è il modello: una sede ha cambiato scanner. Si raccolgono 500 moduli da lì e si riaddestra.
6. **Dopo un anno:** cinque aggiornamenti, un rollback durato 4 minuti, nessuna telefonata a chi ha cambiato lavoro.

## Errori tipici

- **Comprare la piattaforma prima di avere il problema.** Sei strumenti nuovi per un modello solo diventano sei cose da mantenere. Aggiungine uno quando senti la mancanza.
- **Versionare i dati e non le etichette.** Le foto sono le stesse, le etichette cambiano ogni settimana. L'impronta deve comprenderle entrambe.
- **Un rollback mai provato.** Il giorno in cui serve si scopre che la versione vecchia vuole un formato di input diverso. Provalo ogni pochi mesi.
- **Tornare indietro solo con il modello.** Se è cambiata anche la preparazione dei dati, devono tornare indietro insieme.
- **Il modello che si addestra sulle proprie risposte.** Se le sue previsioni diventano le etichette di domani, gli errori si rinforzano a ogni giro. Una parte delle etichette deve arrivare da persone.
- **Avvisi che nessuno legge.** Dieci mail al giorno equivalgono a nessuna. Ogni avviso deve avere un destinatario e un'azione.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| MLOps | Le pratiche per costruire, pubblicare e far durare i modelli |
| Hash | Un codice breve che cambia se cambia il file: la sua impronta |
| Versione dei dati | L'impronta di tutti i file e delle etichette in un certo momento |
| Model registry | L'archivio dei modelli pronti, numerati e con una scheda |
| Alias | Un nome che si può spostare da una versione all'altra |
| Champion | Il modello in uso; chi vuole sostituirlo si chiama challenger |
| Lineage | La catena che collega dati, codice, modello e risposte |
| Rollback | Tornare alla versione precedente |
| DORA | Misure su quanto spesso, in fretta e bene si pubblica |
| Runbook | Le istruzioni per quando qualcosa si rompe |

## Esercizio: Un registro che sa tornare indietro

Costruisci il cuore di un sistema MLOps: versioni dei dati, un registro dei modelli, un cancello e la catena che collega tutto.

- **`fingerprint`** riduce un dataset a un codice breve. Lo stesso contenuto deve dare lo stesso codice, qualunque sia l'ordine dei file. *Suggerimento: ordina i nomi, e passa a `hashlib.sha256` nome e contenuto di ognuno. Metti la lunghezza davanti a ogni pezzo, altrimenti "ab" + "c" e "a" + "bc" sembrano uguali.*
- **`changes`** dice che cosa è stato aggiunto, tolto e modificato. *Suggerimento: lavora con gli insiemi dei nomi.*
- **`Registry.register`** e **`Registry.champion`** numerano le versioni e dicono quale è in uso. *Suggerimento: tieni una lista `history` delle versioni messe in uso. L'ultima è quella attuale.*
- **`Registry.promote`** mette in uso una versione solo se supera quella attuale di almeno `margin`. Il primo modello passa sempre.
- **`Registry.rollback`** torna alla versione usata prima. Farlo due volte di fila deve tornare indietro di due, non rimbalzare. *Suggerimento: togli l'ultimo elemento da `history`.*
- **`Registry.affected_by`** dice quali versioni sono state addestrate con un certo file. *Suggerimento: è la domanda che ti fanno quando qualcuno chiede di cancellare i suoi dati.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 53
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **L'impronta.** Cambia un solo pixel di una foto e calcola di nuovo `stamp`. Quante delle 8 cifre cambiano? *Suggerimento: è voluto, due file quasi uguali devono avere impronte diversissime.*
2. **Una quinta regola.** Riaddestra ogni sei mesi **oppure** quando la sicurezza scende. Quante etichette costa, e quanto rende? *Suggerimento: è una riga in più in `rules`, con un `or`.*
3. **Uno scarto improvviso.** Modifica `camera` in modo che al mese 10 la luce cali di colpo del 40%. Quale delle regole se ne accorge prima? *Suggerimento: guarda il mese peggiore, non la media.*
4. **Cancellare per davvero.** Scrivi una funzione che, dato il nome di una foto, la toglie dai dati, riaddestra e sposta l'alias, ma solo se l'esame va bene. *Suggerimento: hai già tutti i pezzi, sono `cycle` e il lineage.*

**Hai finito quando** un tuo modello si può rifare con un solo comando su un altro computer, ha una scheda con dati, codice e impostazioni, viene rifiutato se peggiora, e hai cronometrato un rollback sotto i cinque minuti.

## Mettiti alla prova

**1. Hai salvato codice e pesi del modello, ma non sai con quali dati è stato addestrato. Che cosa perdi?**

- **A.** Niente, i pesi bastano
- **B.** La possibilità di rifarlo uguale e di spiegare i suoi errori
- **C.** Solo un po' di spazio su disco

<details>
<summary>Risposta</summary>

**B.** Un modello è il risultato di codice, dati e impostazioni. Se ne manca uno, non puoi più ricostruirlo.

</details>

**2. Un modello nuovo arriva in automatico ogni notte. Quando deve andare online?**

- **A.** Sempre, è più recente
- **B.** Mai senza una riunione
- **C.** Quando supera quello in uso sullo stesso esame

<details>
<summary>Risposta</summary>

**C.** Più recente non vuol dire migliore: nella lezione le etichette sbagliate fanno scendere dall'86,4% all'81%.

</details>

**3. A che cosa serve un nome come "champion" nel registro dei modelli?**

- **A.** A cambiare il modello in uso, o a tornare indietro, senza toccare l'applicazione
- **B.** A dare un premio al modello migliore
- **C.** A comprimere i pesi

<details>
<summary>Risposta</summary>

**A.** L'applicazione chiede sempre "champion". Tu decidi a quale versione corrisponde.

</details>

**4. Nella simulazione, riaddestrare ogni mese dà il 92,1% e riaddestrare ogni sei mesi il 91,9%. Che cosa scegli?**

- **A.** Ogni mese, è più alto
- **B.** Dipende dal costo: 24.000 foto da etichettare contro 4.000
- **C.** Mai, la differenza è piccola

<details>
<summary>Risposta</summary>

**B.** Due decimi di punto in cambio di 20.000 etichette in più. Quasi sempre non conviene.

</details>

**5. Un cliente chiede di cancellare le sue foto. Qual è la prima cosa che devi sapere?**

- **A.** Quanto pesano
- **B.** Quante persone usano il modello
- **C.** In quali versioni dei dati e in quali modelli sono finite

<details>
<summary>Risposta</summary>

**C.** Senza il lineage non puoi rispondere, e non sai nemmeno quali modelli rifare.

</details>

## Per approfondire

- [Google Cloud: MLOps levels and pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [DVC: data versioning](https://dvc.org/doc/start/data-management/data-versioning)
- [DORA: software delivery metrics](https://dora.dev/guides/dora-metrics/)

---

[← 52. Drift: accorgersi che il mondo è cambiato](../52-drift-monitoring/README.it.md) &nbsp;·&nbsp; [54. Leggere un paper e rifarne l'esperimento →](../../09-towards-a-senior-role/54-reading-papers/README.it.md)
