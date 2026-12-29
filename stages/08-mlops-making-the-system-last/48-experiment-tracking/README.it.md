[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# Esperimenti: tenerne traccia e confrontarli bene

Dopo trenta prove nessuno ricorda quale fosse la migliore, né perché. Costruisci un registro, impari a cercare le impostazioni con metodo e a distinguere un miglioramento vero da un colpo di fortuna.

[English](README.md) · Italiano &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/48-experiment-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/experiment-tracking)

## A cosa serve

Venerdì sera hai ottenuto l'89%. Lunedì riprovi e viene 86%. Hai cambiato qualcosa? Il learning rate, forse. O la versione dei dati. O niente, ed era fortuna.

Costruire un modello vuol dire fare decine di prove: un'altra feature, un altro algoritmo, un'altra impostazione. Senza un registro, dopo la decima non sai più che cosa hai provato. E c'è un rischio peggiore di dimenticare: **convincersi** di aver trovato un miglioramento che non esiste. Se provi abbastanza cose, una sembrerà funzionare per puro caso.

Questa lezione tratta gli esperimenti come fanno gli scienziati: si scrive prima che cosa ci si aspetta, si cambia una cosa, si misura, si annota tutto. Imparerai:

- a costruire un registro con un database che sta in un file;
- a cercare le impostazioni migliori senza provarle tutte;
- a capire quanto il vincitore deve alla fortuna;
- a confrontare due modelli in modo onesto.

## Come funziona

### Che cosa annotare

![La scheda di un esperimento](figures/card.it.svg)

*Tre domande: che cosa volevo capire, che cosa ho usato, che cosa ho deciso.*

La prima riga è la più trascurata. L'**ipotesi** si scrive **prima** di vedere il risultato: "secondo me il boosting batte la foresta, perché le relazioni sono complicate". Se il risultato ti contraddice, hai imparato qualcosa. Se scrivi la spiegazione dopo, andrà bene con qualsiasi numero.

Le tre righe blu servono a rifare l'esperimento: codice, dati, impostazioni. Il **seed** è il numero che inizializza il generatore casuale. L'ultima riga è la decisione: tra tre mesi vorrai sapere non solo i numeri, ma che cosa ne avete concluso.

### Parametri e iperparametri

I **parametri** li trova l'algoritmo durante il training: i pesi, le domande degli alberi. Gli **iperparametri** li scegli tu prima: il learning rate, la profondità degli alberi, quanti usarne. Cercarli si chiama **tuning**.

### Una scala che moltiplica

Alcuni iperparametri si ragionano per rapporti. Tra 0,001 e 0,01 c'è una differenza enorme, tra 0,901 e 0,91 nessuna. Per questo si sceglie a caso l'**esponente**, non il valore:

$$
\eta = 10^{\,u}
\qquad \text{con } u \text{ a caso tra } -4 \text{ e } 0
$$

$\eta$ (eta) è il learning rate. Con $u = -4$ vale 0,0001, con $u = -2$ vale 0,01, con $u = 0$ vale 1.

![Learning rate scelti su due scale](figures/scales.it.svg)

*Sulla scala normale quasi tutte le prove finiscono tra 0,1 e 1. Su quella logaritmica coprono tutto lo spazio.*

### Griglia o caso

Con due iperparametri viene naturale una **griglia**: tre valori dell'uno per tre dell'altro, nove prove. Ma di solito conta soprattutto uno dei due, e non sai quale.

![Nove prove con la griglia e a caso](figures/gridrandom.it.svg)

*La curva sopra mostra quanto è buono ogni learning rate. La griglia ne prova tre e manca il picco. A caso se ne provano nove.*

Per questo la **random search** è un buon punto di partenza: è semplice, si può interrompere quando vuoi e non spreca prove sull'impostazione che non conta.

### Quante prove bastano

Supponi di accontentarti di un'impostazione tra il 5% migliore di tutte quelle possibili. Ogni prova a caso ha il 95% di probabilità di mancarla. La probabilità di centrarla almeno una volta in $n$ prove è quindi

$$
1 - 0{,}95^{\,n}
$$

Con 10 prove è il 40%, con 30 il 79%, con 60 il 95%. Il bello è che il numero di iperparametri non compare: 60 prove bastano sia con due sia con dieci. Dopo, ogni prova in più aggiunge pochissimo.

### La maledizione del vincitore

Ogni punteggio è una misura con un po' di rumore. Se $\hat{s}$ è il punteggio osservato, $s$ la qualità vera ed $\varepsilon$ (epsilon) il caso,

$$
\hat{s} = s + \varepsilon
$$

Quando scegli il punteggio più alto tra molti, scegli in parte la qualità e in parte un $\varepsilon$ fortunato. Più prove fai, più pesa la fortuna.

![Il miglior punteggio al crescere delle prove](figures/winner.it.svg)

*Tutte le impostazioni valgono davvero 88%. Eppure la migliore di 200 sembra quasi al 92%.*

Per questo esiste il test set: lo usi **una volta**, sul vincitore, per sapere quanto vale davvero.

### Confrontare a coppie

Due modelli si provano sulle **stesse** divisioni dei dati, e si guarda la differenza in ognuna. Se $d_1, \dots, d_n$ sono le differenze e $\bar{d}$ la loro media, l'intervallo al 95% è

$$
\bar{d} \pm t \cdot \frac{s_d}{\sqrt{n}}
$$

$s_d$ è la deviazione standard delle differenze. $t$ con dieci misure vale 2,26: è un po' più grande dell'1,96 che conosci perché dieci misure sono poche. Se l'intervallo non contiene lo zero, la differenza probabilmente è reale.

![Foresta e boosting su dieci divisioni](figures/paired.it.svg)

*I punteggi salgono e scendono insieme: alcune divisioni sono più difficili per tutti. La distanza tra i due, invece, ha sempre lo stesso segno.*

## Scriviamo il codice

### Passo 1: il registro

SQLite è un database che sta in un solo file e fa già parte di Python. Una tabella, una riga per esperimento.

```python
import json, sqlite3, subprocess
import numpy as np

db = sqlite3.connect(":memory:")                           # in a real project: a file, runs.db
db.execute("""CREATE TABLE runs (id INTEGER PRIMARY KEY, hypothesis TEXT, code TEXT,
              model TEXT, params TEXT, seed INTEGER, score REAL)""")

def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not in git"

def track(hypothesis, model, params, seed, score):
    row = (hypothesis, code_version(), model, json.dumps(params, sort_keys=True), seed, score)
    db.execute("""INSERT INTO runs (hypothesis, code, model, params, seed, score)
                  VALUES (?,?,?,?,?,?)""", row)

track("just a try, to see if it writes", "none", {"depth": 3}, 0, 0.5)
print(db.execute("SELECT hypothesis, params, score FROM runs").fetchone())
```
```text
('just a try, to see if it writes', '{"depth": 3}', 0.5)
```

`code_version` chiede a Git il codice breve del commit attuale. Le impostazioni si salvano come testo JSON, così ogni esperimento può averne di diverse. I punti interrogativi in `VALUES (?,?,…)` sono i posti dove il database inserisce i valori: non si costruisce mai la query incollando pezzi di testo.

Perché non un foglio di calcolo? Perché andrebbe compilato a mano, e dopo una settimana non lo farebbe più nessuno.

### Passo 2: prima l'ordine di grandezza

Prima di cercare il valore perfetto, cerca la zona. Cinque learning rate, ognuno dieci volte circa il precedente.

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(3000, 20, n_informative=6, flip_y=0.1, random_state=0)
Xdev, Xte, ydev, yte = train_test_split(X, y, test_size=1000, random_state=0)
Xtr, Xva, ytr, yva = train_test_split(Xdev, ydev, test_size=500, random_state=1)

def boosting(params, seed=0, X=Xtr, y=ytr):
    model = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    return model.fit(X, y)

print("learning rate   accuracy on validation")
for lr in (0.001, 0.01, 0.1, 1.0, 3.0):
    score = boosting({"learning_rate": lr, "max_iter": 60}).score(Xva, yva)
    track("which order of magnitude?", "boosting", {"learning_rate": lr}, 0, score)
    print(f"{lr:13g}   {score:.3f}")
```
```text
learning rate   accuracy on validation
        0.001   0.822
         0.01   0.882
          0.1   0.880
            1   0.852
            3   0.694
```

Agli estremi va male: 0,822 con passi troppo piccoli, 0,694 con passi enormi. In mezzo, tra 0,01 e 0,1, quasi nessuna differenza. Cinque prove sono bastate per sapere dove cercare, e per scoprire che cercare la terza cifra decimale sarebbe tempo perso.

### Passo 3: griglia contro caso

Una funzione inventata, di cui conosciamo il massimo: conta solo il learning rate, l'altra impostazione è inutile. Misuriamo quanto ci si avvicina al massimo con lo stesso numero di prove. Zero è perfetto.

```python
rng = np.random.default_rng(0)
def quality(lr, useless): return -(np.log10(lr) + 1.3) ** 2   # only the first one matters

def grid(n):                                               # n x n values, evenly spaced
    return [(a, b) for a in np.logspace(-4, 0, n) for b in np.linspace(0, 1, n)]
def at_random(n):                                          # the same number of tries, at random
    return list(zip(10 ** rng.uniform(-4, 0, n * n), rng.uniform(0, 1, n * n)))

for n in (3, 4, 5):
    by_grid = max(quality(*p) for p in grid(n))
    by_chance = np.mean([max(quality(*p) for p in at_random(n)) for _ in range(2000)])
    print(f"{n * n:2d} tries: distance from the best, grid {-by_grid:.3f}, random {-by_chance:.3f}")
normal, logarithmic = rng.uniform(0.0001, 1, 10_000), 10 ** rng.uniform(-4, 0, 10_000)
print(f"tries below 0.01: {np.mean(normal < 0.01):.0%} on a normal scale, "
      f"{np.mean(logarithmic < 0.01):.0%} on a logarithmic one")
```
```text
 9 tries: distance from the best, grid 0.490, random 0.071
16 tries: distance from the best, grid 0.001, random 0.026
25 tries: distance from the best, grid 0.090, random 0.011
tries below 0.01: 1% on a normal scale, 50% on a logarithmic one
```

Con 9 prove la griglia resta lontana, 0,490 contro 0,071. Con 25 pure. Con 16, invece, vince lei: per caso uno dei suoi quattro valori cade proprio vicino al massimo. La griglia dipende da dove capitano le sue righe, la ricerca casuale è più **regolare**.

L'ultima riga conferma l'altra idea: su una scala normale solo l'1% delle prove esplora i valori sotto 0,01, su quella logaritmica la metà.

### Passo 4: la ricerca vera

25 combinazioni a caso, tutte registrate. Poi una query per leggere le migliori.

```python
def draw():
    return {"learning_rate": round(float(10 ** rng.uniform(-2.5, 0)), 4),
            "max_leaf_nodes": int(rng.integers(4, 64)), "max_iter": 60}

for _ in range(25):
    params = draw()
    track("random search", "boosting", params, 0, boosting(params).score(Xva, yva))

print("the three best of 25:")
for score, params in db.execute("""SELECT score, params FROM runs
        WHERE hypothesis = 'random search' ORDER BY score DESC LIMIT 3"""):
    print(f"  {score:.3f}  {params}")
best = json.loads(db.execute("""SELECT params FROM runs WHERE hypothesis = 'random search'
                                ORDER BY score DESC""").fetchone()[0])
print(f"best on validation, measured on the test set: {boosting(best).score(Xte, yte):.3f}")
```
```text
the three best of 25:
  0.888  {"learning_rate": 0.0197, "max_iter": 60, "max_leaf_nodes": 42}
  0.888  {"learning_rate": 0.0186, "max_iter": 60, "max_leaf_nodes": 32}
  0.886  {"learning_rate": 0.0545, "max_iter": 60, "max_leaf_nodes": 21}
best on validation, measured on the test set: 0.864
```

Le prime tre sono quasi alla pari, con impostazioni diverse tra loro. È un segno che la zona buona è larga: non serve accanirsi.

Poi il momento della verità: la migliore passa da 0,888 sulla validation a **0,864** sul test set. Non si è rotto niente. È la maledizione del vincitore.

### Passo 5: vincere per caso

Isoliamo l'effetto: 200 impostazioni **identiche**, che indovinano tutte l'88% delle volte, misurate su 500 esempi.

```python
lucky = rng.binomial(500, 0.88, size=(2000, 200)) / 500    # 200 settings, all worth 88%
for tried in (1, 10, 50, 200):
    seen = lucky[:, :tried].max(1).mean()
    print(f"best of {tried:3d} identical settings: {seen:.1%} on validation")
```
```text
best of   1 identical settings: 88.1% on validation
best of  10 identical settings: 90.2% on validation
best of  50 identical settings: 91.2% on validation
best of 200 identical settings: 91.8% on validation
```

Nessuna è migliore delle altre, eppure la vincitrice sembra al 91,8%. Quasi quattro punti di pura fortuna. Tienilo a mente la prossima volta che un articolo o un collega annuncia un record ottenuto dopo centinaia di prove.

### Passo 6: un confronto onesto

L'ipotesi: il boosting, appena ottimizzato, batte una foresta casuale lasciata com'è. Dieci divisioni diverse dei dati, le stesse per tutti e due.

```python
from sklearn.ensemble import RandomForestClassifier

forest, boosted = [], []
for seed in range(10):                                     # ten different splits of the same data
    A, B, a, b = train_test_split(Xdev, ydev, test_size=0.3, random_state=seed)
    forest.append(RandomForestClassifier(100, random_state=seed).fit(A, a).score(B, b))
    boosted.append(boosting(best, seed, A, a).score(B, b))
    track("boosting beats the forest", "forest", {}, seed, forest[-1])
    track("boosting beats the forest", "boosting", best, seed, boosted[-1])
forest, boosted = np.array(forest), np.array(boosted)
gap = boosted - forest
margin = lambda s: 2.26 * s / np.sqrt(10)                  # 95%, with ten measurements
print("forest  ", forest.round(3))
print("boosting", boosted.round(3))
print(f"forest {forest.mean():.3f} ± {margin(forest.std(ddof=1)):.3f}, "
      f"boosting {boosted.mean():.3f} ± {margin(boosted.std(ddof=1)):.3f}")
print(f"difference {gap.mean():+.4f} ± {margin(gap.std(ddof=1)):.4f}, "
      f"boosting wins {(gap > 0).sum()} times out of 10")
```
```text
forest   [0.873 0.87  0.878 0.852 0.878 0.878 0.847 0.883 0.87  0.882]
boosting [0.85  0.862 0.872 0.845 0.86  0.87  0.837 0.87  0.853 0.868]
forest 0.871 ± 0.009, boosting 0.859 ± 0.009
difference -0.0125 ± 0.0040, boosting wins 0 times out of 10
```

Ipotesi sbagliata: la foresta vince **dieci volte su dieci**. Se guardassi solo le medie, 87,1 ± 0,9 contro 85,9 ± 0,9, i due intervalli si sfiorerebbero e avresti dei dubbi. La differenza invece è −1,25 ± 0,4 punti: lo zero è lontano.

Succede: su questi dati, con pochi esempi e 60 alberi, il boosting non è la scelta migliore. Il registro ora lo dice, e nessuno dovrà riprovarci tra sei mesi.

Una cautela: le dieci divisioni usano in parte gli stessi esempi, quindi non sono del tutto indipendenti e l'intervallo è un po' ottimista. Con una differenza così netta non cambia la conclusione. Con una piccola, sii prudente.

### Passo 7: smettere presto con chi va male

Provare 27 impostazioni fino in fondo costa. Con la **successive halving** si comincia dando poco a tutti, si tiene il terzo migliore, gli si dà il triplo e si ripete.

```python
candidates, trees, spent = [draw() for _ in range(27)], 10, 0
while len(candidates) > 1:                                 # a third goes on, with 3 times the trees
    scored = [(boosting(p | {"max_iter": trees}).score(Xva, yva), i, p)
              for i, p in enumerate(candidates)]
    spent += trees * len(candidates)
    print(f"{len(candidates):2d} settings with {trees:3d} trees, best {max(scored)[0]:.3f}")
    candidates = [p for _, _, p in sorted(scored, reverse=True)[:len(candidates) // 3]]
    trees *= 3
print(f"{spent} trees grown instead of {27 * 90}")
```
```text
27 settings with  10 trees, best 0.888
 9 settings with  30 trees, best 0.886
 3 settings with  90 trees, best 0.894
810 trees grown instead of 2430
```

![Successive halving](figures/halving.it.svg)

*In giallo chi passa il turno.*

810 alberi invece di 2.430: un terzo del lavoro. Il rischio è scartare un'impostazione che parte lenta e finisce forte, tipico dei learning rate bassi. Per questo il primo turno non deve essere troppo corto.

Per eseguirlo: `python learn.py run 48`.

## In produzione

### MLflow: lo stesso registro, per una squadra

**MLflow** è lo strumento open source più usato per questo lavoro. Aggiunge una pagina web per confrontare le prove, l'archivio dei modelli e un server condiviso.

```python
import mlflow

mlflow.set_experiment("churn")
with mlflow.start_run():
    mlflow.set_tag("hypothesis", "boosting beats the forest on 3,000 customers")
    mlflow.log_params(params)
    model.fit(X_train, y_train)
    mlflow.log_metric("average_precision", score)
    mlflow.sklearn.log_model(sk_model=model, name="model", registered_model_name="churn")
```

Il **model registry** tiene le versioni di ogni modello e delle etichette mobili, gli **alias**. L'app carica sempre "il modello champion", e cambiare versione vuol dire spostare l'etichetta:

```python
client = mlflow.MlflowClient()
client.set_registered_model_alias("churn", "champion", 7)
live = mlflow.sklearn.load_model("models:/churn@champion")
```

### Optuna: cercare imparando

La ricerca casuale non impara dalle prove precedenti. **Optuna** sì: propone valori vicini a quelli che hanno funzionato e interrompe presto le prove senza speranza (*pruning*).

```python
import optuna

def objective(trial):
    params = {"learning_rate": trial.suggest_float("learning_rate", 1e-3, 1, log=True),
              "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 64, log=True)}
    return cross_val_score(HistGradientBoostingClassifier(**params), X, y).mean()

study = optuna.create_study(direction="maximize", study_name="churn",
                            storage="sqlite:///optuna.db", load_if_exists=True)
study.optimize(objective, n_trials=50)
```

`log=True` è la scala logaritmica di cui abbiamo parlato. `storage` salva tutto in un file: se il computer si spegne, la ricerca riprende da dov'era.

### Dove investire il tempo

| Che cosa | Guadagno tipico |
|---|---|
| Correggere dati ed etichette | Spesso il più grande |
| Una feature che cattura qualcosa di nuovo | Grande |
| Un altro tipo di modello | Medio |
| Perfezionare gli iperparametri | Piccolo, dopo le prime prove |

È un'esperienza diffusa, non una legge. Però spiega perché conviene fermarsi presto con il tuning: venti o trenta prove, poi torna ai dati.

### Regole di squadra

- Un esperimento senza ipotesi non si lancia.
- Il test set lo tocca una persona sola, alla fine.
- Anche i fallimenti restano nel registro: servono a non ripeterli.
- Ogni risultato presentato a qualcuno ha un link alla sua riga.

## Errori tipici

**Scegli sul test set.** Se provi 30 modelli e tieni quello migliore sul test, il test è diventato una validation. Il numero che comunichi è gonfiato, e non hai più modo di saperlo.

**Una prova sola per modello.** Con un solo seed non sai se un punto di differenza è merito o fortuna. Almeno cinque ripetizioni quando la decisione conta.

**Un modello ottimizzato contro uno lasciato com'è.** Se dedichi cinquanta prove alla tua idea e nessuna al rivale, vinci quasi sempre. Nella lezione ha vinto la foresta nonostante lo svantaggio.

**Registri i numeri ma non i dati.** "Accuracy 0,91" senza sapere su quale versione non serve a niente. Salva l'impronta che hai imparato a calcolare nella lezione sulle pipeline.

**Cambi più cose alla volta.** Migliora, ma per quale delle quattro modifiche? A volte tre aiutano e una danneggia.

**Il valore migliore è sul bordo.** Se cercavi tra 0,01 e 0,1 e vince 0,1, forse il massimo è fuori. Allarga e riprova.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Run | Una singola esecuzione, con la sua riga nel registro |
| Ipotesi | Che cosa ti aspetti, scritto prima di misurare |
| Iperparametro | Un'impostazione che scegli tu prima del training |
| Tuning | La ricerca degli iperparametri migliori |
| Grid search | Provare tutte le combinazioni di alcuni valori fissi |
| Random search | Provare combinazioni scelte a caso |
| Scala logaritmica | Una scala in cui ogni passo moltiplica invece di sommare |
| Maledizione del vincitore | Il migliore di tanti sembra più bravo di quanto sia |
| Confronto a coppie | Guardare la differenza sulle stesse divisioni dei dati |
| Successive halving | Dare più risorse solo a chi va meglio |
| Alias | Un'etichetta mobile che indica la versione in uso |

## Esercizio: B è davvero meglio di A?

- **`sign_flip_p`** risponde alla domanda "questa differenza potrebbe essere un caso?". Se A e B fossero uguali, ogni differenza avrebbe potuto avere il segno opposto con la stessa probabilità. Prova **tutte** le combinazioni di segni e conta in quante la media, senza segno, è grande almeno quanto quella osservata. *Suggerimento: `itertools.product([1, -1], repeat=n)`. Lascia una tolleranza di `1e-12` per gli arrotondamenti.*
- **`compare`** confronta due esperimenti sugli **stessi** split e dà un verdetto: `"better"`, `"worse"` o `"indistinguishable"`. Usa solo gli split presenti in entrambi; con meno di due solleva un `ValueError`. *Suggerimento: con 4 split il p-value più piccolo possibile è 2/16 = 0,125, quindi il verdetto sarà sempre "indistinguishable". Non è un errore: 4 split non bastano.*
- **`flatten`** trasforma una configurazione annidata in una riga sola, `{"model.depth": 3}`, così si può cercare e ordinare. *Suggerimento: la funzione può richiamare se stessa, passando il prefisso.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 48
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Due modelli su quattro divisioni: 80, 85, 78, 90 e 82, 86, 80, 91. Calcola le differenze. Il secondo è meglio? *Suggerimento: 2, 1, 2, 1. Tutte positive, anche se i punteggi oscillano di dodici punti.*
2. **Una query utile.** Scrivi la query che mostra, per ogni modello, media e numero di prove dell'ipotesi "boosting beats the forest". *Suggerimento: `AVG(score)`, `COUNT(*)` e `GROUP BY model`.*
3. **Quanto conta la dimensione.** Rifai il passo 5 con una validation da 5.000 esempi invece di 500. Quanto si riduce la fortuna? *Suggerimento: l'oscillazione si divide per la radice di dieci, circa 3,2.*
4. **Pari condizioni.** Ottimizza anche la foresta con 25 prove casuali su `max_features` e `min_samples_leaf`, poi ripeti il confronto. *Suggerimento: usa la stessa funzione `track` con una nuova ipotesi.*

**Hai finito quando** apri il registro dopo una settimana e, leggendo solo quello, sai dire quali tre idee hanno funzionato, quali no e come rifare la migliore.

## Mettiti alla prova

**1. Hai provato 200 impostazioni e la migliore fa 91,8% sulla validation. Che cosa puoi dire?**

- **A.** Che su dati nuovi farà 91,8%
- **B.** Che probabilmente su dati nuovi farà peggio: ha vinto anche grazie alla fortuna
- **C.** Che servono altre 200 prove

<details>
<summary>Risposta</summary>

**B.** Nella lezione 200 impostazioni tutte uguali, da 88%, producono un vincitore da 91,8%. È solo il caso.

</details>

**2. Perché il learning rate si cerca su una scala logaritmica?**

- **A.** Perché contano i rapporti: da 0,001 a 0,01 c'è la stessa distanza che da 0,1 a 1
- **B.** Perché i logaritmi sono più veloci
- **C.** Perché deve essere negativo

<details>
<summary>Risposta</summary>

**A.** Scegliendo a caso tra 0 e 1 su una scala normale, solo l'1% delle prove finirebbe sotto 0,01.

</details>

**3. Due modelli sulle stesse dieci divisioni: A fa 87,1% ± 0,9, B 85,9% ± 0,9. Le barre quasi si toccano. Che cosa guardi?**

- **A.** Niente, sono uguali
- **B.** Solo la media
- **C.** La differenza divisione per divisione

<details>
<summary>Risposta</summary>

**C.** Le divisioni difficili lo sono per tutti e due. Guardando la differenza questa oscillazione comune sparisce.

</details>

**4. Hai due impostazioni, ma conta soprattutto una. Con nove prove, perché cercare a caso batte spesso la griglia?**

- **A.** Perché la griglia è vietata
- **B.** Perché prova nove valori diversi di quella che conta, invece di tre
- **C.** Perché è più veloce da calcolare

<details>
<summary>Risposta</summary>

**B.** In una griglia 3 per 3 ogni valore dell'impostazione importante viene provato tre volte, sprecando due terzi del lavoro.

</details>

**5. Che cosa scrivi per prima cosa nel registro, prima di lanciare un esperimento?**

- **A.** L'ipotesi: che cosa ti aspetti e perché
- **B.** Il risultato
- **C.** Il nome del file

<details>
<summary>Risposta</summary>

**A.** Scritta prima, ti impedisce di raccontarti dopo una storia che va bene con qualsiasi numero.

</details>

## Per approfondire

- [MLflow: Tracking Quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart/)
- [Optuna: efficient optimization algorithms](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

---

[← 47. Pipeline di training: dal notebook a un processo affidabile](../47-ml-pipelines/README.it.md) &nbsp;·&nbsp; [49. Docker e CI/CD: pubblicare senza rompere niente →](../49-docker-cicd/README.it.md)
