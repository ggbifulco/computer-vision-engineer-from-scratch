[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# CI/CD per il machine learning: rilasciare senza paura

Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta.

[English](README.md) · Italiano &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/45-ci-cd-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/ci-cd-ml)

## A cosa serve

Una banca aggiorna il modello che valuta le richieste di prestito. L'accuracy sale di un punto e tutti sono contenti. Due mesi dopo un giornalista scopre che due persone identiche, con lo stesso reddito e gli stessi debiti, ricevono risposte opposte se abitano in due quartieri diversi.

Nessuno l'aveva voluto. Nei dati del passato c'era quella ingiustizia, il modello l'ha imparata, e la metrica l'ha **premiata**. Mancava un controllo automatico che facesse la domanda giusta.

Chi sviluppa software risolve da tempo un problema simile. Ogni modifica passa da una serie di test che partono da soli; se uno fallisce, la modifica non esce. Si chiama **CI/CD**: *continuous integration* (provare ogni modifica) e *continuous delivery* (essere sempre pronti a rilasciare). Per i modelli serve qualcosa in più, perché un modello non è "giusto" o "sbagliato": ha un comportamento.

In questa lezione costruirai:

- test sul codice che prepara i dati;
- test sul **comportamento** del modello;
- un confronto prudente con la versione in uso, anche gruppo per gruppo;
- un controllo che ciò che pubblichi sia esattamente ciò che hai provato.

## Come funziona

### Tre cose che cambiano

![Codice, dati e modello](figures/three.it.svg)

*In un programma normale cambia solo il codice. Qui la risposta può cambiare anche se nessuno ha scritto una riga.*

Ognuna ha i suoi controlli. Il codice si prova con i **test**. I dati con il contratto che hai scritto nella lezione sulle pipeline. Il modello con i test di comportamento e il confronto con la versione in uso.

### Dal più veloce al più lento

![Le fasi, dalla più rapida alla più lenta](figures/stages.it.svg)

*Un errore di battitura si deve scoprire in dieci secondi, non dopo tre ore di training.*

- **Training in piccolo**: duecento righe, pochi passi. Non serve a ottenere un buon modello, ma a sapere che tutto il percorso funziona.
- **Quality gate**: i controlli sul modello finito, il cuore di questa lezione.
- **Shadow e canary**: li conosci dalla lezione sul serving. Sono gli ultimi, perché coinvolgono traffico vero.

### Tre tipi di test di comportamento

Non chiedono "quante volte indovini?", ma "ti comporti in modo sensato?".

| Tipo | Domanda | Esempio |
|---|---|---|
| **Invarianza** | Cambio qualcosa che non deve contare. La risposta resta uguale? | Stessa persona, altro indirizzo |
| **Direzione** | Peggioro una cosa. Il rischio sale, o almeno non scende? | Stessa persona, più debiti |
| **Casi obbligatori** | Questi esempi ovvi li azzecca? | Nessun debito e reddito alto: rischio basso |

Il bello è che **non servono le risposte giuste**. Non sai se quella persona ripagherà il prestito, ma sai che l'indirizzo non deve cambiare la decisione.

![La stessa persona in cinquanta zone diverse](figures/address.it.svg)

*Il modello in uso, la linea blu, non guarda l'indirizzo. Il nuovo dà a chi abita nelle prime cinque zone un rischio più che doppio.*

### Confrontare con prudenza

L'esame è un campione: con pochi casi il risultato balla. La domanda giusta non è "quanto è peggiore?" ma "quanto **potrebbe** essere peggiore?".

Per ogni caso $i$ calcola la differenza $d_i$: vale 1 se il vecchio indovina e il nuovo no, −1 nel caso opposto, 0 se sono d'accordo. Poi

$$
\text{peggioramento nel caso peggiore} = \bar{d} + 1{,}64 \cdot \frac{s_d}{\sqrt{n}}
$$

$\bar{d}$ è la media delle differenze, $s_d$ la loro deviazione standard. Il 1,64 lascia fuori il 5% dei casi più sfortunati, da un lato solo, perché ci interessa solo il rischio di peggiorare.

![Il caso peggiore al crescere dell'esame](figures/worst.it.svg)

*È sempre lo stesso modello. Con 100 casi non supera il controllo, con 1.000 sì.*

Per superare il cancello, quindi, non basta un buon modello: serve anche un esame abbastanza grande da dimostrarlo.

### La media nasconde

Se un gruppo è il 10% dei clienti e perde 22 punti, la media ne perde solo 2,2:

$$
\Delta_{\text{totale}} = \sum_g w_g \, \Delta_g = 0{,}9 \cdot 0 + 0{,}1 \cdot 22 = 2{,}2
$$

$w_g$ è il peso del gruppo $g$ e $\Delta_g$ (delta) quanto perde.

![La media e i due gruppi](figures/segments.it.svg)

*Per nove clienti su dieci non cambia nulla. Per i giovani il modello è diventato una moneta lanciata in aria.*

### Quale versione è online?

Una risposta dipende da codice, pesi, soglia, librerie. Se ne cambia una sola, i clienti ricevono decisioni diverse. Per questo si crea un **pacchetto di rilascio** che contiene tutto, con un'impronta unica.

![Due pacchetti a confronto](figures/bundle.it.svg)

*Basta una soglia diversa, e i test fatti sulla prima versione non valgono per la seconda.*

## Scriviamo il codice

### Passo 1: provare il codice

La funzione calcola una feature: quanta parte dello stipendio va nei debiti. Un **test** è una funzione che la chiama con un caso di cui conosci la risposta. `assert` si ferma se la condizione è falsa.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

def debt_ratio(debt, income):                              # one feature of a loan model
    """Monthly debt divided by monthly income, between 0 and 1. No income: 1, the worst case."""
    if not income > 0:
        return 1.0
    return min(max(debt / income, 0.0), 1.0)

def test_normal_case():   assert debt_ratio(500, 2000) == 0.25
def test_no_income():     assert debt_ratio(500, 0) == 1.0
def test_missing():       assert debt_ratio(500, float("nan")) == 1.0
def test_never_above_1(): assert debt_ratio(9000, 1000) == 1.0

def run_tests():                                           # what pytest does, in four lines
    for name, test in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try: test(); print("PASS", name)
        except AssertionError as error: print("FAIL", name, error)

run_tests()
```
```text
PASS test_normal_case
PASS test_no_income
PASS test_missing
PASS test_never_above_1
```

Un test solo è sul caso normale. Gli altri tre sono sui casi strani: nessun reddito, dato mancante, debiti enormi. È lì che si nascondono gli errori. `run_tests` imita in piccolo ciò che fa **pytest**, il programma che si usa davvero: cerca le funzioni che iniziano con `test_` e le esegue.

### Passo 2: due modelli in gara

I dati sono prestiti del passato. `late` vuol dire "ha pagato in ritardo". Nelle prime cinque zone, per ragioni storiche, i ritardi registrati sono di più. Il modello in uso guarda solo debiti e reddito, il nuovo anche la zona.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

def loans(n):
    d = pd.DataFrame({"debt": rng.uniform(0, 1, n), "income": rng.normal(0, 1, n),
                      "postcode": rng.integers(0, 50, n), "young": rng.random(n) < 0.1})
    unfair = (d["postcode"] < 5) * 1.5                     # in the past some areas were penalised
    risk = 3 * d["debt"] - d["income"] - 1.5 + unfair
    d["late"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    return d

def fit(d, columns, **settings):
    model = HistGradientBoostingClassifier(random_state=0, **settings).fit(d[columns], d["late"])
    return lambda q: model.predict_proba(q[columns])[:, 1]

past, exam = loans(12_000), loans(4000)
live = fit(past, ["debt", "income"], max_iter=15, monotonic_cst={"debt": 1})
new = fit(past, ["debt", "income", "postcode"], max_iter=80)
accuracy = lambda model, d: ((model(d) > 0.5) == d["late"]).mean()
print(f"accuracy: live {accuracy(live, exam):.1%}, new {accuracy(new, exam):.1%}")
```
```text
accuracy: live 71.9%, new 73.0%
```

Il nuovo vince: 73,0% contro 71,9%. Se guardassi solo questo numero, lo pubblicheresti.

`monotonic_cst={"debt": 1}` nel modello in uso è un vincolo: più debiti possono solo aumentare il rischio.

### Passo 3: come si comporta?

Tre controlli, nessuno dei quali guarda le risposte giuste. `d.assign(...)` crea una copia della tabella con una colonna cambiata: stessa persona, altro indirizzo.

```python
def behaviour(model, d):
    moved = d.assign(postcode=rng.permutation(d["postcode"]))   # same person, other address
    more = d.assign(debt=(d["debt"] + 0.2).clip(upper=1))       # same person, more debt
    sure = pd.DataFrame({"debt": [0.0, 1.0], "income": [2.0, -2.0], "postcode": 20, "young": False})
    safe, risky = model(sure)
    return {"address does not matter": np.abs(model(moved) - model(d)).max() < 0.05,
            "more debt, never less risk": (model(more) < model(d) - 0.02).mean() < 0.01,
            "two obvious cases": safe < 0.2 and risky > 0.8}

for name, model in (("live", live), ("new", new)):
    print(name, {k: "ok" if passed else "NO" for k, passed in behaviour(model, exam).items()})
```
```text
live {'address does not matter': 'ok', 'more debt, never less risk': 'ok', 'two obvious cases': 'ok'}
new {'address does not matter': 'NO', 'more debt, never less risk': 'NO', 'two obvious cases': 'ok'}
```

Il modello con la metrica migliore ne fallisce due su tre. Cambia idea se cambia l'indirizzo e, per alcune persone, **più debiti fanno scendere il rischio**: ha inseguito il rumore.

Togliere la zona non garantisce che il modello sia equo: altre colonne possono fare da sostitute, per esempio il negozio dove si fa la spesa. Il test di invarianza controlla solo la colonna che gli dai. È un inizio, non un certificato.

### Passo 4: quanto potrebbe essere peggiore?

Un terzo modello, `fair`: solo debiti e reddito, ma più accurato nei dettagli. Lo confrontiamo con quello in uso su esami di dimensione diversa.

```python
def worst_drop(live_ok, new_ok, z=1.64):                   # how much worse could it really be?
    d = live_ok.astype(float) - new_ok
    return d.mean() + z * d.std(ddof=1) / np.sqrt(len(d))

right = lambda model, d: ((model(d) > 0.5) == d["late"]).to_numpy()
fair = fit(past, ["debt", "income"], max_iter=40, monotonic_cst={"debt": 1})
for n in (100, 1000, 4000):
    d = exam[:n]
    a, b = right(live, d), right(fair, d)
    print(f"{n:4d} cases: measured {a.mean() - b.mean():+.1%}, at worst {worst_drop(a, b):+.1%}")
```
```text
 100 cases: measured +1.0%, at worst +2.6%
1000 cases: measured +0.0%, at worst +0.5%
4000 cases: measured +0.1%, at worst +0.3%
```

Con 100 casi sembra peggiore di un punto e nel caso peggiore di 2,6. Con 4.000 la differenza è 0,1 e nel caso peggiore 0,3: sono alla pari. Il modello non è cambiato, è cambiata la nostra ignoranza.

### Passo 5: guardare i gruppi

`spoiled` è il modello `fair` con un difetto realistico: per i clienti giovani il reddito arriva da un altro sistema, con un valore sbagliato.

```python
def spoiled(d):                                            # a bug only for the young: wrong income
    return fair(d.assign(income=d["income"].where(~d["young"], 5.0)))

a, b = right(live, exam), right(spoiled, exam)
print(f"overall: from {a.mean():.1%} to {b.mean():.1%}")
for young in (False, True):
    m = (exam["young"] == young).to_numpy()
    print(f"{'young' if young else 'others':6s} ({m.sum():4d}): "
          f"from {a[m].mean():.1%} to {b[m].mean():.1%}")
```
```text
overall: from 71.9% to 69.5%
others (3589): from 72.1% to 72.0%
young  ( 411): from 69.6% to 47.9%
```

In totale si passa dal 71,9% al 69,5%: potrebbe sembrare una brutta giornata. Per i giovani si crolla dal 69,6% al 47,9%, peggio di una moneta.

### Passo 6: il cancello completo

Mettiamo insieme comportamento, confronto prudente e gruppi. Il risultato non è un sì o un no, ma l'**elenco dei motivi**.

```python
def gate(new, live, d):
    a, b = right(live, d), right(new, d)
    reasons = [name for name, passed in behaviour(new, d).items() if not passed]
    if worst_drop(a, b) > 0.02:
        reasons.append(f"could be {worst_drop(a, b):.1%} worse")
    for young in (False, True):
        m = (d["young"] == young).to_numpy()
        if a[m].mean() - b[m].mean() > 0.05:
            name = "the young" if young else "the others"
            reasons.append(f"{name} lose {a[m].mean() - b[m].mean():.0%}")
    return reasons

for name, model in (("with the postcode", new), ("wrong for the young", spoiled), ("fair", fair)):
    reasons = gate(model, live, exam)
    print(f"{name:19s} {'BLOCKED: ' + '; '.join(reasons) if reasons else 'RELEASE'}")
```
```text
with the postcode   BLOCKED: address does not matter; more debt, never less risk
wrong for the young BLOCKED: could be 2.9% worse; the young lose 22%
fair                RELEASE
```

Il modello con l'accuracy più alta è respinto. Quello guasto per i giovani è respinto, con il motivo esatto. Passa il terzo, che non è il più accurato, ma è l'unico di cui ci si può fidare.

Notare i motivi scritti in chiaro: chi riceve "BLOCKED" deve sapere da dove cominciare.

### Passo 7: provato e pubblicato sono la stessa cosa?

`bundle` calcola un'impronta per ogni parte e una per l'insieme.

```python
import hashlib, json

def bundle(**parts):                                       # everything that decides an answer
    prints = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:8]
              for k, v in parts.items()}
    prints["release"] = hashlib.sha256(json.dumps(prints).encode()).hexdigest()[:8]
    return prints

tested = bundle(code="commit 41c9e02", model="weights v7", threshold=0.5, libraries="sklearn 1.9")
online = bundle(code="commit 41c9e02", model="weights v7", threshold=0.4, libraries="sklearn 1.9")
print("same release:", tested["release"] == online["release"])
print("different:", [k for k in tested if tested[k] != online[k] and k != "release"])
```
```text
same release: False
different: ['threshold']
```

Stesso codice, stesso modello, ma qualcuno ha cambiato la soglia. Il confronto dice subito **che cosa** è diverso. Senza, avresti cercato il problema nel modello per ore.

Per eseguirlo: `python learn.py run 45`.

## In produzione

### Far partire tutto da solo

**GitHub Actions** esegue comandi a ogni modifica. Si descrive in un file dentro il progetto, `.github/workflows/model.yml`:

```yaml
name: model
on: [pull_request]
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.13", cache: pip}
      - run: pip install -r requirements.txt
      - run: pytest tests/                        # seconds: the code
      - run: python pipeline.py --rows 2000       # minutes: does the whole route work?
      - run: python gate.py --report report.md    # exits with an error if there are reasons to block
  release:
    needs: check
    if: github.ref == 'refs/heads/main'
    environment: production                       # a person must approve
    runs-on: ubuntu-latest
    steps:
      - run: ./deploy.sh
```

Nota due cose. `needs: check` fa partire il rilascio solo se i controlli sono passati. `environment: production` può richiedere l'approvazione di una persona, da configurare nelle impostazioni del progetto. E perché il secondo lavoro parta davvero, aggiungi anche `push` su `main` agli eventi della riga `on`.

Il training completo spesso non sta qui: dura troppo e richiede altre macchine. Il file avvia la pipeline altrove e aspetta il risultato.

### Come cresce la suite di test

Non provare a immaginare tutto subito. Funziona meglio così: **ogni guasto vero diventa un test**. Il modello ha approvato una richiesta assurda? Quella richiesta entra tra i casi obbligatori, per sempre. Dopo un anno avrai la raccolta più utile che esista, perché racconta i *tuoi* problemi.

Per i test di comportamento coinvolgi chi conosce il mestiere. Una persona dell'ufficio prestiti, in un'ora, elenca dieci regole che nessun programmatore avrebbe immaginato.

### Il primo giorno, tre controlli

Un progetto senza test non diventa sicuro in una settimana, e provarci porta spesso ad abbandonare. Comincia da tre: un test sulla feature più usata, un training in piccolo che arrivi fino in fondo e il confronto con il modello in uso. Fermano già molti degli errori che arrivano ai clienti. Gli altri li aggiungi un guasto alla volta.

### Una scheda per ogni modello

Insieme alla versione pubblica una pagina, la **model card**: a che cosa serve, a che cosa **non** serve, su quali dati è stato addestrato, i risultati per gruppo, i limiti noti, chi lo mantiene. Per usi delicati come credito, lavoro e salute, la documentazione in Europa può essere un obbligo di legge: parlane con chi si occupa di aspetti legali.

### Quanta automazione

| Situazione | Rilascio |
|---|---|
| Suggerimenti di prodotti, errore innocuo | Automatico se il cancello è verde |
| Antifrode, prezzi | Automatico in shadow, poi una persona approva |
| Credito, salute, lavoro | Sempre una revisione umana, con i motivi scritti |

## Errori tipici

**Test che confrontano numeri esatti.** `assert accuracy == 0.7314` si rompe a ogni aggiornamento di libreria. Usa un margine: `abs(a - b) < 0.005`, oppure "non peggiore di".

**Test che a volte passano e a volte no.** Se nessuno si fida, tutti premono "riprova" finché diventa verde. Fissa i seed, evita la rete e l'ora attuale, e non misurare i millisecondi su macchine condivise.

**L'esame del cancello usato per scegliere.** Se provi venti modelli finché uno passa, hai scelto sull'esame. È la maledizione del vincitore della lezione sugli esperimenti. Cambia i casi ogni tanto e conta i tentativi.

**Troppi gruppi troppo piccoli.** Con 12 casi una differenza di 10 punti è solo caso. Decidi un minimo, per esempio 100, e per quelli sotto raccogli altri dati.

**Il controllo si può saltare.** "Solo per stavolta, è urgente." Se esiste un pulsante per aggirarlo, verrà usato nel momento peggiore. Fai in modo che lasci una traccia con un nome.

**Provi il file e pubblichi qualcos'altro.** Il modello viene riaddestrato dopo i test "per includere gli ultimi dati". Quello pubblicato non l'ha controllato nessuno.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| CI (continuous integration) | Provare in automatico ogni modifica |
| CD (continuous delivery) | Essere sempre pronti a rilasciare, con pochi passaggi manuali |
| Unit test | Una prova su una sola funzione, con la risposta nota |
| Test di invarianza | Cambiare ciò che non deve contare e verificare che non conti |
| Test di direzione | Verificare che la risposta si muova nel verso giusto |
| Casi obbligatori | Esempi che il modello non può sbagliare |
| Quality gate | L'insieme di condizioni per essere pubblicati |
| Segmento | Un gruppo di clienti guardato a parte |
| Pacchetto di rilascio (bundle) | Codice, modello, soglie e librerie, con un'unica impronta |
| Model card | La pagina che descrive usi, risultati e limiti di un modello |

## Esercizio: Il cancello che blocca i modelli peggiori

- **`accuracy_drop`** stima di quanto il modello nuovo potrebbe essere peggiore, nel caso sfavorevole. I due vettori contengono 1 dove il modello ha indovinato e 0 dove ha sbagliato, sugli stessi casi. *Suggerimento: lavora sulle differenze caso per caso, poi media più `z` errori standard, con `ddof=1`. Con un solo caso l'errore standard vale 0.*
- **`gate`** restituisce i motivi per bloccare il rilascio; un elenco vuoto significa "si può pubblicare". Controlla quattro cose, in quest'ordine: il risultato complessivo, ogni gruppo con almeno `min_segment` casi, i tempi di risposta (il 95° percentile, cioè il tempo che 95 richieste su 100 non superano) e i casi obbligatori. *Suggerimento: non fermarti al primo problema. Chi riceve il rifiuto vuole vederli tutti insieme.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 45
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un gruppo pari al 5% dei clienti perde 30 punti, gli altri ne guadagnano 1. Quanto cambia la media? *Suggerimento: $0{,}95 \cdot 1 - 0{,}05 \cdot 30 = -0{,}55$. Mezzo punto in meno: facile non notarlo.*
2. **Un test in più.** Aggiungi a `behaviour` un controllo di direzione sul reddito: guadagnare di più non deve aumentare il rischio. *Suggerimento: `d.assign(income=d["income"] + 0.5)`, e la disuguaglianza va al contrario.*
3. **Un errore nascosto.** In `debt_ratio` sostituisci `not income > 0` con `income == 0`. Quale test lo scopre? *Suggerimento: prova con `nan`. E un reddito negativo? Forse manca un test.*
4. **Quanti casi?** Trova l'esame più piccolo con cui `fair` supera il limite di 0,02 in almeno 95 tentativi su 100. *Suggerimento: estrai a caso `n` righe con `exam.sample(n)` e ripeti.*

**Hai finito quando** qualcuno propone una modifica che migliora l'accuracy ma peggiora un gruppo, il controllo parte da solo, la blocca e spiega il motivo in una riga che si capisce.

## Mettiti alla prova

**1. Perché per un modello non bastano i test sul codice?**

- **A.** Perché Python non permette di testare i modelli
- **B.** Perché la risposta dipende anche dai dati e dai pesi, che cambiano senza toccare il codice
- **C.** Perché i test sono lenti

<details>
<summary>Risposta</summary>

**B.** Lo stesso codice con dati di un altro mese produce un modello diverso. Va controllato anche quello.

</details>

**2. Il modello nuovo ha un'accuracy più alta di un punto, ma cambia risposta se la stessa persona cambia indirizzo. Lo pubblichi?**

- **A.** Sì, conta l'accuracy
- **B.** Sì, ma solo di notte
- **C.** No: ha imparato una scorciatoia ingiusta, che l'accuracy premia

<details>
<summary>Risposta</summary>

**C.** I dati del passato contengono le ingiustizie del passato. Un test di invarianza le rende visibili.

</details>

**3. Con 100 casi il modello nuovo risulta peggiore di 1 punto; nel caso peggiore, di 2,6. Il limite è 2. Che cosa fai?**

- **A.** Usi un esame più grande, perché con 100 casi non puoi saperlo
- **B.** Pubblichi: 1 è meno di 2
- **C.** Butti via il modello

<details>
<summary>Risposta</summary>

**A.** Nella lezione, con 4.000 casi, lo stesso modello risulta praticamente alla pari. L'esame era troppo piccolo.

</details>

**4. L'accuracy totale scende di 2 punti. Un gruppo pari al 10% dei clienti ne perde 22. Come lo scopri?**

- **A.** Guardando meglio la media
- **B.** Calcolando la metrica gruppo per gruppo
- **C.** Aspettando i reclami

<details>
<summary>Risposta</summary>

**B.** Un gruppo piccolo sposta poco la media, anche quando per lui il servizio è diventato inutile.

</details>

**5. Hai provato una versione, poi qualcuno cambia la soglia da 0,5 a 0,4 prima del rilascio. È la stessa versione?**

- **A.** Sì, il modello è lo stesso file
- **B.** Sì, se la modifica è piccola
- **C.** No: tutto ciò che cambia una risposta fa parte della versione

<details>
<summary>Risposta</summary>

**C.** Con un'altra soglia i clienti ricevono decisioni diverse. I test vanno rifatti.

</details>

## Per approfondire

- [Google Research: The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
- [Martin Fowler: Continuous Delivery for Machine Learning](https://martinfowler.com/articles/cd4ml.html)
- [GitHub Actions: Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)

---

[← 44. Docker e CI/CD: pubblicare senza rompere niente](../44-docker-cicd/README.it.md) &nbsp;·&nbsp; [46. Le basi del cloud: permessi, reti, segreti e costi →](../46-cloud-basics/README.it.md)
