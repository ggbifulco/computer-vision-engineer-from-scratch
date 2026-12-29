[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Guidare un progetto tecnico: decidere, scrivere, far crescere

La parte del lavoro senior che non è codice. Stimi con onestà, scegli tra costruire e comprare con i numeri, scrivi un design doc, fai code review utili e trovi i punti in cui la squadra dipende da una persona sola.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/58-technical-leadership/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/technical-leadership)

## A cosa serve

Due colloqui per lo stesso posto da senior. La domanda è: *"Racconta una scelta tecnica difficile."*

La prima persona risponde: "Abbiamo usato Kubernetes perché è lo standard." La seconda: "Eravamo in tre, con 50.000 richieste al mese. Ho confrontato due strade, ho scritto due pagine, ho chiesto alla sicurezza che cosa temeva. Abbiamo comprato il servizio, con un piano per uscirne. Dopo un anno il traffico è cresciuto di otto volte e abbiamo rifatto i conti."

Tutte e due sanno programmare. La seconda sa **decidere insieme ad altri e spiegare perché**, ed è questo che si cerca in un ruolo senior. Negli annunci lo trovi scritto come *technical leadership*, *mentoring*, *design review*, *stakeholder*.

Non è un talento con cui si nasce. Sono abitudini, e molte si possono sostenere con un po' di calcolo. In questa lezione usi piccole simulazioni per vedere perché i piani saltano, quando conviene costruire, quanto costa tenere aperti troppi lavori. Poi trovi i modelli di testo da usare lunedì mattina.

## Come funziona

### Che cosa cambia da un livello all'altro

| | All'inizio | Con esperienza | Senior |
|---|---|---|---|
| Riceve | Un compito | Un problema | Una situazione confusa |
| Consegna | Codice che funziona | Una soluzione completa | Il problema giusto, risolto da più persone |
| Se si blocca | Chiede aiuto | Trova una strada | Se n'è accorto prima, e ha avvisato |
| Si misura su | Quello che fa | Quello che consegna | Quello che gli altri riescono a fare |

### Ogni decisione merita una cura diversa

Due domande bastano: *quanto conta?* e *posso tornare indietro?*

![Quanta cura merita una decisione](figures/doors.it.svg)

*L'errore più comune è trattare tutto allo stesso modo: settimane di riunioni per un colore, cinque minuti per il formato dei dati.*

Il nome di una funzione si cambia in un minuto. Il formato in cui salvi i dati di un milione di clienti ti accompagnerà per anni. Il primo si decide e basta. Il secondo merita un documento.

### Il design doc

Un **design doc** è un testo di una o due pagine scritto **prima** del codice. Serve a tre cose: costringe a pensare, fa emergere le obiezioni quando rimediare costa poco, e lascia traccia dei motivi.

![Le parti di un design doc](figures/document.it.svg)

*La parte più letta è la prima. Quella che ti salverà fra un anno è la quarta.*

Se dopo la prima pagina nessuno ha capito qual è il problema, il resto non serve.

### Stimare è dire quanto sei incerto

"Quanto ci vuole?" ha una risposta onesta solo se contiene un intervallo. Le attività hanno una particolarità: possono andare molto peggio del previsto, ma solo un po' meglio. Un compito da 5 giorni può durarne 15, non può durarne meno di zero. Sommando tante attività così, il totale si sposta in avanti.

Per questo si danno due numeri: *"probabilmente 50 giorni, sicuri all'80% in 65"*. Il primo serve a organizzarsi, il secondo a promettere.

### Costruire o comprare

Costruire dà controllo, comprare dà tempo. Il confronto onesto comprende voci che di solito si dimenticano:

$$\text{costruire} = \text{sviluppo} + \text{macchine} + \text{persone che lo tengono in vita, per sempre}$$

$$\text{comprare} = \text{canone} + \text{prezzo a consumo} + \text{costo di uscita}$$

C'è poi una domanda che viene prima dei soldi: *è ciò che ci distingue dagli altri?* Una banca non costruisce il proprio sistema di posta. Il modello che decide a chi dare un prestito, forse sì.

### Lavori aperti e tempo di attesa

In media, il tempo che un lavoro passa in una squadra segue una regola semplice, la **legge di Little**:

$$\text{giorni di attesa} = \frac{\text{lavori aperti}}{\text{lavori finiti al giorno}}$$

Se apri il doppio dei lavori e ne finisci altrettanti, ognuno ci mette il doppio. Senza contare che saltare da uno all'altro rallenta tutti.

## Scriviamo il codice

I casi e i numeri sono inventati, ma il modo di ragionare è quello che userai.

### Passo 1: il piano da 40 giorni

Un assistente che risponde sui documenti aziendali, diviso in sette attività con la stima più probabile di ognuna. Simuliamo centomila volte lo stesso progetto. Ogni attività ha i suoi imprevisti, e alcuni colpiscono tutte insieme, come una persona che si ammala.

```python
import numpy as np

rng = np.random.default_rng(0)
# most likely days for each task, as written by the team on the plan
plan = {"collect the documents": 5, "search": 8, "answers with sources": 6, "evaluation": 6,
        "access rules": 5, "web page": 5, "release": 5}

def one_project(n=100_000):
    """Real days: each task is often close to the plan, sometimes much longer, rarely shorter"""
    alone = np.exp(rng.normal(0.10, 0.45, (n, len(plan))))       # one task's surprises
    shared = np.exp(rng.normal(0.05, 0.20, (n, 1)))              # and those that hit them all
    return (np.array(list(plan.values())) * alone * shared).sum(1)

days = one_project()
planned = sum(plan.values())
print(f"the plan says {planned} days. Finished by then: {np.mean(days <= planned):.0%} of times")
for q in (0.5, 0.8, 0.95): print(f"  {q:.0%} sure: {np.quantile(days, q):.0f} days")
```
```text
the plan says 40 days. Finished by then: 19% of times
  50% sure: 51 days
  80% sure: 64 days
  95% sure: 79 days
```

![Quanto dura davvero un progetto da 40 giorni](figures/estimate.it.svg)

*Il piano somma sette casi favorevoli. Che vadano bene tutti insieme è raro.*

Nessuno ha mentito, eppure il piano viene rispettato una volta su cinque. Chi promette 40 giorni fa un regalo avvelenato alla squadra. Con questi numeri la risposta giusta è: "una prima versione utile fra 50 giorni, il progetto completo entro 64, salvo sorprese".

Se la data non si può spostare, si taglia il contenuto. Decidere **che cosa lasciare fuori** a metà strada è molto meglio che scoprirlo all'ultimo giorno.

### Passo 2: scegliere senza illudersi

Tre modi di avere un modello, quattro criteri con un peso, voti da 1 a 5. La tabella è comoda, ma i pesi li ha scelti qualcuno. La funzione `how_often` li sposta un po' ventimila volte e conta chi vince.

```python
criteria = {"quality": 5, "cost": 3, "time to first version": 4, "control of the data": 4}
options = {"API of a provider": (4, 3, 5, 2), "open model on our GPUs": (3, 3, 2, 5),
           "product ready to use": (3, 2, 5, 2)}

def score(weights, marks): return np.dot(weights, marks) / np.sum(weights)

w = np.array(list(criteria.values()), float)
for name, marks in options.items(): print(f"{name:24} {score(w, marks):.2f}")

def how_often(options, tries=20_000):
    """Wobble the weights and the marks a little: who wins, and how many times?"""
    marks = np.array(list(options.values()), float)
    W = w * rng.uniform(0.6, 1.4, (tries, len(w)))
    M = marks + rng.normal(0, 0.5, (tries, *marks.shape))
    totals = (M * W[:, None]).sum(2) / W.sum(1)[:, None]
    return dict(zip(options, np.bincount(totals.argmax(1), minlength=len(options)) / tries))

print("how often each one wins if we are a little wrong:")
for name, v in how_often(options).items(): print(f"  {name:24} {v:.0%}")
strict = {k: v for k, v in options.items() if v[3] >= 4}         # data must stay in the company
print("if the data cannot leave:", list(strict))
```
```text
API of a provider        3.56
open model on our GPUs   3.25
product ready to use     3.06
how often each one wins if we are a little wrong:
  API of a provider        72%
  open model on our GPUs   23%
  product ready to use     5%
if the data cannot leave: ['open model on our GPUs']
```

L'API vince in 72 casi su 100: è una preferenza ragionevole, non una certezza. Se avesse vinto nel 98% dei casi, discutere ancora sarebbe stato tempo perso.

L'ultima riga conta più di tutta la tabella. Se i dati non possono uscire dall'azienda, due opzioni su tre spariscono e la media non serve. **Prima i vincoli, poi i punteggi.** Chiedere quali sono i vincoli, alle persone giuste e il primo giorno, è una delle cose più preziose che puoi fare.

### Passo 3: costruire o comprare?

Il conto di tre anni, mese per mese. Comprare costa un avvio, un canone e 2 centesimi a richiesta. Costruire richiede due persone per tre mesi, poi metà del tempo di una persona per sempre, più le macchine.

```python
MONTHS = np.arange(1, 37)

def cost(kind, requests):
    """Total euros after each month. People cost 6,000 euros a month"""
    if kind == "buy": return 5_000 + np.cumsum(500 + 0.020 * requests)
    build = np.where(MONTHS <= 3, 2 * 6_000, 0.5 * 6_000)        # two people, then half of one
    return np.cumsum(build + 1_500 + 0.002 * requests)           # plus the GPUs

for name, start, growth in (("small", 5e4, 1), ("growing", 5e4, 1.08), ("large", 4e5, 1)):
    traffic = start * growth ** MONTHS
    buy, build = cost("buy", traffic), cost("build", traffic)
    even = np.flatnonzero(build < buy)
    when = f"from month {MONTHS[even[0]]}" if len(even) else "never"
    print(f"{name:8} buy {buy[-1]:,.0f}, build {build[-1]:,.0f}; building pays off {when}")
```
```text
small    buy 59,000, build 192,600; building pays off never
growing  buy 225,070, build 209,207; building pays off from month 35
large    buy 311,000, build 217,800; building pays off from month 7
```

![Con il traffico che cresce le linee si incrociano](figures/buy.it.svg)

*Trentacinque mesi per pareggiare: in tre anni prezzi e modelli saranno cambiati più volte.*

Con poco traffico costruire non conviene mai, e costa il triplo. Con molto traffico conviene dal settimo mese. In mezzo il pareggio arriva così tardi che non è un argomento: meglio comprare adesso, tenere il fornitore dietro un'interfaccia propria e **fissare la data in cui rifare il conto**.

Guarda da dove viene il costo: 135.000 euro su 192.600 sono persone, non macchine. È la voce che manca quasi sempre.

### Passo 4: decidere subito o provare?

Due strade, A e B. L'istinto dice A, con il 60% di sicurezza. Una prova di due settimane dà la risposta giusta 85 volte su 100. Conviene farla?

```python
def value(tries=200_000, trial_right=0.85, trial_cost=10):
    """Two ways, and we do not know which is better. Costs in days of work"""
    a_better = rng.random(tries) < 0.6                           # our feeling: A, 60 to 40
    says_a = np.where(rng.random(tries) < trial_right, a_better, ~a_better)
    out = {}
    for name, redo in (("easy to undo", 8), ("hard to undo", 120)):
        now = redo * np.mean(~a_better)                          # we choose A at once
        after = trial_cost + redo * np.mean(says_a != a_better)  # we try for two weeks, then choose
        out[name] = now, after
    return out

for name, (now, after) in value().items():
    print(f"{name}: deciding now costs {now:.0f} days on average, trying first {after:.0f}")
```
```text
easy to undo: deciding now costs 3 days on average, trying first 11
hard to undo: deciding now costs 48 days on average, trying first 28
```

Se cambiare idea costa 8 giorni, la prova da 10 giorni è uno spreco: scegli e parti. Se ne costa 120, provare quasi dimezza il danno medio. È la tabella delle decisioni vista prima, con i numeri dentro.

C'è una terza possibilità, spesso la migliore: spendere qualche giorno per **rendere reversibile** la scelta. Un'interfaccia tra il tuo codice e il fornitore sposta la decisione dalla seconda riga alla prima.

### Passo 5: quanti lavori aperti?

Quattro persone, circa due richieste nuove a settimana, ognuna da nove giorni di lavoro. Chi ha più lavori aperti passa ogni giorno dall'uno all'altro, e perde un terzo della giornata a riprendere il filo.

```python
def team(limit, people=4, weeks=52, seed=3):
    """2 new jobs a week, 9 days of work each. Changing job every day wastes a third of it"""
    g, jobs, waiting, done = np.random.default_rng(seed), [], [], []
    for day in range(weeks * 5):
        waiting += [[day, g.gamma(6, 1.5)] for _ in range(g.poisson(0.4))]
        while waiting and len(jobs) < limit: jobs.append(waiting.pop(0))
        for p in range(people):                                  # everyone turns between their jobs
            mine = jobs[p::people]
            if mine: mine[day % len(mine)][1] -= 1.0 if len(mine) == 1 else 0.67
        done += [day - j[0] + 1 for j in jobs if j[1] <= 0]
        jobs = [j for j in jobs if j[1] > 0]
    return done

for limit in (4, 8, 16):
    runs = [team(limit, seed=s) for s in range(20)]
    print(f"at most {limit:2} open: {np.mean([len(r) for r in runs]):.0f} finished in a year, "
          f"{np.mean([np.mean(r) for r in runs]):.0f} days from request to end")
```
```text
at most  4 open: 96 finished in a year, 18 days from request to end
at most  8 open: 71 finished in a year, 42 days from request to end
at most 16 open: 68 finished in a year, 47 days from request to end
```

![Giorni di attesa per ogni limite](figures/wip.it.svg)

*Stesse persone, stesso lavoro. Cambia solo quante cose si cominciano.*

Con un lavoro a testa la squadra ne finisce 96 in un anno e ogni richiesta aspetta 18 giorni. Con 16 aperti ne finisce 68, e l'attesa sale a 47. Da fuori la seconda squadra sembra più impegnata: ha qualcosa in corso su tutto.

Limitare i lavori aperti è scomodo, perché costringe a dire "non ancora". È proprio una delle cose che ci si aspetta da chi guida.

### Passo 6: chi conosce che cosa?

Per ogni file guardiamo chi ha scritto almeno un quinto delle modifiche e lavora ancora qui. In un progetto vero i nomi arrivano da `git log`.

```python
history = {"search.py": "Ada Ada Ada Ada Bruno Ada Ada", "access.py": "Bruno Bruno Bruno",
           "evals.py": "Carla Ada Carla Bruno Carla", "api.py": "Ada Bruno Carla Ada Dario",
           "billing.py": "Elio Elio Elio Elio"}                  # who wrote each change
here = {"Ada", "Bruno", "Carla", "Dario"}                        # Elio has left

def knows(authors, share=0.2):
    """People who wrote at least a fifth of the changes and still work here"""
    names = authors.split()
    return sorted(p for p in set(names) & here if names.count(p) / len(names) >= share)

for file, authors in sorted(history.items(), key=lambda x: len(knows(x[1]))):
    print(f"{file:11} known by {len(knows(authors))}: {', '.join(knows(authors)) or 'nobody'}")
for person in sorted(here):
    alone = [f for f, a in history.items() if knows(a) == [person]]
    if alone: print(f"if {person} goes on holiday, nobody knows {', '.join(alone)}")
```
```text
billing.py  known by 0: nobody
search.py   known by 1: Ada
access.py   known by 1: Bruno
evals.py    known by 3: Ada, Bruno, Carla
api.py      known by 4: Ada, Bruno, Carla, Dario
if Ada goes on holiday, nobody knows search.py
if Bruno goes on holiday, nobody knows access.py
```

![La mappa delle conoscenze](figures/knowledge.it.svg)

*Una riga vuota è un pezzo che nessuno conosce più. Di solito lo si scopre quando si rompe.*

Il numero di persone che possono mancare prima che un pezzo si fermi si chiama **bus factor**. Qui `billing.py` è già a zero, e due file dipendono da una persona sola. Non si risolve con la documentazione, che nessuno legge: si risolve facendo fare la prossima modifica di `search.py` a Bruno, con la review di Ada.

Per eseguirlo: `python learn.py run 58`.

## In produzione

### Un design doc, da copiare

```markdown
# Answers on company documents
Author: Ada · Reviewers: Bruno (security), Carla (customer service) · Decision by: 14 March · Status: in review

## Problem
Customer service spends 11 hours a week looking for rules in 900 documents. We will call it solved
when 8 questions out of 10 get a correct answer with its source in under 10 seconds.

## Not included
Contracts with single customers. Answers sent to customers without a person reading them.

## Proposal
Search over the documents plus a model behind an API. (drawing) About 3,000 questions a month, 40 euros.
Access rules are applied before the search: nobody sees a passage they could not open.

## Alternatives
- Model on our own GPUs: 3 times the cost at this traffic. To reconsider above 400,000 questions a month.
- Ready-made product: does not read our access rules.

## Risks and way back
The answers are wrong: they always show the source, and a switch turns the feature off in a minute.
The provider raises its prices: it sits behind our interface, changing takes about 3 days.

## Open questions
Can personal data leave the EU? (Bruno, by 7 March)
```

Nota i **numeri**: 11 ore, 8 su 10, 10 secondi. E la sezione su che cosa *non* si fa, che evita metà delle discussioni.

### Decisioni piccole: gli ADR

Un **ADR**, *architecture decision record*, è la versione di dieci righe, salvata in Git accanto al codice: contesto, decisione, conseguenze, data. Non si cancella mai: se cambi idea, ne scrivi uno nuovo che sostituisce il vecchio.

### Una code review che aiuta

Guarda le cose in quest'ordine: risolve il problema giusto? Che cosa succede quando qualcosa va storto? Ci sono i test? Si capisce? Lo stile viene per ultimo, e lo controlla uno strumento automatico.

| Invece di | Scrivi |
|---|---|
| "Questo è sbagliato" | "Se la lista è vuota, qui dà errore. Aggiungiamo un test?" |
| "Perché l'hai fatto così?" | "Non ho capito perché serve la copia. C'è un caso che non vedo?" |
| "Rinomina la variabile" | "*Facoltativo:* `price` mi sembrerebbe più chiaro" |
| Silenzio | "Bella idea quella di scartare le richieste scadute, la uso anch'io" |

Rispondi entro un giorno lavorativo: una modifica ferma blocca una persona. E se una discussione supera i quattro messaggi, parlatevi a voce e poi scrivete la conclusione.

### Aiutare gli altri a crescere

- **Dai problemi, non istruzioni.** "Trova un modo per ridurre l'attesa" insegna più di "aggiungi una cache qui".
- **Pensa ad alta voce.** Il risultato lo vedono tutti, il modo in cui ci arrivi no.
- **Non rispondere subito.** "Che cosa hai già provato?" e "tu che cosa faresti?" sono le due domande più utili.
- **Lascia sbagliare dove costa poco**, e resta vicino dove costa molto.
- **Dai credito in pubblico**, correggi in privato.

### Quando non sei d'accordo

1. Ripeti la posizione dell'altra persona finché non dice "esatto".
2. Trova su quale **fatto** siete in disaccordo, e chiediti se si può misurare.
3. Se la decisione è reversibile, provate la sua idea e fissate quando riguardarla.
4. Se la decisione va contro il tuo parere, dillo una volta con chiarezza, fallo scrivere, poi **aiuta a farla riuscire**.

### Parlare con chi non è tecnico

Chi decide il budget non ha bisogno di sapere che cos'è un embedding. Ha bisogno di: che cosa cambia per le persone, quanto costa, che cosa può andare storto, che cosa ti serve da lui o da lei. La conclusione va nella **prima** frase: "Propongo di rimandare il lancio di due settimane, perché una risposta su dieci è sbagliata".

### La domanda al colloquio

"Racconta un disaccordo", "racconta un errore". Prepara cinque o sei storie vere con questa struttura: **situazione, che cosa dovevi fare, che cosa hai fatto tu, risultato con un numero, che cosa rifaresti diversamente**. L'ultima parte è quella che distingue. Un errore raccontato bene vale più di un successo raccontato male.

## Errori tipici

- **Essere il collo di bottiglia.** Se ogni decisione passa da te, la squadra va alla tua velocità e tu non dormi. Chiediti ogni settimana che cosa potresti cedere.
- **Il design doc scritto dopo il codice.** A quel punto è una giustificazione, e chi lo legge non può più cambiare niente.
- **Scegliere una tecnologia perché è interessante.** È legittimo volerla imparare, ma va detto. Ogni strumento nuovo si paga per anni.
- **La tabella con i pesi aggiustati.** Si sa già chi deve vincere e si ritoccano i numeri. Scrivi i pesi **prima** di dare i voti.
- **Trasformare una stima in una promessa.** Hai detto "circa 40 giorni" e nella presentazione è diventato "il 15 marzo". Dai sempre l'intervallo, per iscritto.
- **La grande riscrittura.** Un anno senza novità, e alla fine si ritrovano gli stessi errori con nomi diversi. Quasi sempre conviene sostituire un pezzo per volta.
- **Tacere un problema per non disturbare.** Una cattiva notizia data presto è un'informazione. La stessa notizia il giorno prima della consegna è un guaio.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Design doc | Un testo breve, scritto prima del codice, con problema, proposta e alternative |
| ADR | La registrazione di una singola decisione e dei suoi motivi |
| Stakeholder | Chi è toccato dal progetto o può fermarlo |
| Stima all'80% | Il tempo entro cui si finisce in 8 casi su 10 |
| Decisione reversibile | Una scelta che si annulla con poca spesa |
| Costruire o comprare | La scelta tra fare in casa e pagare un fornitore |
| Lock-in | Quanto è difficile lasciare un fornitore |
| WIP | I lavori cominciati e non finiti, *work in progress* |
| Legge di Little | Più lavori aperti, più attesa per ognuno |
| Bus factor | Quante persone possono mancare prima che un pezzo si fermi |

## Esercizio: I numeri dietro una decisione

Scrivi i piccoli calcoli che rendono più onesta una discussione tecnica.

- **`choose`** scarta le opzioni che non rispettano un vincolo e poi mette in ordine le altre per media pesata. *Suggerimento: prima i vincoli, poi i punteggi. A parità di punteggio usa l'ordine alfabetico.*
- **`break_even`** trova il primo mese in cui costruire è costato meno che comprare, sommando tutto dall'inizio. *Suggerimento: confronta i totali, non il costo del singolo mese.*
- **`worth_trying`** dice se conviene fare una prova prima di decidere. *Suggerimento: confronta il danno medio scegliendo subito con quello della prova più il danno che resta, perché anche la prova può sbagliare.*
- **`waiting_days`** applica la legge di Little.
- **`at_risk`** trova i file conosciuti da al massimo una persona ancora presente. *Suggerimento: contano le persone che hanno scritto almeno una certa quota delle modifiche.*
- **`review_order`** mette in ordine i commenti di una review: prima quelli che bloccano, poi le domande, infine i facoltativi. *Suggerimento: dentro ogni gruppo l'ordine originale resta.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 58
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Le tue stime.** Per due settimane scrivi, prima di ogni attività, quanto pensi che durerà. Alla fine calcola il rapporto tra tempo vero e stima, e usalo nel passo 1. *Suggerimento: guarda la mediana e il caso peggiore, non la media.*
2. **Un prezzo che scende.** Nel passo 3 il fornitore dimezza il prezzo per richiesta dopo un anno. Quando conviene costruire con il traffico in crescita? *Suggerimento: moltiplica `requests` per un vettore di prezzi che cambia al tredicesimo mese.*
3. **La mappa vera.** Prendi un repository open source e costruisci `history` da `git log --format=%an --name-only`. Quali file dipendono da una persona sola? *Suggerimento: conta solo l'ultimo anno.*
4. **Due pagine.** Scrivi il design doc del progetto finale di questo percorso, prima di cominciarlo, e fallo leggere a qualcuno. *Suggerimento: chiedi "qual è la parte più debole?", non "ti piace?".*

**Hai finito quando** hai un design doc con numeri, almeno due alternative scartate con il motivo e un modo per tornare indietro, una persona ti ha fatto cambiare qualcosa, e sai raccontare in tre minuti una tua decisione e che cosa rifaresti diversamente.

## Mettiti alla prova

**1. Sommi le stime più probabili di sette attività e ottieni 40 giorni. Perché è facile finire in ritardo?**

- **A.** Le persone lavorano poco
- **B.** Un'attività può durare il triplo, ma non può durare meno di zero: gli imprevisti spingono da una parte sola
- **C.** Le somme sono sbagliate

<details>
<summary>Risposta</summary>

**B.** Nella simulazione il piano da 40 giorni viene rispettato 19 volte su 100. Per essere sicuri all'80% ne servono 64.

</details>

**2. Una decisione si può annullare in un giorno. Come la prendi?**

- **A.** In fretta: provare costa meno che discutere
- **B.** Con un documento di dieci pagine
- **C.** Aspettando che siano tutti d'accordo

<details>
<summary>Risposta</summary>

**A.** La cura va spesa dove tornare indietro costa molto: formato dei dati, contratti, scelte che altri useranno.

</details>

**3. Che cosa rende utile la sezione delle alternative in un design doc?**

- **A.** Rende il documento più lungo
- **B.** Fa vedere che la proposta è l'unica possibile
- **C.** Spiega perché non sono state scelte, così nessuno rifà la discussione fra sei mesi

<details>
<summary>Risposta</summary>

**C.** Chi arriva dopo vede il risultato, non i motivi. Se le condizioni cambiano, saprà anche che cosa riconsiderare.

</details>

**4. Una squadra di quattro persone ha 16 lavori aperti e finisce tutto tardi. Qual è la prima mossa?**

- **A.** Assumere altre persone
- **B.** Finire quelli aperti prima di cominciarne altri
- **C.** Chiedere stime più precise

<details>
<summary>Risposta</summary>

**B.** Passare da un lavoro all'altro spreca tempo e allunga ogni attesa. Con un limite di 4, nella simulazione si passa da 47 a 18 giorni.

</details>

**5. In una code review trovi un nome di variabile che non ti piace. Che cosa scrivi?**

- **A.** Niente, oppure un suggerimento segnato come facoltativo
- **B.** Blocchi la modifica finché non lo cambia
- **C.** Lo riscrivi tu senza dirlo

<details>
<summary>Risposta</summary>

**A.** Se ogni commento sembra obbligatorio, quello importante si perde. Distingui sempre un problema da una preferenza.

</details>

## Per approfondire

- [Google engineering practices: how to do a code review](https://google.github.io/eng-practices/review/reviewer/)
- [Architecture decision records](https://adr.github.io/)
- [StaffEng: guides on technical leadership](https://staffeng.com/guides/)

---

[← 57. Progettare un sistema di computer vision, dalla lente al colloquio](../57-vision-system-design/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
