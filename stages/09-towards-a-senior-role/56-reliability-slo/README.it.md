[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Affidabilità: promesse misurabili, carico e incidenti

Un servizio che funziona non basta: deve continuare a funzionare. Fissi un obiettivo, costruisci allarmi che suonano solo quando serve, trovi il punto in cui il sistema crolla e impari da un guasto.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/56-reliability-slo/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/reliability-slo)

## A cosa serve

Un'app che risponde ai clienti di un negozio è online da sei mesi. La direzione chiede: "è affidabile?". Chi l'ha scritta risponde di sì. Il servizio clienti risponde di no. Hanno ragione tutti e due, perché nessuno ha mai detto **che cosa vuol dire affidabile**.

Poi arriva un lunedì difficile. Il servizio del modello rallenta per dieci secondi, le persone ricaricano la pagina, il traffico triplica. Il modello torna veloce, ma l'app rimane giù per un'ora. Il guasto è durato dieci secondi, il disastro sessanta minuti.

Scrivere un servizio che funziona è il primo passo. Il secondo è farlo continuare a funzionare quando le cose vanno storte, e di solito è la responsabilità di chi ha più esperienza. In un colloquio per un ruolo senior le domande sono queste: *che cosa prometti? quanto carico regge? come te ne accorgi? che cosa fai quando cade?*

In questa lezione rispondi con i numeri, simulando un mese di vita di un servizio.

## Come funziona

### Dalla parola alla misura

Tre sigle che sentirai ovunque:

| Sigla | Significa | Esempio |
|---|---|---|
| **SLI**, indicatore | Che cosa misuri | La percentuale di risposte corrette entro 2 secondi |
| **SLO**, obiettivo | Il valore che vuoi raggiungere | 99,9% in 30 giorni |
| **SLA**, accordo | Che cosa succede se non ci arrivi | Rimborso del 10% al cliente |

L'indicatore va scelto dal punto di vista di chi usa il servizio. "La CPU è al 60%" non interessa a nessuno. "Su mille domande, 999 hanno avuto risposta" sì.

$$\text{SLI} = \frac{\text{richieste andate bene}}{\text{richieste totali}}$$

### Il 100% è l'obiettivo sbagliato

Ogni nove in più costa molto. Ecco quanti minuti di stop al mese permette ogni livello:

| Obiettivo | Stop permesso in 30 giorni |
|---|---|
| 99% | 7 ore e 12 minuti |
| 99,9% | 43 minuti |
| 99,99% | 4 minuti |
| 99,999% | 26 secondi |

Con quattro minuti al mese nessuna persona fa in tempo ad accendere il portatile: deve rimediare il sistema da solo. E chi usa la tua app dal telefono in treno non noterebbe la differenza.

Quello che resta tra l'obiettivo e il 100% si chiama **error budget**:

$$\text{budget} = (1 - \text{SLO}) \cdot \text{richieste}$$

Cioè: con un milione di richieste e un obiettivo del 99,9%, puoi sbagliarne mille. Cambia il modo di discutere. Chi vuole pubblicare novità e chi vuole stabilità non litigano più a sensazione: **se il budget c'è si pubblica, se è finito ci si ferma e si aggiusta.**

### Un allarme deve voler dire "alzati"

Un allarme che suona per niente viene ignorato, anche il giorno in cui è vero. Un buon allarme non guarda gli errori in sé, ma **quanto in fretta stai consumando il budget**. Questa velocità si chiama **burn rate**:

$$\text{burn rate} = \frac{\text{percentuale di errori adesso}}{1 - \text{SLO}}$$

Con burn rate 1 il budget finisce esattamente a fine mese. Con 14 finisce in circa due giorni: bisogna alzarsi subito. Con 3 finisce in dieci giorni: si guarda domattina.

### Perché un servizio affollato diventa lento

Pensa alla cassa di un supermercato. Se arriva un cliente ogni due minuti e servirlo ne richiede uno, la cassa lavora metà del tempo. Eppure ogni tanto due clienti arrivano insieme e uno aspetta. Quando la cassa è occupata al 95%, basta un piccolo gruppo e la coda non si smaltisce più.

La formula, nel caso di una sola cassa e arrivi casuali, è

$$\text{tempo totale} = \frac{\text{tempo di servizio}}{1 - \text{occupazione}}$$

Con occupazione al 50% il tempo raddoppia, al 90% diventa dieci volte, al 99% cento volte. Per questo un sistema sano **non** lavora al 100%: il margine serve ad assorbire i momenti di punta.

### Il circolo che non si spezza

![Il guasto finisce, il circolo no](figures/loop.it.svg)

*Ogni passaggio alimenta il successivo. Tolta la causa, il giro continua da solo.*

Riprovare dopo un errore, cioè fare un **retry**, sembra sempre una buona idea. Quando il problema è il carico, però, ogni retry aggiunge carico. Il server intanto lavora su domande di persone che se ne sono già andate. Questo tipo di guasto si chiama **metastabile**: serve una spinta per entrarci, e poi non ne esci senza intervenire.

## Scriviamo il codice

### Passo 1: un mese di richieste

Simuliamo 30 giorni, minuto per minuto, con più traffico di giorno e meno di notte. Ci mettiamo due guasti molto diversi: 25 minuti in cui fallisce il 60% delle richieste, e tre giorni in cui ne fallisce lo 0,35%.

```python
import numpy as np

rng = np.random.default_rng(0)
DAYS, MINUTES = 30, 30 * 24 * 60
hour = np.arange(MINUTES) / 60 % 24
requests = rng.poisson(200 + 150 * np.sin((hour - 9) / 24 * 2 * np.pi))   # more by day

broken = np.full(MINUTES, 0.0002)                                # a few errors are always there
broken[9 * 1440 + 600:9 * 1440 + 625] = 0.60                     # day 10: 25 minutes, serious
broken[20 * 1440:23 * 1440] = 0.0035                             # days 21-23: small but constant
errors = rng.binomial(requests, broken)

SLO = 0.999                                                      # the promise: 99.9% good answers
budget = (1 - SLO) * requests.sum()
good = 1 - errors.sum() / requests.sum()
print(f"{requests.sum():,} requests, {errors.sum():,} errors: {good:.3%} good answers")
print(f"budget {budget:,.0f} errors, used {errors.sum() / budget:.0%}")
for name, a, b in (("the 25 minutes", 13560, 13585), ("the 3 slow days", 28800, 33120)):
    print(f"  {name}: {errors[a:b].sum():,} errors, {errors[a:b].sum() / budget:.0%} of it")
```
```text
8,635,571 requests, 8,295 errors: 99.904% good answers
budget 8,636 errors, used 96%
  the 25 minutes: 3,748 errors, 43% of it
  the 3 slow days: 3,013 errors, 35% of it
```

![Il budget che resta, giorno per giorno](figures/budget.it.svg)

*Il primo guasto lo ricordano tutti. Il secondo non l'ha notato nessuno, e ha tolto quasi altrettanto.*

La promessa è mantenuta per un soffio: 99,904% contro 99,9%. Il 96% del budget è speso. Guarda le ultime due righe: tre giorni di piccoli errori costano quasi quanto mezz'ora di disastro. Senza un budget da tenere d'occhio, non li avresti mai cercati.

### Passo 2: tre allarmi a confronto

Il primo suona ogni volta che un minuto supera lo 0,1% di errori. Gli altri due guardano il burn rate su due finestre insieme: quella lunga dice che il problema è serio, quella corta che **è ancora in corso**.

```python
def burn(window):
    """How many times faster than allowed the budget is being spent, over the last minutes"""
    e, r = (np.convolve(x, np.ones(window))[:MINUTES] for x in (errors, requests))
    return e / r / (1 - SLO)

def alarms(on):
    """Minutes at which the alarm starts ringing; it can ring again only after an hour of quiet"""
    starts, last = [], -10**9
    for m in np.flatnonzero(on):
        if m - last > 60: starts.append(m)
        last = m
    return starts

def clock(m): return f"day {m // 1440 + 1} {m % 1440 // 60:02}:{m % 60:02}"

rules = {"every bad minute": errors / requests > 1 - SLO,
         "fast (14x, last hour)": (burn(60) > 14.4) & (burn(5) > 14.4),
         "slow (3x, last day)": (burn(1440) > 3) & (burn(120) > 3)}
for name, on in rules.items():
    s = alarms(on)
    true = [m for m in s if broken[max(m - 5, 0):m + 1].max() > 0.001]
    print(f"{name:22} {len(s):3} alarms, {len(s) - len(true):3} for nothing. True ones:",
          ", ".join(map(clock, true)))
```
```text
every bad minute       143 alarms, 142 for nothing. True ones: day 10 10:00
fast (14x, last hour)    1 alarms,   0 for nothing. True ones: day 10 10:01
slow (3x, last day)      3 alarms,   0 for nothing. True ones: day 10 10:05, day 21 19:53, day 22 05:02
```

Il primo allarme suona 143 volte in un mese, e 142 per niente: di notte, con 50 richieste al minuto, basta un solo errore per superare la soglia. Non ha neppure segnalato i tre giorni difficili, perché quando sono cominciati stava già suonando.

Gli altri due non sbagliano mai. Quello **veloce** scopre il guasto grave in un minuto. Quello **lento** trova anche il problema silenzioso del giorno 21, dopo una ventina di ore. Sono lentezze giuste: il primo sveglia qualcuno, il secondo apre un ticket.

### Passo 3: dove sta il ginocchio?

Quattro worker, ognuno impiega in media un decimo di secondo. In teoria 40 richieste al secondo. Aumentiamo il traffico e guardiamo due numeri: il tempo entro cui risponde a metà delle richieste (**p50**) e quello entro cui risponde al 99% (**p99**).

```python
def service(rate, workers=4, mean=0.1, n=40_000, seed=1):
    """Requests arrive at random and take the first free worker. Seconds from arrival to answer"""
    g = np.random.default_rng(seed)
    arrive, work = np.cumsum(g.exponential(1 / rate, n)), g.exponential(mean, n)
    free, took = np.zeros(workers), np.empty(n)
    for i in range(n):
        w = free.argmin()
        free[w] = max(free[w], arrive[i]) + work[i]
        took[i] = free[w] - arrive[i]
    return took

print("4 workers, 0.1 s each: at most 40 requests per second")
curve = {}
for rate in (10, 20, 28, 32, 36, 38, 39):
    t = service(rate)
    curve[rate] = np.median(t), np.quantile(t, 0.99)
    print(f"{rate}/s, busy {rate / 40:.0%}: half within {curve[rate][0]:.2f} s, "
          f"99% within {curve[rate][1]:.2f} s")
```
```text
4 workers, 0.1 s each: at most 40 requests per second
10/s, busy 25%: half within 0.07 s, 99% within 0.46 s
20/s, busy 50%: half within 0.08 s, 99% within 0.47 s
28/s, busy 70%: half within 0.10 s, 99% within 0.54 s
32/s, busy 80%: half within 0.13 s, 99% within 0.66 s
36/s, busy 90%: half within 0.22 s, 99% within 1.08 s
38/s, busy 95%: half within 0.38 s, 99% within 1.60 s
39/s, busy 98%: half within 0.61 s, 99% within 2.17 s
```

![Il ginocchio della curva](figures/knee.it.svg)

*Fino al 70% non succede quasi niente. Poi la curva si impenna.*

Da 28 a 38 richieste al secondo il traffico cresce di un terzo, e l'attesa dei più lenti triplica. Il numero da portarsi a casa non è 40, il massimo teorico, ma **32**: il carico oltre il quale conviene aggiungere macchine.

La media nasconde tutto questo. Se ogni pagina fa 20 richieste, circa una pagina su cinque ne incontra almeno una dell'1% più lento: il p99 è un'esperienza comune.

### Passo 4: il test di carico che mente

Provi il servizio con 20 utenti finti. Ognuno manda una domanda, aspetta la risposta e ne manda un'altra. Al secondo 20 il server si blocca per 10 secondi. Poi ripeti con un ritmo fisso di 20 domande al secondo, che arrivano comunque.

```python
def polite_test(users=20, freeze=10.0, length=60.0):
    """Each user waits for an answer before asking again. The server freezes at 20 s"""
    took = []
    for u in range(users):
        now = u * 0.05
        while now < length:
            done = (20 + freeze if 20 <= now < 20 + freeze else now) + 0.1
            took.append(done - now)
            now = max(done, now + 1)                             # at most one question per second
    return np.array(took)

def steady_test(rate=20, freeze=10.0, length=60.0):
    """Requests arrive at a fixed pace, whether or not the server answers"""
    now = np.arange(0, length, 1 / rate)
    return np.where((now >= 20) & (now < 20 + freeze), 20 + freeze + 0.1 - now, 0.1)

for name, t in (("polite", polite_test()), ("steady", steady_test())):
    print(f"{name}: {len(t)} requests, {np.mean(t > 1):.1%} above one second, "
          f"95% within {np.quantile(t, 0.95):.1f} s")
```
```text
polite: 1020 requests, 2.0% above one second, 95% within 0.1 s
steady: 1200 requests, 15.2% above one second, 95% within 7.1 s
```

Stesso server, stesso blocco. Il primo test dice che il 95% delle risposte arriva in 0,1 secondi, il secondo che servono 7,1 secondi. Il primo è troppo educato: quando il server si ferma, smette di fare domande, e proprio il momento peggiore resta quasi senza misure. Questo errore ha un nome, **coordinated omission**.

Le persone vere non si coordinano con il tuo server. Quando scegli lo strumento, controlla che possa mandare richieste a **ritmo fisso**, spesso indicato come *open model* o *constant arrival rate*.

### Passo 5: dieci secondi di guasto

Il servizio riceve 80 richieste al secondo e può gestirne 100. Dal secondo 60 al 70 ne gestisce solo 20. Chi aspetta più di 2 secondi rinuncia. Proviamo cinque modi di reagire.

```python
from collections import deque

def storm(retries=3, wait=0.0, share=1.0, drop_old=False, seconds=240):
    """80 requests/s, room for 100. From second 60 to 70 the room falls to 20. Patience: 2 s"""
    g, tick, patience = np.random.default_rng(2), 0.1, 2.0
    queue, later, credit = deque(), [], 0.0                      # a request is (arrived, attempt)
    useful = np.zeros(seconds)
    for k in range(int(seconds / tick)):
        now = k * tick
        fresh = g.poisson(80 * tick)
        credit += fresh * share                                  # how many retries are allowed
        queue.extend([(now, 0)] * fresh + [(now, n) for at, n in later if at <= now])
        later = [r for r in later if r[0] > now]
        room = (20 if 60 <= now < 70 else 100) * tick
        while room >= 1 and queue:
            arrived, _ = queue.popleft()
            late = now - arrived > patience                      # the user has already left
            if late and drop_old: continue                       # throwing it away costs nothing
            room -= 1                                            # a ghost costs like the others
            useful[int(now + 1e-9)] += not late
        for arrived, n in queue:                                 # who has just lost patience?
            if now - arrived <= patience: break
            if now - arrived <= patience + tick and n < retries and credit >= 1:
                credit -= 1
                later.append((now + wait * 2 ** n * g.uniform(0.5, 1.5), n + 1))
    return useful

ways = {"no retries": dict(retries=0), "three retries at once": {},
        "three, waiting longer": dict(wait=1.0),
        "retries only 10%": dict(wait=1.0, share=0.1), "old ones dropped": dict(drop_old=True)}
stories = {name: storm(**kw) for name, kw in ways.items()}
print("useful answers per second      before  +30 s  +2.5 min")
for name, u in stories.items():
    print(f"{name:30} {u[40:60].mean():6.0f} {u[90:110].mean():6.0f} {u[210:230].mean():9.0f}")
```
```text
useful answers per second      before  +30 s  +2.5 min
no retries                         81     78        81
three retries at once              81      0         0
three, waiting longer              81      0         0
retries only 10%                   81      0        80
old ones dropped                   81     76        81
```

![Lo stesso guasto con tre strategie](figures/storm.it.svg)

*La fascia scura è il guasto. Con tre retry il servizio non torna più.*

Leggiamo le righe:

- **Tre retry immediati:** dopo due minuti e mezzo il servizio è ancora a zero. Ogni domanda diventa quattro, 320 al secondo contro 100.
- **Aspettare di più tra un retry e l'altro** non cambia niente: le domande si spostano nel tempo, ma restano quattro volte tante.
- **Retry al massimo sul 10% del traffico:** si riprende, ma ci mette più di un minuto a smaltire la coda.
- **Scartare le richieste scadute:** si riprende subito, perché il server lavora solo per chi sta ancora aspettando.

Le ultime due si usano insieme. La prima si chiama **retry budget**. Per la seconda si passa la scadenza insieme alla richiesta, così ogni servizio sa quando non vale più la pena di rispondere.

### Passo 6: quanto puoi promettere?

L'app dipende dalla sua API, dal database, dalla ricerca e dal provider del modello. Se le servono tutti, le disponibilità si moltiplicano:

$$A = A_1 \cdot A_2 \cdot A_3 \cdot A_4$$

```python
MONTH = 30 * 24 * 60

def minutes_down(up): return f"{up:.3%}, {(1 - up) * MONTH:4.0f} minutes down a month"

api, database, search, model = 0.9995, 0.9995, 0.999, 0.995      # availability of each piece
print("all needed:           ", minutes_down(api * database * search * model))
print("two model providers:  ", minutes_down(api * database * search * (1 - (1 - model) ** 2)))
shared = 0.2                                                     # a fifth of the faults hit both
pair = 1 - ((1 - model) * shared + ((1 - model) * (1 - shared)) ** 2)
print("the same, but related:", minutes_down(api * database * search * pair))
print("search is optional:   ", minutes_down(api * database * pair))
```
```text
all needed:            99.301%,  302 minutes down a month
two model providers:   99.798%,   87 minutes down a month
the same, but related: 99.699%,  130 minutes down a month
search is optional:    99.799%,   87 minutes down a month
```

![Minuti di stop al mese](figures/chain.it.svg)

*Un secondo provider aiuta. Anche rendere facoltativo un pezzo aiuta, e non costa niente.*

Con tutti i pezzi obbligatori ti aspettano 302 minuti di stop al mese: prometterne 43 sarebbe una bugia. Un secondo provider riduce molto, ma non quanto dice il calcolo ingenuo. Se i due usano lo stesso data center, a volte cadono insieme: qui basta un quinto di guasti in comune per passare da 87 a 130 minuti.

L'ultima riga è la più interessante. Se la ricerca non risponde, l'app può rispondere lo stesso, avvisando che la risposta non è aggiornata. Si chiama **graceful degradation**: meglio un servizio ridotto che nessun servizio.

### Passo 7: dove sono finiti 57 minuti?

Il lunedì difficile, riscritto come una sequenza di orari.

```python
story = [("10:00", "a release changes the timeout from 2 to 30 seconds", "start"),
         ("10:12", "the model provider slows down, the queue grows", "users notice"),
         ("10:31", "a customer writes to support", "we know"),
         ("10:38", "the person on call opens the laptop", ""),
         ("11:05", "someone remembers the release", "cause found"),
         ("11:09", "rollback done, errors stop", "over")]

def minutes(t): return int(t[:2]) * 60 + int(t[3:])

at = {mark: minutes(t) for t, _, mark in story if mark}
steps = ["users notice", "we know", "cause found", "over"]
total = at["over"] - at["users notice"]
for a, b in zip(steps, steps[1:]):
    print(f"{a:12} -> {b:12} {at[b] - at[a]:3} minutes, {(at[b] - at[a]) / total:.0%}")
waited = at["we know"] - at["users notice"]
print(f"with the fast alarm of step 2: {total - waited + 1} minutes instead of {total}")
```
```text
users notice -> we know       19 minutes, 33%
we know      -> cause found   34 minutes, 60%
cause found  -> over           4 minutes, 7%
with the fast alarm of step 2: 39 minutes instead of 57
```

![I 57 minuti, uno per uno](figures/timeline.it.svg)

*Rimediare ha richiesto quattro minuti. Tutto il resto è servito a capire.*

È quasi sempre così: la correzione è rapida, il tempo se ne va prima. Per questo gli interventi più utili sono un allarme migliore e una regola semplice: **se qualcosa si rompe dopo una pubblicazione, prima torna indietro e poi cerca la causa.**

Per eseguirlo: `python learn.py run 56`.

## In produzione

### Scegliere gli SLO

1. Elenca le due o tre cose che le persone fanno con il servizio. Ognuna ha il suo obiettivo.
2. Misura per un mese che cosa ottieni **oggi**. Partire da un numero inventato non serve.
3. Fissa l'obiettivo un po' sotto quello che già raggiungi, e scrivi che cosa succede quando il budget finisce. Fatelo firmare da chi decide le priorità.
4. Se nessuno si lamenta quando manchi l'obiettivo, era troppo alto. Se le persone si lamentano e l'obiettivo è rispettato, stai misurando la cosa sbagliata.

Per un'app con un LLM servono almeno due indicatori in più: il **tempo al primo token**, che è quello che si percepisce, e la **qualità**, per esempio la percentuale di risposte con una fonte valida. Un servizio che risponde in fretta cose sbagliate è rotto, anche se la dashboard è verde.

### Gli allarmi in Prometheus

La regola veloce del passo 2, nel linguaggio di Prometheus. Le percentuali si calcolano da un contatore di richieste:

```yaml
groups:
  - name: chat-slo
    rules:
      - alert: BudgetBurningFast
        expr: |
          sum(rate(http_requests_total{app="chat", code=~"5.."}[1h])) / sum(rate(http_requests_total{app="chat"}[1h])) > 14.4 * 0.001
          and
          sum(rate(http_requests_total{app="chat", code=~"5.."}[5m])) / sum(rate(http_requests_total{app="chat"}[5m])) > 14.4 * 0.001
        labels: {severity: page}
        annotations:
          summary: "At this pace the monthly error budget is gone in two days"
          runbook: "https://wiki.example.com/chat/errors"
```

Ogni allarme porta con sé un **runbook**, cioè la pagina che dice che cosa controllare e che cosa fare. Chi viene svegliato alle tre di notte non è al suo meglio.

### Un test di carico con k6

```javascript
import http from 'k6/http';

export const options = {
  scenarios: {
    steady: {
      executor: 'ramping-arrival-rate',   // fixed pace: does not slow down with the server
      startRate: 10, timeUnit: '1s', preAllocatedVUs: 200,
      stages: [{ target: 40, duration: '10m' }],
    },
  },
  thresholds: { http_req_duration: ['p(99)<2000'], http_req_failed: ['rate<0.001'] },
};

export default function () { http.post('https://staging.example.com/ask', JSON.stringify({ q: 'Where is my order?' })); }
```

Si prova su un ambiente di test, con dati simili a quelli veri, e con il permesso di chi gestisce i servizi coinvolti. Se dietro c'è un modello a pagamento, fai prima il conto di quanto costa il test.

### Le difese, in ordine

| Difesa | Che cosa fa |
|---|---|
| **Timeout** su ogni chiamata | Nessuno aspetta per sempre |
| **Retry** pochi, con attesa casuale e un budget | Supera i piccoli intoppi senza peggiorare quelli grandi |
| **Idempotenza** | Ripetere una richiesta non addebita due volte |
| **Circuit breaker** | Dopo molti errori smette di chiamare per un po' |
| **Load shedding** | Oltre un limite rifiuta subito, invece di rallentare tutti |
| **Isolamento** | Un cliente rumoroso non consuma le risorse degli altri |

L'attesa casuale, detta **jitter**, evita che tutti riprovino nello stesso istante.

### Durante un incidente

Servono tre ruoli, anche se le persone sono due: chi **coordina** e decide, chi **interviene**, chi **comunica** con il resto dell'azienda e con i clienti. Le priorità sono sempre nell'ordine: fermare il danno, capire, sistemare per bene.

### Il postmortem

Si scrive entro pochi giorni e risponde a cinque punti:

1. **Impatto**: quante persone, per quanto tempo, quanto budget.
2. **Cronologia**, con gli orari, come nel passo 7.
3. **Condizioni** che hanno reso possibile il guasto. Di solito sono più d'una: il timeout sbagliato, il test mancante, l'allarme lento.
4. **Che cosa ha funzionato**, per non perderlo.
5. **Azioni**, ognuna con un nome e una data.

È **senza colpe**: si scrive "la configurazione permetteva un timeout di 30 secondi", non "Bruno ha sbagliato". Non è gentilezza. Se le persone hanno paura, nascondono le informazioni di cui hai bisogno.

## Errori tipici

- **Promettere il 99,99% perché suona bene.** Ogni nove richiede macchine doppie, turni di notte e rilasci più lenti. Chiedi prima quanto costa un'ora di stop.
- **Un allarme per ogni metrica.** CPU alta, memoria alta, disco pieno: se nessuno ne risente, non è un'emergenza. Sveglia le persone solo per ciò che toccano gli utenti.
- **Retry a ogni livello.** Il browser riprova tre volte, l'API tre, la libreria tre: una domanda ne genera 27 o più. Riprova in un punto solo.
- **Guardare soltanto la media.** Il 98% delle risposte in 0,1 secondi e il 2% in 20 fanno mezzo secondo di media, e una persona su cinquanta che non torna più.
- **Il modello di riserva mai provato.** Il giorno del guasto si scopre che la chiave è scaduta. Spegni apposta il provider principale una volta al mese, in orario di lavoro.
- **Un health check che mente.** Dice "sto bene" perché il processo è vivo, mentre il database non risponde. Ma se controlla anche i servizi facoltativi, un piccolo guasto spegne tutte le copie insieme.
- **Un postmortem con venti azioni.** Non ne farà nessuna nessuno. Scegline tre e segui quelle.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| SLI | La misura di quanto bene va il servizio per chi lo usa |
| SLO | Il valore che quella misura deve raggiungere |
| SLA | Il contratto con il cliente, con le conseguenze |
| Error budget | Gli errori permessi prima di mancare l'obiettivo |
| Burn rate | Quanto in fretta si consuma il budget |
| p50, p99 | I tempi entro cui si risponde al 50% e al 99% delle richieste |
| Retry | Un nuovo tentativo dopo un errore |
| Jitter | Un'attesa casuale, per non riprovare tutti insieme |
| Guasto metastabile | Un blocco che continua anche quando la causa è sparita |
| Load shedding | Rifiutare una parte del traffico per salvare il resto |
| Graceful degradation | Offrire un servizio ridotto invece di fermarsi |
| Runbook | Le istruzioni per chi risponde a un allarme |
| Postmortem | L'analisi scritta di un incidente, senza colpe |

## Esercizio: Il guardiano di un servizio

Scrivi i calcoli e le difese che tengono in piedi un servizio.

- **`budget_left`** dice quale parte dell'error budget rimane. *Suggerimento: può essere negativa, se hai già mancato l'obiettivo.*
- **`burn_rate`** dice quante volte più in fretta del permesso stai consumando il budget. *Suggerimento: con zero richieste non stai consumando niente.*
- **`should_page`** decide se svegliare qualcuno: il burn rate deve superare la soglia sia nella finestra lunga sia in quella corta. *Suggerimento: la finestra corta evita di suonare per un problema già finito.*
- **`percentile`** calcola il p50, il p99 e così via. *Suggerimento: ordina i tempi e prendi quello in posizione `ceil(q * n)`, contando da 1.*
- **`availability`** combina pezzi obbligatori e gruppi di riserva. *Suggerimento: un gruppo cade solo se cadono tutti i suoi membri.*
- **`RetryBudget`** permette i retry solo fino a una certa parte del traffico. *Suggerimento: ogni richiesta nuova aggiunge un po' di credito, ogni retry ne toglie 1. Il credito ha un massimo, altrimenti dopo una notte tranquilla se ne accumula troppo.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 56
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Un altro obiettivo.** Nel passo 1 porta lo SLO al 99,5% e poi al 99,95%. Quanto budget è stato speso? *Suggerimento: basta cambiare `SLO`, ma gli allarmi del passo 2 cambiano con lui.*
2. **Più macchine.** Nel passo 3 raddoppia i worker e il traffico. Il ginocchio resta all'80%? *Suggerimento: un gruppo grande assorbe meglio i momenti di punta, quindi può lavorare più occupato.*
3. **Il circuit breaker.** Nel passo 5 aggiungi una regola: se nell'ultimo secondo più di metà delle risposte è arrivata tardi, rifiuta subito le richieste nuove per 5 secondi. *Suggerimento: confrontalo con "vecchie scartate".*
4. **Il tuo postmortem.** Scegli un guasto vero, tuo o raccontato in pubblico da un'azienda, e scrivi la cronologia con gli orari. *Suggerimento: calcola le percentuali come nel passo 7. Dove se n'è andato il tempo?*

**Hai finito quando** un tuo servizio ha due SLO scritti, un allarme che hai fatto suonare apposta, un test di carico a ritmo fisso che dice dove sta il ginocchio, e sopravvive a dieci secondi di guasto riprendendosi da solo entro un minuto.

## Mettiti alla prova

**1. Il tuo obiettivo è il 99,9% di risposte corrette al mese. Che cos'è l'error budget?**

- **A.** I soldi messi da parte per i guasti
- **B.** Lo 0,1% di richieste che puoi sbagliare senza mancare la promessa
- **C.** Il numero di bug aperti

<details>
<summary>Risposta</summary>

**B.** È una quantità che si spende. Finché ne rimane puoi pubblicare novità; quando finisce, si lavora sulla stabilità.

</details>

**2. Un servizio è occupato al 95% e risponde in media in fretta. Perché preoccuparsi?**

- **A.** Perché le attese crescono molto in fretta vicino al 100%, a cominciare da chi è più sfortunato
- **B.** Perché consuma troppa corrente
- **C.** Non c'è motivo

<details>
<summary>Risposta</summary>

**A.** Dall'80% al 95% le richieste crescono di poco, ma nella simulazione l'1% più lento passa da 0,66 a 1,60 secondi.

</details>

**3. Il guasto è finito da un minuto, ma il servizio non si riprende. Qual è la causa più probabile?**

- **A.** Il monitoraggio è rotto
- **B.** I retry: il server lavora su richieste che nessuno aspetta più
- **C.** Il modello va riaddestrato

<details>
<summary>Risposta</summary>

**B.** Chi rinuncia riprova, il traffico triplica e la coda non si svuota più. Servono un limite ai retry e lo scarto delle richieste scadute.

</details>

**4. La tua app usa quattro servizi, ognuno disponibile al 99,9%, e le servono tutti. Che disponibilità puoi promettere?**

- **A.** 99,9%
- **B.** 99,99%
- **C.** Circa 99,6%

<details>
<summary>Risposta</summary>

**C.** Le probabilità si moltiplicano: 0,999 per sé stesso quattro volte fa 0,996. Ogni dipendenza obbligatoria abbassa il totale.

</details>

**5. A che cosa serve un postmortem?**

- **A.** A trovare il colpevole
- **B.** A capire quali condizioni hanno permesso il guasto e che cosa cambiare
- **C.** A scusarsi con i clienti

<details>
<summary>Risposta</summary>

**B.** Se chi sbaglia viene punito, la volta dopo nessuno racconta. Un errore umano è il punto da cui partire, non la conclusione.

</details>

## Per approfondire

- [Google SRE book: service level objectives](https://sre.google/sre-book/service-level-objectives/)
- [Google SRE workbook: alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)
- [AWS: timeouts, retries and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)

---

[← 55. Profiling: dove finiscono tempo e memoria, su CPU e GPU](../55-profiling-performance/README.it.md) &nbsp;·&nbsp; [57. Progettare un sistema di computer vision, dalla lente al colloquio →](../57-vision-system-design/README.it.md)
