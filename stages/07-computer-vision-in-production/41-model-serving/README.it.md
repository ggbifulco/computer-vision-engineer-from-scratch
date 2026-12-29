[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Model serving: mettere un modello a disposizione di un'app

Un modello salvato in un file non serve a nessuno. Costruisci un servizio che riceve richieste, rifiuta quelle sbagliate, prova una versione nuova senza rischi e torna indietro in pochi secondi.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/41-model-serving/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/model-serving)

## A cosa serve

Il modello è pronto, l'hai salvato in un file da 7 MB. Ma l'app della banca è scritta in un altro linguaggio, gira su altri computer e ha bisogno di una risposta mentre il cliente guarda lo schermo. Come fa a usare quel file?

La risposta è un **servizio**: un programma sempre acceso che riceve una richiesta ("cliente 1, 70 anni, saldo 300 euro") e restituisce una risposta ("probabilità 0,87"). Questo passaggio si chiama **model serving**.

Scrivere la versione minima richiede dieci righe. Il lavoro vero è tutto il resto. Che cosa succede se qualcuno manda dati assurdi? Se il modello nuovo ha un difetto? Se arrivano cento richieste insieme? Un servizio maturo si riconosce da come si comporta quando qualcosa va male.

In questa lezione costruirai un servizio che:

- controlla ogni richiesta prima di passarla al modello;
- dichiara se è pronto a lavorare;
- prova una versione nuova di nascosto, poi su pochi clienti;
- torna alla versione precedente quando gli errori aumentano.

## Come funziona

### Prima domanda: serve davvero una risposta immediata?

![Calcolare in anticipo o su richiesta](figures/modes.it.svg)

*Nel primo caso l'app legge una tabella già pronta. Nel secondo aspetta il modello.*

- **Batch**: di notte calcoli le risposte per tutti i clienti e le salvi in una tabella. Semplice, economico, facile da rifare.
- **Real time** (o *online*): calcoli quando arriva la richiesta. Serve se la risposta dipende da qualcosa appena successo, come un pagamento da approvare.

Scegli il batch ogni volta che puoi. Molti servizi in tempo reale esistono solo perché nessuno ha fatto questa domanda.

### Come si parlano due programmi

L'app e il servizio comunicano con **HTTP**, lo stesso protocollo delle pagine web. L'app manda una **richiesta** a un indirizzo, per esempio `/predict`, con i dati in formato **JSON** (testo con nomi e valori). Il servizio risponde con altro JSON e un **codice di stato**:

| Codice | Significato |
|---|---|
| 200 | Tutto bene |
| 422 | La richiesta è scritta male: è colpa di chi chiama |
| 500 | Si è rotto il servizio: è colpa nostra |
| 503 | Il servizio non è pronto: riprova più tardi |

L'insieme di indirizzi, dati richiesti e risposte è l'**API**, il contratto tra i due programmi.

### Controllare prima di rispondere

Un modello risponde sempre. Con età 700 darà una probabilità, dall'aspetto del tutto normale. Per questo il controllo viene **prima**.

![Una richiesta sbagliata viene fermata](figures/request.it.svg)

*Meglio un errore che si nota di una risposta sbagliata che non si nota.*

### Tre modi di cambiare versione senza far danni

Il modello nuovo ha superato l'esame sui dati vecchi. Con i clienti veri potrebbe andare diversamente. Si procede a gradi.

**1. Shadow**, "ombra". Ogni richiesta va a entrambe le versioni. L'app riceve solo la risposta della vecchia, quella della nuova finisce in un registro.

![La versione nuova lavora in ombra](figures/shadow.it.svg)

*Rischio per i clienti: zero. Costo: il doppio dei calcoli.*

**2. Canary**. La versione nuova risponde davvero, ma solo all'1% dei clienti. Se va bene si passa al 5%, al 25%, a tutti. Il nome viene dai canarini che i minatori portavano sottoterra: sentivano il gas prima degli uomini.

![Il rilascio graduale](figures/canary.it.svg)

*Il difetto si scopre quando ha toccato poche centinaia di persone, non ventimila.*

**3. Rollback**. Tornare alla versione precedente. Deve essere un gesto da pochi secondi, provato in anticipo: per questo la vecchia versione resta caricata.

### Perché al 95% di carico tutto rallenta

Se un server impiega $s$ secondi per richiesta e ne arrivano $\lambda$ (lambda) al secondo, con $c$ server l'**utilizzo** è

$$
\rho = \frac{\lambda \, s}{c}
$$

$\rho$ (rho) è la parte del tempo in cui i server sono occupati. Con 25 richieste al secondo, 0,1 secondi l'una e 3 server: $25 \cdot 0{,}1 / 3 \approx 0{,}83$.

Verrebbe da pensare che fino al 100% vada tutto bene. Ma le richieste non arrivano a intervalli regolari: ci sono ondate. Con un solo server e arrivi casuali, il tempo medio in coda è

$$
\text{attesa} = s \cdot \frac{\rho}{1 - \rho}
$$

Con $\rho = 0{,}5$ aspetti in media quanto un'altra richiesta. Con $\rho = 0{,}95$, diciannove volte tanto: il denominatore si avvicina a zero.

![I tempi di attesa vicino al limite](figures/queue.it.svg)

*Fino al 75% quasi non te ne accorgi. Poi la linea rossa si impenna.*

La linea rossa è il **p99**, il 99° percentile: 99 richieste su 100 sono più veloci, una è più lenta. Conta più della media, perché chi usa l'app cento volte al giorno la incontra ogni giorno.

## Scriviamo il codice

### Passo 1: uno alla volta o tutti insieme

Due versioni dello stesso modello: `v1`, addestrata su 300 clienti, e `v2`, su 3.000. Misuriamo quanto costa rispondere a un cliente alla volta rispetto a tutti insieme.

```python
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(0)
X = np.column_stack([rng.integers(18, 90, 4000), rng.uniform(0, 5000, 4000)])   # age, balance
y = (X[:, 0] / 90 - X[:, 1] / 5000 + rng.normal(0, 0.2, 4000) > 0).astype(int)
v1 = RandomForestClassifier(20, random_state=0).fit(X[:300], y[:300])
v2 = RandomForestClassifier(100, random_state=0).fit(X[:3000], y[:3000])

def seconds(work):
    start = time.perf_counter()
    work()
    return time.perf_counter() - start

one_by_one = seconds(lambda: [v2.predict_proba(row[None]) for row in X[:200]]) / 200
together = seconds(lambda: v2.predict_proba(X)) / len(X)
print("one customer at a time is", "more than 50" if one_by_one > 50 * together else "a few",
      "times slower per customer")
```
```text
one customer at a time is more than 50 times slower per customer
```

Più di 50 volte. Ogni chiamata ha un costo fisso (controlli, preparazione) che in batch si paga una volta sola. È un altro motivo per calcolare in anticipo quando si può. Il codice non stampa i secondi, perché cambiano da un computer all'altro.

### Passo 2: il servizio minimo

**FastAPI** trasforma funzioni Python in indirizzi web. **Pydantic** controlla i dati: descrivi la forma di una richiesta con una classe, e ogni violazione diventa un errore 422. `TestClient` chiama il servizio senza bisogno di una rete.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

class Customer(BaseModel):                                 # what we accept
    model_config = ConfigDict(extra="forbid")              # unknown fields are an error
    customer: int
    age: int = Field(ge=16, le=110)
    balance: float = Field(ge=-100_000, le=10_000_000)

class Answer(BaseModel):                                   # what we promise to return
    probability: float
    version: str

def score(model, c): return float(model.predict_proba([[c.age, c.balance]])[0, 1])

app = FastAPI()

@app.post("/predict")
def predict(c: Customer) -> Answer:
    return Answer(probability=round(score(v1, c), 3), version="v1")

web = TestClient(app)                                      # calls the service without a network
print(web.post("/predict", json={"customer": 1, "age": 70, "balance": 300}).json())
for wrong in ({"age": 700, "balance": 300}, {"age": 70, "balanse": 300}):
    r = web.post("/predict", json={"customer": 1} | wrong)
    print(r.status_code, [(e["loc"][-1], e["msg"]) for e in r.json()["detail"]])
```
```text
{'probability': 1.0, 'version': 'v1'}
422 [('age', 'Input should be less than or equal to 110')]
422 [('balance', 'Field required'), ('balanse', 'Extra inputs are not permitted')]
```

`Field(ge=16, le=110)` vuol dire "maggiore o uguale a 16, minore o uguale a 110" (*greater or equal, less or equal*). `extra="forbid"` rifiuta i campi sconosciuti: senza, l'errore di battitura `balanse` verrebbe ignorato in silenzio.

`@app.post("/predict")` è un **decoratore**: registra la funzione sotto di lui come risposta a quell'indirizzo. La risposta contiene anche la versione, che ci servirà tra poco.

### Passo 3: caricare una volta sola

Un errore frequente è leggere il file del modello dentro la funzione che risponde.

```python
import io, joblib
file = io.BytesIO()
joblib.dump(v2, file)                                      # the model as it would be on disk
size = file.tell() / 1e6

def load():
    file.seek(0)
    return joblib.load(file)

loading, answering = min(seconds(load) for _ in range(5)), one_by_one
print(f"the file weighs {size:.0f} MB")
print("loading it at every request would at least double the time:", loading > answering)
```
```text
the file weighs 7 MB
loading it at every request would at least double the time: True
```

Caricare costa più che rispondere, e questo è un modello minuscolo. Con uno da qualche gigabyte ogni richiesta richiederebbe decine di secondi.

### Passo 4: acceso non vuol dire pronto

Il caricamento va fatto all'avvio, nella funzione `lifespan`: ciò che sta prima di `yield` si esegue una volta all'accensione, ciò che sta dopo allo spegnimento. Aggiungiamo due indirizzi di controllo.

```python
from contextlib import asynccontextmanager
from fastapi import HTTPException

MODELS, SHADOW = {}, []

@asynccontextmanager
async def lifespan(app):
    MODELS.update(live=("v1", v1), shadow=("v2", v2))      # once, before the first request
    yield
    MODELS.clear()                                         # when the service shuts down

app = FastAPI(lifespan=lifespan)

@app.get("/live")
def live(): return {"ok": True}                            # is the process alive?

@app.get("/ready")
def ready():                                               # can it answer?
    if "live" not in MODELS:
        raise HTTPException(503, "model not loaded yet")
    return {"version": MODELS["live"][0]}

web = TestClient(app)
print("before start-up:", web.get("/live").status_code, web.get("/ready").status_code)
with TestClient(app) as web:
    print("after start-up: ", web.get("/live").status_code, web.get("/ready").status_code)
```
```text
before start-up: 200 503
after start-up:  200 200
```

`/live` risponde alla domanda "il programma è vivo?", `/ready` a "può lavorare?". Prima dell'avvio il primo dà 200, il secondo 503. Chi smista le richieste usa `/ready` per non mandarne a un server che sta ancora caricando. Se usasse solo `/live`, a ogni riavvio i primi clienti riceverebbero errori.

### Passo 5: la versione nuova, in ombra

`BackgroundTasks` esegue un lavoro **dopo** aver risposto: il cliente non aspetta il secondo modello. Mandiamo 400 richieste di clienti che nessuna delle due versioni ha studiato.

```python
from fastapi import BackgroundTasks

@app.post("/predict")
def predict(c: Customer, later: BackgroundTasks) -> Answer:
    version, model = MODELS["live"]
    p = score(model, c)
    later.add_task(lambda: SHADOW.append((p, score(MODELS["shadow"][1], c))))   # after answering
    return Answer(probability=round(p, 3), version=version)

with TestClient(app) as web:
    for i, (age, balance) in enumerate(X[3000:3400]):      # customers no version has studied
        c = {"customer": i, "age": int(age), "balance": float(balance)}
        web.post("/predict", json=c)
old, new = np.array(SHADOW).T
truth = y[3000:3400]
print(f"{len(SHADOW)} requests, average gap {np.abs(old - new).mean():.2f}")
print(f"decisions that would change: {((old > 0.5) != (new > 0.5)).mean():.0%}")
for name, p in (("v1", old), ("v2", new)):
    print(f"right decisions with {name}: {((p > 0.5) == truth).mean():.0%}")
```
```text
400 requests, average gap 0.12
decisions that would change: 11%
right decisions with v1: 83%
right decisions with v2: 80%
```

![Le risposte delle due versioni a confronto](figures/scatter.it.svg)

*Ogni punto è una richiesta. In giallo quelle su cui la decisione cambierebbe.*

Con `v2` cambierebbe la decisione per l'11% dei clienti, circa 44. Sarebbe un miglioramento? `v1` ne indovina l'83%, `v2` l'80%. Su 400 casi una differenza di tre punti è dentro il caso, ma una cosa è chiara: **non c'è nessuna prova che `v2` sia migliore**, anche se ha studiato dieci volte più clienti.

Senza la prova in ombra l'avremmo pubblicata con entusiasmo. Nella realtà le risposte giuste arrivano spesso dopo settimane. La percentuale di decisioni diverse, invece, la conosci subito.

### Passo 6: rilascio graduale e ritorno indietro

Quale cliente vede quale versione? Decide un **hash** del codice cliente, cioè un numero calcolato dal codice stesso e sempre uguale per lo stesso cliente. Così la stessa persona riceve sempre la stessa versione. Simuliamo una `v2` con un difetto che la fa fallire nel 3% dei casi.

```python
import hashlib

def version_for(customer, share):                          # same customer, same version
    number = int(hashlib.sha256(f"credit:{customer}".encode()).hexdigest()[:8], 16)
    return "v2" if number / 2 ** 32 < share else "v1"

errors = {"v1": 0.002, "v2": 0.03}                         # v2 has a bug nobody has noticed
for share in (0.01, 0.05, 0.25, 1.0):
    calls = [version_for(c, share) for c in range(20_000)]
    failed = sum(rng.random() < errors[v] for v in calls if v == "v2")
    total = calls.count("v2")
    print(f"share {share:4.0%}: {total:4d} customers on v2, "
          f"{failed:3d} errors ({failed / total:.1%})")
    if failed / total > 0.01 and total > 500:
        print("rollback: everyone back to v1")
        break
```
```text
share   1%:  193 customers on v2,   6 errors (3.1%)
share   5%:  998 customers on v2,  27 errors (2.7%)
rollback: everyone back to v1
```

All'1% i segnali ci sono già, 6 errori su 193, ma sono pochi: la regola aspetta almeno 500 clienti prima di decidere. Al 5% scatta: 27 errori su 998. Il difetto ha raggiunto un ventesimo dei clienti, poi tutti tornano a `v1` **da soli**, senza che qualcuno si svegli di notte.

### Passo 7: quante macchine servono

Una simulazione: richieste che arrivano a caso, tre server, 0,1 secondi di lavoro in media.

```python
def waiting(per_second, workers, seconds_each=0.1, n=40_000):
    arrivals = np.cumsum(rng.exponential(1 / per_second, n))   # requests arrive when they want
    free, total = np.zeros(workers), []
    for a in arrivals:
        w = free.argmin()                                  # the first one to be free
        free[w] = max(free[w], a) + rng.exponential(seconds_each)
        total.append(free[w] - a)
    return np.percentile(total, [50, 95, 99])

print("requests/s  busy   median    95%    99%")
for load_ in (5, 15, 25, 28.5):
    p = waiting(load_, workers=3)
    print(f"{load_:10.1f}  {load_ * 0.1 / 3:4.0%}  {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f} s")
```
```text
requests/s  busy   median    95%    99%
       5.0   17%    0.07   0.30   0.46 s
      15.0   50%    0.09   0.33   0.49 s
      25.0   83%    0.19   0.68   1.07 s
      28.5   95%    0.59   3.39   4.26 s
```

Da 15 a 25 richieste al secondo il p99 raddoppia. Da 25 a 28,5, appena il 14% di traffico in più, **quadruplica** e supera i 4 secondi. Il lavoro da fare è lo stesso: sono le code.

Regola pratica: dimensiona il servizio per stare intorno al 60-70% nell'ora di punta.

Per eseguirlo: `python learn.py run 41`.

## In produzione

### In che formato salvare il modello

| Formato | Pregi | Attenzione |
|---|---|---|
| `joblib`, `pickle` | Una riga di codice | Aprire il file **esegue codice**: mai file di sconosciuti. Serve la stessa versione delle librerie |
| `skops` | Simile, ma puoi ispezionare il contenuto prima di caricarlo | Supporta meno tipi di oggetti |
| ONNX | Funziona anche senza Python, di solito con poca memoria | Non tutti i modelli si possono convertire |

### Da script a servizio

Il file `app.py` si avvia con un server web e si impacchetta in un **container**, una scatola con dentro programma e librerie nelle versioni giuste:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py model.joblib ./
USER nobody
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

`--workers 2` avvia due processi, e ognuno carica la propria copia del modello: la memoria raddoppia.

### Usare un servizio già pronto

**SageMaker**, **Vertex AI** e **Azure Machine Learning** ospitano il modello al posto tuo. Su SageMaker trovi quello che hai costruito qui sotto altri nomi: endpoint in tempo reale, elaborazioni batch, varianti in ombra e divisione del traffico. Conviene quando hai molti modelli o picchi difficili da prevedere. Per un modello solo, un container è spesso più semplice e costa meno.

### Se il modello riceve foto

Una foto non si manda dentro un JSON: si carica come file. Con FastAPI, dopo aver installato anche `python-multipart`:

```python
import io

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI()
Image.MAX_IMAGE_PIXELS = 40_000_000                              # stops files made to fill the memory

@app.post("/photo")
def photo(file: UploadFile):
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "photo larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")    # phones save the rotation apart
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "this file is not a readable photo")
    return {"width": image.width, "height": image.height}        # here goes the model
```

Tre cose da ricordare: metti un limite alla grandezza, raddrizza le foto dei telefoni, e usa lo stesso ridimensionamento del training. Se il modello gira su GPU, raccogli le richieste che arrivano negli stessi 10 millisecondi ed elaborale insieme: si chiama **batching dinamico**, e spesso moltiplica le foto al secondo.

### Che cosa tenere d'occhio

| Che cosa | Allarme quando |
|---|---|
| Percentuale di errori 500 | Supera l'1% per cinque minuti |
| p95 e p99 | Superano il limite concordato con chi usa il servizio |
| Percentuale di 422 | Sale di colpo: qualcuno ha cambiato il formato |
| Distribuzione delle risposte | La media si sposta: tema della lezione sul drift |

Per ogni richiesta salva ora, versione, dati ricevuti e risposta. Servirà a rispondere ai reclami, a scoprire quando i dati in arrivo sono diversi da quelli del training e a creare i dati per il prossimo training. Attenzione ai dati personali: conserva solo quelli necessari, e per un tempo definito.

### Un piano B

Se il modello non risponde, che cosa fa l'app? Decidilo prima: una regola semplice ("sopra i 1.000 euro controlla una persona"), l'ultima risposta salvata, oppure un messaggio onesto. Imposta anche un **timeout**, il tempo massimo di attesa. Un servizio lento può bloccare tutto quello che dipende da lui.

## Errori tipici

**Il servizio corregge i dati da solo.** Età mancante? Mette 40. Funziona per mesi, poi scopri che metà delle richieste arrivava senza età. Rifiuta, o almeno conta quante volte succede.

**La preparazione dei dati è riscritta nel servizio.** Una copia della formula nel training, un'altra qui. Prima o poi diventano diverse, e il modello peggiora senza nessun errore nei log. Si chiama **training-serving skew**. Il rimedio è usare lo stesso codice nei due posti, e confrontare ogni tanto le risposte sugli stessi esempi.

**Un rollback mai provato.** Lo provi per la prima volta durante un guasto e scopri che la vecchia versione è stata cancellata. Provalo ogni mese, quando va tutto bene.

**Un canary scelto a caso a ogni richiesta.** Lo stesso cliente vede due prezzi diversi aggiornando la pagina. Usa l'hash del codice cliente.

**Guardi solo la media dei tempi.** 80 millisecondi di media possono nascondere un cliente su cento che aspetta cinque secondi. Guarda sempre anche il p99.

**L'ombra rallenta chi risponde.** Se il secondo modello gira prima della risposta, o usa la stessa macchina già piena, i clienti se ne accorgono. Eseguilo dopo, e se il carico è alto solo su una parte delle richieste.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Model serving | Rendere un modello utilizzabile da altri programmi |
| Batch | Calcolare tutte le risposte in anticipo |
| Real time (online) | Calcolare la risposta quando arriva la richiesta |
| API | Il contratto che dice come chiedere e che cosa si riceve |
| Codice di stato | Il numero che dice com'è andata: 200, 422, 500, 503 |
| Readiness | Il controllo che dice se il servizio è pronto a lavorare |
| Shadow | La versione nuova lavora, ma nessuno vede le sue risposte |
| Canary | La versione nuova risponde a pochi clienti, poi sempre a più |
| Rollback | Tornare alla versione precedente |
| p99 | Il tempo entro cui arrivano 99 risposte su 100 |
| Timeout | Il tempo massimo oltre il quale si smette di aspettare |

## Esercizio: Cambiare modello senza perdere richieste

La classe `ModelSlot` tiene il modello attivo e permette di cambiarlo mentre arrivano richieste da più thread.

- **`predict`** risponde con la previsione e il nome della versione, che devono venire dallo **stesso** modello anche se qualcuno lo sta sostituendo proprio ora. *Suggerimento: conserva versione e modello in un'unica tupla e leggila una volta sola.*
- **`deploy`** prova il modello nuovo su alcuni esempi con un intervallo di valori accettabili. Diventa attivo solo se li supera tutti; altrimenti restituisce l'elenco dei problemi e il vecchio resta al suo posto. Un modello che va in errore è un problema da riportare, non un crash.
- **`rollback`** torna alla versione precedente, di un solo passo. Se non c'è, solleva un `RuntimeError`.
- **`set_shadow`** affianca un modello che vede le richieste vere senza rispondere agli utenti. Le coppie di previsioni finiscono in `shadow_log`. Se il modello shadow si rompe, l'utente non deve accorgersene: nel log finisce `None`.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 41
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Arrivano 40 richieste al secondo, ognuna richiede 0,05 secondi. Quanti server servono per stare sotto il 70%? *Suggerimento: $40 \cdot 0{,}05 = 2$ server sempre occupati; $2 / 0{,}7 \approx 2{,}9$.*
2. **Un campo in più.** Aggiungi a `Customer` un campo facoltativo `country`, che accetta solo "IT", "FR" e "DE". *Suggerimento: `Literal["IT", "FR", "DE"] | None = None`, dal modulo `typing`.*
3. **Registro completo.** Fai in modo che ogni richiesta salvi versione, probabilità e tempo impiegato, poi stampa il p99. *Suggerimento: `time.perf_counter()` all'inizio e alla fine di `predict`.*
4. **Un'ombra che si rompe.** Fai sollevare un errore a `v2` una volta su dieci. Il servizio continua a rispondere? Contane gli errori. *Suggerimento: metti la chiamata in un `try`/`except` dentro la funzione eseguita dopo.*

**Hai finito quando** avvii il servizio sul tuo computer, lo chiami dal browser su `/docs`, cambi versione mentre riceve richieste e torni indietro, senza che una sola richiesta fallisca.

## Mettiti alla prova

**1. Devi mandare una email al mese ai clienti a rischio. Come usi il modello?**

- **A.** Con un servizio sempre acceso che risponde in millisecondi
- **B.** In batch: una notte al mese calcoli tutto e salvi una tabella
- **C.** Nell'app del telefono

<details>
<summary>Risposta</summary>

**B.** Nessuno aspetta la risposta. Il batch costa meno, è più semplice e se si rompe hai tempo per rimediare.

</details>

**2. Arriva una richiesta con età 700. Che cosa deve fare il servizio?**

- **A.** Rispondere con un errore che spiega quale campo non va
- **B.** Dare comunque una probabilità
- **C.** Sostituire 700 con 70

<details>
<summary>Risposta</summary>

**A.** Il modello darebbe un numero credibile e sbagliato. Un errore chiaro fa scoprire il problema a chi chiama.

</details>

**3. A che cosa serve la modalità shadow?**

- **A.** A nascondere il modello agli hacker
- **B.** A usare meno memoria
- **C.** A far lavorare la versione nuova sulle richieste vere, senza che nessuno veda le sue risposte

<details>
<summary>Risposta</summary>

**C.** Scopri errori, lentezze e decisioni diverse prima che un solo cliente ne risenta.

</details>

**4. Tre server sono occupati al 95%. Che cosa succede ai tempi di risposta?**

- **A.** Restano uguali finché non si arriva al 100%
- **B.** Si allungano molto, soprattutto per i più sfortunati
- **C.** Si accorciano, perché i server sono caldi

<details>
<summary>Risposta</summary>

**B.** Le richieste arrivano a ondate. Senza margine, ogni ondata forma una coda che impiega molto a smaltirsi.

</details>

**5. Perché ogni risposta contiene il numero di versione del modello?**

- **A.** Per risalire a quale modello ha deciso, quando qualcuno contesta o qualcosa va storto
- **B.** Per estetica
- **C.** Perché lo chiede Python

<details>
<summary>Risposta</summary>

**A.** Durante un rilascio convivono due versioni. Senza etichetta non puoi distinguere chi ha dato la risposta sbagliata.

</details>

## Per approfondire

- [FastAPI: Tutorial](https://fastapi.tiangolo.com/tutorial/)
- [scikit-learn: Model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [AWS: Shadow tests in SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html)

---

[← 40. Video dal vivo: dalle telecamere agli avvisi](../40-video-pipelines/README.it.md) &nbsp;·&nbsp; [42. Pipeline di training: dal notebook a un processo affidabile →](../../08-mlops-making-the-system-last/42-ml-pipelines/README.it.md)
