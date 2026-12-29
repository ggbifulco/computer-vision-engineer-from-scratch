[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# Docker e CI/CD: pubblicare senza rompere niente

Un'app AI cambia ogni settimana: codice, prompt, modello. Impari a impacchettarla perché funzioni ovunque e a costruire una pipeline che ferma da sola le versioni peggiorate.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/49-docker-cicd/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/docker-cicd)

## A cosa serve

"Sul mio PC funziona." È la frase più famosa di chi scrive software, e di solito è vera. Il problema è che il server non è il tuo PC: ha un'altra versione di Python, una libreria più nuova, un file che manca.

Con le app AI si aggiunge una seconda frase: **"ho cambiato solo una parola nel prompt"**. Il codice è identico, i test sono verdi, eppure da ieri l'assistente promette rimborsi che non esistono.

Immagina una pasticceria che spedisce torte. Le servono due cose:

- una **scatola** che protegga la torta, uguale per ogni corriere;
- un **controllo** prima della spedizione: peso, aspetto, un assaggio.

La scatola è **Docker**: mette in un pacchetto unico il programma e tutto quello che gli serve. Il controllo è la **CI/CD**, una catena automatica che a ogni modifica prova l'app e la pubblica solo se passa.

In questa lezione impari a:

- costruire un'immagine in un secondo invece che in novanta, e senza lasciarci dentro le chiavi;
- provare un'app AI senza pagare il modello a ogni test;
- mettere un controllo di qualità che distingua un peggioramento vero da un'oscillazione casuale;
- pubblicare a pochi utenti alla volta, e tornare indietro in un attimo.

Ti basta aver già costruito un'API per un modello, in una delle lezioni precedenti. L'esempio è un assistente basato su un LLM, il caso più difficile da controllare: le sue risposte si provano con un elenco di domande e di risposte attese, chiamate **eval**. Se il tuo modello dà un numero, o lavora sulle foto, i pezzi sono gli stessi: in fondo trovi che cosa cambia.

## Come funziona

### Immagine e container

Un'**immagine** è un pacchetto con dentro un piccolo sistema Linux, Python, le librerie nelle versioni esatte e il tuo codice. Un **container** è un'immagine in esecuzione. Il rapporto è quello tra una ricetta stampata e la torta nel forno: da una sola immagine puoi avviare dieci container identici.

![Una sola immagine, uguale ovunque](figures/container.it.svg)

*Si costruisce una volta. Quello che hai provato è esattamente quello che pubblichi.*

L'ultima frase della didascalia è il punto. Se ricostruisci il pacchetto sul server, hai provato una cosa e ne pubblichi un'altra.

L'immagine si descrive in un file, il **Dockerfile**: un elenco di istruzioni, una per riga. `FROM` sceglie la base, `COPY` aggiunge dei file, `RUN` esegue un comando, `CMD` dice che cosa avviare.

### Una pila di fogli trasparenti

Ogni istruzione crea un **layer**, uno strato. Pensa a fogli trasparenti messi uno sull'altro: su ognuno c'è solo quello che è cambiato, e guardando dall'alto vedi il risultato.

Docker conserva i fogli già fatti e li riusa, a due condizioni: l'istruzione e i suoi file sono uguali, e **tutti i fogli sotto non sono cambiati**. Se ne rifai uno, devi rifare anche quelli sopra. Quindi l'ordine conta moltissimo.

![Che cosa si rifà dopo aver cambiato il prompt](figures/cache.it.svg)

*A sinistra il prompt viene copiato prima delle librerie: cambiarlo obbliga a reinstallare tutto.*

La regola è semplice: **prima quello che cambia di rado, in fondo quello che cambia sempre**.

Dai fogli trasparenti segue anche un'altra cosa, meno piacevole. Se su un foglio scrivi una password e su quello dopo ci incolli sopra un quadratino bianco, dall'alto non si vede più. Ma basta sfilare il foglio.

### Una catena di controlli

**CI** sta per *continuous integration*: a ogni modifica una macchina pulita scarica il codice, costruisce l'immagine e fa partire i controlli. **CD**, *continuous delivery*, è il passo dopo: se è tutto verde, la nuova versione va online, da sola o con un clic.

![Prima i controlli economici, poi quelli cari](figures/pipeline.it.svg)

*I tempi e i costi sono quelli dell'esempio che scriverai. L'ordine non è casuale.*

Un errore di battitura si scopre in un minuto senza spendere niente. Sarebbe assurdo accorgersene dopo aver pagato 200 chiamate al modello.

### I test normali e quelli per l'AI

Un programma tradizionale con lo stesso input dà sempre lo stesso output, e un test può pretendere il risultato esatto. Un modello no. La soluzione è dividere:

| | Test | Eval |
|---|---|---|
| Domanda | il **mio codice** è giusto? | il **sistema** risponde bene? |
| Modello | risposte registrate, sempre uguali | quello vero |
| Esito | passa o non passa | una percentuale, con un'incertezza |
| Costo | niente, pochi secondi | qualche euro, minuti |
| Quando | a ogni modifica | quando cambiano prompt, modello, dati o ricerca |

Le risposte registrate funzionano così: la prima volta si chiama davvero il modello e si salva la risposta in un file. Da lì in poi i test rileggono il file.

### Quando un calo è davvero un calo?

Supponi che il tuo sistema sia giusto il 90% delle volte. Lo misuri su 200 casi. Otterrai 90%? Quasi mai: a volte 88, a volte 92, solo per la fortuna di quali risposte escono. L'oscillazione tipica è l'**errore standard**, già visto nella lezione di statistica:

$$
\text{ES} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

$p$ è la qualità vera, $n$ il numero di casi. Con $p = 0{,}9$ e $n = 200$ fa $\sqrt{0{,}09 / 200} \approx 0{,}021$, cioè 2,1 punti. Nel 95% dei casi la misura cade entro due errori standard: tra 86% e 94%.

![Pochi casi, misura incerta](figures/noise.it.svg)

*Per dimezzare l'incertezza servono quattro volte i casi, perché $n$ è sotto la radice.*

La conseguenza sorprende molti: un controllo che dice "la nuova versione deve fare almeno quanto la vecchia" boccia **circa metà** delle versioni identiche. Dopo una settimana di falsi allarmi il gruppo impara a ignorarlo, e quel giorno smette di servire.

Ci sono tre rimedi, e conviene usarli insieme:

- un **margine**: si blocca solo se il calo supera quello che può fare il caso;
- il confronto **appaiato**: stesse domande per le due versioni, guardando solo quelle in cui cambia l'esito;
- pochi **casi critici** che non devono sbagliare mai: ne basta uno rotto per fermare tutto.

### Pochi utenti alla volta

Le eval contengono le domande che ti sono venute in mente. Gli utenti ne faranno altre. Per questo l'ultimo controllo è la realtà, presa a piccole dosi. Si chiama **canary release**, dai canarini che i minatori portavano in galleria per accorgersi del gas.

![Pochi utenti alla volta](figures/gradual.it.svg)

*Se qualcosa va storto, se ne accorge il 5% degli utenti. E per poco.*

Perché funzioni, tornare indietro (**rollback**) dev'essere immediato. Con le immagini lo è: la versione precedente esiste già, pronta, basta riavviarla.

## Scriviamo il codice

Docker non gira dentro un notebook, quindi ne scriviamo uno in miniatura: capirai le sue regole meglio che leggendole. Poi passiamo alla pipeline.

### Passo 1: perché "sul mio PC funziona"

`RELEASED` dice in che giorno è uscita ogni versione. Installiamo le stesse librerie il giorno 5 sul PC e il giorno 30 sul server.

```python
RELEASED = {"fastapi": [("0.110", 1), ("0.168", 20)],     # version and day of release
            "numpy": [("1.26", 1), ("2.4", 12)]}

def install(requirements, day):
    """What you really get, installing on a certain day."""
    out = {}
    for line in requirements:
        name, _, pinned = line.partition("==")
        out[name] = pinned or [v for v, released in RELEASED[name] if released <= day][-1]
    return out

for requirements in (["fastapi", "numpy"], ["fastapi==0.110", "numpy==1.26"]):
    mine, server = install(requirements, day=5), install(requirements, day=30)
    print(requirements)
    print("   my PC :", mine, "\n   server:", server, "\n   same?  ", mine == server)
```
```text
['fastapi', 'numpy']
   my PC : {'fastapi': '0.110', 'numpy': '1.26'}
   server: {'fastapi': '0.168', 'numpy': '2.4'}
   same?   False
['fastapi==0.110', 'numpy==1.26']
   my PC : {'fastapi': '0.110', 'numpy': '1.26'}
   server: {'fastapi': '0.110', 'numpy': '1.26'}
   same?   True
```

Il file dei requisiti era identico, il risultato no. Scrivere le versioni esatte, con `==`, risolve. In pratica lo fa per te uno strumento, che produce un **lock file** con tutte le versioni, comprese quelle delle librerie usate dalle tue librerie.

### Passo 2: i layer e la cache

`build` percorre la ricetta. Il nome di ogni layer è un'impronta di tre cose: il layer precedente, l'istruzione, il contenuto dei file. Se il nome esiste già, il layer si riusa. I secondi sono inventati ma verosimili.

```python
import hashlib
short = lambda *parts: hashlib.sha256(repr(parts).encode()).hexdigest()[:8]

def build(recipe, files, cache):
    """A layer is reused if its line, its files and everything before it are the same."""
    parent, seconds = "", 0
    for line, needs, cost in recipe:
        name = short(parent, line, {f: files[f] for f in needs})
        if name not in cache: cache[name] = line; seconds += cost
        parent = name
    return parent, seconds

everything = ["requirements.txt", "app.py", "prompt.txt"]
careless = [("FROM python", [], 20), ("COPY . .", everything, 1), ("RUN pip install", [], 90)]
careful = [("FROM python", [], 20), ("COPY requirements.txt .", ["requirements.txt"], 1),
           ("RUN pip install", [], 90), ("COPY . .", everything, 1)]
for name, recipe in (("careless", careless), ("careful", careful)):
    files, cache = {"requirements.txt": "fastapi==0.110", "app.py": "v1", "prompt.txt": "v1"}, {}
    _, first = build(recipe, files, cache)
    files["prompt.txt"] = "v2"                            # one word changed in the prompt
    _, second = build(recipe, files, cache)
    print(f"{name:9s} first build {first:3d} s, after changing the prompt {second:3d} s")
```
```text
careless  first build 111 s, after changing the prompt  91 s
careful   first build 112 s, after changing the prompt   1 s
```

Da 91 secondi a 1, spostando una riga. Con venti modifiche al giorno è mezz'ora di attesa risparmiata, e chi non aspetta prova più spesso.

### Passo 3: il segreto rimasto nel foglio

Tre layer: il codice, una chiave copiata per sbaglio, la sua cancellazione.

```python
layers = [{"app.py": "print('hi')"},
          {".env": "KEY=sk-live-83f"},                    # copied by mistake
          {".env": None}]                                 # deleted

def visible(layers):
    """What you see inside the container: the last layer wins."""
    out = {}
    for layer in layers: out |= layer
    return {name: text for name, text in out.items() if text is not None}

print("inside the container:", list(visible(layers)))
print("inside the image    :", [layer[".env"] for layer in layers if layer.get(".env")])
```
```text
inside the container: ['app.py']
inside the image    : ['KEY=sk-live-83f']
```

Dall'interno il file non esiste. Nell'immagine c'è ancora, e la legge chiunque la scarichi. Se succede, cancellare non basta: la chiave va **annullata** e sostituita. Per prevenire si usa un file `.dockerignore`, che elenca ciò che non deve entrare mai.

### Passo 4: provare senza pagare

`Recorder` sta al posto del modello. Il codice sotto esame, `total`, deve trasformare "€ 39,50" nel numero 39.5: è quello che vogliamo provare, non la bravura del modello.

```python
import json, tempfile
from pathlib import Path

class Recorder:
    """The first time calls the model and writes the answer down; then it rereads it."""
    def __init__(self, folder, model=None):
        self.folder, self.model, self.calls = Path(folder), model, 0
    def __call__(self, prompt):
        file = self.folder / f"{short(prompt)}.json"
        if file.exists(): return json.loads(file.read_text())["answer"]
        if self.model is None: raise LookupError("prompt changed: record the answer again")
        self.calls += 1
        answer = self.model(prompt)
        file.write_text(json.dumps({"prompt": prompt, "answer": answer}))
        return answer

def total(invoice, llm):
    """The code under test: asks the model for the amount and turns it into a number."""
    reply = llm(f"Total of this invoice, digits only: {invoice}")
    return float(reply.replace("€", "").replace(",", "."))

folder = tempfile.mkdtemp()
real = Recorder(folder, model=lambda prompt: "€ 39,50")
print("recording:", total("2 chairs 39,50", real), "| paid calls:", real.calls)
test = Recorder(folder)                                   # in the tests: no model, no key
print("test     :", total("2 chairs 39,50", test), "| paid calls:", test.calls)
try: total("3 chairs 60,00", test)
except LookupError as error: print("new prompt:", error)
```
```text
recording: 39.5 | paid calls: 1
test     : 39.5 | paid calls: 0
new prompt: prompt changed: record the answer again
```

L'ultima riga è una scelta voluta. Se cambia il prompt, la vecchia risposta non vale più, e il test **fallisce** invece di usare un dato scaduto.

### Passo 5: un cancello che non grida al lupo

`blocked` ripete il confronto 3.000 volte e conta quante volte la nuova versione viene fermata. La vecchia è al 90%.

```python
import random
from math import comb, sqrt

def spread(p, n): return sqrt(p * (1 - p) / n)

print("a system that is right 90% of the time, measured on")
for n in (20, 50, 200, 1000):
    low, high = .9 - 2 * spread(.9, n), min(1, .9 + 2 * spread(.9, n))
    print(f"  {n:4d} cases: usually between {low:.0%} and {high:.0%}")

def blocked(gate, p_new, n=200, runs=3000, seed=0):
    """How often a gate stops a version whose real quality is p_new. The old one is at 90%."""
    rng, stopped = random.Random(seed), 0
    for _ in range(runs):
        old, new = (sum(rng.random() < p for _ in range(n)) for p in (.9, p_new))
        stopped += not gate(old / n, new / n, n)
    return stopped / runs

strict = lambda old, new, n: new >= old
tolerant = lambda old, new, n: new >= old - 1.64 * sqrt(2) * spread(.9, n)
print("version        equal   5 points worse   10 points worse")
for name, gate in (("new >= old", strict), ("with a margin", tolerant)):
    same, worse, bad = (blocked(gate, p) for p in (.9, .85, .8))
    print(f"{name:14s} {same:5.0%} {worse:16.0%} {bad:17.0%}")
```
```text
a system that is right 90% of the time, measured on
    20 cases: usually between 77% and 100%
    50 cases: usually between 82% and 98%
   200 cases: usually between 86% and 94%
  1000 cases: usually between 88% and 92%
version        equal   5 points worse   10 points worse
new >= old       47%              93%              100%
with a margin     6%              53%               93%
```

Leggi la tabella per colonne. Prima: versione **identica**. Il cancello rigido la ferma il 47% delle volte, quello con margine il 6%. Seconda: un peggioramento vero di 5 punti. Con il margine ne scappa quasi la metà. È il prezzo da pagare: 200 casi non bastano a vedere differenze piccole con sicurezza.

### Passo 6: confrontare caso per caso

Si può fare meglio senza aggiungere casi. Se le due versioni rispondono alle **stesse** domande, quelle con esito identico non dicono niente: contano solo le perse e le guadagnate. La probabilità si calcola con il **test dei segni**: se le due versioni valessero lo stesso, perse e guadagnate sarebbero come testa e croce.

```python
def paired(old, new, critical):
    """Same cases, two versions. Blocks if a critical case breaks or losses clearly beat gains."""
    lost = [c for c in old if old[c] and not new[c]]
    gained = [c for c in old if new[c] and not old[c]]
    n = len(lost) + len(gained)
    chance = sum(comb(n, k) for k in range(len(lost), n + 1)) / 2 ** n if n else 1
    broken = [c for c in lost if c in critical]
    if broken: return False, f"critical case broken: {broken[0]}"
    if chance < 0.05: return False, f"{len(lost)} lost, {len(gained)} gained: it is not chance"
    return True, f"{len(lost)} lost, {len(gained)} gained"

old = {f"case {i}": i % 10 != 0 for i in range(200)}      # 90% right
def change(lost, gained):
    new = dict(old)
    for c in [c for c in old if old[c]][:lost]: new[c] = False
    for c in [c for c in old if not old[c]][:gained]: new[c] = True
    return new

for name, new, critical in (("better prompt", change(3, 9), {"case 150"}),
                            ("worse prompt", change(14, 3), set()),
                            ("one bad mistake", change(1, 9), {"case 1"})):
    print(f"{name:16s}", *paired(old, new, critical))
```
```text
better prompt    True 3 lost, 9 gained
worse prompt     False 14 lost, 3 gained: it is not chance
one bad mistake  False critical case broken: case 1
```

La terza riga mostra i casi critici al lavoro. Quella versione ne guadagna 9 e ne perde uno, quindi in media è migliore. Ma quell'uno è "non promettere rimborsi", e la versione si ferma.

### Passo 7: la pipeline

Tre modifiche diverse, la stessa catena. Guarda dove si ferma ognuna e quanto è costato scoprirlo.

```python
def pipeline(steps):
    """Cheap checks first. Stops at the first failure: later steps would be wasted money."""
    minutes = euros = 0
    for name, check, took, cost in steps:
        minutes += took; euros += cost
        ok = check()
        print(f"  {'pass' if ok else 'FAIL'}  {name:18s} {minutes:4.1f} min  {euros:4.2f} euro")
        if not ok: return "not published"
    return "published"

yes = lambda: True
gate = lambda new: (lambda: paired(old, new, set())[0])
for title, tests, new in (("a typo in the code", lambda: False, old),
                          ("a worse prompt", yes, change(14, 3)), ("all good", yes, change(3, 9))):
    print(title)
    steps = [("style and types", yes, .3, 0), ("tests, recorded", tests, .7, 0),
             ("build image", yes, 1.5, 0), ("evals, real model", gate(new), 6, 1.8),
             ("publish to 5%", yes, 1, 0)]
    print(" ", pipeline(steps))
```
```text
a typo in the code
  pass  style and types     0.3 min  0.00 euro
  FAIL  tests, recorded     1.0 min  0.00 euro
  not published
a worse prompt
  pass  style and types     0.3 min  0.00 euro
  pass  tests, recorded     1.0 min  0.00 euro
  pass  build image         2.5 min  0.00 euro
  FAIL  evals, real model   8.5 min  1.80 euro
  not published
all good
  pass  style and types     0.3 min  0.00 euro
  pass  tests, recorded     1.0 min  0.00 euro
  pass  build image         2.5 min  0.00 euro
  pass  evals, real model   8.5 min  1.80 euro
  pass  publish to 5%       9.5 min  1.80 euro
  published
```

L'errore di battitura è costato un minuto e zero euro. Il prompt peggiore ha superato tutti i test, perché il codice era giusto: lo hanno fermato solo le eval. Senza, sarebbe arrivato agli utenti.

### Passo 8: versioni e uscita graduale

Il nome della versione comprende tutto ciò che cambia il comportamento. `version` trasforma ogni utente in un numero da 0 a 99, sempre lo stesso.

```python
def release(code, prompt, model, index): return short(code, prompt, model, index)

v1 = release("a91c", "prompt v12", "claude-opus-5-6", "docs-2026-12-01")
v2 = release("a91c", "prompt v13", "claude-opus-5-6", "docs-2026-12-01")
print("same code, other prompt:", v1, "->", v2)

def version(user, share):
    """The same user always gets the same number from 0 to 99."""
    return "new" if int(short("december", user), 16) % 100 < share else "old"

users = [f"user {i}" for i in range(10_000)]
at_5, at_25 = ({u for u in users if version(u, share) == "new"} for share in (5, 25))
print(f"new version: {len(at_5)} users, then {len(at_25)}; nobody goes back: {at_5 <= at_25}")

def watch(share, errors_new, errors_old, seen):
    """After `seen` answers: go up, or back to zero?"""
    limit = errors_old + 3 * sqrt(errors_old * (1 - errors_old) / seen)
    return 0 if errors_new > limit else min(100, share * 5)

for errors in (.05, .14):
    share = 5
    while 0 < share < 100: share = watch(share, errors, .05, seen=400)
    print(f"errors at {errors:.0%}: ends at {share}%")
```
```text
same code, other prompt: 9972ee6d -> af8e3208
new version: 512 users, then 2464; nobody goes back: True
errors at 5%: ends at 100%
errors at 14%: ends at 0%
```

Chi ha ricevuto la versione nuova al 5% la tiene anche al 25%: sarebbe fastidioso se l'assistente cambiasse carattere a ogni visita. E la versione che sbaglia il 14% delle volte torna a zero da sola, senza svegliare nessuno.

Per eseguirlo: `python learn.py run 49`.

## In produzione

### Il Dockerfile dell'API

Quello di un servizio con FastAPI, come l'API che hai già costruito. `uv` è uno strumento che installa le librerie rispettando il lock file.

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/
WORKDIR /app
ENV UV_NO_DEV=1

# 1. libraries: change rarely
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project

# 2. code and prompts: change every day
COPY app ./app

# 3. an ordinary user, not the administrator
RUN useradd --create-home runner
USER runner
EXPOSE 8000
CMD ["/app/.venv/bin/fastapi", "run", "app/main.py", "--port", "8000"]
```

Con `docker build -t shop-api .` si costruisce, con `docker run -p 8000:8000 --env-file .env shop-api` si avvia. Le chiavi entrano solo **all'avvio**, dall'esterno: nell'immagine non ci sono. Nel file `.dockerignore` metti almeno `.env`, `.git`, `.venv` e i dati.

Un container non ricorda niente: quando si riavvia, quello che ha scritto sul suo disco è perso. File caricati, conversazioni e contatori vanno in un database o in uno spazio esterno.

### La pipeline su GitHub Actions

Un file nella cartella `.github/workflows` e GitHub esegue questi passi a ogni modifica proposta.

```yaml
name: check
on: pull_request
permissions:
  contents: read

jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v5
        with: { python-version: "3.13" }
      - run: pip install uv && uv sync --locked
      - run: uv run ruff check .
      - run: uv run pytest            # recorded answers: no key needed
      - run: docker build -t shop-api .

  evals:
    needs: tests                      # only if the cheap checks passed
    if: github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v5
        with: { python-version: "3.13" }
      - run: pip install uv && uv sync --locked
      - run: uv run python evals/gate.py --baseline evals/main.json --max-cost 5
        env:
          ANTHROPIC_API_KEY: ${{ secrets.EVAL_API_KEY }}
```

Tre dettagli che evitano guai:

- **`needs: tests`** mette le eval dopo i controlli gratuiti.
- **La riga `if`** le salta per le modifiche proposte da estranei. Chi propone codice potrebbe scriverne uno che stampa la chiave.
- **`--max-cost`** è un tetto scritto nel tuo programma: un ciclo sbagliato non deve svuotare il conto.

Usa per le eval una chiave a parte, con un limite di spesa. Per pubblicare sul cloud, invece di salvare una password in GitHub, si può usare **OIDC**: per ogni esecuzione il cloud rilascia un permesso temporaneo, che scade da solo.

### Quando far partire le eval

| Che cosa cambia | Test | Eval |
|---|---|---|
| testo di un pulsante, grafica | sì | no |
| codice della ricerca o dei tool | sì | sì |
| prompt | sì | sì, tutte |
| versione del modello | sì | sì, tutte, più una lettura a mano |
| nuovi documenti nell'indice | no | sì, quelle sulla ricerca |

E una volta al giorno falle partire comunque, anche senza modifiche: i modelli offerti da altri possono cambiare senza che tu tocchi niente.

### I prompt sono codice

Tieni i prompt in file dentro la repository, non in una pagina da cui chiunque li cambia al volo. Così ogni modifica ha un autore, un motivo, una prova superata e un modo per tornare indietro. Se chi li scrive non programma, dagli una pagina comoda, ma che produca una proposta di modifica come tutte le altre.

### E con un modello classico?

Prendi un modello che prevede quali clienti andranno via. La pipeline resta questa, con tre differenze:

- al posto delle eval c'è un **dataset di controllo** fisso. Si calcola la metrica scelta, per esempio l'AUC, e si confronta con quella del modello in uso;
- il controllo costa pochi secondi e nessuna chiamata a pagamento, quindi può girare a ogni modifica;
- il file del modello **non** va nella repository, perché pesa e cambia spesso. Sta in un archivio, e nell'immagine o nella configurazione si scrive solo quale versione caricare.

Il test dei segni funziona anche qui: sugli stessi casi, conta quelli che solo il modello nuovo azzecca e quelli che azzecca solo il vecchio.

### E con un modello per le immagini?

Vale tutto quello che hai appena letto, più tre accorgimenti:

- usa `opencv-python-headless`: la versione normale di OpenCV cerca librerie grafiche che in un container non ci sono, e si ferma all'avvio;
- con una GPU parti da un'immagine che contiene già CUDA, nella versione richiesta da PyTorch. Pesa diversi gigabyte, quindi installa le librerie prima di copiare il codice, per non riscaricarle a ogni modifica;
- tra i test metti dieci foto con la risposta attesa, compresa una storta, una in bianco e nero e una rovinata. Trovano in un secondo gli errori di preparazione, che non danno nessun messaggio.

## Errori tipici

- **Usare `latest` come versione.** Ieri era una cosa, oggi un'altra. Per la base, le librerie e il modello scrivi sempre un numero preciso.
- **Pubblicare un'immagine diversa da quella provata.** Si costruisce una volta sola e la stessa passa da un ambiente all'altro.
- **Chiavi nell'immagine o nel codice.** Cancellarle dopo non serve. Vanno annullate.
- **Test che chiamano il modello vero.** Sono lenti, costano, e falliscono a caso. Dopo un po' il gruppo li rilancia finché non diventano verdi.
- **Un cancello troppo severo.** Blocca metà delle versioni buone, e presto qualcuno lo disattiva.
- **Aggiornare le risposte attese per far passare i test.** Prima di farlo, leggi che cosa è cambiato: a volte il test aveva ragione.
- **Un rollback mai provato.** Funziona sulla carta. Provalo di martedì mattina, non durante un guasto.
- **Il database cambiato insieme al codice.** Se la nuova versione toglie una colonna, la vecchia non può più ripartire. Prima si aggiunge, poi si sposta, e solo alla fine si toglie.

## Le parole da ricordare

| Termine | Significato |
|---|---|
| **Immagine** | Il pacchetto con il programma e tutto quello che gli serve. |
| **Container** | Un'immagine in esecuzione. |
| **Dockerfile** | La ricetta per costruire l'immagine. |
| **Layer** | Il risultato di un'istruzione. Si riusa se niente sotto è cambiato. |
| **Lock file** | L'elenco delle versioni esatte di tutte le librerie. |
| **CI** | Costruire e provare in automatico a ogni modifica. |
| **CD** | Pubblicare in automatico ciò che ha superato i controlli. |
| **Gate** | Un controllo che può fermare la pubblicazione. |
| **Canary release** | Dare una nuova versione prima a pochi utenti. |
| **Rollback** | Tornare alla versione precedente. |

## Esercizio: Cache, segreti e un cancello prima della pubblicazione

Quattro funzioni che stanno dietro a Docker e a una pipeline di pubblicazione.

- **`build`** calcola quanto dura una build con la cache. *Suggerimento: l'impronta di un layer deve comprendere anche quella del layer precedente. È per questo che una modifica in alto rifà tutto ciò che sta sotto.*
- **`leaked`** trova i segreti ancora recuperabili. Cancellare un file in un layer successivo non lo toglie da quello in cui era stato copiato.
- **`gate`** decide se una versione può uscire. Un caso critico rotto la blocca sempre, un piccolo calo no. I casi mancanti contano come sbagliati.
- **`gets_new_version`** sceglie chi prova la versione nuova. *Suggerimento: ricava dal nome un numero fisso tra 0 e 99, invece di tirare a sorte ogni volta.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 49
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Riscaldamento.** Il tuo sistema è giusto l'80% delle volte e lo misuri su 100 casi. Tra quali valori cadrà di solito la misura? E con 400 casi? *Suggerimento: due errori standard in su e in giù.*
2. **Una riga nel posto sbagliato.** Aggiungi alla ricetta `careful` un'istruzione che scarica un modello di embedding (60 secondi). Dove va messa, perché cambiare il prompt continui a costare 1 secondo?
3. **Troppi cancelli.** Dieci controlli indipendenti bloccano ognuno per errore il 5% delle versioni buone. Quante versioni buone vengono fermate da almeno uno? *Suggerimento: calcola prima la probabilità che nessuno dei dieci si sbagli.* Che cosa cambieresti?
4. **La tua pipeline.** Impacchetta un'API che hai già scritto e metti su GitHub i due job di questa pagina. Poi proponi apposta una modifica che peggiora il prompt, o il modello.

**Hai finito quando** la modifica cattiva viene fermata dalle eval, quella buona arriva online senza che tu tocchi il server, e tornare indietro richiede meno di un minuto.

## Mettiti alla prova

**1. Che cosa contiene un'immagine Docker?**

- **A.** Una foto dello schermo dell'app
- **B.** Il codice con tutto quello che gli serve per girare
- **C.** Solo l'elenco delle librerie

<details>
<summary>Risposta</summary>

**B.** Sistema, Python, librerie, codice: per questo si comporta allo stesso modo ovunque.

</details>

**2. Perché nel Dockerfile si copia prima `requirements.txt` e solo dopo il resto?**

- **A.** Perché è un file piccolo
- **B.** Per sicurezza
- **C.** Così, se cambia solo il codice, le librerie non si reinstallano

<details>
<summary>Risposta</summary>

**C.** Un layer si riusa solo se tutto quello che viene prima è rimasto uguale.

</details>

**3. Hai copiato per sbaglio una chiave nell'immagine e l'hai cancellata con l'istruzione dopo. È al sicuro?**

- **A.** No: resta nel layer precedente, e va annullata
- **B.** Sì, il file non c'è più
- **C.** Sì, se l'immagine è piccola

<details>
<summary>Risposta</summary>

**A.** Ogni layer conserva quello che ha aggiunto. Chi ha l'immagine può leggerlo.

</details>

**4. La eval passa dal 90% all'89% su 200 casi. Che cosa concludi?**

- **A.** La versione è peggiorata
- **B.** Da solo non dice niente: su 200 casi una differenza così capita anche per caso
- **C.** La eval è rotta

<details>
<summary>Risposta</summary>

**B.** Con 200 casi la misura oscilla di circa 4 punti in su e in giù.

</details>

**5. Che cosa identifica una versione di un'app AI?**

- **A.** Il commit del codice
- **B.** La data
- **C.** Codice, prompt, modello e dati insieme

<details>
<summary>Risposta</summary>

**C.** Cambiando anche solo il prompt, il comportamento è un altro.

</details>

## Per approfondire

- [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/)
- [FastAPI in containers](https://fastapi.tiangolo.com/deployment/docker/)
- [uv: Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/)
- [GitHub Actions: Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [GitHub Actions: OpenID Connect](https://docs.github.com/en/actions/concepts/security/openid-connect)

---

[← 48. Esperimenti: tenerne traccia e confrontarli bene](../48-experiment-tracking/README.it.md) &nbsp;·&nbsp; [50. CI/CD per il machine learning: rilasciare senza paura →](../50-ci-cd-ml/README.it.md)
