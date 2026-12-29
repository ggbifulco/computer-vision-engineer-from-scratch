[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Git, ambienti e test: lavorare senza paura di rompere tutto

Gli attrezzi che ogni progetto dà per scontati. Scopri come Git riconosce i file, risolvi un conflitto, scrivi i primi test e trovi in 6 controlli il commit che ha rotto tutto, su 60.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/06-git-testing/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/git-testing)

## A cosa serve

Ada e Bruno scrivono insieme un programma che legge i prezzi da vecchi listini. Si scambiano i file per email. Dopo un mese nella cartella ci sono `prezzi.py`, `prezzi_nuovo.py`, `prezzi_nuovo_FUNZIONA.py` e `prezzi_bruno.py`. Un venerdì sera un cliente telefona: un prezzo di oltre un milione non si legge più.

- *Quando ha smesso di funzionare?* Non si sa.
- *Che cosa è cambiato da allora?* Tante cose.
- *Possiamo tornare a ieri?* Quale file era quello di ieri?
- *Sul computer di Bruno però funziona.* Bruno ha versioni diverse delle librerie.

Sono quattro problemi diversi, e hanno tre soluzioni che trovi in qualunque squadra:

- **Git** conserva la storia del codice e permette a più persone di lavorare insieme;
- i **test automatici** controllano in pochi secondi che tutto funzioni ancora;
- gli **ambienti** fanno sì che il programma trovi le stesse librerie su ogni computer.

In questo percorso li useremo di continuo: i progetti stanno in un repository, e più avanti saranno i test a decidere se una versione può andare online. Qui li impari dal basso, ricostruendo i pezzi principali. Alla fine trovi in 6 controlli il commit che ha rotto i prezzi, su 60.

## Come funziona

### Git conserva fotografie

Una cartella controllata da Git si chiama **repository**, spesso abbreviato in *repo*. Ogni volta che vuoi, chiedi a Git di fissare lo stato di tutti i file: quella fotografia si chiama **commit**. Insieme ai file salva chi l'ha fatta, quando, un messaggio e l'indicazione del commit precedente.

![Ogni commit indica quello di prima](figures/chain.it.svg)

*I commit formano una catena. Per tornare a ieri si segue la catena all'indietro.*

I codici come `3a5d788` sono i nomi dei commit. Non sono numeri progressivi: Git li calcola dal contenuto, con una funzione chiamata **hash**. È una specie di impronta digitale:

$$\text{nome} = \text{hash}(\text{contenuto})$$

Lo stesso contenuto dà sempre lo stesso nome, su qualunque computer. Se cambia una virgola, il nome cambia del tutto. Il nome di un commit dipende anche dal commit prima, quindi nessuno può ritoccare il passato di nascosto: cambierebbero tutti i nomi successivi.

### I quattro posti

La difficoltà, all'inizio, è capire dove si trova una modifica. I posti sono quattro.

![Dal file che stai scrivendo alla copia condivisa](figures/places.it.svg)

*Finché non fai `git push`, i tuoi commit esistono solo sul tuo computer.*

1. **La cartella**, dove modifichi i file come sempre.
2. **Lo staging**, l'elenco delle modifiche che entreranno nel prossimo commit. Serve a scegliere: se hai corretto un bug e nel frattempo cambiato un colore, puoi farne due commit separati.
3. **Il repository locale**, con tutta la storia.
4. **Il repository remoto**, per esempio su GitHub, che gli altri possono vedere.

### Lavorare in due: i branch

Un **branch** è un'etichetta attaccata a un commit, che avanza quando ne aggiungi uno nuovo. `main` è quello principale. Quando comincia un lavoro, Bruno crea un branch: può fare tutti i commit che vuole senza toccare `main`. Alla fine unisce i due, con un'operazione che si chiama **merge**.

Se Ada e Bruno hanno toccato punti diversi, Git fa tutto da solo. Se hanno cambiato **la stessa riga**, si ferma: è un **conflitto**, e qualcuno deve scegliere.

### Un test è una domanda con la risposta già scritta

Un **test** è una piccola funzione che chiama il tuo codice con un ingresso noto e controlla il risultato. Se il risultato è giusto non succede niente, altrimenti dà errore. Lo scrivi una volta e lo rilanci mille.

I test non sono tutti uguali:

![Tanti test piccoli, pochi grandi](figures/pyramid.it.svg)

*Un test piccolo, quando fallisce, ti dice anche dove guardare.*

- I **test unitari** provano una funzione sola. Ne hai centinaia e durano pochi millisecondi.
- I **test di integrazione** provano più pezzi insieme, per esempio il codice e il database.
- I **test end-to-end** provano il sistema come lo usa una persona. Sono lenti e si rompono spesso: ne bastano pochi, sui percorsi più importanti.

### Dimezzare i sospetti

Qualcosa si è rotto e hai 60 commit da controllare. Guardarli uno per uno è lungo. Se però sai che all'inizio funzionava e alla fine no, prova quello a metà. Se funziona, il colpevole è dopo; se non funziona, è lì o prima. In un colpo solo hai scartato 30 commit. Continuando così, il numero di controlli è

$$\text{controlli} \approx \log_2(\text{commit})$$

cioè quante volte puoi dividere per 2 prima di arrivare a 1. Per 60 commit circa 6, per un milione circa 20. In Git questo metodo si chiama **bisect**.

### Un ambiente per ogni progetto

Un programma Python usa librerie scritte da altri, e ogni libreria cambia nel tempo. Un **ambiente virtuale** è una cartella con le librerie di un solo progetto: così il progetto A può usare una versione vecchia e il progetto B una nuova.

Resta da scrivere *quali* versioni. I file sono due. Il primo dice che cosa vuoi, per esempio "numpy". Il secondo, il **lock**, elenca le versioni esatte che hai installato, comprese le librerie usate dalle tue librerie.

## Scriviamo il codice

### Passo 1: l'impronta di un file

Usiamo Git vero, chiamato da Python, in una cartella temporanea. La funzione `git` lancia un comando e restituisce quello che stampa; `who` contiene un nome e una data finti, così i codici escono uguali anche sul tuo computer.

`our_id` calcola l'impronta da sola: prende il contenuto del file, ci mette davanti la parola `blob` e la lunghezza, e applica l'hash SHA-1.

```python
import hashlib
import os
import subprocess
import tempfile

folder = tempfile.mkdtemp()                                      # an empty folder to play in
who = {"GIT_AUTHOR_NAME": "Ada", "GIT_AUTHOR_EMAIL": "ada@example.com",
       "GIT_COMMITTER_NAME": "Ada", "GIT_COMMITTER_EMAIL": "ada@example.com",
       "GIT_AUTHOR_DATE": "2026-01-01T09:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T09:00:00Z",
       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

def git(*words):
    """Runs a real git command in the folder and returns what it prints"""
    done = subprocess.run(["git", *words], cwd=folder, env=os.environ | who,
                          capture_output=True, text=True, encoding="utf-8")
    return (done.stdout + done.stderr).strip()

def write(name, content):
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(content)

def our_id(content):
    data = content.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

git("init", "-b", "main")
write("note.txt", "threshold = 0.5\n")
print("git says:", git("hash-object", "note.txt"))
print("we say:  ", our_id("threshold = 0.5\n"))
print("one digit changed:", our_id("threshold = 0.6\n"))
```
```text
git says: ef3982168bc73c1c176a7fac26915fa3ef269a97
we say:   ef3982168bc73c1c176a7fac26915fa3ef269a97
one digit changed: 6f41a9f235c541769afb9a0cd7ba48fbe533dfe5
```

Le prime due righe sono identiche: il nome che Git dà a un file è tutto qui, senza magia. E basta passare da 0.5 a 0.6 per ottenere un codice che non somiglia al primo.

### Passo 2: i primi commit

`prices.py` contiene una funzione che trasforma `1.234,50 €` in un numero. In italiano il punto separa le migliaia e la virgola i decimali; in Python è il contrario. Facciamo un commit, una modifica e un secondo commit.

```python
FIRST = '''def parse(text):
    """'1.234,50 €' -> 1234.5"""
    text = text.replace("€", "").strip()
    return float(text.replace(".", "").replace(",", "."))
'''
os.remove(os.path.join(folder, "note.txt"))
write("prices.py", FIRST)
print("status:", git("status", "--short"))
git("add", "prices.py")
git("commit", "-m", "Read Italian prices")

write("prices.py", FIRST.replace('"").strip()', '"").replace("EUR", "").strip()'))
print("\n".join(git("diff", "--unified=0").splitlines()[5:]))
git("commit", "-am", "Accept EUR as well as the euro sign")
print(git("log", "--oneline"))
print("\n".join(git("cat-file", "-p", "HEAD").splitlines()[:3]))
```
```text
status: ?? prices.py
-    text = text.replace("€", "").strip()
+    text = text.replace("€", "").replace("EUR", "").strip()
5425a95 Accept EUR as well as the euro sign
3a5d788 Read Italian prices
tree 360b6e6c9bc76099a886ba712240859112a8f395
parent 3a5d788ac9029151fa501de786aff6a0a959e12d
author Ada <ada@example.com> 1767258000 +0000
```

Leggiamo l'uscita dall'alto:

- `??` accanto a un file vuol dire "non lo conosco ancora";
- in `git diff` la riga con il meno è quella vecchia, quella con il più è la nuova;
- `git log` mostra la storia, dal più recente;
- nell'ultimo pezzo si vede com'è fatto un commit: `tree` è l'impronta di tutta la cartella, `parent` è il commit di prima.

Nota i messaggi: "Accetta EUR oltre al simbolo dell'euro" si capisce anche fra un anno. "Modifiche varie" no. Un buon messaggio dice **che cosa** cambia e, se non è ovvio, **perché**.

### Passo 3: due persone, la stessa riga

Bruno vuole gestire i prezzi vuoti, Ada vuole scegliere la valuta. Tutti e due aggiungono un parametro alla stessa funzione, ognuno nel suo branch.

```python
base = open(os.path.join(folder, "prices.py"), encoding="utf-8").read()
SIGNATURE = "def parse(text):"

git("switch", "-c", "empty-prices")                              # a branch for Bruno's work
write("prices.py", base.replace(SIGNATURE, "def parse(text, empty=None):"))
git("commit", "-am", "Allow a value for empty prices")

git("switch", "main")                                            # meanwhile, on main
write("prices.py", base.replace(SIGNATURE, "def parse(text, currency='EUR'):"))
git("commit", "-am", "Choose the currency")

print(git("merge", "empty-prices").splitlines()[-1])
print("\n".join(open(os.path.join(folder, "prices.py"), encoding="utf-8").read().splitlines()[:6]))

write("prices.py", base.replace(SIGNATURE, "def parse(text, currency='EUR', empty=None):"))
git("commit", "-am", "Merge empty-prices")
print(git("log", "--oneline", "--graph"))
```
```text
Automatic merge failed; fix conflicts and then commit the result.
<<<<<<< HEAD
def parse(text, currency='EUR'):
=======
def parse(text, empty=None):
>>>>>>> empty-prices
    """'1.234,50 €' -> 1234.5"""
*   514992b Merge empty-prices
|\
| * 56a1bdd Allow a value for empty prices
* | c3e2f09 Choose the currency
|/
* 5425a95 Accept EUR as well as the euro sign
* 3a5d788 Read Italian prices
```

![Lo stesso punto, cambiato in due modi](figures/merge.it.svg)

*Un conflitto non è un errore: è Git che chiede un parere.*

Git scrive le due versioni dentro il file. Tra `<<<<<<<` e `=======` c'è quella di `main`, tra `=======` e `>>>>>>>` quella di Bruno. Per risolvere si modifica il testo fino ad avere la versione giusta, qui con **tutti e due** i parametri, si tolgono i tre segni e si fa un commit.

Il disegno finale, fatto di asterischi, mostra la storia che si divide e si riunisce.

### Passo 4: i primi test

Sei test, sei domande con la risposta già scritta. `assert` controlla che una cosa sia vera e, se non lo è, dà errore. `run` fa in piccolo quello che fa **pytest**, lo strumento più usato in Python: lancia tutte le funzioni e conta quelle che falliscono.

```python
def load(source):
    """Turns the text of prices.py into its function parse"""
    space = {}
    exec(source, space)
    return space["parse"]

def test_simple(parse): assert parse("12,50 €") == 12.5
def test_thousands(parse): assert parse("1.234,50 €") == 1234.5
def test_eur(parse): assert parse("EUR 7,00") == 7
def test_free(parse): assert parse("0 €") == 0
def test_minus(parse): assert parse("-3,20 €") == -3.2
def test_empty(parse): assert parse("") is None

TESTS = [test_simple, test_thousands, test_eur, test_free, test_minus, test_empty]

def run(parse, show=False):
    """What pytest does, in ten lines"""
    failed = []
    for test in TESTS:
        try:
            test(parse)
        except Exception as e:
            failed.append(f"{test.__name__}: {type(e).__name__} {e}".strip())
    if show: print(f"{len(TESTS) - len(failed)} passed, {len(failed)} failed", failed)
    return not failed

now = git("show", "main:prices.py")
run(load(now), show=True)
LINE = '    text = text.replace("€", "")'
fixed = now.replace(LINE, '    if not text.strip(): return empty\n' + LINE)
run(load(fixed), show=True)
write("prices.py", fixed + "\n")
git("commit", "-am", "Empty prices no longer crash")
```
```text
5 passed, 1 failed ["test_empty: ValueError could not convert string to float: ''"]
6 passed, 0 failed []
```

Un test fallisce, e ha ragione: Bruno ha aggiunto il parametro `empty`, ma non l'ha mai usato. Nessuno se n'era accorto. Una riga in più e i sei test sono verdi.

Il ciclo è sempre questo: **rosso, correzione, verde, commit**.

### Passo 5: chi ha rotto i prezzi?

Passano le settimane e arrivano 60 commit di pulizia. I sei test sono verdi, eppure il cliente non riesce più a leggere `1.234.567,00 €`. Scriviamo la sua domanda in `big` e cerchiamo il primo commit in cui la risposta è sbagliata.

```python
good = git("rev-parse", "HEAD")
for n in range(1, 61):                                           # sixty ordinary commits
    code = open(os.path.join(folder, "prices.py"), encoding="utf-8").read()
    if n == 43: code = code.replace('.replace(".", "")', '.replace(".", "", 1)')
    write("prices.py", code + f"# cleaning, part {n}\n")
    git("commit", "-am", f"Cleaning, part {n}")
print("the six tests today:", "all green" if run(load(git("show", "HEAD:prices.py"))) else "red")

def big(parse): return parse("1.234.567,00 €") == 1234567        # a customer reports this one

commits = git("rev-list", "--reverse", f"{good}..HEAD").split()

def works(commit):
    try: return big(load(git("show", f"{commit}:prices.py")))
    except ValueError: return False

low, high, looked = -1, len(commits) - 1, 0                      # low works, high is broken
while high - low > 1:
    middle, looked = (low + high) // 2, looked + 1
    if works(commits[middle]): low = middle
    else: high = middle
print(f"{looked} checks out of {len(commits)}:", git("log", "-1", "--format=%s", commits[high]))
print([l for l in git("show", "--unified=0", commits[high]).splitlines() if l.startswith("+ ")])
```
```text
the six tests today: all green
6 checks out of 60: Cleaning, part 43
['+    return float(text.replace(".", "", 1).replace(",", "."))']
```

![Sei controlli per sessanta commit](figures/bisect.it.svg)

*Il grigio è la zona ancora sospetta. A ogni riga si dimezza.*

Il colpevole è il numero 43, e la riga dice tutto: `replace(".", "", 1)` toglie **soltanto il primo** punto. Con `1.234,50` va bene, con due punti no.

Due lezioni pratiche. La prima: i commit piccoli aiutano. Se le 60 modifiche fossero state un commit unico, sapresti solo che il problema è lì dentro. La seconda: i test verdi dicono che funziona **quello che hai provato**, non tutto.

### Passo 6: farsi inventare i casi dal computer

Nessuno aveva pensato a un prezzo con due punti. Invece di elencare casi a mano, possiamo dichiarare una **proprietà** che deve valere sempre: se scrivo un prezzo e lo rileggo, devo ritrovare lo stesso numero. Poi lasciamo che il computer inventi mille prezzi.

```python
import random

def price_text(value):
    """The way back: 1234.5 -> '1.234,50 €'"""
    return f"{value:,.2f} €".replace(",", "x").replace(".", ",").replace("x", ".")

def search(parse, tries=1000):
    """Invents prices, writes them, reads them again: they must come back equal"""
    rng = random.Random(0)
    for n in range(1, tries + 1):
        value = round(rng.uniform(-1, 1) * 10 ** rng.randint(0, 8), 2)
        try: ok = parse(price_text(value)) == value
        except ValueError: ok = False
        if not ok: return f"wrong after {n} tries: {price_text(value)}"
    return f"{tries} prices, all right"

broken = git("show", "HEAD:prices.py")
print("today:  ", search(load(broken)))
repaired = broken.replace('.replace(".", "", 1)', '.replace(".", "")')
print("repaired:", search(load(repaired)))

def test_two_dots(parse): assert big(parse)                      # the bug becomes a test
TESTS.append(test_two_dots)
print("tests:", run(load(broken)), "->", run(load(repaired)))
```
```text
today:   wrong after 2 tries: -91.903.124,36 €
repaired: 1000 prices, all right
tests: False -> True
```

Trova un controesempio al secondo tentativo. Questo modo di provare il codice si chiama **property-based testing**, e in Python lo fa la libreria Hypothesis, che cerca anche il caso più semplice possibile da mostrarti.

L'ultima parte è un'abitudine da prendere: **ogni bug risolto lascia un test**. Quello nuovo fallisce sul codice rotto e passa su quello riparato, quindi se l'errore torna lo scopri subito.

### Passo 7: lo stesso programma fra due anni

Un negozio di librerie inventato, con le date di uscita. `install` fa quello che fa `pip`: se non chiedi una versione, prende la più recente.

```python
SHOP = {"numpy": [("1.26", 2023), ("2.0", 2024), ("2.4", 2025)],  # an invented package shop
        "charts": [("3.8", 2023), ("3.10", 2024), ("4.0", 2026)]}

def install(wanted, year):
    """No version written: you get the newest one that exists that year"""
    newest = {name: [v for v, born in SHOP[name] if born <= year][-1] for name in wanted}
    return {name: version or newest[name] for name, version in wanted.items()}

loose = {"numpy": None, "charts": None}
lock = install(loose, 2024)                                      # what "pip freeze" writes down
for year in (2024, 2026):
    print(year, "without lock:", install(loose, year), " with lock:", install(lock, year))
```
```text
2024 without lock: {'numpy': '2.0', 'charts': '3.10'}  with lock: {'numpy': '2.0', 'charts': '3.10'}
2026 without lock: {'numpy': '2.4', 'charts': '4.0'}  with lock: {'numpy': '2.0', 'charts': '3.10'}
```

![Lo stesso comando, due anni dopo](figures/lock.it.svg)

*Il lock non impedisce di aggiornare. Fa in modo che succeda quando lo decidi tu.*

Senza lock, chi installa il progetto nel 2026 riceve librerie che nel 2024 non esistevano: magari funzionano, magari no. Ecco spiegato il "sul mio computer funziona". Con il lock l'ambiente è lo stesso.

Per eseguirlo: `python learn.py run 6`.

## In produzione

### Una giornata con Git

```bash
git switch main && git pull                 # start from the latest version
git switch -c fix-large-prices              # a branch with a name that says what it is for
# ... edit, run the tests ...
git status                                  # what changed?
git diff                                    # read your own changes before saving them
git add -p                                  # choose the changes piece by piece
git commit -m "Read prices above one million"
git push -u origin fix-large-prices         # then open a pull request on GitHub
```

Una **pull request** è la richiesta di unire il tuo branch a `main`. Su GitHub gli altri leggono le modifiche, commentano e approvano. Intanto un servizio automatico lancia i test: se sono rossi, il merge si può bloccare.

### Rimediare agli errori

| Che cosa è successo | Comando | È sicuro? |
|---|---|---|
| Voglio buttare le modifiche a un file | `git restore file.py` | No: le modifiche si perdono |
| Ho messo un file di troppo nello staging | `git restore --staged file.py` | Sì |
| Il messaggio dell'ultimo commit è sbagliato | `git commit --amend` | Sì, se non hai ancora fatto push |
| Un commit già condiviso è sbagliato | `git revert 5425a95` | Sì: aggiunge un commit contrario |
| Mi sembra di aver perso un commit | `git reflog` | Sì: elenca dove sei stato |

La regola che evita i guai peggiori: **non riscrivere la storia che altri hanno già**. `git push --force` su `main` può cancellare il lavoro di un'altra persona.

### Che cosa non deve entrare

Il file `.gitignore` elenca ciò che Git deve ignorare:

```text
.venv/            # the environment: it is rebuilt from the lock
__pycache__/
data/             # large files need another tool, such as DVC
*.pt              # weights of the models
.env              # passwords and API keys
```

Una password finita in un commit resta nella storia anche se cancelli il file. **Va considerata rubata**: la prima cosa da fare è cambiarla, poi si pulisce il repository.

### Ambienti con uv

`uv` è uno strumento recente e veloce che gestisce ambiente e lock insieme:

```bash
uv init prices && cd prices
uv add numpy                # writes pyproject.toml (what you want) and uv.lock (exact versions)
uv add --dev pytest         # needed to develop, not to run
uv run pytest               # runs inside the right environment
uv sync                     # on another computer: rebuilds the same environment
```

Con gli strumenti classici si fa così: `python -m venv .venv`, poi `pip install`, poi `pip freeze > requirements.txt`. Vanno in Git sia `pyproject.toml` sia il lock.

### Test con pytest

```python
import pytest
from prices import parse

@pytest.mark.parametrize("text, value", [("12,50 €", 12.5), ("1.234.567,00 €", 1234567)])
def test_parse(text, value):
    assert parse(text) == value

def test_rejects_words():
    with pytest.raises(ValueError):
        parse("expensive")
```

pytest trova da solo i file che cominciano con `test_`. `parametrize` ripete lo stesso test su più casi, `raises` controlla che l'errore arrivi quando deve.

### Provare codice che usa modelli

Con il machine learning i risultati non sono esatti e il training è lento. Ecco che cosa si prova di solito:

| Che cosa | Esempio |
|---|---|
| I dati in ingresso | Nessuna età negativa, nessuna colonna vuota |
| Le trasformazioni | La stessa riga dà sempre le stesse feature |
| Le forme | Da 8 immagini escono 8 risposte |
| Che il training funzioni | Su 10 esempi la rete arriva a un errore quasi nullo |
| La qualità | Sopra una soglia, su un insieme fisso di esempi |

I numeri con la virgola si confrontano con una tolleranza: `0.1 + 0.2 == 0.3` è falso, `pytest.approx` risolve. Le parti casuali si fissano con un seme. Le chiamate a servizi a pagamento si sostituiscono con una risposta finta, e si prova il servizio vero in pochi test separati.

## Errori tipici

- **Un commit enorme il venerdì.** Contiene dieci cose diverse, nessuno riesce a leggerlo e il bisect non serve più. Fai un commit per ogni idea.
- **`git add .` senza guardare.** È così che password e file da due giga finiscono nella storia. Prima leggi `git status`.
- **Un branch che vive un mese.** Più si allontana da `main`, più conflitti troverai. Meglio unire spesso pezzi piccoli.
- **Test che ripetono il codice.** Se il test calcola il risultato con la stessa formula, sbagliano insieme. Il risultato atteso scrivilo a mano.
- **Test che a volte falliscono.** Dipendono dall'ora, dalla rete o dal caso. Dopo una settimana nessuno guarda più il rosso: vanno riparati o tolti.
- **Inseguire il 100% di copertura.** La copertura dice quali righe sono state eseguite, non se il risultato era giusto. Nel passo 5 la riga rotta era eseguita da tutti i test.
- **Aggiornare tutte le librerie insieme alla modifica.** Se qualcosa si rompe non sai di chi è la colpa. L'aggiornamento del lock merita un commit suo.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Repository | Una cartella di cui Git conserva la storia |
| Commit | Una fotografia di tutti i file, con autore, data e messaggio |
| Hash | Un codice calcolato dal contenuto: cambia il contenuto, cambia il codice |
| Staging | L'elenco delle modifiche che entreranno nel prossimo commit |
| Branch | Un'etichetta su un commit, per lavorare senza toccare `main` |
| Merge | L'unione di due branch |
| Conflitto | Due versioni diverse delle stesse righe, tra cui scegliere |
| Pull request | La richiesta di unire un branch, con la revisione degli altri |
| Bisect | La ricerca del commit colpevole dimezzando ogni volta |
| Test unitario | Il controllo di una singola funzione |
| Property-based testing | Provare una regola generale su casi inventati dal computer |
| Ambiente virtuale | Le librerie di un solo progetto, separate dalle altre |
| Lock | L'elenco delle versioni esatte installate |

## Esercizio: Un piccolo Git, con la ricerca del colpevole

Scrivi il cuore di Git: file riconosciuti dal contenuto, commit collegati, merge a tre vie e ricerca del commit che ha rotto qualcosa.

- **`blob_id`** calcola il nome che Git dà a un file. *Suggerimento: SHA-1 di `blob`, spazio, lunghezza in byte, un byte zero, poi il contenuto.*
- **`Repo.commit`** salva una fotografia di tutti i file e restituisce il nome del commit. Lo stesso contenuto con lo stesso genitore e lo stesso messaggio deve dare lo stesso nome. *Suggerimento: ordina i nomi dei file prima di calcolare l'hash, e metti nel conto anche il genitore.*
- **`Repo.log`** elenca i messaggi dal più recente, seguendo i genitori.
- **`merge3`** unisce due versioni sapendo qual era quella di partenza, file per file. *Suggerimento: se solo uno dei due ha cambiato un file, vince lui. Se l'hanno cambiato tutti e due in modo diverso, è un conflitto. Un file cancellato vale `None`.*
- **`first_bad`** trova il primo commit rotto con il minor numero di prove. *Suggerimento: il primo della lista è buono e l'ultimo è rotto, quindi non c'è bisogno di provarli.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 6
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Sposta il colpevole.** Nel passo 5 introduci il bug al commit 7 invece che al 43. Quanti controlli servono? *Suggerimento: il numero dipende da quanti commit ci sono, quasi per niente da dove sta l'errore.*
2. **Un conflitto vero.** Crea un repository con un file di tre righe, cambia la stessa riga in due branch e risolvi il conflitto da terminale. Poi ripeti cambiando righe lontane. *Suggerimento: nel secondo caso Git non chiede niente.*
3. **Bisect automatico.** Rifai la ricerca del passo 5 con il comando vero, `git bisect run python check.py`. *Suggerimento: `check.py` deve finire con `exit(1)` se il prezzo è sbagliato. Prima si indicano un commit buono e uno rotto con `git bisect good` e `git bisect bad`.*
4. **Una proprietà tua.** Prendi una funzione che hai scritto e trova una regola che vale per qualunque ingresso. *Suggerimento: andata e ritorno, l'ordine che non conta, un risultato che non può essere negativo.*

**Hai finito quando** un tuo progetto sta su GitHub con almeno dieci commit piccoli e leggibili, ha un lock, i test passano su un altro computer partendo da un clone, e hai corretto un bug scrivendo prima il test.

## Mettiti alla prova

**1. Che cosa contiene un commit?**

- **A.** Solo le righe cambiate
- **B.** Una fotografia di tutti i file, più il collegamento al commit prima
- **C.** Una copia della cartella compressa in un file zip

<details>
<summary>Risposta</summary>

**B.** Le righe cambiate che vedi con git diff vengono calcolate confrontando due fotografie. I file rimasti uguali non si copiano di nuovo.

</details>

**2. Git segnala un conflitto. Che cosa è successo?**

- **A.** Due branch hanno cambiato le stesse righe in modo diverso
- **B.** Il file è rovinato
- **C.** Qualcuno ha cancellato la storia

<details>
<summary>Risposta</summary>

**A.** Git non sa quale delle due versioni è giusta. Lo decide una persona, che conosce il significato del codice.

</details>

**3. Hai 1.000 commit e uno solo ha introdotto un bug. Quanti controlli servono, al massimo, con la ricerca per dimezzamento?**

- **A.** Circa 500
- **B.** Circa 100
- **C.** Circa 10

<details>
<summary>Risposta</summary>

**C.** Ogni controllo scarta metà dei commit rimasti, e 2 moltiplicato per sé stesso 10 volte fa 1.024.

</details>

**4. Un cliente segnala un errore. Qual è la prima cosa da scrivere?**

- **A.** La correzione
- **B.** Un test che fallisce per colpa di quell'errore
- **C.** Un messaggio di scuse nel codice

<details>
<summary>Risposta</summary>

**B.** Il test rosso dimostra che hai capito il problema. Quando diventa verde sai di averlo risolto, e se l'errore torna te ne accorgi.

</details>

**5. Nel file delle dipendenze c'è scritto soltanto numpy, senza versione. Che cosa rischi?**

- **A.** Niente, si installa sempre la stessa
- **B.** Che fra un anno lo stesso comando installi una versione diversa
- **C.** Che numpy non si installi

<details>
<summary>Risposta</summary>

**B.** Senza versione si installa la più recente del momento. Il file di lock scrive i numeri esatti, così ottieni lo stesso ambiente anche fra un anno.

</details>

## Per approfondire

- [Pro Git: the free book](https://git-scm.com/book/en/v2)
- [pytest: get started](https://docs.pytest.org/en/stable/getting-started.html)
- [uv: working on projects](https://docs.astral.sh/uv/guides/projects/)

---

[← 5. La geometria della fotocamera: dai pixel ai metri](../05-camera-geometry/README.it.md) &nbsp;·&nbsp; [7. Funzioni, esponenziali e logaritmi →](../../02-neural-networks-from-scratch/07-functions-exp-log/README.it.md)
