[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Profiling: dove finiscono tempo e memoria, su CPU e GPU

Prima di ottimizzare si misura. Costruisci un profiler, scopri perché la stessa somma può essere dieci volte più lenta, che cosa frena davvero una GPU e come si misura senza farsi ingannare.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/55-profiling-performance/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/profiling-performance)

## A cosa serve

Un report che di solito impiega mezzo secondo comincia a rallentare. Tre persone propongono tre soluzioni: riscrivere il modello in C++, comprare una GPU, passare a un cloud più grande. Costano rispettivamente un mese, duemila euro e una bolletta per sempre.

Qualcuno invece passa cinque minuti a **misurare**. Scopre che l'80% del tempo se ne va in una riga che cerca un nome dentro una lista. La cambia, e il report diventa cinque volte più veloce. Costo: una parola.

Tutti abbiamo un'intuizione su che cosa sia lento, e di solito è sbagliata. Il **profiling** è il metodo per saperlo: si guarda il programma mentre gira e si annota dove passa il tempo, o quanta memoria usa.

Con le GPU conta ancora di più, perché sono care e perché ingannano. Una scheda può sembrare occupata e fare pochissimo, e l'orologio può dirti zero mentre sta ancora lavorando. In questa lezione costruisci gli strumenti in piccolo, così poi sai leggere quelli veri.

## Come funziona

### Quanto puoi guadagnare, al massimo?

Se una parte occupa la quota $p$ del tempo e la fai sparire del tutto, resta il resto. Il guadagno massimo è

$$\text{volte più veloce} = \frac{1}{1 - p}$$

Si chiama **legge di Amdahl**. Con $p = 0{,}5$ il massimo è 2. Con $p = 0{,}1$ è 1,11, anche se lavori un mese.

![La legge di Amdahl](figures/amdahl.it.svg)

*I due punti sono le funzioni del programma che misureremo. Su quale conviene lavorare?*

Da qui il ciclo di chi ottimizza: **misura, cambia la parte più grossa, misura di nuovo**. Dopo ogni modifica la classifica è diversa.

### Due modi di spiare un programma

- Il profiler **a campionamento** guarda ogni pochi millisecondi quale funzione è in corso. È leggero e puoi usarlo anche su un servizio in produzione, ma le funzioni brevissime gli sfuggono.
- Il profiler **deterministico** annota ogni chiamata, con inizio e fine. È completo, però rallenta il programma, soprattutto se ha molte funzioni piccole.

### La memoria è una scala

Il processore calcola in frazioni di miliardesimo di secondo. I numeri, però, stanno lontano.

![La scala delle memorie](figures/ladder.it.svg)

*Ordini di grandezza, diversi da un computer all'altro. Un nanosecondo è un miliardesimo di secondo.*

Tra il processore e la **RAM** ci sono memorie piccole e veloci, le **cache**, che tengono a portata di mano i dati usati da poco. La RAM non consegna un numero alla volta: consegna blocchi di 64 byte, cioè 16 numeri da 4 byte. Se ti serve anche il vicino, ce l'hai già.

![Per righe e per colonne](figures/layout.it.svg)

*Una tabella è una fila di numeri, una riga dopo l'altra. Leggerla per colonne vuol dire saltare.*

### Che cosa frena una GPU

Una GPU fa due cose: sposta numeri dalla sua memoria ai suoi calcolatori, e calcola. Le fa insieme, quindi il tempo lo decide la più lenta:

$$t = \max\left(\frac{\text{calcoli}}{\text{calcoli al secondo}},\ \frac{\text{byte spostati}}{\text{byte al secondo}}\right)$$

Conta quindi il rapporto tra calcoli e byte: è l'**intensità** del lavoro.

![Il modello roofline](figures/roofline.it.svg)

*Si chiama roofline, linea del tetto. A sinistra comanda la memoria, a destra i calcoli.*

Sommare due tabelle richiede un calcolo ogni 12 byte: la scheda passa il tempo a spostare numeri. Moltiplicare due tabelle grandi riusa ogni numero migliaia di volte, e arriva al tetto. Un LLM che scrive una parola per una sola persona sta in mezzo, nella zona limitata dalla memoria.

### Che cos'è CUDA

**CUDA** è il sistema con cui si programmano le GPU NVIDIA. Un programma per GPU si chiama **kernel**: descrive che cosa fare per un solo elemento, e la scheda lo esegue per migliaia di elementi insieme, a gruppi di 32 che procedono allo stesso passo. Per questo le GPU amano lavori identici su molti dati e soffrono quando ogni elemento prende una strada diversa.

Di solito non scrivi kernel: PyTorch ne ha già migliaia. Ma sapere che esistono spiega molte cose, per esempio perché tante operazioni piccole sono più lente di una grande: ogni lancio ha un costo fisso.

## Scriviamo il codice

I tempi di questa lezione sono misurati davvero, quindi sul tuo computer saranno diversi. Contano i rapporti.

### Passo 1: costruire un profiler

`report` pulisce 12.000 ordini, calcola qualche numero per cliente e applica un modello finto. `sample` lancia un secondo filo di esecuzione che ogni 2 millisecondi guarda quale funzione è attiva, e le attribuisce il tempo passato dall'ultima occhiata.

```python
import sys
import threading
import time
from collections import Counter

import numpy as np

rng = np.random.default_rng(0)
CUSTOMERS = [f"c{i:05}" for i in range(6000)]
ORDERS = [(CUSTOMERS[i], float(p))
          for i, p in zip(rng.integers(0, 6000, 12_000), rng.gamma(2, 20, 12_000))]
BLOCKED = CUSTOMERS[::2]                                         # a list of 3,000 names

def clean(orders):
    return [(who, price) for who, price in orders if who not in BLOCKED]

def features(orders):
    table = {}
    for who, price in orders:
        table.setdefault(who, []).append(price)
    return np.array([(np.mean(v), np.max(v), len(v)) for v in table.values()])

def predict(x, rounds=600):
    w = np.ones((3, 3)) / 3
    for _ in range(rounds): x = np.tanh(x @ w)
    return x

def report(): return predict(features(clean(ORDERS)))

def sample(work, every=0.002, times=5):
    """Looks at the program every 2 thousandths of a second and notes which function is running"""
    seen, me, stop = Counter(), threading.get_ident(), threading.Event()
    ours = {"clean", "features", "predict"}
    def spy():
        last = time.perf_counter()
        while not stop.wait(every):
            f, now = sys._current_frames()[me], time.perf_counter()
            while f and f.f_code.co_name not in ours: f = f.f_back   # who called whom
            if f: seen[f.f_code.co_name] += now - last               # time since the last look
            last = now
    t = threading.Thread(target=spy); t.start()
    begin = time.perf_counter()
    for _ in range(times): work()
    took = (time.perf_counter() - begin) / times
    stop.set(); t.join()
    return took, {k: v / seen.total() for k, v in seen.most_common()}

report()                                                         # the first run is always slower
took, shares = sample(report)
print(f"{took:.2f} seconds", {k: f"{v:.0%}" for k, v in shares.items()})
```
```text
0.37 seconds {'clean': '79%', 'predict': '14%', 'features': '7%'}
```

Il modello, che tutti sospettavano, occupa poco più del 10%. Il vero responsabile è `clean`: per ogni ordine scorre una lista di 3.000 nomi per vedere se il cliente è bloccato. Fanno circa 18 milioni di confronti.

### Passo 2: cambiare una parola

Prima chiediamoci quanto si può guadagnare. Poi trasformiamo la lista in un `set`, che trova un nome senza scorrerli tutti.

```python
def at_most(share): return 1 / (1 - share)                       # if that part became free

for name, v in shares.items():
    print(f"{name:9} if it took no time at all: {at_most(v):4.1f} times faster")

BLOCKED = set(BLOCKED)                                           # the only change
faster, after = sample(report)
print(f"\n{faster:.2f} seconds, {took / faster:.1f} times faster",
      {k: f"{v:.0%}" for k, v in after.items()})
```
```text
clean     if it took no time at all:  4.7 times faster
predict   if it took no time at all:  1.2 times faster
features  if it took no time at all:  1.1 times faster

0.07 seconds, 5.0 times faster {'predict': '66%', 'features': '34%'}
```

Il guadagno è vicino al massimo previsto da Amdahl per `clean`, che ora è sparita dalla classifica. Se volessimo continuare, adesso toccherebbe a `predict`. Ma vale la pena? Il report dura circa un decimo di secondo: probabilmente ci si ferma qui. **Decidere quando smettere fa parte del mestiere.**

### Passo 3: gli stessi numeri, dieci volte più lenti

Una tabella di 36 milioni di numeri. Sommiamo una riga ogni quattro, poi una colonna ogni quattro: il numero di somme è identico. Poi misuriamo quanti numeri al secondo elabora il processore quando la tabella è piccola e quando è grande.

```python
def best(f, tries=7):
    """The fastest of some attempts: the others were disturbed by something else"""
    out = []
    for _ in range(tries):
        t = time.perf_counter(); f(); out.append(time.perf_counter() - t)
    return min(out)

a = rng.random((6000, 6000), dtype=np.float32)                   # 36 million numbers, 144 MB
def rows():
    for i in range(0, 6000, 4): a[i].sum()                       # neighbours in memory
def columns():
    for i in range(0, 6000, 4): a[:, i].sum()                    # one every 24 thousand bytes
r, c = best(rows, 3), best(columns, 3)
print(f"same sums, by columns: {c / r:.0f} times slower")

def rate(kb, total=2**24):
    """Billions of numbers per second when the table takes kb kilobytes"""
    x = np.ones(kb * 256, np.float32); y = np.empty_like(x)
    n = max(1, total // len(x))
    def work():
        for _ in range(n): np.add(x, 1, out=y)
    return n * len(x) / best(work, 5) / 1e9

speed = {kb: rate(kb) for kb in (64, 256, 1024, 4096, 16384, 65536)}
for kb, v in speed.items():
    print(f"table of {kb:6} KB: {v:4.1f} billion sums per second")
```
```text
same sums, by columns: 9 times slower
table of     64 KB:  5.6 billion sums per second
table of    256 KB:  8.2 billion sums per second
table of   1024 KB:  5.8 billion sums per second
table of   4096 KB:  5.3 billion sums per second
table of  16384 KB:  1.9 billion sums per second
table of  65536 KB:  2.0 billion sums per second
```

Per colonne ci vuole circa dieci volte tanto, soltanto per l'ordine in cui si legge. E nella seconda parte si vede la scala: finché la tabella sta nelle cache il processore corre, quando deve andare in RAM rallenta di tre o quattro volte.

La regola pratica: tieni vicini i dati che usi insieme, e lavora a pezzi abbastanza piccoli da stare in cache.

### Passo 4: la memoria di picco

Prepariamo 400 piccole foto per una rete: dividere per 255, togliere la media, dividere per la deviazione. Tre versioni dello stesso calcolo. `peak` misura la memoria massima usata nello stesso momento.

```python
import tracemalloc

def peak(f):
    """The most memory in use at the same time, in MB"""
    tracemalloc.start(); f(); top = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return top / 1e6

photos = rng.integers(0, 256, (400, 128, 128, 3), np.uint8)      # 400 small photos, 20 MB
def everything(): return ((photos / 255.0 - 0.5) / 0.25).mean()
def light():
    x = photos.astype(np.float32); x /= 255; x -= 0.5; x /= 0.25
    return x.mean()
def in_pieces():
    means = []
    for i in range(0, 400, 40):
        means.append(((photos[i:i + 40].astype(np.float32) / 255 - 0.5) / 0.25).mean())
    return np.mean(means)

for f in (everything, light, in_pieces):
    print(f"{f.__name__:10} {peak(f):4.0f} MB   result {f():.4f}")
```
```text
everything  315 MB   result -0.0003
light        79 MB   result -0.0003
in_pieces    16 MB   result -0.0003
```

Le foto occupano 20 MB. La prima versione arriva a 315, per due motivi: `/ 255.0` crea numeri da 8 byte al posto di 1, e ogni operazione costruisce una tabella nuova mentre la vecchia è ancora in memoria. La seconda usa numeri da 4 byte e modifica sempre la stessa tabella. La terza lavora 40 foto alla volta. Il risultato non cambia.

Su una GPU è la stessa storia, con in più il messaggio `out of memory`: conta il **picco**, non la media.

### Passo 5: calcolo o memoria?

Niente GPU: usiamo la formula. Prendiamo una scheda plausibile, che fa 60.000 miliardi di calcoli al secondo e sposta 2.000 miliardi di byte.

```python
GPU = {"calculations": 60e12, "bytes": 2.0e12}                   # per second: a plausible card

def limit(calculations, moved):
    """Seconds needed, and what is holding us back"""
    think, carry = calculations / GPU["calculations"], moved / GPU["bytes"]
    slow, fast = max(think, carry), min(think, carry)
    return slow, "calculations" if think > carry else "memory", fast / slow

n = 4096
cases = {"adding two tables": (n * n, 3 * 4 * n * n),
         "table times table": (2 * n**3, 3 * 4 * n * n)}
weights = 8e9                                                    # a model with 8 billion weights
for people in (1, 8, 64):                                       # 2 bytes per weight, read once
    cases[f"a word for {people} people"] = (2 * weights * people, 2 * weights)
for name, (k, b) in cases.items():
    s, why, other = limit(k, b)
    print(f"{name:22} {s * 1000:6.2f} ms, limit: {why}, the other part works {other:.0%}")
```
```text
adding two tables        0.10 ms, limit: memory, the other part works 0%
table times table        2.29 ms, limit: calculations, the other part works 4%
a word for 1 people      8.00 ms, limit: memory, the other part works 3%
a word for 8 people      8.00 ms, limit: memory, the other part works 27%
a word for 64 people    17.07 ms, limit: calculations, the other part works 47%
```

Le ultime tre righe spiegano come si servono gli LLM. Per scrivere una parola bisogna leggere tutti gli 8 miliardi di pesi: 16 GB, 8 millisecondi. Se la parola è per una persona sola, i calcolatori lavorano il 3% del tempo. Se le persone sono 8, la lettura è la stessa e **il tempo non cambia**: sono sette risposte gratis. A 64 comandano i calcoli, e il tempo comincia a salire.

Spiega anche perché la quantizzazione accelera: con pesi da 1 byte invece di 2 c'è metà della roba da leggere. Il conto è semplificato, perché ignora la memoria della conversazione, ma l'ordine di grandezza è giusto.

### Passo 6: l'orologio che mente

Quando Python chiede qualcosa alla GPU, mette l'ordine in coda e va avanti subito. `Card` imita questo comportamento: accetta il lavoro all'istante e lo svolge dopo.

```python
from concurrent.futures import ThreadPoolExecutor

class Card:
    """A pretend GPU: it accepts the work at once and does it later, one job after the other"""
    def __init__(self): self.line, self.jobs = ThreadPoolExecutor(1), []
    def run(self, seconds): self.jobs.append(self.line.submit(time.sleep, seconds))
    def synchronize(self): [j.result() for j in self.jobs]

card = Card()
def timed(name, *actions):
    t = time.perf_counter()
    for act in actions: act()
    print(f"{name:32} {time.perf_counter() - t:.2f} s")

model = lambda: card.run(0.2)
timed("the model, without waiting:", model)
timed("saving the result, it seems:", card.synchronize)
timed("the model, waiting for the card:", model, card.synchronize)
```
```text
the model, without waiting:      0.00 s
saving the result, it seems:     0.20 s
the model, waiting for the card: 0.20 s
```

![Che cosa misura davvero l'orologio](figures/queue.it.svg)

*L'attesa ricade sulla prima riga che ha bisogno del risultato.*

Senza aspettare, il modello sembra gratis e il salvataggio lentissimo. Se ti fidi, passi una settimana a ottimizzare il salvataggio. La riga giusta è la terza: prima di fermare l'orologio si chiama `synchronize`.

### Passo 7: la scheda che aspetta i dati

Ogni passo di training ha bisogno di un batch di immagini, che la CPU legge e prepara in 0,3 secondi. La GPU poi impiega 0,1 secondi. Proviamo con più processi che preparano in anticipo.

```python
def training(steps, load, compute, helpers=0, buffer=4):
    """Seconds for the whole training. Helpers prepare the next batches while the card works"""
    card, ready, free = 0.0, [], [0.0] * max(helpers, 1)         # times at which things are done
    for i in range(steps):
        if helpers:
            w = int(np.argmin(free))
            begin = max(free[w], ready[i - buffer] if i >= buffer else 0)
            free[w] = begin + load
            ready.append(free[w]); start = max(card, free[w])
        else: start = card + load
        card = start + compute
    return card, steps * compute / card

for helpers in (0, 1, 2, 4, 8):
    total, used = training(500, 0.30, 0.10, helpers, buffer=2 * max(helpers, 1))
    print(f"{helpers} helpers: {total:4.0f} s, card busy {used:4.0%}")
```
```text
0 helpers:  200 s, card busy  25%
1 helpers:  150 s, card busy  33%
2 helpers:   75 s, card busy  66%
4 helpers:   50 s, card busy  99%
8 helpers:   50 s, card busy  99%
```

![Quanto lavora la GPU](figures/loader.it.svg)

*Da 4 processi in poi il limite non sono più i dati.*

Senza aiuto la scheda lavora un quarto del tempo, e stai pagando il resto per niente. Bastano 3 processi in teoria, 4 per stare tranquilli: da lì in poi aggiungerne non serve, perché ora comanda la GPU. Quattro volte più veloce, senza toccare il modello.

Per eseguirlo: `python learn.py run 55`.

## In produzione

### Gli strumenti veri

| Domanda | Strumento |
|---|---|
| Quale funzione Python è lenta? | `py-spy top --pid 1234`, anche su un processo già avviato |
| Che cosa chiama che cosa, e quante volte? | `python -m cProfile -s cumtime app.py` |
| Chi consuma memoria? | `tracemalloc`, oppure `memray` |
| Che cosa fa la GPU, operazione per operazione? | `torch.profiler` |
| E ancora più in basso? | NVIDIA Nsight Systems |
| La GPU è occupata? | `nvidia-smi dmon`, da leggere con prudenza |

Un **flame graph** disegna i campioni di un profiler: ogni rettangolo è una funzione, quelle sopra sono chiamate da quelle sotto, e la larghezza è il tempo. Si cercano i rettangoli larghi. Con py-spy si ottiene così: `py-spy record -o profile.svg --pid 1234`.

### Un profilo con PyTorch

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=2, active=3),       # skip the first steps: they are unusual
             on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
             profile_memory=True) as prof:
    for step in range(6):
        with record_function("load the batch"):
            x, y = next(batches)
        with record_function("forward and backward"):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
        opt.step(); opt.zero_grad()
        prof.step()                                               # tells the profiler that a step is over

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
```

Il file `trace.json` si apre su `ui.perfetto.dev` e mostra una linea del tempo, una riga per la CPU e una per la GPU. **Gli spazi vuoti nella riga della GPU sono il tuo lavoro da fare.**

### Come leggere la linea del tempo

| Che cosa vedi | Causa probabile | Che cosa provare |
|---|---|---|
| Un vuoto a ogni inizio di passo | I dati arrivano tardi | `num_workers`, `pin_memory=True`, immagini già ridimensionate |
| Tanti blocchi minuscoli e distanziati | Troppi lanci piccoli | `torch.compile`, batch più grandi, meno cicli Python |
| Pause regolari a metà passo | `.item()`, `print(loss)` o `.cpu()` che costringono ad aspettare | Leggere la loss ogni 100 passi |
| Blocchi pieni, ma lenti | Limite di memoria o di calcolo | Precisione `bfloat16`, attention ottimizzata, quantizzazione |

### `nvidia-smi` dice 100%

Quel numero indica la percentuale di tempo in cui **almeno un** kernel era in esecuzione. Anche un lavoro minuscolo la porta al 100%. Guarda piuttosto la potenza assorbita: una scheda da 700 watt che ne usa 250 sta aspettando qualcosa.

### Quando scrivere C++ o CUDA

In quest'ordine, e fermati appena basta:

1. un algoritmo migliore, come nel passo 2;
2. operazioni NumPy o PyTorch al posto dei cicli;
3. `torch.compile` o Numba, che compilano il tuo codice Python;
4. una libreria che fa già quella cosa;
5. solo alla fine, un pezzo scritto a mano in C++ o CUDA, che qualcuno dovrà mantenere.

### Misurare bene

- **Scalda prima di misurare.** Le prime esecuzioni caricano librerie, riempiono le cache e compilano.
- **Ripeti e prendi il minimo o la mediana**, non la media: un antivirus che si sveglia la rovina.
- **Cambia una cosa sola per volta**, e scrivi com'era prima.
- **Usa dati veri.** Un testo di 20 parole non dice nulla su uno di 20.000.
- **Tieni un test di velocità** nella CI, con una soglia larga. Altrimenti fra sei mesi qualcuno rimette la lista.

## Errori tipici

- **Ottimizzare per intuito.** È il modo più comune di rendere illeggibile un codice che non era lento.
- **Misurare un pezzo e dimenticare il percorso.** Il modello risponde in 20 millisecondi, la pagina in 3 secondi: gli altri 2,98 erano da un'altra parte.
- **Lasciare `print(loss)` a ogni passo.** Costringe la CPU ad aspettare la GPU ogni volta. Sembra innocuo e può costare un quarto della velocità.
- **Alzare `num_workers` a caso.** Ogni processo occupa memoria. Oltre il numero di core il training rallenta, e a volte il computer si blocca.
- **Svuotare la cache della GPU a ogni passo.** `torch.cuda.empty_cache()` non libera la memoria che stai usando, e costringe a richiederla di nuovo. Se manca memoria, cerca chi la tiene.
- **Confrontare tempi presi su macchine diverse.** Anche due macchine uguali nel cloud possono dare numeri diversi. Misura prima e dopo sulla stessa, nella stessa ora.
- **Guadagnare il 5% e perdere la chiarezza.** Il codice si legge molte più volte di quante si ottimizza.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Profiling | Misurare dove un programma spende tempo e memoria |
| Profiler a campionamento | Guarda ogni tanto che cosa è in esecuzione |
| Legge di Amdahl | Il guadagno massimo dipende da quanto pesa la parte che migliori |
| Cache | Una memoria piccola e veloce, vicina al processore |
| Picco di memoria | Il massimo usato nello stesso momento |
| CUDA | Il sistema per programmare le GPU NVIDIA |
| Kernel | Un programma eseguito dalla GPU su migliaia di elementi insieme |
| Banda di memoria | Quanti byte al secondo si possono spostare |
| Roofline | Il grafico che dice se il limite è la memoria o il calcolo |
| Asincrono | L'ordine parte subito, il lavoro finisce dopo |
| Flame graph | Un disegno dei campioni: più è largo, più tempo occupa |

## Esercizio: Leggere un profilo e trovare il limite

Scrivi gli strumenti per capire dove se ne va il tempo, su CPU e su GPU.

- **`speedup`** applica la legge di Amdahl: una parte che pesa `share` diventa `factor` volte più veloce. *Suggerimento: con `factor` infinito resta solo il resto del programma.*
- **`self_time`** legge un elenco di campioni. Ogni campione è la pila delle funzioni attive, dalla più esterna alla più interna. Il tempo proprio va solo all'ultima. *Suggerimento: è il numero che dice dove intervenire.*
- **`total_time`** assegna invece il campione a tutte le funzioni della pila. *Suggerimento: se una funzione richiama sé stessa, compare due volte ma va contata una volta sola.*
- **`bottleneck`** dice se un lavoro su GPU è frenato dalla memoria o dai calcoli, e quanto dura.
- **`free_batch`** trova quante persone puoi servire insieme senza che il tempo aumenti. *Suggerimento: i byte non cambiano con le persone, i calcoli sì.*
- **`gpu_busy`** misura quanta parte del tempo la scheda ha lavorato, dato un elenco di intervalli che possono sovrapporsi. *Suggerimento: ordinali per inizio e uniscili.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 55
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **La seconda parte più lenta.** Dopo il passo 2, migliora `features` senza cambiarne il risultato. *Suggerimento: ordina gli ordini per cliente e usa `np.add.reduceat` e `np.maximum.reduceat`. Quanto prevede Amdahl? Quanto ottieni?*
2. **Pesi più leggeri.** Nel passo 5 porta i pesi a 1 byte e poi a mezzo byte. Quante parole al secondo per una persona? Da quante persone in poi comandano i calcoli? *Suggerimento: cambia solo i byte spostati.*
3. **Il picco nel tuo codice.** Misura con `peak` una funzione che hai scritto e dimezzane la memoria. *Suggerimento: cerca le tabelle in `float64` e quelle che restano in vita senza motivo.*
4. **Un training vero.** Su Colab, con una GPU gratuita, profila dieci passi di una piccola rete e apri `trace.json`. *Suggerimento: metti apposta un `time.sleep(0.05)` nel caricamento dei dati e guarda dove compare il vuoto.*

**Hai finito quando** hai reso almeno due volte più veloce un programma vero, puoi mostrare il profilo prima e dopo, sai dire che cosa lo limita adesso, e hai deciso, con un numero, che non vale la pena andare oltre.

## Mettiti alla prova

**1. Una funzione occupa il 10% del tempo totale. La rendi mille volte più veloce. Di quanto migliora il programma?**

- **A.** Di mille volte
- **B.** Di circa l'11%
- **C.** Della metà

<details>
<summary>Risposta</summary>

**B.** Il restante 90% dura come prima: 1 diviso 0,9 fa 1,11. È la legge di Amdahl, e per questo si misura prima di scegliere.

</details>

**2. Sommi una tabella NumPy per righe e poi per colonne. I numeri sono gli stessi. Perché i tempi no?**

- **A.** Per righe i numeri sono vicini in memoria, e arrivano già a blocchi
- **B.** Le colonne sono di più
- **C.** NumPy ha un difetto

<details>
<summary>Risposta</summary>

**A.** La memoria consegna blocchi di 64 byte. Per righe li usi tutti, per colonne ne usi un numero solo e butti il resto.

</details>

**3. Misuri il modello su GPU con time.time() e ottieni quasi zero. Che cosa è successo?**

- **A.** La GPU è velocissima
- **B.** Hai misurato il tempo per dare l'ordine, non quello per eseguirlo
- **C.** L'orologio è impreciso

<details>
<summary>Risposta</summary>

**B.** Python mette il lavoro in coda e prosegue. Prima di leggere l'orologio bisogna aspettare la scheda, con torch.cuda.synchronize().

</details>

**4. Un LLM risponde a una sola persona alla volta e la GPU fa pochissimi calcoli. Che cosa la frena?**

- **A.** La temperatura
- **B.** Il numero di calcoli
- **C.** La lettura dei pesi dalla memoria

<details>
<summary>Risposta</summary>

**C.** Per ogni parola si rileggono tutti i pesi. Servire più persone insieme sfrutta la stessa lettura, ed è il motivo del batching.

</details>

**5. Durante il training la GPU è occupata al 25%. Qual è il primo sospetto?**

- **A.** I dati arrivano troppo lentamente
- **B.** La rete è troppo profonda
- **C.** Il learning rate è basso

<details>
<summary>Risposta</summary>

**A.** Se preparare un batch richiede tre volte il tempo del calcolo, la scheda aspetta. Più processi in parallelo risolvono.

</details>

## Per approfondire

- [PyTorch: performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Making deep learning go brrrr from first principles](https://horace.io/brrr_intro.html)
- [py-spy: sampling profiler for Python](https://github.com/benfred/py-spy)

---

[← 54. Leggere un paper e rifarne l'esperimento](../54-reading-papers/README.it.md) &nbsp;·&nbsp; [56. Affidabilità: promesse misurabili, carico e incidenti →](../56-reliability-slo/README.it.md)
