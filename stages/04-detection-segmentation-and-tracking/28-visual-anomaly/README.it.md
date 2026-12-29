[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Trovare difetti con poche foto difettose

In fabbrica hai migliaia di pezzi buoni e quasi nessun difetto da mostrare alla rete. Costruisci un controllo qualità che impara solo dai pezzi buoni e indica dove guardare.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/28-visual-anomaly/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-anomaly)

## A cosa serve

Una fabbrica di biscotti vuole fermare quelli rotti o bruciati prima che finiscano in scatola. Ne produce centomila al giorno. La prima richiesta sembra facile: "Addestra una rete che riconosca i difetti". Poi chiedi le foto dei difetti, e te ne danno undici.

È la situazione normale nell'industria. Le linee funzionano bene, quindi i difetti sono rari. E sono tutti diversi: domani una vite caduta nell'impasto farà un segno che nessuno ha mai visto.

![Un biscotto buono e quattro difettosi](figures/gallery.it.svg)

*Di biscotti buoni ne hai quanti ne vuoi. Degli altri quasi nessuno.*

La soluzione è cambiare domanda. Non "quale difetto è?", ma **"somiglia a un pezzo buono?"**. Si chiama **anomaly detection**. In questa lezione costruisci un sistema che impara da 200 biscotti buoni e da **nessun** difetto. Alla fine ne ferma il 96% tra quelli difettosi e indica il punto da guardare.

## Come funziona

### Il primo tentativo: il biscotto medio

Fai la media di 200 foto buone e guarda quanto si discosta ogni nuova foto. Sembra ragionevole, ma non funziona.

![La media cancella ciò che cambia da un pezzo all'altro](figures/average.it.svg)

*Questo biscotto è buono. Eppure la differenza è rossa dappertutto.*

I fori non sono mai nello stesso punto, quindi nella media diventano un anello grigio. Ogni biscotto è diverso dalla media, anche quelli perfetti. Confrontare pixel con pixel va bene solo se i pezzi sono identici e fermi nella stessa posizione, come certi circuiti stampati.

### L'idea giusta: descrivere, poi cercare un simile

Servono due cambiamenti.

**Primo: non pixel, ma descrizioni.** Una rete convoluzionale trasforma ogni zona della foto in una lista di numeri che ne riassume l'aspetto: bordi, macchie, trama. Sono le **feature** che conosci dalle lezioni precedenti. Due zone con lo stesso aspetto hanno numeri simili anche se si trovano in posti diversi.

**Secondo: non una media, ma una memoria.** Conserva le descrizioni di tutte le zone buone. Per una zona nuova cerca quella più simile. Se ne trovi una vicina, è normale. Se la più vicina è lontana, non hai mai visto niente del genere.

![Ogni zona cerca la sua simile tra quelle buone](figures/memory.it.svg)

*La zona verde ha tante simili. Quella rossa, sulla crepa, è sola.*

In formule, il punteggio di una zona $h$ è la distanza dalla più vicina nella memoria $M$:

$$s(h) = \min_{m \in M} \lVert h - m \rVert$$

Il punteggio della foto è quello della sua zona peggiore, cioè il massimo. Una crepa occupa l'1% del biscotto: se facessi la media delle zone sparirebbe.

Questo metodo si chiama **PatchCore**. È del 2021, non richiede training sui tuoi pezzi, ed è ancora uno dei primi da provare.

### Una rete che non ha mai visto biscotti

Da dove arriva la rete che descrive le zone? Da un altro lavoro. Di solito si usa un modello addestrato su milioni di foto qualsiasi, perché bordi e trame servono dappertutto. È lo stesso motivo per cui funziona il transfer learning. Qui, per poter eseguire tutto in un minuto, ne addestriamo una minuscola a riconoscere disegni geometrici.

### Misurare senza scegliere una soglia

Per confrontare i metodi usiamo l'**AUROC**. Prendi a caso un pezzo difettoso e uno buono: con quale probabilità il difettoso ha il punteggio più alto? 1 è perfetto, 0,5 è tirare una moneta.

## Scriviamo il codice

### Passo 1: la linea dei biscotti

Biscotti rotondi con 8 fori, spostati e girati a caso, con una grana sempre diversa. Quattro difetti. Per imparare usiamo **solo i 200 buoni**; i difetti compaiono soltanto nell'esame.

```python
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)
S = 64
yy, xx = np.mgrid[:S, :S]

def biscuit(defect=None):
    """A round biscuit with 8 holes, never in the same place. Returns photo and defect mask"""
    cx, cy, turn = 32 + rng.normal(0, 1.5), 32 + rng.normal(0, 1.5), rng.uniform(0, 2 * np.pi)
    far = np.hypot(xx - cx, yy - cy)
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 1.5)
    img = 0.15 + 0.55 * (far < 25) + 0.2 * grain
    mask = np.zeros((S, S), bool)
    around = turn + np.arange(8) * np.pi / 4
    holes = list(zip(cx + 14 * np.cos(around), cy + 14 * np.sin(around)))
    if defect == "missing hole": holes = holes[1:]
    for hx, hy in holes: img[np.hypot(xx - hx, yy - hy) < 2.2] = 0.3
    a = rng.uniform(0, 2 * np.pi); px, py = cx + 12 * np.cos(a), cy + 12 * np.sin(a)
    if defect == "crack":
        b = rng.uniform(0, np.pi)
        along = (xx - px) * np.cos(b) + (yy - py) * np.sin(b)
        across = (yy - py) * np.cos(b) - (xx - px) * np.sin(b)
        mask = (abs(across) < 0.8) & (abs(along) < 9)
        img[mask] = 0.35
    if defect == "burn":
        mask = np.hypot(xx - px, yy - py) < 5; img[mask] -= 0.2
    if defect == "bite":
        px, py = cx + 25 * np.cos(a), cy + 25 * np.sin(a)
        mask = (np.hypot(xx - px, yy - py) < 7) & (far < 25); img[mask] = 0.15
    return (img + rng.normal(0, 0.02, (S, S))).astype(np.float32), mask

DEFECTS = ["crack", "burn", "bite", "missing hole"]
good = np.stack([biscuit()[0] for _ in range(200)])
test = [(k, *biscuit(k)) for k in [None] * 100 + DEFECTS * 25]
kinds = np.array([k or "good" for k, _, _ in test]); photos = np.stack([p for _, p, _ in test])
print(f"{len(good)} good biscuits to learn from, {len(test)} to examine")
```
```text
200 good biscuits to learn from, 200 to examine
```

### Passo 2: la media, per avere un termine di paragone

Proviamo la differenza dal biscotto medio, prima sommando tutti i pixel, poi guardando solo il peggiore.

```python
def report(name, score):
    parts = []
    for k in DEFECTS:
        use = (kinds == "good") | (kinds == k)
        parts.append(f"{k} {roc_auc_score(kinds[use] != 'good', score[use]):.2f}")
    print(f"{name:<18}", " | ".join(parts))

average = good.mean(0)
report("average biscuit", abs(photos - average).mean((1, 2)))
report("same, worst pixel", abs(photos - average).max((1, 2)))
```
```text
average biscuit    crack 0.63 | burn 0.55 | bite 0.66 | missing hole 0.48
same, worst pixel  crack 0.60 | burn 0.64 | bite 0.75 | missing hole 0.51
```

Valori intorno a 0,6: poco meglio di una moneta. Tienili a mente, è il punto da battere.

### Passo 3: una rete presa da un altro lavoro

`Eye` impara a distinguere otto tipi di disegno: righe, cerchi, quadrati, macchie. Niente biscotti. Non ci interessano le sue risposte, ma quello che ha imparato a vedere per darle.

```python
class Eye(nn.Module):
    """A small network trained on another job: it will only lend us its features"""
    def __init__(self, classes=8, c=24):
        super().__init__()
        layer = lambda i, o, step: nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False),
                                                 nn.BatchNorm2d(o), nn.ReLU())
        self.a, self.b = nn.Sequential(layer(1, c, 1), layer(c, c, 2)), layer(c, 2 * c, 2)
        self.last = nn.Linear(2 * c, classes)
    def forward(self, x): return self.last(self.b(self.a(x)).mean((2, 3)))

def shapes(n):
    """Eight kinds of drawing that have nothing to do with biscuits"""
    kind, out = rng.integers(0, 8, n), []
    for k in kind:
        a, w, (px, py) = rng.uniform(0, np.pi), rng.uniform(5, 12), rng.uniform(20, 44, 2)
        along = xx * np.cos(a) + yy * np.sin(a)
        far = np.hypot(xx - px, yy - py)
        img = [np.sin(along * 6 / w) > 0, np.sin(along * 6 / w) > 0.9, far < w, abs(far - w) < 1.5,
               (abs(xx - px) < w) & (abs(yy - py) < w), along > along.mean(),
               (np.sin(xx * 6 / w) > 0.5) & (np.sin(yy * 6 / w) > 0.5),
               ndimage.gaussian_filter(rng.normal(0, 1, (S, S)), 2) > 0][k]
        img = 0.5 + rng.choice([-1, 1]) * rng.uniform(0.2, 0.5) * img
        out.append(img + rng.normal(0, 0.03, (S, S)))
    return torch.tensor(np.stack(out), dtype=torch.float32)[:, None], torch.tensor(kind)

eye, (Z, k) = Eye(), shapes(1600)
opt = torch.optim.AdamW(eye.parameters(), lr=3e-3)
for _ in range(8):
    for i in torch.randperm(len(Z)).split(32):
        loss = F.cross_entropy(eye(Z[i]), k[i]); opt.zero_grad(); loss.backward(); opt.step()
eye.eval()
Zt, kt = shapes(300)
own = (eye(Zt).argmax(1) == kt).float().mean()
print(f"on its own job the network is right {own:.0%} of the times")
```
```text
on its own job the network is right 92% of the times
```

### Passo 4: la memoria dei pezzi buoni

`patches` prende le feature di due livelli: `a` vede i dettagli fini, `b` un po' di contesto. Le affianca, e ogni foto diventa una griglia di 32 × 32 descrizioni da 72 numeri. Con 200 foto fanno 204.800 descrizioni.

```python
@torch.no_grad()
def patches(photos):
    """Each photo becomes 32 x 32 descriptions: fine details plus what is around them"""
    x = torch.tensor(photos)[:, None]
    a = eye.a(x); b = eye.b(a)
    h = torch.cat([a, F.interpolate(b, size=32, mode="bilinear")], 1)
    return F.avg_pool2d(h, 3, 1, 1).permute(0, 2, 3, 1)          # n, 32, 32, 72 numbers

memory = patches(good).reshape(-1, 72)
print("descriptions of good biscuits:", tuple(memory.shape))

def distances(photos, memory):
    """For each patch, how far the most similar good patch is"""
    h = patches(photos)
    d = [torch.cdist(q.reshape(-1, 72), memory).min(1).values for q in h]
    return torch.stack(d).reshape(-1, 32, 32).numpy()

some = memory[torch.randperm(len(memory))[:4000]]                # 2%: comparing with all is slow
heat = distances(photos, some)
report("nearest good patch", heat.max((1, 2)))
```
```text
descriptions of good biscuits: (204800, 72)
nearest good patch crack 0.97 | burn 0.99 | bite 0.93 | missing hole 0.36
```

La crepa passa da 0,63 a 0,97, la bruciatura da 0,55 a 0,99. E la rete non ha mai visto né biscotti né difetti.

Guarda però l'ultimo numero: **foro mancante 0,36**. Peggio di una moneta. Ci torniamo tra poco.

### Passo 5: una memoria piccola ma completa

Confrontare ogni zona con 200.000 descrizioni è lento, e quasi tutte si ripetono: metà sono "impasto normale". Ne teniamo poche, scelte bene. `coreset` prende ogni volta la descrizione più lontana da quelle già scelte, così copre anche i casi buoni ma rari, come il bordo.

```python
def coreset(memory, n):
    """Choose n descriptions that cover all the others: each time take the farthest one"""
    chosen = [0]; d = torch.cdist(memory, memory[:1])[:, 0]
    for _ in range(n - 1):
        chosen.append(d.argmax().item())
        d = torch.minimum(d, torch.cdist(memory, memory[chosen[-1:]])[:, 0])
    return memory[chosen]

pool = memory[torch.randperm(len(memory))[:40000]]
seen = kinds != "missing hole"                                   # the defects a patch can show
for n in (100, 1000):
    for name, m in (("at random", pool[:n]), ("well spread", coreset(pool, n))):
        s = distances(photos[seen], m).max((1, 2))
        print(f"{n:>4} descriptions {name:<11} AUROC {roc_auc_score(kinds[seen] != 'good', s):.2f}")
best = m
heat = distances(photos, best)
report("well spread, 1000", heat.max((1, 2)))
```
```text
 100 descriptions at random   AUROC 0.91
 100 descriptions well spread AUROC 0.97
1000 descriptions at random   AUROC 0.90
1000 descriptions well spread AUROC 0.99
well spread, 1000  crack 1.00 | burn 1.00 | bite 0.98 | missing hole 0.49
```

Con 100 descrizioni a caso si ottiene 0,91, con 100 ben distribuite 0,97. Mille ben distribuite, lo 0,5% del totale, danno 0,99.

![Il sistema indica dove guardare, tranne quando manca qualcosa](figures/heat.it.svg)

*Nessuno ha mai detto alla rete dove fossero i difetti.*

La mappa è metà del valore del sistema. Chi controlla non riceve solo "scarto", vede anche il punto, e può dire subito se è un errore.

### Passo 6: scegliere la soglia

L'AUROC serve a confrontare. In fabbrica serve un sì o un no. Scegliamo la soglia usando **solo pezzi buoni mai visti**: se accetto l'1% di falsi allarmi, prendo il valore superato dall'1% di loro.

```python
spare = np.stack([biscuit()[0] for _ in range(300)])             # good ones never seen before
normal = distances(spare, best).max((1, 2))
score = heat.max((1, 2))
for wanted in (0.05, 0.01):
    limit = np.quantile(normal, 1 - wanted)
    false = (score[kinds == "good"] > limit).mean()
    print(f"false alarms wanted {wanted:.0%}, obtained {false:.0%} |",
          ", ".join(f"{k} {(score[kinds == k] > limit).mean():.0%}" for k in DEFECTS))
```
```text
false alarms wanted 5%, obtained 4% | crack 96%, burn 100%, bite 96%, missing hole 0%
false alarms wanted 1%, obtained 1% | crack 88%, burn 100%, bite 84%, missing hole 0%
```

![La soglia si sceglie solo con i pezzi buoni](figures/threshold.it.svg)

*I difettosi a sinistra della linea sono quelli che scappano: quasi tutti con un foro in meno.*

I falsi allarmi ottenuti sono quelli chiesti, quindi il metodo regge. Bruciature trovate tutte, crepe l'88%. Fori mancanti: zero.

### Passo 7: quello che le zone non possono vedere

Perché il foro mancante sfugge? Prendi la zona dove dovrebbe esserci: è impasto normale, identico a quello tra due fori. **Ogni zona è buona, l'insieme è sbagliato.** Si chiama **anomalia logica**, e un sistema che guarda le zone una alla volta non può accorgersene, nemmeno con una rete mille volte più grande.

La soluzione è una regola: conta i fori, devono essere 8.

```python
def holes(photo):
    """The rule for what the patches do not see: count the dark spots inside the biscuit"""
    whole = ndimage.binary_fill_holes(ndimage.gaussian_filter(photo, 1) > 0.45)
    inside = ndimage.binary_erosion(whole, iterations=3)
    spots, _ = ndimage.label((ndimage.gaussian_filter(photo, 0.7) < 0.5) & inside)
    return int((np.bincount(spots.ravel())[1:] >= 6).sum())

n = np.array([holes(p) for p in photos])
for k in ("good", "missing hole"):
    counted = [int((n[kinds == k] == q).sum()) for q in (6, 7, 8)]
    print(f"{k:<13} photos with 6, 7, 8 holes:", counted)
limit = np.quantile(normal, 0.99)
stop = (score > limit) | (n != 8)
print("stopped:", ", ".join(f"{k} {stop[kinds == k].mean():.0%}" for k in ["good"] + DEFECTS))
```
```text
good          photos with 6, 7, 8 holes: [0, 0, 100]
missing hole  photos with 6, 7, 8 holes: [0, 25, 0]
stopped: good 1%, crack 100%, burn 100%, bite 84%, missing hole 100%
```

La regola trova tutti i fori mancanti, e per caso anche altre crepe, che tagliano o uniscono i fori. Insieme fermano 96 difettosi su 100 con l'1% di falsi allarmi. Venti righe di elaborazione classica hanno fatto ciò che alla rete era impossibile. Nel controllo qualità è la norma: **modello più regole**.

### Passo 8: quanti pezzi si fermano davvero

L'1% di falsi allarmi sembra poco. Ma in fabbrica i difetti sono 2 su 1.000. Rifacciamo il conto su 10.000 pezzi, come con Bayes nella lezione sulla probabilità.

```python
def stopped(bad_rate, found, false_alarms, pieces=10000):
    bad = pieces * bad_rate
    real, wrong = bad * found, (pieces - bad) * false_alarms
    return real, wrong, real / (real + wrong)

for false in (0.05, 0.01, 0.001):
    real, wrong, share = stopped(0.002, 0.95, false)
    print(f"false alarms {false:.1%}: stopped {real + wrong:.0f} of 10,000,",
          f"really defective {share:.0%}")
```
```text
false alarms 5.0%: stopped 518 of 10,000, really defective 4%
false alarms 1.0%: stopped 119 of 10,000, really defective 16%
false alarms 0.1%: stopped 29 of 10,000, really defective 66%
```

![Con difetti rari, quasi tutti i pezzi fermati sono buoni](figures/stopped.it.svg)

*Con il 5% di falsi allarmi, 96 pezzi fermati su 100 sono buoni.*

Non è per forza un disastro: se ricontrollare un pezzo richiede due secondi, 119 pezzi sono quattro minuti di lavoro. Ma va detto **prima** a chi userà il sistema, altrimenti dopo una settimana lo spegneranno.

Per eseguirlo: `python learn.py run 28`.

## In produzione

### Prima la luce, poi il modello

Nel controllo qualità il risultato si decide spesso prima della rete. Una crepa illuminata di fronte non si vede; con la luce radente, che arriva di lato, proietta un'ombra ed è evidente. Fissa la camera, copri la luce esterna, blocca esposizione e bilanciamento del bianco. Un giorno passato sulle luci vale più di un mese sul modello.

### Anomalib

**Anomalib** raccoglie decine di metodi con la stessa interfaccia. Con una cartella di foto buone, e qualche difetto per misurare:

```python
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

data = Folder(name="biscuits", root="photos", normal_dir="good", abnormal_dir="defects")
model = Patchcore()
engine = Engine()
engine.fit(datamodule=data, model=model)
engine.test(datamodule=data, model=model)
```

La libreria cambia in fretta: controlla sempre la guida della versione che installi.

### Quale metodo

| Metodo | Idea | Quando |
|---|---|---|
| PatchCore | Memoria di zone buone | Il primo da provare. Pochi pezzi, nessun training |
| PaDiM | Per ogni posizione, media e variabilità delle feature | Pezzi sempre nella stessa posizione |
| EfficientAD | Una rete piccola imita una grande solo sui pezzi buoni. Dove non ci riesce, c'è un'anomalia | Servono pochi millisecondi per foto |
| Autoencoder | Ricostruisce il pezzo e guarda la differenza | Facile da capire, spesso meno preciso |
| Vision-language model | "C'è qualcosa di strano in questa foto?" | Per esplorare o spiegare, raramente in linea |
| Classificatore o segmentazione | Impara i difetti uno per uno | Quando hai centinaia di esempi per tipo |

Se conosci bene un difetto e ne hai molte foto, **usa un modello supervisionato per quello** e tieni l'anomaly detection per gli imprevisti. Insieme funzionano meglio.

### Attento ai voti dei benchmark

Sul dataset **MVTec AD** molti metodi superano il 99% di AUROC. Non aspettarti lo stesso in fabbrica: lì foto e luci sono molto curate. Proprio per questo è uscito MVTec AD 2, con riflessi, pezzi trasparenti e luce che cambia. Entrambi vietano l'uso commerciale: vanno bene per studiare, non per il tuo prodotto.

### La memoria invecchia

Cambia il fornitore della farina, i biscotti diventano un po' più scuri, e il sistema ferma tutto. "Diverso dal solito" non vuol dire "difettoso". Servono tre abitudini:

- controllare ogni giorno il punteggio **medio dei pezzi buoni**. Se sale, è cambiato qualcosa prima ancora che partano gli allarmi;
- aggiungere alla memoria i falsi allarmi confermati da una persona, **mai in automatico**;
- far passare ogni mattina qualche pezzo difettoso conservato apposta, per verificare che venga ancora fermato.

### Un caso, dall'inizio alla fine

I biscotti dell'inizio. Il caso e i numeri sono inventati, l'ordine delle scelte è quello tipico.

1. **La domanda alla qualità:** che cosa costa di più, uno scarto inutile o un reclamo? Rispondono: "Fermatene pure 200 al giorno, ma niente bruciati in scatola".
2. **La luce:** due giorni di prove. Con quella radente le crepe diventano visibili.
3. **I dati:** 500 biscotti buoni, presi in cinque giorni diversi e da due forni, non tutti nello stesso minuto.
4. **La prova:** 80 difettosi fabbricati apposta, rompendoli e bruciandoli. Costano poco e permettono di misurare.
5. **Il modello:** PatchCore più la regola sui fori. Con lo 0,2% di falsi allarmi trova il 93% dei difetti.
6. **Due settimane in ombra:** il sistema decide, ma non ferma niente. Si scopre che le briciole sul nastro vengono segnalate: si ritaglia il biscotto prima di analizzarlo.
7. **In funzione:** i pezzi fermati finiscono in un cassetto, con la foto e il punto evidenziato. Ogni giudizio umano viene salvato.

## Errori tipici

- **Un difetto dentro la memoria.** Se tra le foto "buone" ce n'è una con una crepa, per il sistema le crepe sono normali. Riguardale tutte, e controlla quelle più lontane dalle altre.
- **Buoni presi tutti lo stesso giorno.** Il sistema impara la luce di martedì. Raccogli i pezzi in giorni, turni e macchine diverse.
- **Soglia scelta sulle foto della memoria.** Hanno distanza quasi zero: in produzione si fermerebbe tutto.
- **Foto rimpicciolite troppo.** Se una crepa è larga un pixel e dimezzi la foto, sparisce. Il difetto più piccolo deve occupare almeno alcuni pixel.
- **Media al posto del massimo.** Un difetto piccolo si perde nella media delle zone.
- **Anomalie logiche dimenticate.** Pezzo mancante, doppio, al posto sbagliato: le zone sono tutte normali. Elenca con chi produce gli errori "di insieme" e scrivi una regola per ognuno.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Anomaly detection | Accorgersi di ciò che non somiglia al normale |
| Feature | I numeri con cui una rete descrive una zona |
| Patch | Una piccola zona della foto |
| Memoria | Le descrizioni delle zone dei pezzi buoni |
| Coreset | Un piccolo gruppo di esempi che rappresenta tutti gli altri |
| PatchCore | Il metodo che confronta ogni zona con la memoria |
| AUROC | La probabilità che un difettoso abbia un punteggio più alto di un buono |
| Falso allarme | Un pezzo buono fermato per errore |
| Anomalia logica | Ogni zona è normale, l'insieme no |
| In ombra | Il sistema decide ma non agisce, per essere controllato |

## Esercizio: Un controllo qualità con una memoria piccola

Hai le descrizioni delle zone di tanti pezzi buoni. Costruisci il sistema che decide se fermare un pezzo nuovo.

- **`coreset`** sceglie `n` descrizioni che rappresentano tutte le altre. Parti dalla prima, poi prendi ogni volta la più lontana da quelle già scelte. *Suggerimento: conserva per ogni descrizione la distanza dalla scelta più vicina, e aggiornala a ogni giro con `np.minimum`.*
- **`anomaly_map`** dà a ogni zona la distanza dalla descrizione più vicina in memoria. *Suggerimento: sfrutta il broadcasting: `patches[:, None] - memory[None]`.*
- **`choose_threshold`** trova la soglia dai punteggi di pezzi **buoni**, in modo che a superarla sia al massimo la quota richiesta. *Suggerimento: ordina i punteggi. Con 200 pezzi e l'1%, possono superarla in 2.*
- **`stopped`** prevede la giornata: quanti pezzi si fermano, e che parte è davvero difettosa. *Suggerimento: conta separatamente buoni e difettosi.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 28
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** 5.000 pezzi, 0,5% difettosi, il sistema ne trova il 90% e ha il 2% di falsi allarmi. Quanti pezzi ferma, e quanti sono davvero difettosi? *Suggerimento: conta separatamente buoni e difettosi.*
2. **Memoria sporca.** Metti 5 biscotti con la crepa tra i 200 buoni. Come cambia l'AUROC delle crepe? *Suggerimento: rifai i passi 4 e 5.*
3. **Biscotti più scuri.** Togli 0,08 di luminosità ai biscotti buoni del test. Quanti falsi allarmi arrivano? Che cosa aggiungeresti alla memoria? *Suggerimento: è il caso della nuova farina.*
4. **Un'altra regola.** Aggiungi un controllo sul diametro e uno sulla rotondità del biscotto. Quali morsi in più trovi? *Suggerimento: area divisa per il quadrato del perimetro.*

**Hai finito quando** hai costruito un controllo su un oggetto vero (tappi, monete, foglie) con almeno 50 foto buone e 20 con difetti fatti da te, e riporti difetti trovati per tipo, falsi allarmi e le mappe di tre errori.

## Mettiti alla prova

**1. Perché non addestrare un normale classificatore "buono / difettoso"?**

- **A.** Perché i classificatori non funzionano sulle immagini
- **B.** Perché hai pochissimi difetti, e domani ne arriverà uno mai visto
- **C.** Perché è troppo lento

<details>
<summary>Risposta</summary>

**B.** Imparare com'è fatto un pezzo buono permette di accorgersi anche di difetti che nessuno aveva previsto.

</details>

**2. Un pezzo viene confrontato con una memoria di pezzi buoni. Che cosa vuol dire un punteggio alto?**

- **A.** Che almeno una zona non somiglia a niente di già visto
- **B.** Che il pezzo è quasi perfetto
- **C.** Che la foto è luminosa

<details>
<summary>Risposta</summary>

**A.** Il punteggio è la distanza dalla zona buona più simile. Attenzione: "mai visto" non vuol dire sempre "difettoso".

</details>

**3. Perché il sistema a zone non si accorge che manca un foro?**

- **A.** Perché la rete è troppo piccola
- **B.** Perché la soglia è troppo alta
- **C.** Perché ogni zona, presa da sola, è normale

<details>
<summary>Risposta</summary>

**C.** Un pezzo di biscotto senza foro esiste in tutti i biscotti buoni. È un errore di logica, e serve una regola che guardi l'insieme.

</details>

**4. 2 pezzi su 1.000 sono difettosi e il sistema ha l'1% di falsi allarmi. Tra i pezzi fermati, quanti sono davvero difettosi?**

- **A.** Circa il 16%
- **B.** Circa il 99%
- **C.** Circa la metà

<details>
<summary>Risposta</summary>

**A.** Su 10.000 pezzi ci sono 20 difettosi e circa 100 buoni fermati per errore.

</details>

**5. Su quali foto si sceglie la soglia?**

- **A.** Sulle foto usate per la memoria
- **B.** Su pezzi buoni mai visti prima
- **C.** Sul test, finché il risultato è bello

<details>
<summary>Risposta</summary>

**B.** Le foto della memoria hanno distanza quasi zero da se stesse: la soglia sarebbe troppo bassa e fermeresti tutto.

</details>

## Per approfondire

- [Anomalib: anomaly detection library](https://github.com/open-edge-platform/anomalib)
- [PatchCore: Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- [MVTec AD: the reference dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

[← 27. Tracking: seguire gli oggetti in un video](../27-tracking/README.it.md) &nbsp;·&nbsp; [29. Stimare la posa: dalle articolazioni agli angoli →](../../05-actions-3d-and-robots/29-pose-estimation/README.it.md)
