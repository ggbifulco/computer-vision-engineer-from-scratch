[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Tracking: seguire gli oggetti in un video

Un detector vede ogni frame come se fosse il primo. Costruisci un tracker che prevede dove sarà ogni persona, la riconosce dopo un'occlusione e conta davvero chi passa.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking)

## A cosa serve

Un negozio vuole sapere quante persone entrano. Hai un detector ottimo: su ogni frame trova tutti. In un'ora di video ha dato 180.000 box. Quante persone sono?

Non lo sai. Un detector vede ogni frame come se fosse il primo, senza memoria. La stessa persona, in piedi davanti a uno scaffale per dieci secondi, produce 250 box.

![Il detector vede due box, non le stesse due persone](figures/problem.it.svg)

*Quando si separano, chi è andato a destra e chi a sinistra?*

Il **tracking** dà a ogni oggetto un numero, che resta lo stesso per tutto il video. Con quel numero puoi contare chi passa, misurare velocità, accorgerti che un bagaglio è fermo da dieci minuti, disegnare i percorsi in un magazzino.

In questa lezione costruisci un tracker completo in un centinaio di righe. Lo provi in un corridoio dove due persone si incrociano dietro a un pilastro, con un detector che ne perde una ogni tanto e inventa box. Senza tracking fatto bene, 40 persone diventano 308. Con il tuo, 40.

## Come funziona

### Tre mosse

Quasi tutti i tracker usano i box di un detector e ripetono tre passaggi a ogni frame. Si chiama *tracking-by-detection*.

![Le tre mosse di un tracker](figures/cycle.it.svg)

*Una traccia è un oggetto seguito nel tempo, con il suo numero e la sua posizione stimata.*

### Prevedere: il filtro di Kalman

Vedi un'auto al chilometro 10, un secondo dopo al chilometro 10,02. Entra in una galleria. Dopo cinque secondi dove sarà? Lo dici senza vederla, perché hai capito la sua velocità.

Il **filtro di Kalman** fa questo ragionamento con i numeri. Per ogni oggetto tiene due cose, posizione e velocità, e per ognuna un **dubbio**, cioè quanto potrebbe sbagliarsi. La previsione è semplice:

$$\text{nuova posizione} = \text{posizione} + \text{velocità}$$

Poi arriva il box del detector, che trema di qualche pixel. A chi credere, alla previsione o al box? Il filtro fa una media pesata:

$$\text{stima} = \text{previsione} + K \times (\text{box} - \text{previsione})$$

$K$ è un numero tra 0 e 1, la **fiducia nel box**:

$$K = \frac{\text{dubbio della previsione}}{\text{dubbio della previsione} + \text{rumore del detector}}$$

Se la previsione è incerta, $K$ si avvicina a 1 e si segue il box. Se il detector è rumoroso, $K$ si avvicina a 0 e si segue il movimento.

Un conto a mano: la previsione è 40 con dubbio 4, il rumore del detector è 4, il box dice 44. Allora $K = 4 / 8 = 0{,}5$ e la stima è $40 + 0{,}5 \times 4 = 42$. Sono ugualmente affidabili, quindi si sta a metà strada.

![Senza box la stima va avanti, e il dubbio cresce](figures/kalman.it.svg)

*La fascia azzurra è il dubbio. Dietro il pilastro si allarga, con il primo box si restringe.*

Il dubbio che cresce è il pezzo più intelligente. Quando l'oggetto ricompare, il filtro sa di essere incerto e si affida subito al box.

### Abbinare: chi è chi?

Ora hai le posizioni previste delle tracce e i box del nuovo frame. Quale box appartiene a quale traccia? Si calcola la IoU tra ogni traccia e ogni box e si cerca l'abbinamento migliore.

Prendere il massimo una traccia alla volta non funziona:

![La traccia A si prende il box che serviva a B](figures/matching.it.svg)

*A sinistra A sceglie per prima e lascia a B un box che non c'entra niente.*

Serve la combinazione con il **totale** più alto. Con 10 tracce e 10 box le combinazioni sono più di 3 milioni, ma l'**algoritmo ungherese** trova la migliore senza provarle tutte. In Python è una riga: `linear_sum_assignment` di SciPy.

### Aggiornare: chi nasce e chi sparisce

- **Traccia abbinata:** si aggiorna con il box.
- **Box senza traccia:** forse è una persona nuova, forse un falso allarme. Nasce una traccia **in prova**, che diventa ufficiale solo dopo tre box.
- **Traccia senza box:** forse è dietro a un pilastro. La si tiene in vita, continuando a prevedere, per un certo numero di frame. È la **pazienza** del tracker.

## Scriviamo il codice

### Passo 1: il corridoio

Due persone si vengono incontro. Il detector ne perde una nel 15% dei frame, i suoi box tremano, a volte inventa, e per 8 frame la seconda persona è nascosta da un pilastro proprio mentre si incrociano.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

def video(seed, frames=80):
    """Two people cross in a corridor: for each frame the real boxes and what the detector sees"""
    rng = np.random.default_rng(seed)
    for f in range(frames):
        centre = np.array([[20 + 4 * f, 50 + 0.5 * f], [340 - 4 * f, 80]])
        real = np.c_[centre - 15, centre + 15].astype(float)
        seen = [b + rng.normal(0, 1.5, 4) for k, b in enumerate(real)      # boxes shake
                if rng.random() > 0.15 and not (k == 1 and 36 <= f < 44)]  # misses, a pillar
        if rng.random() < 0.2:                                             # false alarms
            c = rng.uniform(0, 350, 2); seen.append(np.r_[c, c + 30])
        yield real, np.array(seen).reshape(-1, 4)

for f, (real, seen) in enumerate(video(0)):
    if f in (10, 38, 60): print(f"frame {f}: {len(real)} people, {len(seen)} boxes")
```
```text
frame 10: 2 people, 1 boxes
frame 38: 2 people, 1 boxes
frame 60: 2 people, 3 boxes
```

### Passo 2: abbinare tutti insieme

I numeri del disegno di prima. SciPy cerca il **costo** più basso, quindi gli passiamo le sovrapposizioni con il segno meno.

```python
table = np.array([[0.60, 0.55],                                  # track A with boxes 1 and 2
                  [0.50, 0.05]])                                 # track B with boxes 1 and 2

free, greedy = {0, 1}, []
for track in range(2):                                           # each takes the best one left
    box = max(free, key=lambda b: table[track, b])
    free.remove(box); greedy.append((track, box))
best = np.transpose(linear_sum_assignment(-table)).tolist()
for name, pairs in (("one at a time", greedy), ("all together", best)):
    who = " ".join(f"{'AB'[t]}-{b + 1}" for t, b in pairs)
    print(f"{name:<14} {who} | total overlap {sum(table[t, b] for t, b in pairs):.2f}")
```
```text
one at a time  A-1 B-2 | total overlap 0.65
all together   A-2 B-1 | total overlap 1.05
```

### Passo 3: il filtro di Kalman

Lavoriamo su una coordinata sola. `P` è il dubbio: una tabella 2 × 2, perché l'errore sulla posizione e quello sulla velocità sono legati. All'inizio la velocità ha dubbio 100, cioè "non ne ho idea". `Q` aggiunge un po' di dubbio a ogni frame, perché le persone possono cambiare passo.

```python
class Kalman:
    """Where is it, how fast is it going, and how sure am I of both"""
    def __init__(self, z, noise=4.0, change=0.05):
        self.x = np.array([z, 0.0])                              # position and speed
        self.P = np.diag([noise, 100.0])                         # doubt: the speed is unknown
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])              # new position = position + speed
        self.Q, self.noise = change * np.eye(2), noise

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q             # doubt grows

    def update(self, z):
        trust = self.P[:, 0] / (self.P[0, 0] + self.noise)       # between 0 and 1 for position
        self.x = self.x + trust * (z - self.x[0])
        self.P = self.P - np.outer(trust, self.P[0])             # doubt shrinks
        return trust[0]

rng, k = np.random.default_rng(3), None
for f in range(14):
    truth, z = 10 + 4 * f, 10 + 4 * f + rng.normal(0, 2)
    if k is None: k = Kalman(z); continue
    k.predict()
    if f in (8, 9, 10, 11):                                      # hidden behind a pillar
        print(f"frame {f:>2}: real {truth}, guess {k.x[0]:.1f} +/- {k.P[0, 0] ** 0.5:.1f}")
        continue
    trust = k.update(z)
    if f in (1, 3, 7, 12):
        print(f"frame {f:>2}: real {truth}, seen {z:5.1f}, estimate {k.x[0]:5.1f}",
              f"speed {k.x[1]:.1f}, trust in the box {trust:.0%}")
```
```text
frame  1: real 14, seen   8.9, estimate   9.1 speed -4.8, trust in the box 96%
frame  3: real 22, seen  20.9, estimate  20.2 speed 3.0, trust in the box 70%
frame  7: real 38, seen  37.5, estimate  35.9 speed 3.7, trust in the box 45%
frame  8: real 42, guess 39.6 +/- 1.7
frame  9: real 46, guess 43.3 +/- 2.2
frame 10: real 50, guess 47.0 +/- 2.6
frame 11: real 54, guess 50.7 +/- 3.2
frame 12: real 58, seen  57.4, estimate  56.8 speed 4.1, trust in the box 78%
```

Leggi l'ultima colonna. All'inizio il filtro si fida del box al 96%, perché non sa niente. Dopo sette frame scende al 45%. Esce dal pilastro e risale al 78%. Nessuno gliel'ha detto: viene dai conti sul dubbio. E la velocità, che nessun box contiene, è diventata 4,1: quella vera è 4.

### Passo 4: il tracker

`Track` ha due filtri, uno per la x e uno per la y. `Tracker.step` fa le tre mosse.

```python
class Track:
    def __init__(self, id, box):
        self.id, self.lost, self.hits, self.size = id, 0, 1, box[2:] - box[:2]
        self.axes = [Kalman(c) for c in (box[:2] + box[2:]) / 2]     # one filter for x, one for y

    @property
    def box(self):
        c = np.array([k.x[0] for k in self.axes])
        return np.r_[c - self.size / 2, c + self.size / 2]

    def update(self, box):
        for k, c in zip(self.axes, (box[:2] + box[2:]) / 2): k.update(c)
        self.size = 0.8 * self.size + 0.2 * (box[2:] - box[:2])
        self.lost, self.hits = 0, self.hits + 1

class Tracker:
    def __init__(self, motion=True, patience=15, confirm=3, minimum=0.15):
        self.tracks, self.next = [], 1
        self.motion, self.patience, self.confirm, self.minimum = motion, patience, confirm, minimum

    def step(self, boxes):
        for t in self.tracks:                                    # 1. where should each one be?
            t.lost += 1
            if self.motion:
                for k in t.axes: k.predict()
        taken = set()
        if self.tracks and len(boxes):                           # 2. who is who?
            table = iou(np.stack([t.box for t in self.tracks]), boxes)
            for i, j in zip(*linear_sum_assignment(-table)):
                if table[i, j] >= self.minimum:
                    self.tracks[i].update(boxes[j]); taken.add(j)
        for j in set(range(len(boxes))) - taken:                 # 3. new ones and lost ones
            self.tracks.append(Track(self.next, boxes[j])); self.next += 1
        self.tracks = [t for t in self.tracks
                       if t.lost <= (self.patience if t.hits >= self.confirm else 1)]
        return {t.id: t.box for t in self.tracks if t.hits >= self.confirm}

tracker = Tracker()
for f, (real, seen) in enumerate(video(0)):
    out = tracker.step(seen)
    if f in (1, 2, 30, 42, 60): print(f"frame {f:>2}: {len(seen)} boxes, tracks {sorted(out)}")
```
```text
frame  1: 1 boxes, tracks []
frame  2: 2 boxes, tracks [2]
frame 30: 2 boxes, tracks [1, 2]
frame 42: 1 boxes, tracks [1, 2]
frame 60: 3 boxes, tracks [1, 2]
```

Al frame 42 il detector vede una persona sola, ma le tracce sono ancora due. Al frame 60 i box sono tre, e il falso allarme non diventa una persona.

### Passo 5: che cosa serve davvero

Togliamo i pezzi uno alla volta e proviamo su 20 video. Contiamo quante volte una persona cambia numero.

```python
def score(videos=20, **settings):
    changes = covered = 0
    for seed in range(videos):
        tracker, last = Tracker(**settings), {}
        for real, seen in video(seed):
            out = tracker.step(seen)
            if not out: continue
            table, who = iou(real, np.stack(list(out.values()))), list(out)
            for person in range(2):
                if table[person].max() < 0.3: continue
                now = who[table[person].argmax()]
                covered += 1
                changes += last.get(person, now) != now          # same person, another number
                last[person] = now
    return changes / videos, covered / (videos * 160)

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("only patience", dict(motion=False)), ("motion and patience", {})):
    changes, covered = score(**settings)
    print(f"{name:<24} identity changes per video {changes:.1f} | people followed {covered:.0%}")
```
```text
no motion, no patience   identity changes per video 14.2 | people followed 53%
only patience            identity changes per video 14.4 | people followed 55%
motion and patience      identity changes per video 0.1 | people followed 97%
```

![La posizione nel tempo: ogni colore è un'identità](figures/identities.it.svg)

*Un video dei venti. A sinistra ogni box mancante spezza la traccia.*

La riga di mezzo sorprende: la pazienza **da sola** non serve. Se aspetti senza prevedere, la traccia resta ferma dov'era e quando la persona ricompare è ormai lontana. Sono le due cose insieme a funzionare.

### Passo 6: contare le persone

Due modi: contare i numeri assegnati, o contare quante tracce attraversano una linea.

```python
def entrances(line=180, **settings):
    """Count people in two ways: how many ids were given, how many tracks cross a line"""
    ids = crossings = 0
    for seed in range(20):
        tracker, side = Tracker(**settings), {}
        for _, seen in video(seed):
            for i, box in tracker.step(seen).items():
                x = (box[0] + box[2]) / 2
                if abs(x - line) < 5: continue                   # too close to say
                now = x > line
                crossings += side.get(i, now) != now
                side[i] = now
        ids += len(side)
    return ids, crossings

for name, settings in (("no motion, no patience", dict(motion=False, patience=1)),
                       ("motion and patience", {})):
    ids, crossings = entrances(**settings)
    print(f"{name:<24} real people 40 | ids given {ids} | line crossings {crossings}")
```
```text
no motion, no patience   real people 40 | ids given 308 | line crossings 1
motion and patience      real people 40 | ids given 40 | line crossings 40
```

![Contare le identità vuol dire contare gli errori del tracker](figures/crossing.it.svg)

*La linea è a metà corridoio, proprio dove le persone si incrociano.*

Con il tracker debole gli id sono 308, otto volte troppi. Anche la linea fallisce, perché le tracce sono troppo corte per attraversarla. Con quello completo tornano entrambi i conti. In un video vero, più disordinato, gli id saranno sempre più delle persone: **conta i passaggi**. La fascia di 5 pixel in cui non si decide evita di contare dieci volte chi si ferma proprio sulla linea.

Per eseguirlo: `python learn.py run 26`.

## In produzione

### Non partire da zero

Il tuo tracker è una versione di **SORT**, un metodo del 2016 ancora usato come riferimento. In un progetto conviene una libreria:

```python
import cv2
import supervision as sv
from rfdetr import RFDETRMedium
from trackers import ByteTrackTracker

model, tracker = RFDETRMedium(), ByteTrackTracker()
line = sv.LineZone(start=sv.Point(0, 400), end=sv.Point(1280, 400))
video = cv2.VideoCapture("entrance.mp4")
while True:
    ok, frame = video.read()
    if not ok: break
    boxes = model.predict(frame[:, :, ::-1].copy(), threshold=0.1)     # keep the doubtful ones
    line.trigger(tracker.update(boxes))
print(line.in_count, line.out_count)
```

| Metodo | Idea in più | Quando |
|---|---|---|
| **SORT** | Nessuna: Kalman e algoritmo ungherese | Scene ordinate |
| **ByteTrack** | Un secondo giro con i box poco sicuri | Il punto di partenza consigliato |
| **OC-SORT** | Dopo un'occlusione corregge il movimento stimato | Movimenti bruschi, balli, sport |
| **BoT-SORT**, **DeepSORT** | Confrontano anche l'aspetto | Oggetti che escono e rientrano |

L'idea di ByteTrack merita due righe. Una persona mezza nascosta spesso viene trovata, ma con confidenza 0,3, e di solito quel box si butta. ByteTrack prima abbina i box sicuri, poi prova quelli incerti **solo sulle tracce rimaste senza box**. Un falso allarme quasi mai si trova proprio dove una traccia è attesa. La scriverai nell'esercizio della repo.

### Regolare il tracker

Pochi parametri fanno quasi tutto. Cambiane uno alla volta, guardando lo stesso video:

| Parametro | Se è troppo basso | Se è troppo alto |
|---|---|---|
| Pazienza | Le tracce si spezzano a ogni occlusione | Una traccia vecchia si attacca a un'altra persona |
| Box per confermare | I falsi allarmi diventano persone | Chi passa in fretta non viene contato |
| IoU minima | Abbinamenti sbagliati tra persone vicine | Chi si muove veloce viene perso |

La pazienza va pensata in **secondi**: 15 frame sono mezzo secondo a 30 frame al secondo, e tre secondi a 5.

### Dalla traccia alla misura

Con una traccia stabile le altre misure arrivano quasi gratis:

- **velocità**: prendi due posizioni a distanza di un secondo, portale in metri con l'omografia della lezione sulla geometria, e dividi per il tempo vero;
- **tempo di permanenza**: quanti secondi una traccia resta dentro una zona;
- **percorsi**: la sequenza delle posizioni, utile per capire come si muove la gente in un negozio;
- **allarmi più solidi**: avvisa solo se l'oggetto resta nella zona per due secondi. Un falso allarme del detector dura quasi sempre un frame solo.

Per posizioni e velocità usa il **centro del lato inferiore** del box, cioè i piedi o le ruote. Il centro del box è a mezz'aria e l'omografia vale solo per il piano della strada.

### Riconoscere dall'aspetto

Se una persona esce dall'inquadratura e rientra dopo un minuto, la posizione non aiuta. Si usa la **re-identification**: una rete trasforma ogni ritaglio in un vettore, e ritagli della stessa persona hanno vettori vicini.

Con le persone, fermati prima della tecnica. Riconoscere qualcuno da una telecamera all'altra tratta dati personali e, a seconda dell'uso, dati biometrici: in Europa GDPR e AI Act pongono limiti seri. Per contare gli ingressi non serve. Se non ti serve, non costruirlo.

### Quando la telecamera si muove

Su un drone o in un'auto tutto si sposta insieme e la previsione è sbagliata per tutti. Prima si stima il movimento dello sfondo tra due frame e lo si sottrae. Molte librerie lo chiamano *camera motion compensation*.

### Come si misura

- **IDF1**: per quanta parte del video ogni oggetto ha avuto il numero giusto.
- **HOTA**: unisce la qualità dei box e quella delle identità. È la misura più usata oggi.
- **MOTA**: più vecchia, guarda soprattutto il detector.

E la più importante: **contato da te a mano su dieci minuti di video**, confrontato con il numero del sistema.

Quasi sempre, se il tracking va male, la colpa è del detector. Prima di cambiare algoritmo guarda quanti box mancano.

## Errori tipici

- **Pochi frame al secondo.** Se tra due frame l'oggetto si sposta più della sua larghezza, la IoU è zero e l'abbinamento fallisce. Analizza più frame o allarga i box per il confronto.
- **Il tempo contato in frame.** Se lo stream ne perde qualcuno, le velocità sono sbagliate. Usa l'ora di cattura di ogni frame.
- **Pazienza infinita.** Una traccia persa da un minuto finisce per agganciarsi a un'altra persona. Pochi secondi di solito bastano.
- **Soglia del detector troppo alta.** Se butti i box incerti prima del tracker, ByteTrack non può recuperarli.
- **Un tracker per più telecamere.** Le tracce si mescolano. Serve un oggetto `Tracker` per ogni video.
- **Linea sul bordo dell'immagine.** Lì i box sono tagliati e le tracce appena nate. Mettila dove le persone sono già ben visibili.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Traccia | Un oggetto seguito nel tempo, con il suo numero |
| Id | Il numero che identifica una traccia |
| Filtro di Kalman | Un metodo che unisce previsione e misura in base al dubbio |
| Fiducia (*gain*) | Quanto la stima si sposta verso il box appena visto |
| Algoritmo ungherese | Trova l'abbinamento con il totale migliore |
| Occlusione | Un oggetto nascosto da qualcos'altro |
| Pazienza | Per quanti frame si tiene viva una traccia senza box |
| Scambio di identità | Una persona che cambia numero durante il video |
| ByteTrack | Un tracker che recupera i box poco sicuri |
| Re-identification | Riconoscere lo stesso soggetto dall'aspetto |

## Esercizio: Contare chi passa, anche quando si vede male

Contare i numeri assegnati dal tracker vuol dire contare anche i suoi errori. È più affidabile contare chi attraversa una linea. In più recuperi gli oggetti che il detector vede con poca sicurezza, come fa ByteTrack.

- **`match`** trova l'abbinamento migliore tra tracce e box, e scarta le coppie troppo diverse. *Suggerimento: `linear_sum_assignment` cerca il costo più basso, quindi passagli la somiglianza con il segno meno.*
- **`two_rounds`** fa due giri. Nel primo usa solo i box sicuri; nel secondo prova ad abbinare le tracce rimaste con quelli incerti. Un box incerto può prolungare una traccia, mai iniziarne una. *Suggerimento: attenzione agli indici. Dopo aver scelto un sottoinsieme di colonne, la colonna 0 non è più il box 0.*
- **`LineCounter`** conta gli attraversamenti nelle due direzioni. Chi si ferma sulla linea non deve essere contato dieci volte, quindi c'è un margine: finché qualcuno è troppo vicino, resta dalla parte in cui era. *Suggerimento: ricorda per ogni oggetto l'ultima parte sicura (+1 o −1), e conta quando cambia.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 26
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** La previsione è 100 con dubbio 12, il rumore del detector è 4, il box dice 108. Qual è la stima? *Suggerimento: prima calcola K, poi la formula della media pesata.*
2. **Quanta pazienza?** Prova `patience` a 3, 8, 15 e 60. Da che valore in poi gli scambi spariscono? *Suggerimento: il pilastro nasconde una persona per 8 frame, e poi il detector può perderla ancora.*
3. **Una persona che si ferma.** Modifica `video` in modo che la prima persona si fermi dieci frame a metà corridoio. Il tracker regge? *Suggerimento: prova ad alzare `change` nel filtro.*
4. **Entrate e uscite.** Fai restituire a `entrances` due conteggi, uno per direzione. *Suggerimento: guarda se `now` è vero o falso quando cambia.*

**Hai finito quando** conti i veicoli nei due sensi di marcia in un video stradale pubblico, l'errore rispetto al tuo conteggio a mano di dieci minuti è sotto il 5%, e hai scritto da che cosa dipendono gli errori rimasti.

## Mettiti alla prova

**1. Perché non abbinare ogni traccia al box più vicino, una alla volta?**

- **A.** Perché le prime tracce possono prendersi il box che serviva a un'altra
- **B.** Perché è troppo lento
- **C.** Perché serve una GPU

<details>
<summary>Risposta</summary>

**A.** L'abbinamento va deciso tutto insieme, cercando il totale migliore. Lo fa l'algoritmo ungherese.

</details>

**2. Una persona non viene vista per 5 frame. Che cosa fa un buon tracker?**

- **A.** La cancella subito
- **B.** Le dà un numero nuovo
- **C.** Prevede dove si trova e aspetta un po'

<details>
<summary>Risposta</summary>

**C.** Le occlusioni brevi sono normali. La traccia si cancella solo dopo un certo numero di frame senza box.

</details>

**3. Nel filtro di Kalman il detector è molto impreciso. Che cosa succede?**

- **A.** Il filtro si fida di più dei box
- **B.** Il filtro si fida di più della propria previsione
- **C.** Il filtro smette di funzionare

<details>
<summary>Risposta</summary>

**B.** La fiducia nel box dipende dal confronto tra il dubbio del filtro e il rumore del detector.

</details>

**4. Vuoi sapere quante persone sono entrate in un negozio. Che cosa conti?**

- **A.** I box in tutti i frame
- **B.** Il numero più alto tra gli id
- **C.** Le tracce che attraversano una linea sulla porta

<details>
<summary>Risposta</summary>

**C.** Ogni identità persa crea un id nuovo, cioè un visitatore fantasma. Il passaggio sulla linea è molto più robusto.

</details>

**5. Analizzi un frame ogni secondo e il tracker perde tutti. Perché?**

- **A.** Tra un frame e l'altro le persone si spostano più della loro larghezza, e i box non si sovrappongono
- **B.** Il detector è troppo lento
- **C.** Servono più classi

<details>
<summary>Risposta</summary>

**A.** Con IoU zero non c'è niente su cui basare l'abbinamento. Servono più frame, oppure anche l'aspetto delle persone.

</details>

## Per approfondire

- [Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763)
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- [Trackers: a library with SORT, ByteTrack and OC-SORT](https://github.com/roboflow/trackers)

---

[← 25. Segmentazione: una risposta per ogni pixel](../25-segmentation/README.it.md) &nbsp;·&nbsp; [27. Trovare difetti con poche foto difettose →](../27-visual-anomaly/README.it.md)
