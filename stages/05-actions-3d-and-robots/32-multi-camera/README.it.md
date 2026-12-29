[Computer Vision Engineer from scratch](../../../README.it.md) / [Azioni, 3D e robot](../README.it.md)

# Tante telecamere, una sola scena

Quattro telecamere guardano la stessa sala e contano 29 persone. Sono 8. Impari a mettere in batch gli stream, ad allineare gli orologi, a riportare tutto su un'unica mappa e a riconoscere chi passa da una sala all'altra.

[English](README.md) · Italiano &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/32-multi-camera/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/multi-camera)

## A cosa serve

Un museo vuole sapere quante persone ci sono in ogni sala, e come si spostano da una all'altra. Ha già le telecamere: quattro nella sala grande, una per angolo, così nessuno resta nascosto dietro una colonna.

Il tuo detector funziona benissimo su ogni video. Colleghi le quattro telecamere, sommi, e il pannello segna **29 persone**. Nella sala ce ne sono 8.

Nessun modello ha sbagliato. Ogni telecamera ha contato bene quello che vedeva. Il problema è che un sistema con tante telecamere non è *un sistema con una telecamera, ripetuto*. Compaiono domande nuove:

- come fanno 16 video a stare su una sola GPU?
- le quattro immagini sono dello **stesso istante**?
- la persona nell'immagine A è la stessa dell'immagine B?
- chi esce da una sala ed entra in un'altra, senza che nessuno veda il passaggio, è sempre la stessa persona?

Sono le domande dei magazzini, degli stadi, degli incroci, dei supermercati senza casse. E sono quelle che separano una demo da un impianto.

## Come funziona

### Riempire la GPU, non stressarla

Ogni volta che chiami la GPU paghi un costo fisso: preparare, copiare, avviare. Poi un costo per ogni immagine. Se il fisso è $a$ e quello per immagine è $b$, un batch di $n$ immagini costa

$$t(n) = a + b \cdot n$$

e ogni immagine costa $a/n + b$. Con batch grandi il costo fisso quasi sparisce. Ma per riempire un batch bisogna **aspettare** che arrivino i fotogrammi, quindi si mette un limite: *parti quando sei pieno, o dopo 30 millisecondi*. Con tante telecamere l'attesa è breve, perché i fotogrammi arrivano di continuo.

### Una sola mappa

Un pixel della telecamera A non si può confrontare con un pixel della B. I **metri sul pavimento** sì. Per ogni telecamera si calcola un'omografia: la tabella 3×3 che porta dai pixel dell'immagine ai metri del pavimento, che hai incontrato nella lezione sulla geometria della fotocamera. Bastano quattro segni a terra di cui conosci la posizione, meglio otto.

Da ogni box si prende il punto in basso al centro, dove i piedi toccano terra. La testa non sta sul pavimento, e sulla mappa finirebbe metri più in là.

### Lo stesso istante

Ogni telecamera ha il suo orologio, e gli orologi vanno alla deriva. Una persona cammina a circa 1,3 metri al secondo. Se due orologi differiscono di $\Delta t$, le due posizioni differiscono di

$$\text{errore} = v \cdot \Delta t$$

Con 0,7 secondi fa 90 centimetri: abbastanza perché una persona diventi due.

![Con gli orologi sbagliati e a posto](figures/hall.it.svg)

*Quattro telecamere negli angoli, otto persone. A sinistra i punti verdi arrivano dal futuro.*

### Due casi molto diversi

Se le telecamere si **sovrappongono**, la posizione risolve quasi tutto: due rilevamenti nello stesso punto, nello stesso istante, sono la stessa persona.

Se **non** si sovrappongono, la posizione non aiuta. Restano due indizi:

- **l'aspetto**, riassunto in un vettore da una rete di *re-identification* (Re-ID): vestiti, zaino, corporatura;
- **il tempo di percorrenza**: 40 metri si fanno in mezzo minuto, non in cinque secondi.

Nessuno dei due basta da solo. Insieme sì, come vedrai.

## Scriviamo il codice

### Passo 1: sedici telecamere, una GPU

Simuliamo 16 telecamere a 15 fotogrammi al secondo. Supponiamo che ogni chiamata alla GPU costi 4 ms fissi più 1,1 ms per immagine: misura i tuoi valori e sostituiscili.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def serve(cameras, size, wait, fps=15, seconds=20, seed=0):
    """A batch leaves when it has `size` frames or when the oldest one waited `wait` ms"""
    rng = np.random.default_rng(seed); gap = 1000 / fps
    arrive = np.sort(np.concatenate([rng.uniform(0, gap) + gap * np.arange(seconds * fps)
                                     for _ in range(cameras)]))
    free = busy = 0.0; delays = []; i = 0
    while i < len(arrive):
        start = max(free, min(arrive[min(i + size, len(arrive)) - 1], arrive[i] + wait))
        n = min(size, np.searchsorted(arrive, start, "right") - i); cost = 4 + 1.1 * n    # ms
        free = start + cost; busy += cost; delays += list(free - arrive[i:i + n]); i += n
    return busy / arrive[-1], np.percentile(delays, 95)

for size in (1, 4, 8, 16):
    load, slow = serve(16, size, 30)
    print(f"batch up to {size:2}: GPU busy {load:4.0%}, 95% ready within {slow:,.0f} ms")
```
```text
batch up to  1: GPU busy 122%, 95% ready within 4,262 ms
batch up to  4: GPU busy  50%, 95% ready within 37 ms
batch up to  8: GPU busy  38%, 95% ready within 37 ms
batch up to 16: GPU busy  38%, 95% ready within 45 ms
```

![L'occupazione della GPU](figures/batches.it.svg)

Un fotogramma alla volta il lavoro **non ci sta**: serve il 122% della GPU, e la coda cresce senza fine. Già in gruppi di 4 si scende al 50%. Oltre 8 non cambia più niente, perché il limite di 30 ms fa partire il batch prima che si riempia. Stesso modello, stessa scheda.

### Passo 2: dai pixel ai metri

Creiamo una sala di 20 × 14 metri con quattro telecamere simulate negli angoli. Per ognuna usiamo otto segni sul pavimento per calcolare l'omografia, e poi misuriamo l'errore.

```python
class Camera:
    """A pinhole camera on a wall, looking down at the floor"""
    def __init__(self, x, y, turn, tilt=35, height=4, f=1100):
        a, b = np.radians(turn), np.radians(tilt)
        ahead = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)])
        right = np.array([np.sin(a), -np.cos(a), 0]); down = np.cross(ahead, right)
        self.R = np.stack([right, down, ahead]); self.at = np.array([x, y, height]); self.f = f
        self.clock = 0.0                                         # seconds of error
    def shoot(self, floor):
        """Points on the floor, in metres -> pixels, and whether they fall in the picture"""
        q = (np.c_[floor, np.zeros(len(floor))] - self.at) @ self.R.T
        uv = self.f * q[:, :2] / q[:, 2:] + (960, 540)
        return uv, (q[:, 2] > 1) & (uv > 0).all(1) & (uv < (1920, 1080)).all(1)

def homography(a, b):
    """The 3x3 table that sends points a to points b (at least four pairs)"""
    rows = [r for (x, y), (u, v) in zip(a, b) for r in
            ([x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v])]
    return np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 3)

def apply(H, pts): q = np.c_[pts, np.ones(len(pts))] @ H.T; return q[:, :2] / q[:, 2:]

rng = np.random.default_rng(0)
cams = {"A": Camera(0, 0, 45), "B": Camera(20, 0, 135),          # a hall of 20 x 14 metres
        "C": Camera(20, 14, 225), "D": Camera(0, 14, -45)}
grid = np.stack(np.meshgrid(np.linspace(1, 19, 10), np.linspace(1, 13, 7)), -1).reshape(-1, 2)
to_floor = {}
for name, c in cams.items():
    uv, seen = c.shoot(grid); marks = rng.permutation(np.flatnonzero(seen))[:8]  # tape marks
    to_floor[name] = homography(uv[marks] + rng.normal(0, 1, (8, 2)), grid[marks])
    back = apply(to_floor[name], uv[seen] + rng.normal(0, 3, uv[seen].shape))
    off = np.linalg.norm(back - grid[seen], axis=1)
    far = np.linalg.norm(grid[seen] - c.at[:2], axis=1) > 10
    print(f"camera {name}: sees {seen.mean():.0%} of the floor, "
          f"error {off[~far].mean():.2f} m near, {off[far].mean():.2f} m far")
```
```text
camera A: sees 96% of the floor, error 0.04 m near, 0.12 m far
camera B: sees 96% of the floor, error 0.05 m near, 0.13 m far
camera C: sees 96% of the floor, error 0.03 m near, 0.14 m far
camera D: sees 96% of the floor, error 0.08 m near, 0.13 m far
```

Lontano dalla telecamera l'errore è più del doppio, perché lì un pixel copre più pavimento. Tienilo a mente: quando due telecamere vedono la stessa persona, quella **più vicina** ha ragione più spesso.

### Passo 3: trovare l'orologio sbagliato

Otto persone camminano nella sala. L'orologio della telecamera C è avanti di 0,7 secondi, ma facciamo finta di non saperlo. Per scoprirlo proviamo a spostare nel tempo i suoi rilevamenti, e guardiamo quando vanno a cadere su quelli della telecamera A.

```python
class People:
    """People who walk along smooth paths, at about 1.3 metres a second"""
    def __init__(self, n=8, seed=1):
        r = np.random.default_rng(seed); self.c = r.uniform((5, 4), (15, 10), (n, 2))
        self.size = r.uniform(2, 4, (n, 2))
        self.turn = 1.3 / self.size.mean(1) * r.choice([-1, 1], n)
        self.start = r.uniform(0, 7, (n, 2)); self.look = r.normal(size=(n, 16))     # clothes
    def where(self, t):
        a = self.start + (self.turn * t)[:, None]
        return self.c + self.size * np.c_[np.cos(a[:, 0]), np.sin(a[:, 1])]

crowd = People()

def watch(name, t, rng, miss=0.1, blur=0.6):
    """What a camera reports: positions on the floor, looks, and who they are (only to check)"""
    c = cams[name]; uv, seen = c.shoot(crowd.where(t + c.clock)); seen &= rng.random(len(uv)) > miss
    who = np.flatnonzero(seen); uv = uv[who] + rng.normal(0, 3, (len(who), 2))
    return apply(to_floor[name], uv), crowd.look[who] + rng.normal(0, blur, (len(who), 16)), who

def distance(p, q): return np.linalg.norm(p[:, None] - q[None], axis=2)

cams["C"].clock = 0.7                                            # its clock is wrong, nobody knows
times = np.arange(0, 60, 0.2)
log = {c: [watch(c, t, rng) for t in times] for c in cams}

def gap(a, b, shift):
    """Average distance between the people of a and the closest ones of b, moved by some frames"""
    d = [distance(log[a][i][0], log[b][i + shift][0]).min(1).mean()
         for i in range(20, len(times) - 20) if len(log[a][i][0]) and len(log[b][i + shift][0])]
    return np.mean(d)

lag = {}
for name in "BCD":
    score = {k: gap("A", name, k) for k in range(-10, 11)}; k = min(score, key=score.get)
    lag[name] = k * 0.2
    print(f"camera {name}: best shift {lag[name]:+.1f} s, "
          f"distance {score[0]:.2f} m -> {score[k]:.2f} m")
```
```text
camera B: best shift +0.0 s, distance 0.36 m -> 0.36 m
camera C: best shift -0.8 s, distance 1.02 m -> 0.45 m
camera D: best shift +0.0 s, distance 0.39 m -> 0.39 m
```

![La ricerca dello spostamento](figures/lag.it.svg)

Il minimo cade a −0,8 secondi. I fotogrammi arrivano ogni 0,2, quindi più precisi di così non si può essere senza interpolare. Nessuno ha toccato la telecamera e nessuno ha etichettato niente: **le persone che camminano sono lo strumento di misura**.

### Passo 4: contare una volta sola

Uniamo i rilevamenti vicini, partendo dalle coppie più vicine. La regola che evita disastri: due rilevamenti della **stessa** telecamera sono sempre due persone diverse.

```python
def merge(seen, limit=1.0):
    """Joins the closest pairs first. Two detections of the same camera are never the same person"""
    pts = np.concatenate([s[0] for s in seen])
    cam = np.repeat(np.arange(len(seen)), [len(s[0]) for s in seen])
    group = np.arange(len(pts)); d = distance(pts, pts); i, j = np.triu_indices(len(pts), 1)
    for a, b in sorted(zip(i, j), key=lambda ab: d[ab]):
        if d[a, b] > limit: break
        x, y = group == group[a], group == group[b]
        if group[a] != group[b] and not set(cam[x]) & set(cam[y]): group[y] = group[a]
    keep = np.unique(group); look = np.concatenate([s[1] for s in seen])
    return (np.stack([pts[group == g].mean(0) for g in keep]),
            np.stack([look[group == g].mean(0) for g in keep]))

shift = {"A": 0} | {n: round(v / 0.2) for n, v in lag.items()}; steps = range(20, len(times) - 20)
def views(i, fix=True): return [log[c][i + fix * shift[c]] for c in cams]

count = {"adding the cameras up": [sum(len(v[0]) for v in views(i)) for i in steps],
         "one map, clocks wrong": [len(merge(views(i, False))[0]) for i in steps],
         "one map, clocks right": [len(merge(views(i))[0]) for i in steps]}
for name, v in count.items():
    right = np.mean(np.array(v) == 8); print(f"{name}: {np.mean(v):4.1f} people, right {right:.0%}")
```
```text
adding the cameras up: 28.7 people, right 0%
one map, clocks wrong: 10.0 people, right 8%
one map, clocks right:  8.0 people, right 98%
```

![Quante persone?](figures/counts.it.svg)

Da 28,7 a 10 con la mappa. Da 10 a 8 con gli orologi a posto. Il conteggio è giusto nel 98% degli istanti, contro l'8%. Chi salta il passo 3 passa settimane a migliorare un detector che non ha colpa.

### Passo 5: seguire tutti sulla mappa

Ora il tracking si fa **una volta sola**, sulla mappa comune, non per ogni telecamera. Per renderlo realistico, ogni 20 secondi la rete cade per 3 secondi e non arriva niente.

```python
def follow(use_look, limit=1.0, patience=25):
    """Tracks on one map. Every 20 seconds the network fails for 3. Counts identity changes"""
    tracks, last, swaps, new = [], {}, 0, 0
    for i in steps:
        pos, look = merge(views(i)) if i % 100 >= 15 else (np.empty((0, 2)), np.empty((0, 16)))
        cost = np.full((len(tracks), len(pos)), 99.0)
        for k, t in enumerate(tracks):
            t["age"] += 1; t["speed"] = t["speed"] * 0.95; t["pos"] = t["pos"] + t["speed"]
            near = np.linalg.norm(pos - t["pos"], axis=1); far = near > limit + 0.3 * (t["age"] - 1)
            cost[k] = near + (np.linalg.norm(look - t["look"], axis=1) if use_look else 0)
            cost[k][far] = 99
        used = set()
        for k, j in zip(*linear_sum_assignment(cost)):
            if cost[k, j] < 99:
                t = tracks[k]; used.add(j); miss = pos[j] - t["pos"]
                t["speed"] = t["speed"] + 0.3 * miss / t["age"]; t["pos"] = pos[j]; t["age"] = 0
                t["look"] = 0.9 * t["look"] + 0.1 * look[j]
        for j in set(range(len(pos))) - used:
            tracks.append(dict(pos=pos[j], speed=np.zeros(2), look=look[j], age=0, id=new))
            new += 1
        tracks = [t for t in tracks if t["age"] <= patience]
        if not len(pos): continue
        truth = crowd.where(times[i]); d = distance(truth, np.array([t["pos"] for t in tracks]))
        for person, k in zip(*linear_sum_assignment(d)):
            now = tracks[k]["id"]; swaps += last.get(person, now) != now and d[person, k] < 1
            if d[person, k] < 1: last[person] = now
    return swaps, new

for name, look in (("position only", False), ("position and clothes", True)):
    swaps, new = follow(look)
    print(f"{name:21}{swaps} identity changes, {new} tracks for 8 people")
```
```text
position only        14 identity changes, 8 tracks for 8 people
position and clothes 4 identity changes, 8 tracks for 8 people
```

In tre secondi una persona fa quattro metri e può girare. Con la sola posizione, al ritorno della rete le identità si scambiano 14 volte. L'aspetto le riduce a 4. Non a zero: due persone che si incrociano a mezzo metro restano un caso difficile.

### Passo 6: il corridoio

Trenta persone escono da una sala ed entrano in un'altra, a 40 metri. In mezzo nessuna telecamera. L'aspetto è molto più rumoroso: luce diversa, angolazione diversa.

```python
def corridor(n=30, seed=2, blur=1.6):
    """People leave a hall and enter another one 40 metres away, where no camera looks in between"""
    r = np.random.default_rng(seed); out = np.sort(r.uniform(0, 240, n)); walk = r.normal(31, 4, n)
    look = r.normal(size=(n, 16)); mixed = r.permutation(n)      # the order in which they arrive
    see = lambda: look + r.normal(0, blur, look.shape)
    return out, see(), (out + walk)[mixed], see()[mixed], mixed

def match(use_look, use_time, seed):
    out, a, into, b, truth = corridor(seed=seed); cost = np.zeros((len(out), len(into)))
    if use_look: cost += distance(a, b) ** 2 / (4 * 1.6**2)      # how unlikely are these clothes
    if use_time:
        trip = into[None] - out[:, None]; cost += (trip - 31) ** 2 / (2 * 4**2)      # and this walk
        cost[trip <= 0] = 1e4
    i, j = linear_sum_assignment(cost); return (truth[j] == i).mean()

for name, look, clock in (("clothes only", 1, 0), ("walking time only", 0, 1), ("both", 1, 1)):
    print(f"{name:18}{np.mean([match(look, clock, s) for s in range(40)]):.0%} recognised")
```
```text
clothes only      20% recognised
walking time only 57% recognised
both              80% recognised
```

![Chi è arrivato?](figures/corridor.it.svg)

I vestiti da soli: 20%. Il tempo da solo: 57%. Insieme: **80%**. Nel codice i due indizi si sommano perché ognuno è scritto come "quanto è improbabile", quindi nella stessa unità. È lo stesso ragionamento del filtro di Kalman: pesare ogni fonte per quanto è affidabile.

Resta un 20% di errori. Per una statistica sui flussi va benissimo. Per un addebito sulla carta di credito no.

### Passo 7: qualcuno ha urtato la B

Una scala tocca la telecamera B, che ora è 40 centimetri più in basso. L'immagine è perfetta. Come te ne accorgi?

```python
def health(moved=None):
    """How far the people of each camera are from those the others see. No labels needed"""
    r = np.random.default_rng(5); out = {}
    if moved: cams[moved].at = cams[moved].at + (0, 0, -0.4)     # hit by a ladder: 40 cm lower
    shots = {c: [watch(c, t, r)[0] for t in np.arange(0, 20, 0.5)] for c in ("A", "B", "D")}
    if moved: cams[moved].at = cams[moved].at + (0, 0, 0.4)
    for c in shots:
        rest = [o for o in shots if o != c]
        out[c] = np.median(np.concatenate([distance(shots[c][k], shots[o][k]).min(1)
                                           for o in rest for k in range(40) if len(shots[c][k])]))
    return {c: f"{v:.2f} m" for c, v in out.items()}

print("a normal day:        ", health()); print("someone hit camera B:", health("B"))
```
```text
a normal day:         {'A': '0.14 m', 'B': '0.15 m', 'D': '0.15 m'}
someone hit camera B: {'A': '0.54 m', 'B': '1.38 m', 'D': '0.65 m'}
```

![Il controllo tra telecamere](figures/health.it.svg)

Ogni telecamera controlla le altre. Quella colpita non è d'accordo con nessuno, e la sua distanza cresce più di tutte. Questo numero, calcolato ogni ora e con una soglia, vale più di qualsiasi ispezione mensile.

Per eseguirlo: `python learn.py run 32`.

## In produzione

### GStreamer e DeepStream

Decodificare 16 video con la CPU la riempie prima ancora di arrivare al modello. La soluzione è decodificare **sulla GPU** e non far mai tornare i pixel indietro.

**GStreamer** è una libreria che monta una catena di pezzi: leggi, decodifica, ridimensiona. **DeepStream**, di NVIDIA, aggiunge pezzi che lavorano nella memoria della GPU: `nvstreammux` riunisce i video in un batch, `nvinfer` esegue il modello, `nvtracker` segue gli oggetti.

```bash
gst-launch-1.0 \
  nvstreammux name=mux batch-size=2 width=1280 height=720 \
              live-source=1 batched-push-timeout=33000 ! \
  nvinfer config-file-path=detector.txt batch-size=2 ! \
  nvtracker ll-lib-path=libnvds_nvmultiobjecttracker.so ! \
  fakesink \
  uridecodebin uri=rtsp://10.0.0.11/stream ! nvvideoconvert ! mux.sink_0 \
  uridecodebin uri=rtsp://10.0.0.12/stream ! nvvideoconvert ! mux.sink_1
```

`batched-push-timeout` è il limite di attesa del passo 1, in microsecondi. Con `batch-size` pari al numero di telecamere, ogni giro prende un fotogramma da ognuna.

Il resto del sistema, cioè mappa, orologi e identità, è **codice tuo**, e può girare su una CPU: riceve solo posizioni e vettori, non immagini.

### Gli orologi, per davvero

| Metodo | Precisione | Quando |
|---|---|---|
| Ora di arrivo sul server | centinaia di ms, variabile | Mai, se puoi evitarlo |
| NTP sulle telecamere e ora dentro lo stream | 10-50 ms | Il minimo per un impianto |
| PTP su una rete dedicata | meno di 1 ms | Misure industriali |
| Trigger elettrico | microsecondi | Ricostruzione 3D, sport |

Anche con NTP, tieni acceso il controllo del passo 3. Prima o poi una telecamera perde la connessione con il server dell'ora, e nessuno se ne accorge.

### Dove far girare che cosa

| Schema | Va bene se |
|---|---|
| Tutto su un server | Poche telecamere, rete locale buona |
| Detector vicino alle telecamere, mappa al centro | Molte telecamere: viaggiano numeri, non video |
| Tutto nel cloud | Quasi mai dal vivo: banda e ritardo costano troppo |

Un video Full HD occupa 4-8 Mbit al secondo. I suoi rilevamenti, pochi kilobit. Il secondo schema è il più diffuso.

### Quando una telecamera si spegne

Il sistema deve **sapere** di non vedere. "Zero persone nella sala 3" e "nessuna telecamera attiva nella sala 3" sono due messaggi diversi, e scambiarli è l'errore più grave di tutti. Ogni conteggio porta con sé la copertura: *8 persone, 3 telecamere su 4*.

### Come si misura

- **Conteggio**: errore medio per sala, rispetto a qualche ora contata a mano.
- **IDF1**: quanto a lungo ogni persona conserva la stessa identità, in tutte le telecamere insieme.
- **Matrice dei passaggi**: quante persone vanno dalla sala 1 alla 2. Spesso è l'unico numero che interessa a chi paga.

Per avere la verità non serve etichettare tutto: due persone con un gilet arancione che fanno un percorso prestabilito danno un test in un pomeriggio.

### Prima di seguire le persone

Riconoscere qualcuno da una telecamera all'altra, anche solo dai vestiti, è un trattamento di dati personali. In Europa servono una base legale, un'informativa, tempi di conservazione brevi e di solito una valutazione d'impatto. L'identificazione biometrica ha regole molto più severe. Parlane **prima** di scrivere il codice. Spesso il progetto si può cambiare: identificatori che scadono ogni sera, vettori mai salvati, solo totali per sala.

## Errori tipici

- **Il pavimento non è piatto.** Scale, rampe e soppalchi rompono l'omografia. Usa una zona per ogni piano.
- **Piedi nascosti.** Dietro un tavolo il box finisce alle ginocchia, e la persona si allontana di due metri sulla mappa. Scarta i box tagliati, o fidati di un'altra telecamera.
- **Divise.** Venti persone vestite uguali rendono inutile l'aspetto. Restano posizione e tempo.
- **Errori che si propagano.** Uno scambio nella prima sala segue la persona per tutto il giorno. Conserva l'incertezza, e correggi quando arriva un indizio migliore.
- **Un batch in attesa di una telecamera spenta.** Senza limite di tempo, una sola telecamera guasta ferma le altre quindici.
- **La deriva lenta.** Il supporto cede di un millimetro al giorno, e nessun allarme scatta. Confronta con il giorno dell'installazione, non con ieri.
- **Calibrare solo il centro.** Segni tutti vicini danno un'omografia che negli angoli sbaglia di metri. Distribuiscili.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Stream | Un video che arriva di continuo |
| Batch tra telecamere | Fotogrammi di telecamere diverse elaborati insieme |
| Omografia | La tabella 3×3 che porta dai pixel ai metri di un piano |
| NTP, PTP | Protocolli per tenere allineati gli orologi in rete |
| Fusione | Unire i rilevamenti di più telecamere in uno solo |
| Re-ID | Riconoscere la stessa persona in immagini diverse |
| Embedding | Il vettore che riassume l'aspetto |
| Grafo dei passaggi | Quali telecamere si raggiungono da quali, e in quanto tempo |
| GStreamer, DeepStream | Librerie per montare catene di elaborazione video |
| IDF1 | La misura di quanto a lungo le identità restano giuste |

## Esercizio: Da quattro telecamere a un solo conteggio

Scrivi i pezzi che trasformano tanti rilevamenti in una scena sola.

- **`make_batches`** decide quando far partire ogni batch. *Suggerimento: parte quando è pieno oppure quando il primo fotogramma ha aspettato `wait`.*
- **`to_floor`** porta i box sul pavimento usando il punto dei piedi. *Suggerimento: il centro in basso è `((x1 + x2) / 2, y2)`; dopo la moltiplicazione dividi per il terzo valore.*
- **`clock_shift`** trova di quanti fotogrammi è sfasata una telecamera. *Suggerimento: prova ogni spostamento e tieni quello con la distanza media minore, confrontando solo i fotogrammi presenti in entrambe.*
- **`fuse`** unisce i rilevamenti, mai due della stessa telecamera.
- **`handover`** abbina chi esce e chi entra usando aspetto e tempo insieme.
- **`moved_cameras`** segnala le telecamere in disaccordo con le altre.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 32
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Pesare chi è vicino.** In `merge` sostituisci la media semplice con una pesata sulla distanza dalla telecamera. Quanto migliora la posizione? *Suggerimento: usa come peso 1 diviso il quadrato della distanza, e confronta con `crowd.where(t)`.*
2. **Mezzo fotogramma.** Nel passo 3 trova lo spostamento con una precisione migliore di 0,2 secondi. *Suggerimento: fai passare una parabola per i tre valori attorno al minimo.*
3. **Una telecamera spenta.** Togli la telecamera D per 20 secondi. Che cosa succede al conteggio e alle identità? *Suggerimento: fai restituire a `views` una lista vuota per lei, e aggiungi la copertura all'output.*
4. **Dal vivo.** Prendi due telefoni, riprendi la stessa stanza con quattro segni di nastro sul pavimento e unisci i due video. *Suggerimento: per allineare gli orologi batti le mani una volta all'inizio e cerca il picco nell'audio.*

**Hai finito quando** due telecamere vere danno un solo conteggio su una mappa comune, sai di quanto sono sfasati i loro orologi, un controllo automatico si accorge se ne sposti una, e sai dire a voce alta che cosa succede quando una si spegne.

## Mettiti alla prova

**1. Quattro telecamere con le aree che si sovrappongono. Perché non puoi sommare i conteggi?**

- **A.** I detector contano male
- **B.** La stessa persona viene vista da più telecamere
- **C.** Le telecamere hanno risoluzioni diverse

<details>
<summary>Risposta</summary>

**B.** Serve un punto di vista comune, la mappa del pavimento, dove riconoscere che due rilevamenti sono la stessa persona.

</details>

**2. L'orologio di una telecamera è avanti di 0,7 secondi. Che effetto ha sulla mappa?**

- **A.** Nessuno, se i video sono fluidi
- **B.** Chi cammina appare quasi un metro più in là, e viene contato due volte
- **C.** L'immagine diventa più scura

<details>
<summary>Risposta</summary>

**B.** A 1,3 metri al secondo, 0,7 secondi sono 90 centimetri. Con le persone ferme non te ne accorgi.

</details>

**3. Perché elaborare 8 fotogrammi insieme invece che uno alla volta?**

- **A.** Il costo fisso di ogni chiamata alla GPU si divide per 8
- **B.** Il modello diventa più preciso
- **C.** Si usa meno memoria

<details>
<summary>Risposta</summary>

**A.** Nel nostro caso la GPU passa dal 122% al 38% di occupazione, con lo stesso modello.

</details>

**4. Tra due sale c'è un corridoio senza telecamere. Quale indizio aiuta di più, oltre all'aspetto?**

- **A.** Il tempo che ci vuole per percorrerlo
- **B.** L'altezza della telecamera
- **C.** Il numero di fotogrammi al secondo

<details>
<summary>Risposta</summary>

**A.** Chi arriva dopo 5 secondi non può aver fatto 40 metri. Combinando i due indizi si passa dal 20% all'80%.

</details>

**5. Come ti accorgi che una telecamera è stata urtata, senza etichette?**

- **A.** Guardando se l'immagine è nitida
- **B.** Confrontando le sue posizioni con quelle delle telecamere vicine
- **C.** Non si può

<details>
<summary>Risposta</summary>

**B.** L'immagine resta perfetta, ma i suoi metri non coincidono più con quelli delle altre.

</details>

## Per approfondire

- [NVIDIA DeepStream: nvstreammux](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_plugin_gst-nvstreammux.html)
- [GStreamer: introduction](https://gstreamer.freedesktop.org/documentation/application-development/introduction/gstreamer.html)
- [Torchreid: person re-identification](https://github.com/KaiyangZhou/deep-person-reid)

---

[← 31. Profondità e nuvole di punti: vedere in tre dimensioni](../31-depth-3d/README.it.md) &nbsp;·&nbsp; [33. Sensor fusion: telecamera, LiDAR, radar e IMU insieme →](../33-sensor-fusion/README.it.md)
