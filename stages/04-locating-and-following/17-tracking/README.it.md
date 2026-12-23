[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Tracking: seguire gli oggetti nel video

Predire, abbinare, aggiornare: un multi-object tracker scritto da zero.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/17-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking)

## A cosa serve

Un detector vede ogni frame come se fosse il primo. Per contare chi entra, misurare una velocità o capire se qualcuno è fermo da dieci minuti serve un'identità che duri nel tempo. Un buon tracker, tra l'altro, copre gratis anche i buchi del detector.

## Come funziona

L'approccio *tracking-by-detection* ripete tre passaggi:

1. **Predizione**: si stima dove sarà ogni traccia con un modello di moto. Il **filtro di Kalman** tiene conto di posizione, velocità e incertezza su entrambe.
2. **Associazione**: predizioni e detection si abbinano con una matrice dei costi (`1 − IoU`) e l'algoritmo ungherese.
3. **Aggiornamento**: si aggiornano le tracce abbinate, si creano quelle nuove e si eliminano quelle perse da troppo tempo.

Il filtro di Kalman pesa predizione e misura in base alla loro incertezza: se il detector è rumoroso si fida di più del moto, dopo un'occlusione si fida di più della misura. **ByteTrack** aggiunge un'idea semplice ed efficace: in un secondo giro usa anche le detection a bassa confidenza, che spesso sono oggetti semicoperti.

## Scriviamo il codice

Due oggetti si incrociano, con detection mancanti e falsi allarmi. Confrontiamo il tracker completo con uno che non prevede il movimento e non aspetta mai.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

class Kalman:
    """State: centre x, y, velocity vx, vy. Width and height are smoothed separately."""
    F = np.eye(4); F[0, 2] = F[1, 3] = 1
    H = np.eye(2, 4)
    def __init__(self, box, q=0.05, r=4.0):
        self.x = np.r_[(box[:2] + box[2:]) / 2, 0, 0]; self.wh = box[2:] - box[:2]
        self.P = np.diag([r, r, 100, 100.0]); self.Q, self.R = q * np.eye(4), r * np.eye(2)
    def predict(self):
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + self.Q
    def update(self, box):
        z = (box[:2] + box[2:]) / 2
        K = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)   # how much to trust z
        self.x = self.x + K @ (z - self.H @ self.x); self.P = (np.eye(4) - K @ self.H) @ self.P
        self.wh = 0.8 * self.wh + 0.2 * (box[2:] - box[:2])
    @property
    def box(self): return np.r_[self.x[:2] - self.wh / 2, self.x[:2] + self.wh / 2]

def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(br - tl, 0, None).prod(-1); s = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return i / (s(a)[:, None] + s(b)[None] - i)

class Tracker:
    def __init__(self, motion=True, patience=15, confirm=3, min_iou=0.15):
        self.tracks, self.next, self.motion = [], 1, motion
        self.patience, self.confirm, self.min_iou = patience, confirm, min_iou
    def step(self, dets):
        for t in self.tracks:
            if self.motion: t["k"].predict()
            t["lost"] += 1
        matched = set()
        if self.tracks and len(dets):
            s = iou(np.stack([t["k"].box for t in self.tracks]), dets)
            for i, j in zip(*linear_sum_assignment(-s)):
                if s[i, j] < self.min_iou: continue
                t = self.tracks[i]; t["k"].update(dets[j]); t["lost"] = 0; t["hits"] += 1; matched.add(j)
        for j in set(range(len(dets))) - matched:
            self.tracks.append(dict(id=self.next, k=Kalman(dets[j]), lost=0, hits=1)); self.next += 1
        self.tracks = [t for t in self.tracks if t["lost"] <= (self.patience if t["hits"] >= self.confirm else 1)]
        return {t["id"]: t["k"].box for t in self.tracks if t["hits"] >= self.confirm}

def video(seed, n=80):
    rng = np.random.default_rng(seed)
    for f in range(n):
        gt = np.array([[20 + 4 * f, 50 + .5 * f], [340 - 4 * f, 80]])          # they cross in the middle
        gt = np.c_[gt - 15, gt + 15].astype(float)
        seen = [b + rng.normal(0, 1.5, 4) for k, b in enumerate(gt) if rng.random() > .15 and not (k == 1 and 36 <= f < 44)]
        if rng.random() < .2: c = rng.uniform(0, 350, 2); seen.append(np.r_[c, c + 30])
        yield gt, np.array(seen).reshape(-1, 4)

for name, kw in {"nearest box, no memory": dict(motion=False, patience=1), "Kalman + patience": {}}.items():
    switches = covered = 0
    for seed in range(20):
        tr, last = Tracker(**kw), {}
        for gt, dets in video(seed):
            out = tr.step(dets)
            if not out: continue
            o = iou(gt, np.stack(list(out.values()))); ids = list(out)
            for k in range(2):
                if o[k].max() < .3: continue
                now = ids[o[k].argmax()]; covered += 1
                switches += k in last and last[k] != now; last[k] = now
    print(f"{name:24s} identity switches per video {switches / 20:.1f}, objects covered {covered / (20 * 160):.0%}")
```

Per eseguirlo: `python learn.py run 17`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
nearest box, no memory   identity switches per video 14.2, objects covered 53%
Kalman + patience        identity switches per video 0.1, objects covered 97%
```

## In produzione

Parti da ByteTrack, ma tieni presente che quasi sempre conviene investire prima sul detector. Se gli oggetti escono e rientrano dall'inquadratura servono degli embedding visivi (*re-identification*). Con le persone vanno usati con molta cautela: la privacy e le norme sui dati biometrici vengono prima della tecnica. Se la telecamera si muove, compensa il movimento prima della predizione. Come metriche usa HOTA e IDF1 per l'identità; la MOTA dà peso soprattutto alla detection.

## Errori tipici

- **Frame rate troppo basso.** Se tra un frame e l'altro l'oggetto si sposta più della sua larghezza, la IoU è zero e l'associazione fallisce.
- **Tempo misurato in frame.** Se lo stream ne perde qualcuno, le velocità sono sbagliate. Usa il timestamp di acquisizione.
- **Contare gli ID** per contare le persone. Ogni scambio aggiunge un visitatore fantasma: conta invece gli attraversamenti di una linea.

## Esercizio: Contare i passaggi e recuperare le detection deboli

Se conti gli ID, stai contando gli errori del tracker. Conta invece gli attraversamenti di una linea, con un margine per non contare più volte chi si ferma proprio lì sopra. Poi implementa l'idea di ByteTrack: un secondo giro di associazione per i box con confidenza bassa.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 17
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Conta i veicoli nei due sensi di marcia in un video stradale pubblico. **Hai finito quando** l'errore rispetto al conteggio manuale di dieci minuti è sotto il 5% e hai elencato le cause degli errori rimasti.

## Mettiti alla prova

**1. Perché non basta abbinare ogni traccia alla detection più vicina, una alla volta?**

- **A.** Perché le prime tracce possono prendersi la detection giusta per un'altra
- **B.** Perché è troppo lento
- **C.** Perché non funziona con i video

<details>
<summary>Risposta</summary>

**A.** L'algoritmo ungherese minimizza il costo totale di tutti gli abbinamenti.

</details>

**2. Un oggetto non viene rilevato per 5 frame. Che cosa dovrebbe fare il tracker?**

- **A.** Eliminarlo subito
- **B.** Assegnargli un nuovo ID
- **C.** Prevederne la posizione e aspettare un po'

<details>
<summary>Risposta</summary>

**C.** Le occlusioni brevi sono normali: una traccia si elimina solo dopo un certo numero di frame.

</details>

## Per approfondire

- [Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763)
- [ByteTrack](https://arxiv.org/abs/2110.06864)

---

[← 16. Segmentazione con U-Net](../16-segmentation/README.it.md) &nbsp;·&nbsp; [18. L'attention, un tensore alla volta →](../../05-modern-vision/18-attention/README.it.md)
