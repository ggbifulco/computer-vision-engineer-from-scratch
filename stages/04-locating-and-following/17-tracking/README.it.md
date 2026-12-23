[Computer Vision Engineer from scratch](../../../README.it.md) / [Localizzare e seguire](../README.it.md)

# Tracking: la stessa auto, fotogramma dopo fotogramma

Predire, abbinare, aggiornare: un tracker multi-oggetto da zero.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/17-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/tracking)

## Perché ti serve

Un rilevatore vede ogni fotogramma come se fosse il primo. Per contare chi entra, misurare velocità o capire se qualcuno è fermo da dieci minuti serve un'identità che duri nel tempo. Un buon tracker, inoltre, riempie i buchi del rilevatore gratis.

## Come funziona

Lo schema *tracking-by-detection* ripete tre mosse:

1. **Predici** dove sarà ogni traccia, con un modello di moto. Il **filtro di Kalman** tiene posizione, velocità e l'incertezza su entrambe.
2. **Abbina** previsioni e rilevamenti: matrice dei costi (`1 − IoU`) e algoritmo ungherese.
3. **Aggiorna** le tracce abbinate, crea quelle nuove, elimina quelle perse da troppo tempo.

Kalman pesa previsione e misura secondo la loro incertezza: se il rilevatore è rumoroso si fida di più del moto, dopo un'occlusione si fida di più della misura. **ByteTrack** aggiunge un'idea semplice ed efficace: usare in un secondo giro anche i rilevamenti a bassa confidenza, che spesso sono oggetti semicoperti.

## Costruiscilo

Due oggetti si incrociano con rilevamenti mancanti e falsi allarmi. Confrontiamo il tracker completo con uno senza moto né pazienza.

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

Eseguilo: `python learn.py run 17`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
nearest box, no memory   identity switches per video 14.2, objects covered 53%
Kalman + patience        identity switches per video 0.1, objects covered 97%
```

## In produzione

Parti da ByteTrack: nella maggior parte dei casi il miglior investimento resta il rilevatore. Se gli oggetti escono e rientrano dall'inquadratura servono embedding d'aspetto (*re-identification*), da valutare con attenzione quando si tratta di persone: privacy e normativa sui dati biometrici vengono prima della tecnica. Se la camera si muove, compensa il movimento prima di predire. Metriche: HOTA e IDF1 per l'identità, MOTA pesa soprattutto il rilevamento.

## Dove si rompe

- **Frequenza dei fotogrammi troppo bassa.** Se l'oggetto si sposta più della propria larghezza l'IoU è zero e l'abbinamento fallisce.
- **Tempo calcolato in fotogrammi.** Se il flusso ne perde qualcuno le velocità sono sbagliate. Usa l'orario di cattura.
- **Contare gli identificativi** per contare le persone. Ogni scambio aggiunge un visitatore fantasma: conta gli attraversamenti di una linea.

## Esercizio: Contare i passaggi, recuperare i rilevamenti deboli

Contare gli identificativi significa contare gli errori del tracker. Conta invece gli attraversamenti di una linea, con un margine perché chi esita sulla linea valga una volta sola. Poi implementa l'idea di ByteTrack: un secondo giro per i riquadri poco sicuri.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 17
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Conta i veicoli nei due sensi in un video stradale pubblico. **È fatto quando** l'errore rispetto al conteggio manuale di dieci minuti è sotto il 5% e hai elencato le cause degli errori rimasti.

## Controlla di aver capito

**1. Perché non abbinare ogni traccia al rilevamento più vicino, una alla volta?**

- **A.** Le prime tracce possono rubare il rilevamento giusto alle altre
- **B.** È troppo lento
- **C.** Non funziona con i video

<details>
<summary>Risposta</summary>

**A.** L'algoritmo ungherese minimizza il costo totale di tutti gli abbinamenti.

</details>

**2. Un oggetto non viene rilevato per 5 fotogrammi. Il tracker dovrebbe…**

- **A.** cancellarlo subito
- **B.** assegnare un nuovo identificativo
- **C.** prevederne la posizione e aspettare un po'

<details>
<summary>Risposta</summary>

**C.** Le occlusioni brevi sono normali: si elimina solo dopo una pazienza definita.

</details>

## Per approfondire

- [Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763)
- [ByteTrack](https://arxiv.org/abs/2110.06864)

---

[← 16. Segmentazione con U-Net](../16-segmentation/README.it.md) &nbsp;·&nbsp; [18. L'attenzione, un tensore alla volta →](../../05-modern-vision/18-attention/README.it.md)
