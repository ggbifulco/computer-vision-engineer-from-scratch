[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Pipeline video in tempo reale

Code, frame persi e regole temporali: come si passa da uno stream a un evento.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines)

## A cosa serve

Una demo analizza un file. Un sistema vero riceve dodici stream per mesi, con reti instabili e telecamere che si spengono. E nessuno vuole leggere "persona, 0,87" trenta volte al secondo: vuole **un** messaggio quando qualcuno resta in una zona vietata per più di cinque secondi.

## Come funziona

La pipeline è divisa in fasi collegate da code piccole: **acquisizione → decodifica → modello → tracking → regole → eventi**. I principi da seguire sono tre:

- **Backpressure**: se una fase è lenta, si scartano i frame vecchi. Nella sorveglianza dal vivo conta di più avere l'immagine recente che averle tutte; quando si analizza un archivio è il contrario.
- **Timestamp di acquisizione**: ogni frame porta con sé il momento in cui è stato ripreso. Durate e velocità si calcolano da lì, mai contando i frame.
- **Dagli stati agli eventi**: le regole temporali (durata minima, isteresi, pausa dopo un allarme) trasformano segnali rumorosi in pochi eventi affidabili.

## Scriviamo il codice

Prima misuriamo il ritardo con una coda senza limiti e con una da un solo posto. Poi scriviamo una regola di zona con isteresi e la proviamo su un segnale rumoroso.

```python
from collections import deque
from dataclasses import dataclass
import random
random.seed(0)

def simulate(seconds, camera_fps, model_ms, queue_size):
    q, busy_until, delays, dropped = deque(maxlen=queue_size), 0.0, [], 0
    for n in range(int(seconds * camera_fps)):
        t = n / camera_fps
        while q and busy_until <= t:                                   # the model is free: take a frame
            shot = q.popleft(); start = max(busy_until, shot)
            busy_until = start + model_ms / 1000; delays.append(busy_until - shot)
        if queue_size and len(q) == queue_size: dropped += 1           # deque(maxlen) discards the oldest
        q.append(t)
    return delays[-1], dropped

for size in (None, 1):
    delay, dropped = simulate(60, 30, 100, size)
    print(f"queue={str(size):4s} after one minute the result is {delay:5.2f} s old, frames dropped {dropped}")

def inside(point, polygon):                                            # ray casting
    x, y = point; odd = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: odd = not odd
    return odd

@dataclass
class ZoneAlarm:
    polygon: list
    dwell: float = 5.0           # seconds inside before the alarm
    grace: float = 1.0           # a gap shorter than this does not reset the clock
    cooldown: float = 30.0       # silence after an alarm for the same track
    def __post_init__(self): self.state = {}
    def update(self, t, tracks):                                       # tracks: {id: ground contact point}
        events = []
        for i, p in tracks.items():
            if not inside(p, self.polygon): continue
            s = self.state.setdefault(i, dict(since=t, last=t, alarm=-1e9))
            if t - s["last"] > self.grace: s["since"] = t              # really left and came back
            s["last"] = t
            if t - s["since"] >= self.dwell and t - s["alarm"] >= self.cooldown:
                s["alarm"] = t; events.append((round(t, 1), i))
        self.state = {i: s for i, s in self.state.items() if t - s["last"] < 60}    # forget: no memory leak
        return events

zone = [(0, 0), (100, 0), (100, 100), (0, 100)]
alarm, naive, events, t = ZoneAlarm(zone), 0, [], 0.0
while t < 20:
    t += random.choice([.1, .1, .1, .3])                               # irregular arrival, as in real life
    tracks = {}
    if random.random() > .15: tracks[1] = (50 + random.gauss(0, 5), 50)             # stays, detector blinks
    if 8 < t < 10: tracks[2] = (50, 20)                                             # just passing through
    naive += len(tracks); events += alarm.update(t, tracks)
print(f"one message per detection: {naive}; with the rule: {events}")
```

Per eseguirlo: `python learn.py run 26`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
queue=None after one minute the result is 40.03 s old, frames dropped 0
queue=1    after one minute the result is  0.10 s old, frames dropped 1199
one message per detection: 119; with the rule: [(5.4, 1)]
```

## In produzione

Usa la decodifica hardware (NVDEC, VAAPI) e tieni i frame sulla GPU, perché le copie avanti e indietro costano più del modello. Se gli stream sono tanti, raggruppa in un unico batch i frame di telecamere diverse. Monitora ogni telecamera: ultimo frame ricevuto, ritardo, immagine nera, sfocata o spostata. Conserva solo quello che serve, cioè brevi clip intorno agli eventi, con una scadenza. Le norme sulla videosorveglianza vanno verificate **prima** dell'installazione.

## Errori tipici

- **Nessuna riconnessione.** Gli stream RTSP cadono. Senza retry con attesa crescente, il sistema si fermerà di domenica.
- **Buffer nascosti.** Anche la libreria di acquisizione ha la sua coda: leggi in un processo dedicato e tieni solo l'ultimo frame.
- **Una telecamera lenta che blocca tutte le altre.** Tieni gli stream isolati tra loro.

## Esercizio: Ultimo frame disponibile e allarmi stabili

Costruisci i due componenti che servono per il video in tempo reale: un buffer condiviso tra thread che contiene sempre il frame più recente e un allarme a due soglie, che non si accende e si spegne di continuo quando il punteggio oscilla intorno a una delle due.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 26
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Con la webcam costruisci un avviso "sei alla scrivania da più di 50 minuti". **Hai finito quando** funziona per una giornata intera, resiste a tre scollegamenti della webcam e genera al massimo un falso avviso.

## Mettiti alla prova

**1. Il modello regge 10 fps, la telecamera ne invia 30. Che cosa fai?**

- **A.** Metti tutti i frame in coda
- **B.** Scarti i frame vecchi ed elabori sempre il più recente
- **C.** Abbassi la luminosità

<details>
<summary>Risposta</summary>

**B.** Con una coda senza limiti, dopo un minuto stai guardando quello che è successo 40 secondi fa.

</details>

**2. Un allarme si accende e si spegne di continuo. Come rimedi?**

- **A.** Con un modello più grande
- **B.** Con più telecamere
- **C.** Con una durata minima e due soglie diverse per attivarlo e disattivarlo

<details>
<summary>Risposta</summary>

**C.** L'isteresi impedisce che il rumore intorno a una soglia generi eventi.

</details>

## Per approfondire

- [Supervision: computer vision utilities](https://supervision.roboflow.com/latest/)
- [GStreamer documentation](https://gstreamer.freedesktop.org/documentation/)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 25. Dalla GPU ai dispositivi edge con ONNX](../25-onnx-edge/README.it.md) &nbsp;·&nbsp; [27. Drift: quando i dati cambiano →](../27-drift-monitoring/README.it.md)
