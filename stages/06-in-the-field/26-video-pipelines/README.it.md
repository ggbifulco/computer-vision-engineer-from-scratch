[Computer Vision Engineer from scratch](../../../README.it.md) / [Sul campo](../README.it.md)

# Pipeline video in tempo reale

Code, fotogrammi persi e regole temporali: dal flusso all'evento.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines)

## Perché ti serve

Una demo analizza un file. Un sistema vero riceve dodici flussi per mesi, con reti instabili e telecamere che si spengono. E nessuno vuole "persona, 0,87" trenta volte al secondo: vuole **un** messaggio quando qualcuno resta in una zona vietata per più di cinque secondi.

## Come funziona

La pipeline ha fasi separate, collegate da code piccole: **cattura → decodifica → modello → tracking → regole → eventi**. Tre principi:

- **Contropressione**: se una fase è lenta si scartano i fotogrammi vecchi. Per la sorveglianza dal vivo la freschezza vale più della completezza; per l'analisi di un archivio è il contrario.
- **Orario di cattura**: ogni fotogramma porta l'istante in cui è stato ripreso. Durate e velocità si calcolano da lì, mai contando i fotogrammi.
- **Dagli stati agli eventi**: le regole temporali (persistenza, isteresi, pausa dopo un allarme) trasformano segnali rumorosi in pochi eventi affidabili.

## Costruiscilo

Prima il ritardo con una coda illimitata e con una da un solo posto. Poi una regola di zona con isteresi, su un segnale rumoroso.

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

Eseguilo: `python learn.py run 26`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
queue=None after one minute the result is 40.03 s old, frames dropped 0
queue=1    after one minute the result is  0.10 s old, frames dropped 1199
one message per detection: 119; with the rule: [(5.4, 1)]
```

## In produzione

Decodifica con l'hardware (NVDEC, VAAPI) e tieni i fotogrammi sulla GPU: le copie avanti e indietro costano più del modello. Per molti flussi raggruppa i fotogrammi di telecamere diverse in un unico batch. Sorveglia ogni telecamera: ultimo fotogramma ricevuto, ritardo, immagine nera, sfocata o spostata. Conserva solo ciò che serve: brevi spezzoni attorno agli eventi, con una scadenza. Le regole sulla videosorveglianza vanno verificate **prima** di installare.

## Dove si rompe

- **Riconnessione assente.** I flussi RTSP cadono. Senza tentativi con attesa crescente, il sistema muore di domenica.
- **Buffer nascosti.** Anche la libreria di cattura ha la sua coda: leggi in un processo dedicato e tieni l'ultimo.
- **Una telecamera lenta blocca tutte.** Isola i flussi tra loro.

## Esercizio: L'ultimo fotogramma, un allarme calmo

Costruisci i due pezzi che fanno funzionare il video dal vivo: uno spazio condiviso fra thread che contiene sempre il fotogramma più recente, e un allarme a due soglie che non lampeggia quando il punteggio oscilla attorno a una di esse.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 26
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Con la webcam costruisci un avviso "sei alla scrivania da più di 50 minuti". **È fatto quando** funziona per una giornata intera, sopravvive a tre scollegamenti della webcam e produce al massimo un falso avviso.

## Controlla di aver capito

**1. Il modello regge 10 fps, la camera ne invia 30. Che fai?**

- **A.** Li metti tutti in coda
- **B.** Scarti i fotogrammi vecchi ed elabori sempre il più recente
- **C.** Abbassi la luminosità

<details>
<summary>Risposta</summary>

**B.** Con una coda illimitata, dopo un minuto stai guardando 40 secondi fa.

</details>

**2. Un allarme scatta e si spegne di continuo. Rimedio?**

- **A.** Un modello più grande
- **B.** Più telecamere
- **C.** Persistenza minima e due soglie diverse per entrare e uscire

<details>
<summary>Risposta</summary>

**C.** L'isteresi impedisce che il rumore attorno a una soglia generi eventi.

</details>

## Per approfondire

- [Supervision: computer vision utilities](https://supervision.roboflow.com/latest/)
- [GStreamer documentation](https://gstreamer.freedesktop.org/documentation/)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 25. Dalla GPU al dispositivo: ONNX ed edge](../25-onnx-edge/README.it.md) &nbsp;·&nbsp; [27. Drift: accorgersi che il mondo è cambiato →](../27-drift-monitoring/README.it.md)
