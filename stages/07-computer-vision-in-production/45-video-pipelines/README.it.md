[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Video dal vivo: dalle telecamere agli avvisi

Un sistema video vero deve reggere mesi di telecamere che si spengono e reti che cadono, e mandare un solo avviso utile. Costruisci i pezzi che una demo non ha: code, tempi, zone, regole, riconnessione.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/45-video-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-pipelines)

## A cosa serve

Hai un detector, un tracker, e una demo che analizza un file video. Tutti applaudono. Poi il magazzino la installa davvero:

- dopo un'ora il sistema segnala cose successe venti minuti prima;
- sul telefono della responsabile arrivano 4.000 messaggi "persona rilevata";
- domenica notte il router si riavvia, e lunedì nessuna telecamera funziona più.

Il modello non c'entra. Manca tutto quello che gli sta intorno.

Nessuno vuole sapere "persona, 0,87" trenta volte al secondo. Vuole **un** messaggio quando qualcuno resta in una zona vietata per più di cinque secondi, e lo vuole subito, anche tra sei mesi.

In questa lezione costruisci quei pezzi. Non serve nessuna GPU: sono regole, orologi e code. È la parte che trasforma un modello in un prodotto, e quella che nei colloqui distingue chi ha già messo un sistema in funzione.

## Come funziona

### Le fasi

![Dalle foto a un solo messaggio utile](figures/pipeline.it.svg)

*Ogni fase lavora per conto suo e passa il risultato alla successiva.*

Una telecamera di rete invia un flusso compresso, di solito con un protocollo chiamato **RTSP**. La **decodifica** lo trasforma in immagini, che in questo campo si chiamano **frame**. Poi arrivano modello e tracking, che conosci. Le ultime due fasi, regole e avviso, sono quelle nuove.

### Le code e il ritardo

Tra una fase e l'altra c'è una **coda**, un posto dove i frame aspettano. Se la telecamera ne manda 30 al secondo e il modello ne elabora 10, ogni secondo se ne accumulano 20. Dopo un minuto quanto è vecchio il frame che stai guardando?

$$\text{ritardo} = 60 \times \left(1 - \frac{10}{30}\right) = 40 \text{ secondi}$$

![Senza un limite, il ritardo cresce per sempre](figures/delay.it.svg)

*Con la coda illimitata prima o poi finisce anche la memoria.*

La soluzione è una coda con **un posto solo**: quando arriva un frame nuovo, quello vecchio si butta. Sembra uno spreco, ma dal vivo conta l'immagine di adesso.

Vale il contrario quando analizzi un archivio registrato. Lì nessuno ha fretta e ogni frame può contare: si rallenta la lettura, e non si butta niente. Decidi quale dei due casi è il tuo **prima** di scrivere il codice.

### L'ora dello scatto

Ogni frame deve portare con sé il momento in cui è stato ripreso, il **timestamp**. Tutte le durate e le velocità si calcolano da lì.

![I frame persi falsano ogni conteggio](figures/clock.it.svg)

*Contare i frame funziona solo se arrivano tutti. Non arrivano mai tutti.*

### Dagli stati agli eventi

Il detector dà uno **stato** per ogni frame: "la persona c'è". A chi riceve gli avvisi serve un **evento**: "è successo qualcosa". Per passare dall'uno all'altro servono tre tempi:

- **permanenza:** quanto deve durare prima di avvisare;
- **tolleranza:** quale vuoto si può ignorare, perché è un errore del detector;
- **pausa:** per quanto tempo tacere dopo un avviso.

![I piccoli vuoti non azzerano il tempo, i passaggi brevi non contano](figures/alarm.it.svg)

*Ogni barretta è un frame in cui la persona è stata vista. Il risultato è un avviso solo.*

## Scriviamo il codice

### Passo 1: la coda

Simuliamo una telecamera da 30 frame al secondo e un modello che impiega 100 millisecondi. `room` è il numero di posti in coda.

```python
import random
from collections import deque
from dataclasses import dataclass, field

def simulate(seconds, camera_fps, model_ms, room):
    """A camera that never stops and a model that is slower. room: how many frames can wait"""
    waiting, free_at, delays, lost = deque(), 0.0, [], 0
    for n in range(int(seconds * camera_fps)):
        now = n / camera_fps
        while waiting and free_at <= now:                        # the model is free: next frame
            shot = waiting.popleft()
            free_at = max(free_at, shot) + model_ms / 1000
            delays.append(free_at - shot)                        # age of the photo at the answer
        if len(waiting) == room:
            waiting.popleft(); lost += 1                         # throw away the oldest one
        waiting.append(now)
    return delays, lost

for name, room in (("no limit", 10**9), ("1 place", 1)):
    delays, lost = simulate(60, 30, 100, room)
    print(f"queue with {name:<9} after a minute the answer is {delays[-1]:5.2f} s old,",
          f"{lost} frames thrown away")
```
```text
queue with no limit  after a minute the answer is 40.03 s old, 0 frames thrown away
queue with 1 place   after a minute the answer is  0.10 s old, 1199 frames thrown away
```

40 secondi contro un decimo. I 1.199 frame buttati non mancano a nessuno: ne restano 10 al secondo, sempre freschi.

### Passo 2: contare o guardare l'orologio

Una persona resta 10 secondi. La telecamera dovrebbe mandare 10 frame al secondo, ma la rete ne perde alcuni.

```python
random.seed(0)
arrivals, now = [], 0.0
while now < 10:                                                  # a person stays for 10 seconds
    arrivals.append(now)
    now += 0.1 if random.random() < 0.7 else 0.35                # sometimes frames get lost

by_counting = (len(arrivals) - 1) / 10                           # "the camera does 10 a second"
by_clock = arrivals[-1] - arrivals[0]
print(f"real 10 s | counting frames {by_counting:.1f} s | with the clock {by_clock:.1f} s")
```
```text
real 10 s | counting frames 5.0 s | with the clock 10.0 s
```

Contando i frame la durata si dimezza, e una velocità calcolata allo stesso modo raddoppia. Un'auto a 50 all'ora diventa una a 100.

### Passo 3: dentro o fuori

Le zone si disegnano come poligoni sull'immagine. Per sapere se un punto è dentro c'è un trucco antico: si traccia una riga verso destra e si contano gli incroci con il bordo. **Dispari vuol dire dentro, pari fuori.** Provalo con un dito su un disegno.

```python
def inside(point, zone):
    """Draw a line to the right: if it crosses the border an odd number of times, we are inside"""
    x, y, odd = *point, False
    for (x1, y1), (x2, y2) in zip(zone, zone[1:] + zone[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            odd = not odd
    return odd

def feet(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, y2                                 # where the person touches the ground

zone = [(100, 200), (400, 200), (500, 400), (50, 400)]           # drawn on the floor, in pixels
person = (380, 60, 440, 230)                                     # x1, y1, x2, y2
middle = ((person[0] + person[2]) / 2, (person[1] + person[3]) / 2)
print("center inside:", inside(middle, zone), "| feet inside:", inside(feet(person), zone))
```
```text
center inside: False | feet inside: True
```

![Dove si trova una persona lo dicono i piedi, non il centro del box](figures/zone.it.svg)

*La zona è disegnata sul pavimento, quindi bisogna usare il punto che tocca il pavimento.*

### Passo 4: la regola

`ZoneAlarm` ricorda per ogni persona da quando è dentro (`since`), quando è stata vista l'ultima volta (`last`) e l'ultimo avviso. Il numero della persona arriva dal tracker.

La penultima riga cancella chi non si vede da un minuto. Senza, dopo qualche mese il programma avrebbe in memoria milioni di persone.

```python
@dataclass
class ZoneAlarm:
    zone: list
    stay: float = 5.0                                            # seconds inside before the alarm
    gap: float = 1.0                                             # shorter absences do not count
    pause: float = 30.0                                          # silence after an alarm
    people: dict = field(default_factory=dict)

    def update(self, now, tracks):
        """tracks: {number of the person: box}. Returns who has just triggered the alarm"""
        alarms = []
        for who, box in tracks.items():
            if not inside(feet(box), self.zone): continue
            p = self.people.setdefault(who, {"since": now, "last": now, "alarm": -1e9})
            if now - p["last"] > self.gap: p["since"] = now      # really left, then came back
            p["last"] = now
            if now - p["since"] >= self.stay and now - p["alarm"] >= self.pause:
                p["alarm"] = now
                alarms.append(who)
        self.people = {w: p for w, p in self.people.items() if now - p["last"] < 60}
        return alarms

random.seed(1)
rule, messages, alarms, now = ZoneAlarm(zone), 0, [], 0.0
while now < 20:
    now += random.choice([0.1, 0.1, 0.1, 0.3])
    tracks = {}
    if random.random() > 0.15:                                 # the detector misses 15% of frames
        tracks[1] = (250 + random.gauss(0, 5), 150, 300, 300)    # stays the whole time
    if 8 < now < 10: tracks[2] = (300, 150, 350, 320)            # just passing through
    messages += len(tracks)
    alarms += [(round(now, 1), who) for who in rule.update(now, tracks)]
print(f"one message per detection: {messages} | with the rule: {alarms}")
```
```text
one message per detection: 114 | with the rule: [(5.3, 1)]
```

Da 114 messaggi a uno solo, dopo 5,3 secondi. La seconda persona, che attraversava e basta, non ha generato niente.

### Passo 5: riconnettersi

Le telecamere si spengono e le reti cadono. Il programma deve riprovare, ma non all'impazzata. Aspetta un secondo, poi due, poi quattro, fino a un massimo di un minuto: si chiama **exponential backoff**.

```python
def reconnect(back_at, wait=1.0, longest=60.0):
    """The camera is off and comes back after back_at seconds. Double the wait at each failure"""
    now, tries = 0.0, 0
    while True:
        tries += 1
        if now >= back_at: return now, tries
        now += wait
        wait = min(wait * 2, longest)

for name, off in (("a short drop", 3), ("router restarted", 90), ("a whole night", 8 * 3600)):
    now, tries = reconnect(off)
    print(f"{name:<17} {tries:>4} attempts, back {now - off:>4.0f} s after the camera")
```
```text
a short drop         3 attempts, back    0 s after the camera
router restarted     8 attempts, back   33 s after the camera
a whole night      486 attempts, back    3 s after the camera
```

Un'interruzione breve si recupera subito, una notte intera costa solo 486 tentativi. E lunedì mattina tutto funziona.

### Passo 6: quante telecamere per GPU

Una GPU lavora meglio su gruppi di foto. I tempi qui sono di esempio: 4 millisecondi fissi per ogni gruppo, più 1,5 per foto.

```python
def cameras(batch, fixed=4.0, each=1.5, wanted=10):
    """Cameras at 10 photos a second, if a group of photos costs fixed + each * batch ms"""
    return int(1000 / (fixed + each * batch) * batch / wanted)

for batch in (1, 4, 8, 16):
    print(f"groups of {batch:>2}: {cameras(batch):>3} cameras on the same GPU")
```
```text
groups of  1:  18 cameras on the same GPU
groups of  4:  40 cameras on the same GPU
groups of  8:  50 cameras on the same GPU
groups of 16:  57 cameras on the same GPU
```

![Telecamere seguite da una sola GPU](figures/together.it.svg)

*Mettendo insieme i frame di telecamere diverse, la stessa GPU ne segue il triplo.*

Oltre 8 il guadagno si riduce, mentre cresce l'attesa per riempire il gruppo. Meglio fissare un tempo massimo: si parte quando il gruppo è pieno **oppure** dopo 20 millisecondi.

Per eseguirlo: `python learn.py run 45`.

## In produzione

### Leggere uno stream vero

Per una o due telecamere va bene OpenCV. Il frame si legge in un **thread separato**, cioè in una parte del programma che gira in contemporanea al resto e tiene solo l'ultimo:

```python
import threading, time
import cv2

class Camera(threading.Thread):
    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.latest = url, None

    def run(self):
        wait = 1
        while True:
            video = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while video.isOpened():
                ok, frame = video.read()
                if not ok: break
                self.latest, wait = (time.time(), frame), 1       # overwrite: one place only
            video.release()
            time.sleep(wait); wait = min(wait * 2, 60)
```

L'ora qui è quella di arrivo, che è un'approssimazione accettabile per molti usi. Se devi misurare velocità o confrontare telecamere diverse, usa il timestamp dello stream e sincronizza gli orologi con NTP.

### Un caso, dall'inizio alla fine

Un magazzino vuole un avviso quando qualcuno cammina nella corsia dei muletti. Il caso e i numeri sono inventati, ma le tappe sono quelle di un progetto vero.

1. **Scrivere la regola a parole, con chi lavora lì.** "Una persona a piedi nella corsia per più di 3 secondi, mentre un muletto è in movimento". Senza la seconda parte arriverebbe un avviso ogni volta che qualcuno attraversa a corsia vuota.
2. **Disegnare la zona** su un'immagine della telecamera, stando un po' dentro ai bordi: i box tremano di qualche pixel, e chi cammina accanto alla corsia non deve entrarci per sbaglio.
3. **Due settimane in silenzio.** Il sistema registra 61 eventi. Rivisti con il responsabile, 38 sono veri. Dei 23 falsi, 15 vengono dalla stessa telecamera, dove un riflesso sul pavimento sembra una persona.
4. **Correggere il punto giusto.** Si aggiungono al training 200 foto di quel riflesso. La permanenza passa da 3 a 4 secondi. I falsi scendono a 5 in due settimane.
5. **Accendere gli avvisi**, con un pulsante "non era vero" accanto a ognuno. Ogni pressione diventa un esempio per il training successivo.

Il modello è cambiato una volta sola. Quasi tutto il miglioramento è venuto dal guardare gli eventi, uno per uno.

### Quando le telecamere sono tante

Con dieci o più, la decodifica diventa la fase più pesante. Gli strumenti per gestirla:

- **GStreamer** costruisce la pipeline collegando blocchi già pronti: ricezione, decodifica, resize. Fa lavorare i circuiti di decodifica della GPU o del processore;
- **DeepStream**, di NVIDIA, si basa su GStreamer e aggiunge modello con TensorRT, tracking e gruppi di frame da più telecamere, tutto sulla GPU. È quello che molti annunci chiedono insieme a Jetson.

```bash
gst-launch-1.0 rtspsrc location=rtsp://camera/stream latency=100 ! rtph264depay ! h264parse \
  ! avdec_h264 ! videoconvert ! videoscale ! video/x-raw,width=640,height=360 \
  ! queue max-size-buffers=1 leaky=downstream ! fakesink
```

Riconosci la nostra coda? `max-size-buffers=1 leaky=downstream`: un posto solo, si butta il vecchio.

La regola generale: **tieni i frame sulla GPU** dall'inizio alla fine. Copiarli avanti e indietro può costare più del modello.

### Controllare le telecamere, non solo il modello

Una telecamera che non manda niente non genera errori. Genera silenzio, che sembra "tutto tranquillo".

| Che cosa controllare | Come |
|---|---|
| È viva? | Secondi dall'ultimo frame |
| È in ritardo? | Ora attuale meno ora dello scatto |
| Vede qualcosa? | Luminosità media, immagine sempre uguale |
| È a fuoco? | Quantità di contorni nell'immagine |
| È stata spostata? | Confronto con una foto di riferimento |

L'ultimo caso è il più subdolo: basta un colpo di scopa, e la zona vietata finisce disegnata sul muro.

### Se il programma stesso si ferma

Un sistema che gira per mesi prima o poi si blocca, per un aggiornamento, un disco pieno o un errore mai visto. Tre difese semplici:

- un **guardiano** esterno (systemd, Docker con riavvio automatico) che lo fa ripartire;
- un **battito**: ogni minuto il programma segnala "sono vivo" a un servizio esterno, che avvisa se il segnale manca. Chi è bloccato non può dirtelo da solo;
- lo **stato** importante salvato su disco: zone, avvisi già inviati, versione del modello. Così al riavvio non manda di nuovo gli stessi messaggi.

### Che cosa conservare

Le regole sulla videosorveglianza vanno verificate **prima** dell'installazione, con chi si occupa di privacy e, sul lavoro, con le rappresentanze dei lavoratori. In pratica:

- tieni gli eventi, non i video interi;
- salva brevi clip intorno all'evento, con una scadenza e la cancellazione automatica;
- se non serve riconoscere le persone, sfoca i volti prima di salvare;
- registra chi ha guardato che cosa.

### Il numero che conta

Per chi usa il sistema la mAP non vuol dire niente. Contano **falsi avvisi per telecamera al giorno** ed **eventi veri mancati**. Con più di qualche falso avviso al giorno, dopo una settimana nessuno li guarda più.

Prima di accendere gli avvisi, fai girare tutto in silenzio per due settimane. Rivedi gli eventi con chi conosce il posto e regola i tre tempi. Spesso si migliora di più così che cambiando modello.

## Errori tipici

- **Code nascoste.** Anche la libreria che legge lo stream ne ha una. Se leggi lentamente, il ritardo si accumula lì dentro, dove non lo vedi.
- **Una telecamera lenta che blocca le altre.** Ogni stream deve avere il suo thread o processo.
- **Orologi diversi.** Due telecamere sfasate di tre secondi fanno sembrare la stessa persona in due posti.
- **Zone disegnate alla risoluzione sbagliata.** Se il modello lavora a 640 e la zona è disegnata a 1920, non coincidono. Salva i poligoni in percentuale dell'immagine.
- **Identità che cambiano.** Quando il tracker assegna un numero nuovo alla stessa persona, il tempo riparte da zero. Misura quanto succede.
- **Prove solo di giorno e solo per un'ora.** Alba, pioggia, fari, ragnatele davanti all'obiettivo: gli errori arrivano di notte.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Frame | Una singola immagine del video |
| Stream | Un flusso di frame che arriva di continuo |
| RTSP | Il protocollo più usato dalle telecamere di rete |
| Decodifica | Trasformare i dati compressi in immagini |
| Coda | Il posto dove i frame aspettano la fase successiva |
| Backpressure | Che cosa si fa quando una fase è più lenta di quella prima |
| Timestamp | Il momento in cui il frame è stato ripreso |
| Evento | Un fatto che merita un avviso, ricavato da molti frame |
| Exponential backoff | Riprovare aspettando ogni volta il doppio |
| DeepStream | Lo strumento di NVIDIA per pipeline video su GPU |

## Esercizio: L'ultimo frame e un allarme che non lampeggia

Due pezzi che servono in ogni sistema video dal vivo: una coda con un posto solo, usata da due parti del programma insieme, e un interruttore che non si accende e spegne dieci volte al secondo.

- **`LatestFrame`** è il posto in cui la telecamera lascia i frame e il modello li prende. Se ne arriva uno nuovo, il vecchio si sovrascrive e si conta come perso. *Suggerimento: `with self._ready:` fa entrare una parte alla volta. `notify` sveglia chi aspetta, `wait_for` aspetta finché una condizione è vera.*
- **`Hysteresis`** si accende quando il valore resta sopra una soglia alta per un certo tempo, e si spegne quando resta sotto una soglia **più bassa**. Tra le due soglie non cambia niente: è ciò che evita lo sfarfallio. *Suggerimento: ricorda da quando la condizione per cambiare è vera. Se smette di esserlo anche una volta sola, si ricomincia da capo.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 45
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** La telecamera manda 25 frame al secondo, il modello ne elabora 20. Quanto ritardo c'è dopo un'ora con una coda senza limiti? *Suggerimento: ogni secondo di video costa 1,25 secondi di lavoro.*
2. **Quale coda serve.** Nel passo 1 prova con 5 e 30 posti. Quanto vale il ritardo a regime? *Suggerimento: guarda l'ultimo valore di `delays` e confrontalo con posti × 0,1.*
3. **Regolare i tempi.** Nel passo 4 porta gli errori del detector dal 15 al 60%. L'avviso arriva ancora? Quale parametro cambi? *Suggerimento: guarda quanto durano i vuoti più lunghi.*
4. **Una linea invece di una zona.** Scrivi una regola che conta chi attraversa una linea, con la direzione. *Suggerimento: controlla da che parte della linea sono i piedi adesso e prima.*

**Hai finito quando** hai costruito con la webcam un avviso "sei alla scrivania da più di 50 minuti" che funziona per una giornata intera, resiste a tre scollegamenti e dà al massimo un falso avviso.

## Mettiti alla prova

**1. La telecamera invia 30 frame al secondo e il modello ne elabora 10. Che cosa fai in un sistema di sorveglianza dal vivo?**

- **A.** Li metti tutti in coda
- **B.** Tieni solo il più recente e scarti gli altri
- **C.** Rallenti la telecamera con uno sleep

<details>
<summary>Risposta</summary>

**B.** Con la coda, dopo un minuto stai guardando quello che è successo 40 secondi prima.

</details>

**2. Come si misura da quanto tempo una persona è in una zona?**

- **A.** Contando i frame e dividendo per 30
- **B.** Con l'ora in cui il risultato arriva
- **C.** Con l'ora in cui ogni frame è stato ripreso

<details>
<summary>Risposta</summary>

**C.** I frame si perdono e il modello ha ritardi variabili. Solo l'ora dello scatto dice quando è successo.

</details>

**3. Quale punto del box usi per sapere se una persona è in una zona disegnata a terra?**

- **A.** Il punto in basso al centro, dove sono i piedi
- **B.** Il centro del box
- **C.** L'angolo in alto a sinistra

<details>
<summary>Risposta</summary>

**A.** Il centro è a mezz'aria: visto dalla telecamera cade più lontano di dove la persona sta davvero.

</details>

**4. Il detector perde la persona per mezzo secondo. Perché la regola non deve azzerare il tempo?**

- **A.** Perché altrimenti userebbe più memoria
- **B.** Perché i vuoti brevi sono quasi sempre errori del detector, e l'avviso non scatterebbe mai
- **C.** Perché la legge lo vieta

<details>
<summary>Risposta</summary>

**B.** Si accetta un vuoto fino a una certa durata, e solo oltre si considera la persona uscita.

</details>

**5. Perché raddoppiare l'attesa a ogni tentativo di riconnessione?**

- **A.** Per non sommergere di richieste una rete già in difficoltà, riprendendo comunque in fretta dopo un'interruzione breve
- **B.** Perché le telecamere lo impongono
- **C.** Per far durare di più l'hard disk

<details>
<summary>Risposta</summary>

**A.** Con cento telecamere che riprovano dieci volte al secondo, la rete non si riprende più.

</details>

## Per approfondire

- [Supervision: computer vision utilities](https://supervision.roboflow.com/latest/)
- [GStreamer documentation](https://gstreamer.freedesktop.org/documentation/)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 44. C++ per la computer vision: quello che serve davvero](../44-cpp-for-vision/README.it.md) &nbsp;·&nbsp; [46. Model serving: mettere un modello a disposizione di un'app →](../46-model-serving/README.it.md)
