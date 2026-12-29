[Computer Vision Engineer from scratch](../../../README.it.md) / [Azioni, 3D e robot](../README.it.md)

# Sensor fusion: telecamera, LiDAR, radar e IMU insieme

La telecamera sa in che direzione è un pedone, il radar sa a che distanza. Impari a combinarli in base a quanto sono affidabili, a calibrarli, a scartare le misure false e a usare quelle che arrivano in ritardo.

[English](README.md) · Italiano &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/33-sensor-fusion/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/sensor-fusion)

## A cosa serve

Un robot consegna pacchi sui marciapiedi. Davanti a lui attraversa una persona.

La **telecamera** la riconosce subito, e sa con precisione in che direzione si trova. Ma quanto è lontana? Dieci metri o tredici? Da una sola immagine è un'ipotesi.

Il **radar** sa benissimo la distanza, e anche la velocità. Ma in che direzione? Lì, più o meno. E che cos'è, una persona o un cestino? Non lo sa.

Il **LiDAR** misura con un laser migliaia di distanze precise. Costa di più, vede male nella nebbia, e non legge i cartelli.

L'**IMU** (accelerometro e giroscopio, come nel telefono) sente ogni movimento 100 o 1.000 volte al secondo. Ma chiudi gli occhi e cammina: dopo un minuto non sai più dove sei. Neanche lei.

Nessuno basta da solo, e ognuno fallisce in un momento **diverso**. La **sensor fusion** è il modo di unirli in una stima sola, migliore di ciascuno, che sa anche *quanto* è sicura. È alla base di auto, droni, robot, visori per la realtà aumentata.

## Come funziona

### Pesare per precisione

Due bilance danno 70,0 e 71,0 kg. La prima sbaglia di solito di 0,1 kg, la seconda di 1. Nessuno farebbe la media. Con due misure $a$ e $b$, che hanno varianza $\sigma_a^2$ e $\sigma_b^2$ (l'errore tipico al quadrato), la stima migliore è

$$x = a + K (b - a) \qquad K = \frac{\sigma_a^2}{\sigma_a^2 + \sigma_b^2}$$

A parole: parti da $a$ e spostati verso $b$ di una quota $K$. Se $a$ è molto incerta, $K$ è vicino a 1 e ti fidi di $b$. Se $a$ è precisa, quasi non ti muovi.

In due dimensioni l'incertezza ha una **forma**: un'ellisse. La formula è la stessa, con le matrici al posto dei numeri.

![Le incertezze di telecamera e radar](figures/ellipses.it.svg)

### Parlare la stessa lingua

Ogni sensore ha i suoi assi. "5 metri avanti" per il LiDAR sul tetto non è "5 metri avanti" per la telecamera dietro il parabrezza. Servono due informazioni, che insieme si chiamano **calibrazione estrinseca**: quanto un sensore è ruotato rispetto all'altro, $R$, e quanto è spostato, $t$.

$$p_{\text{telecamera}} = R \, p_{\text{lidar}} + t$$

![Punti del LiDAR sull'immagine](figures/overlay.it.svg)

*Il controllo più semplice che esista: disegna i punti sulla foto e guarda.*

### Prevedere e correggere

Con il tempo di mezzo, entra in gioco il **filtro di Kalman**, che hai già usato per il tracking. Ripete due mosse.

1. **Prevedi**: con l'IMU, dove dovrei essere un centesimo di secondo dopo? L'incertezza cresce.
2. **Correggi**: arriva una misura. La confronti con la previsione e ti sposti di una quota $K$. L'incertezza cala.

L'IMU è veloce ma deriva. Il GPS è lento e trema, ma non deriva. Sono complementari, e il filtro lo sfrutta da solo.

### Tre complicazioni vere

- Le misure a volte sono **false**, non solo imprecise. Vanno rifiutate.
- Un sensore può **sparire**. Il filtro continua, ma deve sapere che è sempre più incerto.
- Le misure arrivano **in ritardo**. Una rete neurale impiega 0,3 secondi a guardare una foto, e intanto il robot si è mosso.

## Scriviamo il codice

### Passo 1: un pedone, due sensori

Il pedone è a 20 metri. La telecamera sbaglia di 8 cm di lato e di un metro e mezzo in profondità. Il radar, il contrario.

```python
import numpy as np

def fuse(a, Pa, b, Pb):
    """Two estimates and their uncertainty -> one. Each counts as much as it is precise"""
    K = Pa @ np.linalg.inv(Pa + Pb); return a + K @ (b - a), Pa - K @ Pa

def spread(P): return [f"{v:.2f}" for v in np.sqrt(np.diag(P))]

rng = np.random.default_rng(0); true = np.array([0.5, 20.0])      # a pedestrian: 20 m ahead
camera = np.diag([0.08, 1.5]) ** 2                               # good sideways, poor in depth
radar = np.diag([1.0, 0.15]) ** 2                                # the opposite
one, P = fuse(np.zeros(2), camera, np.zeros(2), radar)
print("typical error (sideways, ahead) in metres:")
print("camera", spread(camera), "| radar", spread(radar), "| together", spread(P))

errors = {"camera": [], "radar": [], "average": [], "weighted": []}
for _ in range(4000):
    c = rng.multivariate_normal(true, camera); r = rng.multivariate_normal(true, radar)
    for k, v in (("camera", c), ("radar", r), ("average", (c + r) / 2),
                 ("weighted", fuse(c, camera, r, radar)[0])):
        errors[k].append(np.linalg.norm(v - true))
print({k: f"{np.mean(v):.2f} m" for k, v in errors.items()})
```
```text
typical error (sideways, ahead) in metres:
camera ['0.08', '1.50'] | radar ['1.00', '0.15'] | together ['0.08', '0.15']
{'camera': '1.20 m', 'radar': '0.83 m', 'average': '0.79 m', 'weighted': '0.15 m'}
```

Insieme sono precisi **quanto il migliore dei due in ogni direzione**: 0,15 metri. La media semplice fa 0,79, quasi come il radar da solo: unire male due sensori può non servire a niente.

### Passo 2: mezzo grado

Proiettiamo un punto del LiDAR sull'immagine. Poi sbagliamo apposta la calibrazione: mezzo grado di rotazione, oppure due centimetri di spostamento.

```python
def turn(yaw, pitch=0.0, roll=0.0):
    """A rotation, from three angles in degrees: left-right, up-down, sideways tilt"""
    y, p, r = np.radians([yaw, pitch, roll]); c, s = np.cos, np.sin
    Ry = np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]])
    Rx = np.array([[1, 0, 0], [0, c(p), -s(p)], [0, s(p), c(p)]])
    return Ry @ Rx @ np.array([[c(r), -s(r), 0], [s(r), c(r), 0], [0, 0, 1]])

R, t = turn(2, -3, 1), np.array([0.05, -0.30, 0.10])           # where the lidar is, for the camera
def to_pixels(points, R, t, f=1000):
    """Lidar points in metres -> camera axes -> pixels of a 1920 x 1080 image"""
    q = points @ R.T + t; return f * q[:, :2] / q[:, 2:] + (960, 540)

for far in (5, 20, 60):
    p = np.array([[0.0, 0, far]]); good = to_pixels(p, R, t)
    bent = np.linalg.norm(to_pixels(p, turn(2.5, -3, 1), t) - good)
    moved = np.linalg.norm(to_pixels(p, R, t + (0.02, 0, 0)) - good)
    print(f"at {far:2} m: half a degree wrong {bent:.1f} pixels, 2 centimetres wrong {moved:.1f}")
```
```text
at  5 m: half a degree wrong 8.6 pixels, 2 centimetres wrong 3.9
at 20 m: half a degree wrong 8.7 pixels, 2 centimetres wrong 1.0
at 60 m: half a degree wrong 8.7 pixels, 2 centimetres wrong 0.3
```

Due errori con due firme diverse. La posizione sbagliata si nota da vicino e svanisce in lontananza. La rotazione sbagliata vale circa 9 pixel **ovunque**, e a 60 metri un pedone intero è largo una decina di pixel: il punto del laser finisce sul muro dietro.

Quindi, quando controlli una calibrazione, guarda gli oggetti lontani.

### Passo 3: trovare la calibrazione

Si mostra a entrambi i sensori un pannello con quattro angoli ben visibili, in posti diversi. Si ottengono coppie di punti 3D corrispondenti. L'algoritmo di Kabsch trova la rotazione e lo spostamento che le fanno combaciare meglio.

```python
def align(a, b):
    """The rotation and shift that best bring points a onto points b (Kabsch)"""
    ca, cb = a.mean(0), b.mean(0); U, _, V = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]); R = V.T @ D @ U.T; return R, cb - R @ ca

def angle(A, B): return np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))

for boards in (1, 5, 20):                                        # a board shown in several places
    found = []
    for _ in range(200):
        centre = rng.uniform((-3, -1, 4), (3, 1, 12), (boards, 1, 3))
        corners = (centre + rng.uniform(-0.5, 0.5, (boards, 4, 3))).reshape(-1, 3)
        seen_l = corners + rng.normal(0, 0.02, corners.shape)
        seen_c = corners @ R.T + t + rng.normal(0, 0.02, corners.shape)
        found.append(angle(R, align(seen_l, seen_c)[0]))
    print(f"{boards:2} positions of the board: rotation wrong by {np.mean(found):.2f} degrees")
```
```text
 1 positions of the board: rotation wrong by 4.67 degrees
 5 positions of the board: rotation wrong by 0.36 degrees
20 positions of the board: rotation wrong by 0.13 degrees
```

Con un solo posto l'errore è di quasi 5 gradi: inutilizzabile. Con venti posti, 0,13. Conta soprattutto che siano **sparsi**: vicino, lontano, a sinistra, in alto. Quattro punti raccolti in un angolo non dicono nulla su come girano gli altri.

### Passo 4: l'accelerometro e il GPS

Un robot si muove lungo una strada per un minuto. L'accelerometro ha un piccolo difetto costante, 0,05 m/s², come tutti quelli economici.

```python
dt = 0.01; T = np.arange(0, 60, dt)                              # a robot, for one minute
accel = 0.6 * np.sin(T / 3) + 0.3 * np.sin(T * 1.1)
speed = np.cumsum(accel) * dt; place = np.cumsum(speed) * dt
imu = accel + 0.05 + rng.normal(0, 0.2, len(T))                  # 100 times a second, slightly off
blind = np.cumsum(np.cumsum(imu) * dt) * dt
every = 50; gps = place + rng.normal(0, 1.0, len(T))           # twice a second, one metre of noise
lost = {f"{s} s": f"{abs(blind - place)[s * 100 - 1]:.0f} m" for s in (5, 20, 60)}
print("accelerometer alone:", lost)
print(f"GPS alone: {abs(gps - place)[::every].mean():.2f} m on average, twice a second")
```
```text
accelerometer alone: {'5 s': '1 m', '20 s': '10 m', '60 s': '93 m'}
GPS alone: 0.73 m on average, twice a second
```

Da 1 metro dopo 5 secondi a 93 dopo un minuto. Per arrivare alla posizione si somma due volte, e un errore costante $b$ diventa $\frac{1}{2} b t^2$. Il GPS invece sbaglia sempre uguale, ma parla due volte al secondo e in mezzo tace.

### Passo 5: insieme

Il filtro prevede con l'accelerometro e corregge con il GPS. Nello stato teniamo tre numeri: posizione, velocità e, idea decisiva, **il difetto dell'accelerometro**.

```python
def kalman(gps, know_bias=True, gate=None, use=lambda i: True, r=1.0):
    """State: place, speed, error of the accelerometer. Predicts always, corrects with GPS"""
    F = np.array([[1, dt, -dt * dt / 2], [0, 1, -dt], [0, 0, 1]]); H = np.array([[1.0, 0, 0]])
    Q = np.diag([1e-8, (0.2 * dt) ** 2, 1e-10]); x = np.zeros(3)
    P = np.diag([1.0, 1.0, 0.1**2 if know_bias else 1e-12]); out, thrown = [], 0
    for i in range(len(T)):
        x = F @ x + np.array([dt * dt / 2, dt, 0]) * imu[i]; P = F @ P @ F.T + Q
        if i % every == 0 and use(i):
            miss = gps[i] - x[0]; S = P[0, 0] + r**2             # how far it could reasonably be
            if gate and miss**2 / S > gate: thrown += 1
            else: K = P[:, 0] / S; x = x + K * miss; P = P - np.outer(K, H @ P)
        out.append(x.copy())
    return np.array(out), thrown

for name, know in (("ignoring the sensor's error", False), ("estimating it too", True)):
    est, _ = kalman(gps, know); print(f"fused, {name}: {abs(est[:, 0] - place).mean():.2f} m")
print(f"error of the accelerometer: true 0.050, estimated {est[-1, 2]:.3f}")
```
```text
fused, ignoring the sensor's error: 1.47 m
fused, estimating it too: 0.32 m
error of the accelerometer: true 0.050, estimated 0.051
```

![Gli errori a confronto](figures/drift.it.svg)

Il filtro che finge che l'accelerometro sia perfetto fa **peggio del GPS da solo**: 1,47 metri contro 0,73. Quello che ne stima il difetto scende a 0,32. E lo trova davvero: 0,051 contro 0,050. Nessuno glielo ha detto, l'ha capito dal fatto che le previsioni finivano sempre dalla stessa parte.

La regola generale: un filtro è buono quanto è onesta la sua descrizione degli errori.

### Passo 6: bugie e gallerie

Vicino ai palazzi il segnale GPS rimbalza, e la posizione salta di 25 metri. Il **gate** chiede: *questa misura è plausibile, visto quanto sono incerto?* Il confronto si fa in unità di incertezza: errore al quadrato diviso varianza. Oltre 9, cioè tre volte l'errore tipico, si rifiuta.

```python
bad = gps.copy(); jump = (T % 10 > 4) & (T % 10 < 5)             # near tall buildings
bad[jump] += 25
for name, gate in (("believing everything", None), ("with a gate", 9)):
    est, thrown = kalman(bad, gate=gate)
    print(f"{name}: {abs(est[:, 0] - place).mean():.2f} m on average, "
          f"at worst {abs(est[:, 0] - place).max():.1f} m, {thrown} measures refused")
tunnel = lambda i: not 30 <= T[i] < 45
est, _ = kalman(gps, use=tunnel); worst = abs(est[:, 0] - place)[(T >= 30) & (T < 45)].max()
print(f"15 seconds in a tunnel, without GPS: at worst {worst:.1f} m")
```
```text
believing everything: 1.39 m on average, at worst 11.6 m, 0 measures refused
with a gate: 0.35 m on average, at worst 2.0 m, 6 measures refused
15 seconds in a tunnel, without GPS: at worst 3.0 m
```

![Con e senza gate](figures/gate.it.svg)

Senza gate, l'errore peggiore è di quasi 12 metri: il robot è in mezzo alla strada. Con il gate, 2.

E in galleria, 15 secondi senza GPS, si perdono solo 3 metri, perché il difetto dell'accelerometro era già stato stimato. Il filtro **sa** di essere più incerto:

![L'incertezza in galleria](figures/band.it.svg)

*La fascia contiene la posizione vera circa 95 volte su 100. Il robot può usarla: se supera la larghezza del marciapiede, rallenta.*

### Passo 7: una misura vecchia

Una telecamera riconosce un cartello e dà una posizione precisa a 5 centimetri. Ma la rete impiega 0,3 secondi. Quando il risultato arriva, parla del passato.

```python
late = np.roll(place, 30) + rng.normal(0, 0.05, len(T))          # a camera: precise, 0.3 s late
late[:30] = 0
def follow(delay):
    """Corrects the state of `delay` steps ago, then replays the accelerometer up to now"""
    x, P, err, hist = np.zeros(3), np.diag([1.0, 1, 0.01]), [], []
    F = np.array([[1, dt, -dt * dt / 2], [0, 1, -dt], [0, 0, 1]]); Q = np.diag([1e-8, 4e-6, 1e-10])
    push = np.array([dt * dt / 2, dt, 0])
    for i in range(len(T)):
        x = F @ x + push * imu[i]; P = F @ P @ F.T + Q; hist.append((x, P))
        if i % 10 == 0 and i > 100:
            x, P = hist[i - delay]; K = P[:, 0] / (P[0, 0] + 0.05**2)
            x = x + K * (late[i] - x[0]); P = P - np.outer(K, P[0]); hist[i - delay] = (x, P)
            for j in range(i - delay + 1, i + 1):
                x = F @ x + push * imu[j]; P = F @ P @ F.T + Q; hist[j] = (x, P)
        err.append(abs(x[0] - place[i]))
    return np.mean(err[300:])

print(f"used as if it were from now: {follow(0):.2f} m")
print(f"used at the moment it was taken: {follow(30):.2f} m")
```
```text
used as if it were from now: 0.61 m
used at the moment it was taken: 0.02 m
```

![Tornare indietro e ripetere](figures/late.it.svg)

Il sensore più preciso di tutti, usato come se fosse di adesso, sbaglia di 0,61 metri. Usato **al momento dello scatto**, 0,02: trenta volte meglio, senza cambiare sensore. Il filtro conserva gli ultimi stati, torna a quello giusto, corregge, e ripete le mosse dell'accelerometro fino a ora.

Per eseguirlo: `python learn.py run 33`.

## In produzione

### In quale punto unire

| Fusione | Che cosa si unisce | Vantaggio | Svantaggio |
|---|---|---|---|
| Tardiva (*late*) | Gli oggetti trovati da ogni sensore | Se uno si rompe gli altri vanno avanti; facile da capire | Un oggetto che nessuno vede bene si perde |
| Intermedia | Le feature delle reti, spesso in una vista dall'alto (*BEV*) | I risultati migliori sui benchmark | Serve molto più training, con dati sincronizzati |
| Precoce (*early*) | I dati grezzi: punti colorati con i pixel | Nessuna informazione persa | Molto sensibile alla calibrazione |

Parti dalla tardiva. Funziona con i detector che hai già, e ogni pezzo si può provare da solo.

### Non riscrivere il filtro

Lo scrivi una volta per capirlo. Poi in un robot si usa un pacchetto collaudato. In **ROS 2**, l'ambiente più comune in robotica, `robot_localization` fa quello che hai fatto tu, in tre dimensioni.

```yaml
ekf_filter_node:
  ros__parameters:
    frequency: 50.0
    two_d_mode: true                  # a robot on the ground: ignores height and tilt
    odom_frame: odom
    base_link_frame: base_link
    world_frame: odom
    odom0: /wheel/odometry            # which fields to use: x y z, roll pitch yaw,
    odom0_config: [false, false, false, false, false, false,    # their speeds,
                   true,  true,  false, false, false, true,     # and accelerations
                   false, false, false]
    imu0: /imu/data
    imu0_config: [false, false, false, false, false, true,
                  false, false, false, false, false, true,
                  true,  false, false]
    imu0_remove_gravitational_acceleration: true
    odom0_twist_rejection_threshold: 4.0      # the gate, in units of uncertainty
```

Gli angoli non si comportano come i numeri normali: 359° e 1° distano 2, non 358. Per questo i filtri veri sono versioni *estese* (EKF) o basate su quaternioni. È il motivo principale per non farlo in casa.

### Il tempo prima di tutto

1. L'orario si mette **quando il sensore misura**, non quando il messaggio arriva.
2. Tutti sullo stesso orologio (PTP, oppure un segnale elettrico comune).
3. Un LiDAR rotante impiega 100 ms a fare un giro. A 50 km/h, l'auto si sposta di 1,4 metri tra il primo e l'ultimo punto: le nuvole vanno *raddrizzate* con l'IMU.

### Calibrare e restare calibrati

- **Intrinseca**: le lenti di ogni telecamera, con una scacchiera.
- **Estrinseca**: tra i sensori, come nel passo 3.
- **Controllo continuo**: i bordi degli oggetti nel LiDAR devono cadere sui bordi dell'immagine. Se la distanza media cresce, un supporto si è mosso.

Vibrazioni, caldo e urti spostano tutto. Metti il controllo nel sistema, non in un foglio da compilare, e scrivi nei log quando la calibrazione è stata cambiata: serve per capire, mesi dopo, perché una registrazione non torna.

### Decidere che cosa fare quando manca qualcosa

| Manca | Che cosa si può ancora fare |
|---|---|
| GPS | Continuare, con incertezza crescente e velocità ridotta |
| Telecamera | Fermarsi: nessuno sa che cosa sono gli ostacoli |
| Un LiDAR su due | Tornare alla base, lentamente |
| IMU | Fermarsi: tutto il resto dipende da lei |

Questa tabella si scrive **prima** e si prova staccando i cavi uno a uno.

### Verificare che il filtro non menta

Se il filtro dice "sono sicuro a 10 cm" e sbaglia di un metro, è peggio che non averlo. Il controllo: dividi ogni errore per l'incertezza dichiarata. Circa il 95% dei valori deve stare entro 2. Se sono molti meno, il filtro è troppo sicuro di sé, e finirà per rifiutare misure buone.

## Errori tipici

- **Il gate che chiude fuori la verità.** Il filtro sbaglia, rifiuta il GPS perché "troppo lontano", e sbaglia sempre di più. Dopo molti rifiuti di fila, riparti dal GPS.
- **Contare due volte la stessa prova.** Due detector sulla stessa immagine non sono due sensori. Se sbagliano insieme, il filtro diventa sicuro di una cosa falsa.
- **Assi scambiati.** Per la telecamera z è avanti, per il robot x è avanti. Metà dei problemi "strani" sono qui.
- **Una rotazione al contrario.** "Da LiDAR a telecamera" o "da telecamera a LiDAR"? Scrivilo nel nome della variabile.
- **Rumore scelto a caso.** Misuralo: lascia il robot fermo per dieci minuti e guarda quanto variano i sensori.
- **Provare solo con il sole.** La telecamera cede di notte, il LiDAR nella nebbia, il radar vicino al metallo. I casi in cui due cedono insieme sono quelli da cercare.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Sensor fusion | Unire più sensori in una stima sola |
| LiDAR | Un laser che misura migliaia di distanze |
| IMU | Accelerometro e giroscopio insieme |
| Covarianza | La forma e la grandezza dell'incertezza |
| Bias | Un errore costante di un sensore |
| Deriva (*drift*) | Un errore che cresce con il tempo |
| Calibrazione estrinseca | Rotazione e spostamento tra due sensori |
| Gate | La soglia oltre la quale una misura viene rifiutata |
| Distanza di Mahalanobis | Una distanza misurata in unità di incertezza |
| EKF | Il filtro di Kalman per movimenti che non sono in linea retta |
| BEV | Una rappresentazione della scena vista dall'alto |

## Esercizio: Un filtro onesto

Scrivi i pezzi di un filtro che unisce sensori diversi e sa quanto fidarsi.

- **`fuse`** unisce due stime con le loro covarianze. *Suggerimento: `K = Pa @ inv(Pa + Pb)`.*
- **`align`** trova rotazione e spostamento tra due sensori. *Suggerimento: sottrai i centri, fai la SVD di `a.T @ b`, e controlla che il determinante sia +1.*
- **`predict`** sposta lo stato con l'accelerazione misurata e fa crescere l'incertezza.
- **`correct`** usa una misura solo se è plausibile. *Suggerimento: la misura è una combinazione `H @ x`; confronta `miss**2 / S` con il gate.*
- **`replay`** usa una misura arrivata in ritardo. *Suggerimento: riparti dallo stato salvato in quel momento, correggi, poi ripeti le previsioni.*
- **`honest`** dice quante volte l'errore è rimasto entro due volte l'incertezza dichiarata.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 33
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Il filtro mente?** Fai restituire a `kalman` anche `P[0, 0]` e calcola quante volte l'errore sta entro due volte la radice. *Suggerimento: deve essere circa il 95%. Poi metti `r=0.3` e guarda che cosa succede.*
2. **Un terzo sensore.** Aggiungi le ruote, che misurano la **velocità** con un errore di 0,1 m/s. *Suggerimento: la correzione usa `H = [0, 1, 0]`, quindi `K = P[:, 1] / (P[1, 1] + r**2)`. Riprova la galleria.*
3. **Il gate bloccato.** Fai saltare il GPS di 25 metri per 10 secondi di fila, poi fallo tornare giusto. Il filtro si riprende? *Suggerimento: conta i rifiuti consecutivi e, dopo 20, allarga `P`.*
4. **Il tuo telefono.** Registra accelerometro e GPS con un'app gratuita mentre cammini intorno a un isolato, e fondili. *Suggerimento: togli la gravità, e parti da fermo per 30 secondi per stimare il bias.*

**Hai finito quando** una stima fusa batte ogni sensore da solo su dati veri, l'incertezza dichiarata è onesta, una misura falsa viene rifiutata, il ritardo di ogni sensore è scritto da qualche parte, e hai una tabella di che cosa fare quando ne manca uno.

## Mettiti alla prova

**1. Telecamera e radar danno due posizioni diverse. Qual è il modo giusto di unirle?**

- **A.** Fare la media
- **B.** Pesare ognuna per quanto è precisa, direzione per direzione
- **C.** Usare sempre il sensore più costoso

<details>
<summary>Risposta</summary>

**B.** Nel nostro esempio la media sbaglia di 0,79 metri, quasi come il radar da solo. La pesata di 0,15.

</details>

**2. L'accelerometro da solo sbaglia di 1 metro dopo 5 secondi e di 93 dopo un minuto. Perché?**

- **A.** Si scalda
- **B.** Un piccolo errore costante, sommato due volte, cresce con il quadrato del tempo
- **C.** Misura solo 100 volte al secondo

<details>
<summary>Risposta</summary>

**B.** Dall'accelerazione alla velocità, dalla velocità alla posizione: due somme, e l'errore non torna mai indietro.

</details>

**3. A che cosa serve un gate?**

- **A.** A rifiutare le misure troppo lontane da ciò che il filtro ritiene possibile
- **B.** A rallentare i sensori veloci
- **C.** A salvare i dati

<details>
<summary>Risposta</summary>

**A.** Il GPS vicino ai palazzi può saltare di 25 metri. Un robot non può.

</details>

**4. Una misura precisa arriva con 0,3 secondi di ritardo. Che cosa fai?**

- **A.** La scarti
- **B.** La usi come se fosse di adesso
- **C.** Correggi lo stato di 0,3 secondi fa e ripeti i calcoli fino a ora

<details>
<summary>Risposta</summary>

**C.** Usata al momento sbagliato porta l'errore a 0,61 metri. Usata al momento giusto, a 0,02.

</details>

**5. I punti del LiDAR cadono accanto all'auto, sempre dello stesso numero di pixel, vicino e lontano. Che cosa è sbagliato?**

- **A.** La rotazione tra i due sensori
- **B.** La distanza tra i due sensori
- **C.** La luce

<details>
<summary>Risposta</summary>

**A.** Un errore di posizione si vede da vicino e sparisce da lontano. Uno di rotazione resta uguale a ogni distanza.

</details>

## Per approfondire

- [How a Kalman filter works, in pictures](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/)
- [Kalman and Bayesian filters in Python (free book)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
- [ROS 2 robot_localization](https://docs.ros.org/en/humble/p/robot_localization/)

---

[← 32. Tante telecamere, una sola scena](../32-multi-camera/README.it.md) &nbsp;·&nbsp; [34. Visual odometry e SLAM: sapere dove sei senza GPS →](../34-visual-odometry-slam/README.it.md)
