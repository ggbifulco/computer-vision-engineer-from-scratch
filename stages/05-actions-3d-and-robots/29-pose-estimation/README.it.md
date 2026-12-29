[Computer Vision Engineer from scratch](../../../README.it.md) / [Azioni, 3D e robot](../README.it.md)

# Stimare la posa: dalle articolazioni agli angoli

Un box dice dov'è una persona, non che cosa sta facendo. Costruisci una rete che trova sette articolazioni, misuri l'angolo del ginocchio, conti gli squat e ricavi come è girata una scatola.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/29-pose-estimation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/pose-estimation)

## A cosa serve

Un'app di fisioterapia deve dire se stai facendo bene gli squat. Hai già un detector: trova la persona e le disegna intorno un box. Ma il box di chi sta in piedi e quello di chi ha la schiena storta sono quasi identici.

Quello che serve è **il punto in cui si trovano anca, ginocchio e caviglia**. Con tre punti hai un angolo, con un angolo sai quanto sei sceso, e se lo segui nel tempo conti le ripetizioni.

Trovare questi punti si chiama **pose estimation**, stima della posa. I punti si chiamano **keypoint**. La usano le app di fitness, chi analizza i gesti degli atleti, i sistemi che si accorgono di una caduta, l'animazione dei personaggi nei videogiochi. E non riguarda solo le persone: un robot che deve afferrare una scatola ha bisogno di sapere com'è girata.

In questa lezione costruisci una rete che trova sette articolazioni in foto molto disturbate, scopri perché conviene farle disegnare delle mappe, conti gli squat senza farti ingannare dal tremolio e alla fine calcoli la posizione di una scatola nello spazio.

## Come funziona

### Dalla foto ai punti

![Una persona diventa sette punti](figures/joints.it.svg)

*A sinistra la foto, a destra la risposta giusta: sette coppie di numeri, x e y.*

I sistemi veri usano di solito 17 punti, quelli del dataset **COCO**: naso, occhi, orecchie, spalle, gomiti, polsi, anche, ginocchia, caviglie. Alcuni ne trovano 33, altri più di 130, comprese le dita delle mani. L'idea è la stessa: una lista fissa di punti, sempre nello stesso ordine.

### Tre punti fanno un angolo

L'angolo nel ginocchio è quello tra due frecce: una va dal ginocchio all'anca, l'altra dal ginocchio alla caviglia. Lo conosci già: è il coseno della prima lezione, il prodotto scalare diviso le due lunghezze.

$$\cos\theta = \frac{u \cdot v}{\lVert u \rVert \, \lVert v \rVert}$$

$u$ e $v$ sono le due frecce, $\theta$ (theta) è l'angolo. Gamba tesa: circa 180 gradi. Coscia parallela al pavimento: circa 90.

### Chiedere numeri o chiedere mappe?

La strada più ovvia: la foto entra, escono 14 numeri. Funziona, ma male. La rete deve trasformare "ho visto un ginocchio in quella zona" in "x = 37,4", e una convoluzione non è fatta per questo. Una convoluzione fa la stessa domanda in ogni punto dell'immagine.

Allora le facciamo una domanda adatta: **"qui c'è un ginocchio?"**, ripetuta in ogni punto. La risposta è un'immagine, luminosa dove il ginocchio c'è e scura altrove. Si chiama **heatmap**, mappa di calore. Una per articolazione.

![La rete accende il punto in cui vede ogni articolazione](figures/maps.it.svg)

*Le mappe disegnate dalla rete che addestreremo tra poco.*

Per il training serve la mappa giusta. Accendere un solo pixel sarebbe troppo severo: mancarlo di uno costerebbe come mancarlo di trenta. Si disegna una macchia sfumata, una **gaussiana**:

$$H(x, y) = e^{-\frac{(x - x_0)^2 + (y - y_0)^2}{2\sigma^2}}$$

$(x_0, y_0)$ è la posizione vera, dove la formula vale 1. Allontanandosi il valore scende verso 0. $\sigma$ (sigma) decide quanto è larga la macchia.

### Più persone nella stessa foto

Se ci sono tre persone, la mappa "ginocchio" ha sei macchie. Di chi sono? Esistono tre strategie:

- **top-down**: un detector trova le persone, poi si ritaglia ognuna e si stima la sua posa. È preciso, ma il tempo cresce con il numero di persone;
- **bottom-up**: si trovano tutte le articolazioni della foto, poi si collegano quelle della stessa persona. Il tempo cambia poco con la folla, ma i collegamenti si possono sbagliare;
- **one-stage**: un detector che, insieme al box, dà anche i keypoint. È veloce e semplice da usare.

### Quanto è grave un errore?

Otto pixel di errore sono pochi o tanti? Dipende da due cose: quanto è grande la persona, e di quale punto parliamo. Un occhio si vede con precisione. L'anca è coperta dai vestiti, e neanche due medici metterebbero il punto nello stesso pixel.

![Lo stesso errore, in rosso, pesa di più su un occhio e su una persona lontana](figures/oks.it.svg)

*Il cerchio dell'occhio è piccolo, quello dell'anca grande. Se la persona è lontana si restringono tutti e due.*

L'**OKS** (*Object Keypoint Similarity*) mette insieme le due cose e dà un voto da 0 a 1. Ha lo stesso ruolo della IoU per i box: si fissa una soglia, si contano i giusti, si calcola la mAP.

## Scriviamo il codice

### Passo 1: l'angolo del ginocchio

Tre punti in pixel. `np.clip` tiene il coseno tra −1 e 1: per colpa degli arrotondamenti a volte esce 1,0000001, e l'arcocoseno darebbe errore.

```python
import numpy as np
import torch
from scipy.optimize import least_squares
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def angle(a, b, c):
    """The angle in b, in degrees, between the segments b-a and b-c"""
    u, v = np.subtract(a, b), np.subtract(c, b)
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

hip, knee, ankle = (100, 100), (104, 160), (100, 220)            # x, y in pixels
print(f"standing:  {angle(hip, knee, ankle):.0f} degrees")
print(f"squatting: {angle((60, 150), knee, ankle):.0f} degrees")
```
```text
standing:  172 degrees
squatting: 99 degrees
```

### Passo 2: persone fatte di bastoncini

Ogni persona è vista di lato, con angoli casuali per schiena, braccio e gamba. Per ogni pixel calcoliamo la distanza dal bastoncino più vicino: se è minore di 1,6 il pixel si accende. Poi aggiungiamo parecchio disturbo. Il vantaggio dei dati finti è che conosciamo la posizione esatta di ogni articolazione.

```python
JOINTS = ["head", "neck", "hip", "elbow", "hand", "knee", "foot"]
BONES = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (5, 6)]
SIZE = 64

def people(n):
    """n side views of a person, drawn with sticks: noisy photos and the true joints"""
    tilt = lambda low, high: torch.deg2rad(torch.empty(n).uniform_(low, high))
    def step(start, a, length):
        return start + length * scale * torch.stack([a.sin(), a.cos()], 1)
    scale = torch.empty(n, 1).uniform_(0.8, 1.1)
    neck = torch.stack([torch.empty(n).uniform_(24, 40), torch.empty(n).uniform_(14, 20)], 1)
    head, hip = step(neck, tilt(150, 210), 7), step(neck, tilt(-25, 25), 17)
    elbow = step(neck, tilt(-80, 80), 10); hand = step(elbow, tilt(-110, 110), 9)
    knee = step(hip, tilt(-10, 80), 12); foot = step(knee, tilt(-60, 10), 12)
    joints = torch.stack([head, neck, hip, elbow, hand, knee, foot], 1)
    grid = torch.stack(torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="xy"), -1)
    photo = torch.zeros(n, SIZE, SIZE)
    for a, b in BONES:                                           # how far each pixel is from it
        A, along = joints[:, a, None, None], (joints[:, b] - joints[:, a])[:, None, None]
        t = (((grid - A) * along).sum(-1) / (along ** 2).sum(-1)).clamp(0, 1)[..., None]
        photo = torch.maximum(photo, ((grid - A - t * along).norm(dim=-1) < 1.6).float())
    photo = torch.maximum(photo, ((grid - head[:, None, None]).norm(dim=-1) < 3.5).float())
    return photo[:, None] + 0.35 * torch.randn(n, 1, SIZE, SIZE), joints

X, J = people(1000)
Xt, Jt = people(300)
print("photos:", tuple(X.shape), "| joints:", tuple(J.shape))
```
```text
photos: (1000, 1, 64, 64) | joints: (1000, 7, 2)
```

### Passo 3: la macchia da imitare

`heatmaps` disegna una mappa 32 × 32 per ogni articolazione, cioè metà della foto per lato: basta, e costa un quarto dei conti. Guarda i numeri intorno a un punto in (20, 12): 100 al centro, 80 accanto, 41 a due celle di distanza.

```python
def heatmaps(joints, spread=1.5):
    """One 32 x 32 map per joint: 1 on the joint, falling to 0 around it"""
    r = torch.arange(SIZE // 2)
    x, y = joints[..., 0, None, None] / 2, joints[..., 1, None, None] / 2
    return torch.exp(-((r[None, :] - x) ** 2 + (r[:, None] - y) ** 2) / (2 * spread ** 2))

one = heatmaps(torch.tensor([[[20.0, 12.0]]]))[0, 0]             # a joint in (20, 12)
print((one[4:9, 7:14] * 100).round().int())
```
```text
tensor([[  6,  17,  33,  41,  33,  17,   6],
        [ 11,  33,  64,  80,  64,  33,  11],
        [ 14,  41,  80, 100,  80,  41,  14],
        [ 11,  33,  64,  80,  64,  33,  11],
        [  6,  17,  33,  41,  33,  17,   6]], dtype=torch.int32)
```

### Passo 4: due reti, stesso compito

`Maps` è una piccola U, parente di quella della segmentazione: scende, risale e affianca le mappe delle tre misure. `Numbers` appiattisce tutto e dà 14 numeri. Stessi dati, stesse epoche.

```python
def layer(i, o, step=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, step, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class Maps(nn.Module):
    """A small U: it ends with one map per joint"""
    def __init__(self, c=16):
        super().__init__()
        self.a, self.b = layer(1, c, 2), nn.Sequential(layer(c, 2 * c, 2), layer(2 * c, 2 * c))
        self.c = nn.Sequential(layer(2 * c, 3 * c, 2), layer(3 * c, 2 * c))
        self.last = nn.Sequential(layer(5 * c, 2 * c), nn.Conv2d(2 * c, len(JOINTS), 1))
    def forward(self, x):
        a = self.a(x); b = self.b(a); c = self.c(b)
        up = lambda t: F.interpolate(t, size=32, mode="bilinear")
        return self.last(torch.cat([a, up(b), up(c)], 1))

class Numbers(nn.Module):
    """The direct road: photo in, 14 numbers out"""
    def __init__(self, c=16):
        super().__init__()
        self.net = nn.Sequential(layer(1, c, 2), layer(c, 2 * c, 2), layer(2 * c, 3 * c, 2),
                                 nn.Flatten(), nn.Linear(3 * c * 64, 128), nn.ReLU(),
                                 nn.Linear(128, 2 * len(JOINTS)))
    def forward(self, x): return self.net(x).view(-1, len(JOINTS), 2)

def train(net, target, epochs=10):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(32):
            loss = F.mse_loss(net(X[i]), target[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def peak(maps):
    """The brightest cell of each map, back in pixels of the photo"""
    best = maps.flatten(2).argmax(-1)
    return torch.stack([best % 32, best // 32], -1).float() * 2

direct, maps = train(Numbers(), J / SIZE), train(Maps(), heatmaps(J) * 10)
with torch.no_grad():
    by_numbers, seen = direct(Xt) * SIZE, maps(Xt)
error = lambda guess: (guess - Jt).norm(dim=-1)                  # distance from the true joint
for name, guess in (("14 numbers", by_numbers), ("heatmaps", peak(seen))):
    e = error(guess)
    print(f"{name:<11} average error {e.mean():.2f} pixels |",
          f"within 3 pixels {(e < 3).float().mean():.0%}")
```
```text
14 numbers  average error 3.22 pixels | within 3 pixels 54%
heatmaps    average error 1.23 pixels | within 3 pixels 96%
```

![Chiedendo le coordinate lo scheletro è approssimativo, con le mappe è preciso](figures/compare.it.svg)

*La rete a sinistra ha capito più o meno dov'è la persona. Quella a destra segue i bastoncini.*

L'errore medio passa da 3,2 a 1,2 pixel. Entro 3 pixel dalla verità ci sono il 54% delle articolazioni con i numeri e il 96% con le mappe. Non è una regola assoluta: con molti dati e una loss studiata apposta la strada diretta si difende bene. Ma con pochi dati le mappe vincono quasi sempre.

### Passo 5: più fine di una cella

`peak` sceglie la cella più luminosa. Ma ogni cella vale 2 pixel, quindi anche una rete perfetta sbaglierebbe un po'. La macchia però contiene un'informazione in più: se la cella a destra è più chiara di quella a sinistra, il centro vero è spostato a destra. Facciamo la media delle posizioni vicine, pesata con la luminosità.

```python
def refine(maps):
    """Average of the cells around the peak, weighted by brightness: finer than a single cell"""
    cell = (peak(maps) / 2).long(); out = torch.zeros(*cell.shape)
    for i, j in np.ndindex(*cell.shape[:2]):
        cx, cy = cell[i, j].tolist()
        x0, x1, y0, y1 = max(cx - 2, 0), min(cx + 3, 32), max(cy - 2, 0), min(cy + 3, 32)
        w = maps[i, j, y0:y1, x0:x1].clamp(min=0)
        out[i, j, 0] = (w.sum(0) * torch.arange(x0, x1)).sum() / w.sum()
        out[i, j, 1] = (w.sum(1) * torch.arange(y0, y1)).sum() / w.sum()
    return out * 2

fine = refine(seen)
print(f"brightest cell {error(peak(seen)).mean():.2f} pixels,",
      f"with the average {error(fine).mean():.2f}")
for name, e in zip(JOINTS, error(fine).mean(0)): print(f"  {name:<6}{e:.2f}")
```
```text
brightest cell 1.23 pixels, with the average 0.94
  head  0.45
  neck  0.69
  hip   1.09
  elbow 1.22
  hand  1.82
  knee  0.70
  foot  0.63
```

L'errore scende da 1,23 a 0,94 pixel **senza riaddestrare niente**. Guarda anche l'elenco: la testa è facile (0,45), la mano è la peggiore (1,82). Succede anche nelle reti vere. La mano è piccola, si muove molto e spesso finisce davanti al corpo. Se il tuo prodotto dipende dai polsi, la media su tutti i punti ti sta raccontando una storia troppo bella.

### Passo 6: il voto OKS

Il conto per un punto è di nuovo una gaussiana: distanza al quadrato, divisa per l'area della persona e per la tolleranza di quel punto.

```python
def oks(guess, real, area, tolerance):
    """Object Keypoint Similarity: 1 = perfect. Each joint has its own tolerance"""
    d2 = ((np.asarray(guess, float) - real) ** 2).sum(-1)
    return np.exp(-d2 / (2 * area * (2 * np.asarray(tolerance)) ** 2)).mean()

eye, hip_ = 0.025, 0.107                                         # values used by COCO
for name, size in (("close person", 300), ("far person", 60)):
    print(name, "| 8 pixels off:",
          f"eye {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [eye]):.2f},",
          f"hip {oks([[8, 0]], [[0, 0]], size ** 2 / 2, [hip_]):.2f}")
```
```text
close person | 8 pixels off: eye 0.75, hip 0.98
far person | 8 pixels off: eye 0.00, hip 0.68
```

Stesso errore di 8 pixel, quattro voti diversi: da 0,98 per l'anca di una persona vicina a 0 per l'occhio di una lontana.

### Passo 7: contare gli squat

Simuliamo venti secondi di angoli del ginocchio, come li darebbe una rete: un movimento regolare, un po' di tremolio e sei frame completamente sbagliati. Gli squat sono cinque.

```python
rng = np.random.default_rng(3)
t = np.arange(0, 20, 1 / 15)                                     # 20 seconds, 15 frames a second
true = 130 + 45 * np.cos(2 * np.pi * t / 4)                      # five squats
knee_angle = true + rng.normal(0, 9, len(t))
knee_angle[rng.choice(len(t), 6, replace=False)] = 60            # six frames badly wrong

def count(angles, down, up):
    """A squat is: go below `down`, then back above `up`"""
    done, low = 0, False
    for a in angles:
        if a < down: low = True
        elif a > up and low: done, low = done + 1, False
    return done

def median(a, k=7):
    """Each value becomes the middle one among itself and its neighbours"""
    return np.array([np.median(a[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(a))])

print("true squats: 5")
print("one threshold, raw angles:    ", count(knee_angle, 110, 110))
print("two thresholds, raw angles:   ", count(knee_angle, 100, 150))
print("two thresholds, median of 7:  ", count(median(knee_angle), 100, 150))
```
```text
true squats: 5
one threshold, raw angles:     15
two thresholds, raw angles:    6
two thresholds, median of 7:   5
```

![Cinque squat, una volta tolto il disturbo](figures/squats.it.svg)

*La linea grigia attraversa ogni soglia molte volte. Quella verde no.*

Con una soglia sola ne conta 15. I rimedi sono due, e servono entrambi:

- **due soglie**: devi scendere sotto 100 *e poi* risalire sopra 150. Il tremolio non è abbastanza ampio da fare tutto il percorso. In elettronica si chiama **isteresi**, ed è il motivo per cui un termostato non si accende e si spegne di continuo;
- **la mediana di 7 frame**: ogni valore diventa quello centrale tra sette vicini. Un frame impazzito sparisce, mentre con una media lascerebbe un segno.

### Passo 8: la posa di una scatola

Un robot deve prendere una scatola di 30 × 20 × 15 cm. Una rete come la nostra ha trovato gli 8 spigoli nella foto. Dove si trova, e com'è girata?

Servono sei numeri: tre per la posizione, tre per la rotazione. Si parte da un'ipotesi, si calcola dove cadrebbero gli spigoli nella foto (la proiezione della lezione sulla geometria della camera) e si correggono i sei numeri finché la differenza è minima. `least_squares` fa proprio questo. Il problema si chiama **PnP**, *Perspective-n-Point*.

```python
f, center = 800, np.array([320, 240])
box = np.array([[x, y, z] for x in (0, .3) for y in (0, .2) for z in (0, .15)])     # metres

def turn(r):
    """Rotation by |r| radians around the direction of r"""
    a = np.linalg.norm(r) + 1e-12; x, y, z = r / a
    C = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * C + (1 - np.cos(a)) * C @ C

def project(pose):
    p = box @ turn(pose[:3]).T + pose[3:]
    return f * p[:, :2] / p[:, 2:] + center

real = np.array([0.4, -0.6, 0.2, 0.1, -0.05, 1.5])               # 3 for turning, 3 for position
corners = project(real) + rng.normal(0, 1, (8, 2))               # a network, 1 pixel off
found = least_squares(lambda p: (project(p) - corners).ravel(), [0, 0, 0, 0, 0, 1.0]).x
twist = np.degrees(np.linalg.norm(found[:3] - real[:3]))
off = 1000 * np.linalg.norm(found[3:] - real[3:])
print(f"position: {found[3:].round(3)} metres, {off:.0f} mm off")
print(f"rotation: about {twist:.1f} degrees off")
```
```text
position: [ 0.1   -0.049  1.504] metres, 4 mm off
rotation: about 0.4 degrees off
```

![Bastano otto spigoli nella foto per sapere dove afferrare la scatola](figures/pnp.it.svg)

*Con spigoli sbagliati di circa un pixel, la posizione è giusta a meno di 4 millimetri.*

Per eseguirlo: `python learn.py run 29`.

## In produzione

### Quale strumento usare

| Situazione | Da dove partire |
|---|---|
| App su telefono o nel browser, una persona | **MediaPipe Pose Landmarker**: 33 punti, anche in tre dimensioni |
| Tempo reale su PC o Jetson | **RTMPose**, top-down, pensato per girare anche su CPU |
| Massima precisione, con una GPU | **ViTPose**, un transformer per immagini (ne parla il prossimo modulo) che disegna heatmap |
| Hai già un detector YOLO | La sua versione *pose*, one-stage. Controlla la licenza AGPL |
| Oggetti, non persone | I tuoi keypoint: pochi punti ben riconoscibili, più PnP con OpenCV |

Con `transformers` un sistema top-down ha due passaggi. I box delle persone li dà il detector che preferisci, nel formato x, y, larghezza, altezza:

```python
import torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation

name = "usyd-community/vitpose-base-simple"
processor = AutoProcessor.from_pretrained(name)
model = VitPoseForPoseEstimation.from_pretrained(name, device_map="auto")

photo = Image.open("squat.jpg")
people = [[120.0, 40.0, 210.0, 480.0]]                   # from your detector: x, y, width, height
inputs = processor(photo, boxes=[people], return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model(**inputs)
for person in processor.post_process_pose_estimation(out, boxes=[people])[0]:
    print(person["keypoints"], person["scores"])         # 17 points and how sure it is of each
```

### La sicurezza di ogni punto

Ogni keypoint arriva con un punteggio. Se una caviglia è coperta da un tavolo, la rete la mette comunque da qualche parte, con un punteggio basso. **Non calcolare angoli con punti poco sicuri**: meglio dire "non lo so" per qualche frame che dare un consiglio sbagliato a chi si allena. Una regola semplice: se anche uno solo dei tre punti è sotto 0,3, salta il frame.

### Due dimensioni non bastano sempre

L'angolo che hai misurato è quello **nella foto**. Se la persona è di lato rispetto alla camera, coincide con quello vero. Se è di tre quarti, un ginocchio piegato a 90 gradi può sembrare a 130. Hai tre possibilità: chiedere di mettersi di profilo e controllare che sia vero, usare un modello che dà i punti in 3D, o usare due telecamere.

### Un caso, dall'inizio alla fine

Un'app per la riabilitazione del ginocchio. Il caso è inventato, i passaggi sono quelli tipici.

1. **Prima domanda: quale numero serve al fisioterapista?** L'angolo massimo di flessione, con un errore sotto i 5 gradi, e il numero di ripetizioni.
2. **Il riferimento.** Dieci persone fanno l'esercizio con un goniometro sul ginocchio. È la verità con cui confrontarsi, e nessun dataset pubblico può sostituirla.
3. **Primo risultato con un modello già pronto:** errore di 11 gradi. Le foto mostrano il motivo: metà delle persone è di tre quarti.
4. **Il rimedio non è un modello più grande.** L'app mostra una sagoma e chiede di mettersi di profilo. L'errore scende a 6.
5. **La mediana e la regola sulla sicurezza** portano a 4. Le ripetizioni sono giuste in 58 serie su 60.
6. **Quando non sa, lo dice.** Con pantaloni larghi o poca luce l'app chiede di ripetere, invece di inventare.

### Privacy

Uno scheletro sembra anonimo, ma il modo di camminare può far riconoscere una persona, e i dati sulla salute sono protetti in modo particolare. Quando puoi, elabora sul dispositivo, conserva gli angoli e non il video, e spiega a che cosa servono.

## Errori tipici

- **Specchiare la foto e dimenticare i nomi.** Se fai data augmentation con lo specchio, il ginocchio sinistro diventa il destro: devi scambiare anche le etichette. È l'errore più comune in assoluto.
- **Ordine dei punti diverso.** Due dataset possono numerare le articolazioni in modo diverso. Disegna sempre lo scheletro sulla prima foto prima di addestrare.
- **Ritaglio troppo stretto.** In un sistema top-down, se il box taglia una mano la rete non può trovarla. Allarga i box del 20-25%.
- **Tornare alle coordinate sbagliate.** La mappa è più piccola della foto e il ritaglio ha una sua origine. Dimenticare una delle due trasformazioni sposta tutto di qualche pixel.
- **Punti coperti trattati come sbagliati.** Nei dataset un punto può essere visibile, coperto o assente. Quelli assenti non devono entrare nella loss.
- **Filtri che guardano avanti.** La mediana centrata usa anche i frame futuri. Dal vivo introduce un ritardo di 3 frame: decidi se va bene.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Pose estimation | Trovare la posizione delle parti di una persona o di un oggetto |
| Keypoint | Un punto da trovare, per esempio il ginocchio |
| Heatmap | Un'immagine luminosa dove la rete vede quel punto |
| Top-down | Prima le persone, poi la posa di ognuna |
| Bottom-up | Prima tutti i punti, poi si collegano |
| One-stage | Box e keypoint in un solo passaggio |
| OKS | Un voto da 0 a 1 che tiene conto della grandezza e del tipo di punto |
| Isteresi | Usare due soglie diverse per accendere e per spegnere |
| Mediana | Il valore che sta in mezzo, dopo aver messo i numeri in ordine |
| PnP | Ricavare posizione e rotazione di un oggetto dai suoi punti nella foto |

## Esercizio: Contare le ripetizioni anche quando un punto sparisce

Un'app conta gli squat dai punti trovati da una rete. Ma ogni tanto la caviglia finisce dietro una sedia, e il punto non è affidabile. Il conteggio non deve impazzire.

- **`angle`** calcola l'angolo in `b`, in gradi, tra la freccia che va ad `a` e quella che va a `c`. *Suggerimento: prodotto scalare diviso le due lunghezze, poi `np.arccos`. Usa `np.clip` prima.*
- **`knee_angles`** dà un angolo per frame, oppure `nan` se anche uno solo dei tre punti ha un punteggio sotto `limit`. *Suggerimento: `np.nan` vuol dire "non lo so", ed è più onesto di un numero inventato.*
- **`count_reps`** conta le ripetizioni con due soglie: scendi sotto `low`, poi risali sopra `high`. I frame `nan` si saltano, senza perdere il conto. *Suggerimento: ricorda in una variabile se sei "giù". Un confronto con `nan` è sempre falso.*
- **`oks`** dà il voto da 0 a 1 a una persona. I punti non visibili nella verità non contano. *Suggerimento: calcola il voto di tutti i punti, poi fai la media solo di quelli visibili.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 29
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Anca in (0, 0), ginocchio in (0, 3), caviglia in (3, 3). Quanto vale l'angolo del ginocchio? *Suggerimento: disegna le due frecce che partono dal ginocchio.*
2. **Macchie più larghe.** Prova `spread` a 0,7 e a 3. Che cosa succede all'errore prima e dopo `refine`? *Suggerimento: una macchia troppo stretta è difficile da imparare, una troppo larga è imprecisa.*
3. **Meno dati.** Addestra le due reti con 300 foto. Quale delle due peggiora di più? *Suggerimento: basta passare a `train` una parte di `X`.*
4. **Uno squat a metà.** Aggiungi alla simulazione una discesa che si ferma a 120 gradi. Il contatore la ignora? E se volessi segnalarla come "troppo poco"? *Suggerimento: serve una terza soglia e un contatore in più.*

**Hai finito quando** hai un programma che conta le ripetizioni di un esercizio a tua scelta su dieci video girati da te, con al massimo una ripetizione sbagliata, e che avvisa quando le articolazioni non si vedono bene.

## Mettiti alla prova

**1. Perché le reti per la posa di solito disegnano una mappa per ogni articolazione, invece di dare direttamente x e y?**

- **A.** Perché le mappe occupano meno memoria
- **B.** Perché "dov'è luminoso?" è una domanda più facile per una rete convoluzionale
- **C.** Perché x e y non si possono calcolare

<details>
<summary>Risposta</summary>

**B.** Ogni punto della mappa guarda la sua zona e risponde lì. Nella lezione l'errore medio scende da 3,2 a 1,2 pixel.

</details>

**2. La rete sbaglia di 8 pixel. Quando è più grave?**

- **A.** Sull'occhio di una persona lontana
- **B.** Sull'anca di una persona vicina
- **C.** È uguale

<details>
<summary>Risposta</summary>

**A.** Se la persona è piccola, 8 pixel sono mezzo corpo, e un occhio si localizza in modo molto più preciso di un'anca. L'OKS tiene conto di entrambe le cose.

</details>

**3. Conti gli squat con una sola soglia a 110 gradi e ne trovi 15 invece di 5. Perché?**

- **A.** La soglia è troppo bassa
- **B.** La persona è troppo veloce
- **C.** Vicino alla soglia l'angolo trema e la attraversa più volte

<details>
<summary>Risposta</summary>

**C.** Ogni tremolio sembra un nuovo squat. Con due soglie lontane tra loro il tremolio non basta più ad attraversarle entrambe.

</details>

**4. In una scena affollata con 40 persone, un sistema top-down:**

- **A.** Rallenta, perché elabora una persona alla volta
- **B.** Va più veloce
- **C.** Non può funzionare

<details>
<summary>Risposta</summary>

**A.** Prima trova le persone, poi stima la posa di ognuna: 40 persone, 40 passaggi. Un sistema one-stage fa tutto in uno.

</details>

**5. Che cosa ti serve per sapere come è girata una scatola nello spazio, a partire da una foto?**

- **A.** Solo il suo box
- **B.** Due telecamere
- **C.** Le sue misure, la posizione degli spigoli nella foto e i dati della camera

<details>
<summary>Risposta</summary>

**C.** Si cerca la posizione in cui la scatola, vista da quella camera, cadrebbe proprio su quegli spigoli. Si chiama PnP.

</details>

## Per approfondire

- [RTMPose: Real-Time Multi-Person Pose Estimation](https://arxiv.org/abs/2303.07399)
- [ViTPose in transformers](https://huggingface.co/docs/transformers/model_doc/vitpose)
- [COCO keypoints: evaluation and OKS](https://cocodataset.org/#keypoints-eval)

---

[← 28. Trovare difetti con poche foto difettose](../../04-detection-segmentation-and-tracking/28-visual-anomaly/README.it.md) &nbsp;·&nbsp; [30. Capire i video: riconoscere le azioni nel tempo →](../30-video-understanding/README.it.md)
