[Computer Vision Engineer from scratch](../../../README.it.md) / [Posa, 3D e azioni](../README.it.md)

# Profondità e nuvole di punti: vedere in tre dimensioni

Una foto non dice quanto è lontano un oggetto. Ricavi la distanza da due foto, trasformi i pixel in punti nello spazio e misuri in litri le scatole di un magazzino.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/29-depth-3d/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/depth-3d)

## A cosa serve

Un corriere vuole sapere quanto spazio occupano i pacchi che passano sul nastro. Il volume decide il prezzo e in quale furgone vanno. Oggi qualcuno li misura con il metro.

Hai una foto e un detector. Il box dice che il pacco è alto 200 pixel. Ma 200 pixel quanti centimetri sono? Dipende da quanto è lontano, e **una foto non lo dice**: quando la scena diventa un'immagine piatta, la terza dimensione si perde.

![La stessa foto: un'auto vera lontana o una macchinina vicina](figures/toy.it.svg)

*Le due auto occupano gli stessi pixel. Dalla foto sola non si può sapere quale sia.*

In questa lezione la recuperi in tre modi: con due telecamere, con uno scanner, e con una sola foto più un modello. Poi lavori con quello che ottieni, la **nuvola di punti**: trovi il pavimento, separi le scatole e ne calcoli il volume con pochi litri di errore.

## Come funziona

### Due occhi

Tieni un dito davanti al naso e chiudi un occhio alla volta: il dito salta da una parte all'altra. Un palazzo lontano no. Il cervello usa questa differenza per capire le distanze.

![Più un oggetto è vicino, più si sposta tra i due occhi](figures/eyes.it.svg)

*I contorni tratteggiati sono le posizioni viste dall'occhio sinistro.*

Lo spostamento in pixel si chiama **disparità**. Con due telecamere parallele la distanza è:

$$Z = \frac{f \cdot B}{d}$$

- $f$ è la lunghezza focale in pixel, che conosci dalla calibrazione;
- $B$ (*baseline*) è la distanza tra le due telecamere, in metri;
- $d$ è la disparità, in pixel;
- $Z$ è la distanza dell'oggetto, in metri.

Un conto a mano: $f = 300$, $B = 0{,}10$, $d = 20$. Fa $30 / 20 = 1{,}5$ metri.

### Perché lontano è meno preciso

Se sbagli la disparità di un pixel, da 20 a 19, la distanza passa da 1,50 a 1,58 m: 8 centimetri. A 10 metri la disparità è 3 pixel. Sbagliarne uno vuol dire leggere 15 metri invece di 10. **L'errore cresce con il quadrato della distanza.** Per vedere lontano servono telecamere più distanti tra loro o con più pixel.

### Altri modi di misurare

| Sensore | Come funziona | Pregi | Limiti |
|---|---|---|---|
| Stereo | Due telecamere | Economico, funziona al sole | Soffre sulle pareti lisce e al buio |
| Luce strutturata | Proietta un disegno invisibile e guarda come si deforma | Preciso da vicino | Il sole lo acceca |
| Time of flight | Misura quanto impiega la luce a tornare | Funziona anche al buio | Confuso da specchi e superfici nere |
| LiDAR | Un laser che gira o scansiona | Preciso fino a decine di metri e oltre | Costa di più, punti radi |
| Una sola camera | Un modello che ha visto milioni di foto | Nessun hardware in più | La scala può essere sbagliata |

### La nuvola di punti

Se per ogni pixel conosci la distanza, puoi tornare indietro nella proiezione che hai studiato nella lezione sulla geometria della camera. Il pixel $(u, v)$ con distanza $Z$ diventa un punto nello spazio:

$$X = \frac{(u - c_x)\, Z}{f}, \qquad Y = \frac{(v - c_y)\, Z}{f}$$

$c_x$ e $c_y$ sono il centro dell'immagine. Facendolo per tutti i pixel ottieni una lista di punti con tre coordinate in metri. È una **nuvola di punti**, e un LiDAR la produce direttamente.

È un dato strano rispetto a un'immagine: non c'è una griglia, i punti non hanno un ordine e la densità cambia con la distanza. Una convoluzione normale non ci si può applicare. In cambio, le misure sono vere: una scatola è larga 60 cm sia a un metro sia a cinque.

## Scriviamo il codice

### Passo 1: una scena di cui sappiamo tutto

Una parete a 2 metri e due scatole davanti, a 1,2 e 1,5. Per ogni pixel conosciamo la distanza vera, quindi anche lo spostamento.

```python
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)

f, BASE, H, W = 300, 0.10, 120, 160          # focal length in pixels, eyes 10 cm apart
cx, cy = W / 2, H / 2
v, u = np.mgrid[:H, :W]                                          # row and column of each pixel

def scene():
    """A wall 2 m away with two boxes in front of it: the true depth of each pixel"""
    z = np.full((H, W), 2.0)
    z[40:90, 25:65] = 1.2
    z[60:105, 95:140] = 1.5
    return z

z = scene()
shift = f * BASE / z                                             # how much each pixel moves
print("shift between the two eyes:", {float(d): round(f * BASE / d, 1) for d in (1.2, 1.5, 2.0)})
```
```text
shift between the two eyes: {1.2: 25.0, 1.5: 20.0, 2.0: 15.0}
```

### Passo 2: ritrovare la profondità da due foto

Coloriamo la scena con una trama piena di dettagli e costruiamo le due foto. Poi `match` fa il lavoro vero: per ogni pixel prova 31 spostamenti e tiene quello in cui i due quadratini si somigliano di più. Si chiama **block matching**.

```python
paint = ndimage.gaussian_filter(rng.normal(0, 1, (H, W + 40)), 0.8)      # full of small details
left = paint[:, 20:20 + W]
right = np.zeros((H, W))
for d in np.unique(shift):                                  # far things first, near ones on top
    r, c = np.nonzero(shift == d)
    to = np.round(c - d).astype(int); ok = to >= 0
    right[r[ok], to[ok]] = left[r[ok], c[ok]]
right += rng.normal(0, 0.03, (H, W))

def match(left, right, window=7, top=32):
    """For each pixel try every shift: keep the one where the two little squares look alike"""
    costs = np.full((top, H, W), np.inf)
    for d in range(1, top):
        costs[d, :, d:] = ndimage.uniform_filter(abs(left[:, d:] - right[:, :W - d]), window)
    return costs.argmin(0)

for window in (1, 7, 21):
    found = f * BASE / np.maximum(match(left, right, window), 1)
    print(f"window {window:>2}: pixels within 5 cm {(abs(found - z)[:, 30:] < 0.05).mean():.0%}")
```
```text
window  1: pixels within 5 cm 44%
window  7: pixels within 5 cm 98%
window 21: pixels within 5 cm 97%
```

![Confrontare un pixel solo confonde, un quadratino molto meno](figures/match.it.svg)

*A destra le due scatole si vedono bene, anche se nella foto di partenza sono invisibili.*

Un pixel da solo ha troppi sosia: giusto nel 44% dei casi. Un quadratino di 7 × 7 è quasi unico: 98%. Con 21 × 21 si peggiora un po', perché vicino ai bordi il quadrato prende dentro sia la scatola sia la parete. La striscia nera a sinistra di ogni scatola è un'altra cosa: sono punti che un occhio vede e l'altro no, perché la scatola li copre.

### Passo 3: dai pixel ai metri

`cloud` applica le due formule a tutta la mappa di profondità. La prima scatola occupa 40 × 50 pixel. Ora sappiamo che è 16 × 20 centimetri.

```python
def cloud(z):
    """Each pixel with its depth becomes a point: metres right, down and forward"""
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)

points = cloud(z)
print(points.shape, "| first point:", points[0].round(2))
box = points[(points[:, 2] < 1.3)]
print("first box, metres wide and tall:", np.ptp(box, axis=0)[:2].round(2))
```
```text
(19200, 3) | first point: [-0.53 -0.4   2.  ]
first box, metres wide and tall: [0.16 0.2 ]
```

### Passo 4: trovare il pavimento

Passiamo al magazzino. Uno scanner montato in alto, inclinato, vede un pavimento e tre scatole: 8.700 punti. Prima cosa da fare: capire dov'è il pavimento, perché le altezze si misurano da lì.

Trovare il piano che passa in mezzo a *tutti* i punti non va bene, le scatole lo tirerebbero su. **RANSAC** ragiona così: pesca tre punti a caso, calcola il loro piano, conta quanti altri punti ci stanno sopra. Ripeti 200 volte e tieni il più votato.

```python
def warehouse(n=6000):
    """A floor seen by a tilted scanner, with three boxes on it: position and three sizes"""
    floor = np.c_[rng.uniform(-2, 2, n), rng.uniform(1, 5, n), np.zeros(n)]
    out = [floor]
    for x, y, w, d, h in BOXES:
        top = np.c_[rng.uniform(x, x + w, 500), rng.uniform(y, y + d, 500), np.full(500, h)]
        side = np.c_[rng.uniform(x, x + w, 400), np.full(400, y), rng.uniform(0, h, 400)]
        out += [top, side]
    p = np.concatenate(out) + rng.normal(0, 0.008, (n + 900 * len(BOXES), 3))
    a = np.radians(25)                                           # the scanner looks down
    turn = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    return p @ turn.T

BOXES = [(-1.5, 2, 0.6, 0.4, 0.5), (0, 2.5, 0.8, 0.6, 0.3), (1, 3.5, 0.4, 0.4, 0.9)]

def plane(points, tolerance=0.02, tries=200):
    """RANSAC: the plane that touches the most points. Returns direction, distance, who is on it"""
    best = None
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        up = np.cross(b - a, c - a); up /= np.linalg.norm(up)
        on = abs((points - a) @ up) < tolerance
        if best is None or on.sum() > best[2].sum(): best = up * np.sign(up[2]), a, on
    return best

P = warehouse()
up, a, floor = plane(P)
print(f"{len(P)} points, {floor.sum()} on the floor")
print(f"the scanner is tilted by {np.degrees(np.arccos(up[2])):.1f} degrees")
```
```text
8700 points, 5969 on the floor
the scanner is tilted by 25.0 degrees
```

![Il piano che tocca più punti è il pavimento](figures/ransac.it.svg)

*La scena vista di lato, com'è uscita dallo scanner. Il pavimento sembra in discesa perché è lo scanner a essere inclinato.*

Ha trovato anche l'inclinazione dello scanner, 25 gradi esatti. Nessuno gliel'aveva detta.

Perché bastano 200 tentativi? Circa due punti su tre sono sul pavimento. La probabilità di pescarne tre giusti è $0{,}69^3 \approx 0{,}33$. Sbagliare tutti e 200 i tentativi è praticamente impossibile.

### Passo 5: separare e misurare le scatole

Tolto il pavimento restano tre gruppi di punti. `groups` unisce i punti a meno di 15 cm l'uno dall'altro, di vicino in vicino. È l'idea di un metodo molto usato, che si chiama **DBSCAN**. `cKDTree` è un indice che trova i vicini senza confrontare tutti con tutti. Poi si misura ogni gruppo lungo le due direzioni del pavimento e in altezza.

```python
def groups(p, near=0.15):
    """Points closer than `near` belong to the same object"""
    label, tree, n = np.full(len(p), -1), cKDTree(p), 0
    for i in range(len(p)):
        if label[i] >= 0: continue
        todo, label[i] = [i], n
        while todo:
            new = [j for j in tree.query_ball_point(p[todo.pop()], near) if label[j] < 0]
            label[new] = n; todo += new
        n += 1
    return label

height = (P - a) @ up
above = height > 0.04
flat = P - np.outer(height, up)                                  # each point, moved to the floor
right_ = np.cross([0, 1, 0], up); right_ /= np.linalg.norm(right_)
ahead = np.cross(up, right_)
label = groups(P[above])
for k in range(label.max() + 1):
    mine = np.flatnonzero(above)[label == k]
    if len(mine) < 50: continue                                  # a few stray points
    size = lambda t: np.subtract(*np.percentile(t, [99, 1]))     # ignore the last few points
    w, d = size(flat[mine] @ right_), size(flat[mine] @ ahead)
    h = np.percentile(height[mine], 95)
    print(f"box {k}: {w:.2f} x {d:.2f} x {h:.2f} m = {1000 * w * d * h:.0f} litres")
print("true volumes:", [round(1000 * w * d * h) for _, _, w, d, h in BOXES])
```
```text
box 0: 0.59 x 0.41 x 0.51 m = 124 litres
box 1: 0.79 x 0.60 x 0.31 m = 147 litres
box 2: 0.40 x 0.40 x 0.91 m = 147 litres
true volumes: [120, 144, 144]
```

![Tolto il pavimento, i punti che restano sono le scatole](figures/warehouse.it.svg)

*Un colore per gruppo. Lo scanner vede solo la faccia davanti e quella sopra, ma per il volume bastano.*

124, 147 e 147 litri contro 120, 144 e 144: errori del 2-3%. Nota i percentili al posto di minimo e massimo: basterebbe un punto sbagliato a mezzo metro di altezza per raddoppiare il volume. Qui tutte le scatole sono allineate con gli assi. Se fossero girate, prima dovresti trovare la loro direzione, per esempio con la PCA.

### Passo 6: unire due scansioni

Uno scanner da solo vede metà scena. Se ne fai due da posizioni diverse, devi capire come sovrapporle: rotazione più spostamento. Se sapessi quale punto corrisponde a quale, `align` darebbe la risposta con una SVD. Ma non lo sai.

**ICP** (*Iterative Closest Point*) fa finta che il corrispondente sia il punto più vicino, allinea, e ricomincia. A ogni giro le coppie sono un po' più giuste.

```python
def align(a, b):
    """The rotation and the shift that bring a onto b, when we know who corresponds to whom"""
    A, B = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - A).T @ (b - B))
    flip = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])   # a rotation, not a mirror
    R = Vt.T @ flip @ U.T
    return R, B - R @ A

def icp(a, b, rounds=30):
    """Nobody tells us who corresponds to whom: take the nearest, align, repeat"""
    tree, moved, story = cKDTree(b), a.copy(), []
    for _ in range(rounds):
        d, near = tree.query(moved)
        story.append(d.mean())
        R, t = align(moved, b[near])
        moved = moved @ R.T + t
    return moved, story

def turned(p, degrees, shift):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + shift

first, second = P[above][::2], P[above][1::2]                    # two scans, different points
for degrees in (10, 120):
    start = turned(first, degrees, [0.1, 0.05, 0])
    moved, story = icp(start, second)
    off = lambda p: 100 * np.linalg.norm(p - first, axis=1).mean()
    print(f"turned by {degrees:>3} degrees: from {off(start):.0f} cm to {off(moved):.1f} cm off")
```
```text
turned by  10 degrees: from 42 cm to 1.8 cm off
turned by 120 degrees: from 498 cm to 233.2 cm off
```

![Partendo vicino si allinea, partendo lontano si perde](figures/icp.it.svg)

*In azzurro la scansione ferma, in arancione quella da spostare. Vista dall'alto.*

Da 10 gradi di differenza arriva a 1,8 cm. Da 120 gradi si ferma in una posizione che gli sembra buona ed è sbagliata di oltre due metri. ICP **rifinisce**, non cerca: la partenza deve dargliela qualcun altro.

### Passo 7: una sola foto, e venti misure

Molti modelli da una sola immagine danno una profondità **relativa**: sanno chi sta davanti a chi, ma non i metri. Simuliamone uno, con l'ordine giusto e la scala inventata. Poi misuriamo 20 punti con un laser e cerchiamo due soli numeri, `k` e `b`, che riportino tutto in metri.

```python
true = z.ravel()
guess = 1 / (0.35 / true + 0.1) + rng.normal(0, 0.01, true.size) # right order, wrong metres
known = rng.choice(true.size, 20, replace=False)                 # 20 points measured with a laser
A = np.c_[1 / guess[known], np.ones(20)]
k, b = np.linalg.lstsq(A, 1 / true[known], rcond=None)[0]
fixed = 1 / (k / guess + b)
i, j = rng.integers(0, true.size, (2, 5000)); different = true[i] != true[j]
same = ((guess[i] < guess[j]) == (true[i] < true[j]))[different]
print(f"which one is nearer? right {same.mean():.0%} of the times")
print(f"error as it is {abs(guess - true).mean():.2f} m,",
      f"after 20 measurements {100 * abs(fixed - true).mean():.1f} cm")
```
```text
which one is nearer? right 100% of the times
error as it is 1.59 m, after 20 measurements 0.7 cm
```

Da 1,59 metri a 0,7 centimetri di errore, con venti misure. Nella realtà la relazione non è così pulita e l'errore finale è più grande, ma il procedimento è questo. Il conto si fa su $1/Z$ e non su $Z$, perché è quello che questi modelli stimano di solito.

Per eseguirlo: `python learn.py run 29`.

## In produzione

### Gli strumenti

**Open3D** contiene già quasi tutto quello che hai scritto: lettura dei file, RANSAC, raggruppamento e ICP.

```python
import open3d as o3d

cloud = o3d.io.read_point_cloud("warehouse.ply")
cloud = cloud.voxel_down_sample(voxel_size=0.02)         # one point every 2 cm
plane, on_floor = cloud.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=1000)
objects = cloud.select_by_index(on_floor, invert=True)
labels = objects.cluster_dbscan(eps=0.15, min_points=20)
```

`voxel_down_sample` divide lo spazio in cubetti e tiene un punto per ognuno. Fallo sempre all'inizio: una scansione vera ha milioni di punti, e quelli vicini ne hanno molti più del necessario.

### Profondità da una sola foto

Con `transformers` bastano poche righe:

```python
from PIL import Image
from transformers import pipeline

depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
depth(Image.open("room.jpg"))["depth"].save("room_depth.png")    # bright = near
```

Prima di sceglierne uno, tre domande:

- **relativo o metrico?** Quello qui sopra è relativo. I modelli metrici danno i metri, ma hanno bisogno della lunghezza focale giusta. Depth Anything 3, per esempio, chiede di moltiplicare il risultato per la focale;
- **che licenza ha?** Nella stessa famiglia le versioni piccole possono essere libere e quelle grandi vietate per usi commerciali. Leggi la scheda del modello esatto che usi;
- **quanto sbaglia sulle tue foto?** Misura con il metro venti distanze vere. I modelli sono bravi sulle stanze e le strade, meno su una vasca di bulloni.

### Reti per i punti

Se devi riconoscere oggetti direttamente nella nuvola, servono reti fatte apposta:

- **PointNet**: elabora ogni punto da solo, poi prende il massimo su tutti. Il massimo non dipende dall'ordine, e così il problema dei punti disordinati è risolto;
- **voxel**: si divide lo spazio in cubetti e si usano convoluzioni 3D, che saltano i cubetti vuoti;
- **vista dall'alto**: si proietta tutto sul pavimento e si usa un normale detector per immagini. È la soluzione più semplice, molto usata nella guida autonoma e nei magazzini.

### Molte foto, un modello 3D

Con decine di foto dello stesso oggetto puoi ricostruirlo. Il metodo classico si chiama **structure from motion**: trova gli stessi punti in più foto e calcola insieme la loro posizione e quella delle camere. Programmi come COLMAP lo fanno da anni. Modelli recenti come VGGT e Depth Anything 3 ci arrivano in un solo passaggio. Il **Gaussian splatting**, invece, rappresenta la scena con milioni di macchie colorate: è ottimo per mostrarla da nuovi punti di vista, meno per misurarla.

### Un caso, dall'inizio alla fine

I pacchi del corriere. Il caso e i numeri sono inventati, le scelte sono quelle tipiche.

1. **L'obiettivo:** volume con un errore sotto il 5%, un pacco ogni due secondi.
2. **Il sensore:** una camera di profondità time of flight a 1,5 metri sopra il nastro. Un modello da una foto costerebbe meno, ma per una misura che decide il prezzo non basta.
3. **Calibrazione:** a nastro vuoto si trova il piano una volta sola, e si ricontrolla ogni mattina. Se si è spostato di più di mezzo centimetro, parte un avviso.
4. **La prima prova:** errore del 3% sulle scatole di cartone, del 30% su quelle avvolte nella plastica nera, che assorbe la luce.
5. **Il rimedio:** quando mancano troppi punti, il pacco va alla misura manuale. Sono il 4%.
6. **Il controllo:** tre scatole campione, di misura nota, passano sul nastro a ogni inizio turno.

## Errori tipici

- **Millimetri scambiati per metri.** Molte camere salvano la profondità in millimetri interi. Se le tue scatole sono alte 300 metri, è questo.
- **Lo zero vuol dire "non lo so".** I pixel senza misura valgono 0, non "vicinissimo". Se non li togli, nella nuvola appare un ammasso di punti sulla camera.
- **Colore e profondità non allineati.** Sono due sensori diversi, in due posizioni diverse. Prima di usare un box della foto sulla mappa di profondità, allineali con la calibrazione.
- **Ridimensionare la foto senza ridimensionare la focale.** Metà immagine, metà $f$, $c_x$ e $c_y$. Altrimenti tutte le misure sono sbagliate del doppio.
- **Medie sui bordi.** Rimpicciolire una mappa di profondità con l'interpolazione crea punti a metà strada tra scatola e parete, dove non c'è niente. Usa il vicino più prossimo.
- **Fidarsi del punteggio di ICP.** Dice quanto sono vicini i punti, non se la posizione è giusta. Nell'esempio a 120 gradi si era fermato convinto.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Disparità | Di quanti pixel si sposta un punto tra le due foto |
| Baseline | La distanza tra le due telecamere |
| Block matching | Cercare lo stesso quadratino nell'altra foto |
| Mappa di profondità | Un'immagine in cui ogni pixel è una distanza |
| Nuvola di punti | Una lista di punti con tre coordinate |
| LiDAR | Un sensore che misura le distanze con un laser |
| RANSAC | Provare tante ipotesi da pochi punti a caso e tenere la più votata |
| ICP | Allineare due scansioni usando ogni volta i punti più vicini |
| Profondità relativa | Sapere chi è davanti, senza i metri |
| Voxel | Un cubetto di spazio, l'equivalente 3D del pixel |

## Esercizio: Misurare una scatola da una mappa di profondità

Una camera guarda dall'alto un tavolo con sopra una scatola. Per ogni pixel dà una distanza in **millimetri**, e 0 dove non è riuscita a misurare. Trova l'altezza della scatola.

- **`to_depth`** trasforma la disparità in metri con $Z = fB/d$. Dove la disparità è zero o negativa mette `nan`. *Suggerimento: prepara un array pieno di `nan` e riempi solo i pixel validi.*
- **`to_points`** trasforma la mappa in punti in metri, saltando gli zeri. *Suggerimento: `np.mgrid` dà riga e colonna di ogni pixel. Dividi per 1.000 una volta sola, all'inizio.*
- **`find_plane`** trova con RANSAC il piano che tocca più punti. *Suggerimento: tre punti a caso, prodotto vettoriale di due differenze, distanza di tutti gli altri. Se i tre punti sono in fila il vettore è lungo zero: salta il tentativo.*
- **`box_height`** dà l'altezza della scatola sopra il piano. *Suggerimento: usa la mediana delle distanze dei punti fuori dal piano, non il massimo: un pixel sbagliato non deve decidere.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 29
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Focale 600 pixel, telecamere a 12 cm, disparità di 24 pixel. Quanto è lontano l'oggetto? E se la disparità vera fosse 23? *Suggerimento: usa $Z = fB/d$ due volte.*
2. **Parete liscia.** Sostituisci la trama con una quasi uniforme, sfumandola con `sigma=15`. Quanto scende la percentuale di pixel giusti? *Suggerimento: è il caso della parete bianca.*
3. **Una scatola girata.** Ruota una scatola di 30 gradi sul pavimento. Quanto diventa sbagliato il volume? Correggilo trovando la direzione con la PCA. *Suggerimento: applica la PCA alle sole due coordinate del pavimento.*
4. **Pochi punti sul pavimento.** Riduci il pavimento a 1.000 punti. RANSAC trova ancora il piano giusto? Quante prove servono? *Suggerimento: guarda la probabilità di pescare tre punti buoni.*

**Hai finito quando** misuri il volume di dieci scatole di casa tua con un telefono o una camera di profondità, confronti con il metro e riporti l'errore medio e il caso peggiore, spiegando da che cosa dipende.

## Mettiti alla prova

**1. Due telecamere distanti 10 cm vedono un oggetto spostato di 20 pixel. Se lo spostamento fosse di 10 pixel, l'oggetto sarebbe:**

- **A.** Due volte più lontano
- **B.** Due volte più vicino
- **C.** Alla stessa distanza

<details>
<summary>Risposta</summary>

**A.** Distanza e spostamento sono inversamente proporzionali: metà spostamento, doppia distanza.

</details>

**2. La stereo visione non funziona su una parete bianca. Perché?**

- **A.** Perché riflette troppa luce
- **B.** Perché è troppo lontana
- **C.** Perché ogni quadratino è uguale a quelli accanto e non si capisce quale corrisponde a quale

<details>
<summary>Risposta</summary>

**C.** Per misurare lo spostamento bisogna riconoscere lo stesso punto nelle due foto. Senza dettagli è impossibile.

</details>

**3. A che cosa serve RANSAC?**

- **A.** A rendere più veloce la rete
- **B.** A trovare un piano anche se molti punti non gli appartengono
- **C.** A unire due foto

<details>
<summary>Risposta</summary>

**B.** Prova tanti piani a caso e tiene quello che tocca più punti. Le scatole non disturbano.

</details>

**4. Un modello da una sola foto dice che la sedia è più vicina del tavolo. Puoi usarlo per misurare una stanza?**

- **A.** Sì, dà sempre i metri
- **B.** Non da solo: spesso l'ordine è giusto ma la scala no
- **C.** No, non serve a niente

<details>
<summary>Risposta</summary>

**B.** Servono alcune misure vere per trovare la scala, oppure un modello metrico verificato con la tua camera.

</details>

**5. ICP parte da due scansioni ruotate di 120 gradi e si ferma nella posizione sbagliata. Che cosa manca?**

- **A.** Una partenza approssimativa vicina a quella giusta
- **B.** Più punti
- **C.** Più giri

<details>
<summary>Risposta</summary>

**A.** ICP prende come corrispondente il punto più vicino. Se la partenza è molto sbagliata, i più vicini sono quelli sbagliati.

</details>

## Per approfondire

- [Open3D: Point cloud tutorial](https://www.open3d.org/docs/release/tutorial/geometry/pointcloud.html)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [PointNet: Deep Learning on Point Sets](https://arxiv.org/abs/1612.00593)

---

[← 28. Stimare la posa: dalle articolazioni agli angoli](../28-pose-estimation/README.it.md) &nbsp;·&nbsp; [30. Capire i video: riconoscere le azioni nel tempo →](../30-video-understanding/README.it.md)
