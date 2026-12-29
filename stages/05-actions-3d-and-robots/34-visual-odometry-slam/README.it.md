[Computer Vision Engineer from scratch](../../../README.it.md) / [Azioni, 3D e robot](../README.it.md)

# Visual odometry e SLAM: sapere dove sei senza GPS

Due foto bastano per capire come ti sei mosso. Impari a ricavare il movimento dalle immagini, a scartare le coppie sbagliate, a costruire una mappa e a correggerla quando riconosci un posto già visto.

[English](README.md) · Italiano &nbsp;|&nbsp; 200 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/34-visual-odometry-slam/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/visual-odometry-slam)

## A cosa serve

Un robot aspirapolvere parte dalla sua base, gira per tutta la casa, passa sotto il letto, evita il gatto, e un'ora dopo torna esattamente alla base. In casa il GPS non funziona. Come fa a sapere dov'è?

Fa quello che faresti tu in un palazzo sconosciuto. Guardi un quadro sul muro; fai due passi, il quadro si è spostato a destra, quindi **tu** sei andato a sinistra. Questo è la **visual odometry**: ricavare il proprio movimento da come cambia ciò che vedi.

Dopo venti minuti di corridoi, però, non sei più tanto sicuro. Poi giri un angolo e rivedi quel quadro. *Ah, sono di nuovo qui.* E in un attimo rimetti a posto tutta la mappa che avevi in testa.

Questa seconda parte ha un nome: **SLAM**, *Simultaneous Localization And Mapping*, cioè capire dove sei e disegnare la mappa nello stesso momento. Il bello, e il difficile, è che per sapere dove sei serve la mappa, e per disegnare la mappa serve sapere dove sei.

La stessa idea è nei visori per la realtà aumentata, nei droni che volano al chiuso, nei robot di magazzino, nel telefono quando appoggi un mobile virtuale sul pavimento.

## Come funziona

### Due foto, un movimento

Scatti una foto, ti sposti, ne scatti un'altra. In entrambe riconosci gli stessi punti: l'angolo della finestra, la maniglia, il bordo del quadro.

![Due viste degli stessi punti](figures/twoviews.it.svg)

Ogni punto visto due volte mette un vincolo sul movimento. Se $a$ e $b$ sono le direzioni in cui vedi lo stesso punto nelle due foto, vale sempre

$$b^{\top} E \, a = 0$$

A parole: la linea che parte dalla prima telecamera, quella che parte dalla seconda e il segmento che unisce le due telecamere devono stare **sullo stesso piano**, perché si incontrano nel punto. $E$ si chiama **matrice essenziale**, è una tabella 3×3, e contiene la rotazione e la direzione dello spostamento. Ogni coppia di punti dà un'equazione. Con 8 coppie, $E$ si ricava.

### Un limite che non si può aggirare

Fotografa una stanza. Poi fotografa un modellino perfetto della stanza, cento volte più piccolo, facendo passi cento volte più piccoli. Le foto sono **identiche**. Quindi da una sola telecamera non saprai mai se hai fatto un metro o un centimetro: conosci la direzione, non la lunghezza.

La scala deve arrivare da fuori: due telecamere a distanza nota (*stereo*), una telecamera di profondità, un'IMU, o le ruote.

### Un passo dopo l'altro, e la deriva

Unendo un movimento dopo l'altro ottieni il percorso. Ma ogni passo ha un piccolo errore, e parte da dove finiva quello prima. È come copiare la copia di una copia. L'errore può solo accumularsi: è la **deriva**.

### Riconoscere un posto

Quando il robot rivede un posto già visto, ha un'informazione che non dipende dalla strada fatta. È il **loop closure**. Ora le pose (posizione e direzione in ogni momento) sono legate da vincoli diversi.

![Un grafo di pose](figures/springs.it.svg)

Immagina degli anelli uniti da molle. Ogni molla vuole una certa lunghezza e un certo angolo: quelli misurati. Quando aggiungi la molla verde, tutta la catena si assesta. In formula, si cercano le pose $x$ che rendono minima

$$\sum_{(i,j)} \big\| \, (x_i \to x_j) - z_{ij} \, \big\|^2 \, w_{ij}$$

cioè la somma, su tutte le molle, di quanto il movimento tra due pose è lontano da quello misurato $z_{ij}$, ognuna con il suo peso $w_{ij}$. Si chiama **pose graph optimization**.

## Scriviamo il codice

### Passo 1: il movimento da due foto

Creiamo 300 punti in una stanza e li guardiamo da due posti. La telecamera si è girata di 4 gradi e si è spostata di 95 centimetri. Il programma vede solo le direzioni dei punti, con mezzo pixel di errore.

```python
import numpy as np

def about_y(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def view(P, R, t):
    """Points in the world -> directions seen by a camera. R, t: from world to camera"""
    q = P @ R.T + t; return q[:, :2] / q[:, 2:]

def motion(a, b):
    """The essential matrix from at least eight matching points (8-point algorithm)"""
    A = np.stack([np.outer(np.r_[q, 1], np.r_[p, 1]).ravel() for p, q in zip(a, b)])
    U, _, V = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    return U @ np.diag([1, 1, 0]) @ V

def off_line(E, a, b):
    """How far each point falls from the line where it should be"""
    A, B = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]; line = A @ E.T
    return abs((B * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1)

def place(a, b, Ra, ta, Rb, tb):
    """Triangulation: the 3D point where two lines of sight meet"""
    Pa, Pb = np.c_[Ra, ta], np.c_[Rb, tb]
    rows = np.stack([a[0] * Pa[2] - Pa[0], a[1] * Pa[2] - Pa[1],
                     b[0] * Pb[2] - Pb[0], b[1] * Pb[2] - Pb[1]])
    X = np.linalg.svd(rows)[2][-1]; return X[:3] / X[3]

def unpack(E, a, b):
    """Four movements explain E: only one puts the points in front of both cameras"""
    U, _, V = np.linalg.svd(E); W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    U, V = U * np.sign(np.linalg.det(U)), V * np.sign(np.linalg.det(V))
    best, win, I, o = -1, None, np.eye(3), np.zeros(3)
    for R, t in ((r, t) for r in (U @ W @ V, U @ W.T @ V) for t in (U[:, 2], -U[:, 2])):
        X = np.array([place(p, q, I, o, R, t) for p, q in zip(a[:20], b[:20])])
        front = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).sum()
        if front > best: best, win = front, (R, t)
    return win

def degrees(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

rng = np.random.default_rng(0); P = rng.uniform((-6, -5, 3), (6, 5, 15), (300, 3))
R, t = about_y(np.radians(-4)), np.array([-0.9, 0.1, -0.3])     # the camera turned and moved 95 cm
a = view(P, np.eye(3), np.zeros(3)) + rng.normal(0, 0.0005, (300, 2))      # half a pixel of noise
b = view(P, R, t) + rng.normal(0, 0.0005, (300, 2))
r, d = unpack(motion(a, b), a, b)
turned = np.degrees(np.arccos((np.trace(r) - 1) / 2))
print(f"rotation {turned:.2f} degrees (true 4.00), direction wrong by {degrees(d, t):.1f} degrees")
print(f"length of the step: found {np.linalg.norm(d):.2f}, true {np.linalg.norm(t):.2f}")
```
```text
rotation 4.01 degrees (true 4.00), direction wrong by 0.1 degrees
length of the step: found 1.00, true 0.95
```

Rotazione giusta al centesimo di grado, direzione giusta al decimo. E la lunghezza del passo? Il programma dice 1,00. Dice **sempre** 1,00: è un numero messo lì per convenzione, non una misura.

`unpack` merita una riga. Da $E$ escono quattro movimenti possibili, tutti corretti per l'algebra. Ma in tre di questi i punti finiscono **dietro** una telecamera. Uno solo è possibile nella realtà.

### Passo 2: coppie sbagliate

Nella realtà le coppie le trova un algoritmo che confronta i dettagli delle due foto, e a volte sbaglia: due finestre uguali, due mattonelle uguali. Ne rendiamo false 90 su 300.

```python
def ransac(a, b, tries=300, limit=0.002, seed=0):
    """Many attempts with 8 random pairs: the movement most of the others agree with wins"""
    r = np.random.default_rng(seed); best = np.zeros(len(a), bool)
    for _ in range(tries):
        i = r.choice(len(a), 8, replace=False); ok = off_line(motion(a[i], b[i]), a, b) < limit
        if ok.sum() > best.sum(): best = ok
    for _ in range(5): best = off_line(motion(a[best], b[best]), a, b) < limit         # refine
    return motion(a[best], b[best]), best

wrong = b.copy(); bad = rng.permutation(300)[:90]                # 30% of the matches are wrong
wrong[bad] = rng.uniform(-0.6, 0.6, (90, 2))
_, d1 = unpack(motion(a, wrong), a, wrong)
E, ok = ransac(a, wrong); _, d2 = unpack(E, a[ok], wrong[ok])
print(f"direction wrong by {degrees(d1, t):.0f} degrees, {degrees(d2, t):.1f} with RANSAC")
print(f"kept {ok.sum()} pairs out of 300, wrong ones among them: {ok[bad].sum()}")
```
```text
direction wrong by 73 degrees, 0.2 with RANSAC
kept 209 pairs out of 300, wrong ones among them: 0
```

![Le coppie prima e dopo RANSAC](figures/flow.it.svg)

Usando tutto, la direzione è sbagliata di 73 gradi: inutile. Con **RANSAC** l'errore è di 0,2 gradi, e tra le 209 coppie tenute non ce n'è una falsa. L'idea è semplice: 8 coppie a caso, un movimento, *quante delle altre sono d'accordo?* Ripeti 300 volte. Le coppie giuste votano tutte la stessa cosa, quelle sbagliate si disperdono.

Perché 300 tentativi? La probabilità che 8 coppie a caso siano tutte giuste è $0{,}7^8 \approx 0{,}06$. In 300 tentativi ce ne sono circa 17 fortunati, e ne basta uno.

### Passo 3: due giri di corridoi

Ora un robot vero e proprio, visto dall'alto. Percorre due volte un rettangolo di corridoi, 256 metri, e scatta una foto ogni mezzo metro. Ha una telecamera di profondità, quindi conosce la scala. Le "foto" qui sono semplificate: un elenco di segni riconoscibili, ognuno con la sua posizione vista dal robot, più imprecisa se è lontano.

```python
def along(d, w=40, h=24):
    """The robot's true path: a rectangle of corridors, walked in circles. d = metres walked"""
    d = d % (2 * (w + h)); q = np.pi / 2
    for length, x, y, a in ((w, 0, 0, 0), (h, w, 0, q), (w, w, h, 2 * q), (h, 0, h, 3 * q)):
        if d < length: return np.array([x + d * np.cos(a), y + d * np.sin(a), a])
        d -= length

def join(p, m):
    """Pose p (x, y, angle), then a movement m seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * m[0] - s * m[1], p[1] + s * m[0] + c * m[1], p[2] + m[2]])

def between(p, q):
    """The movement that leads from p to q, seen from p"""
    c, s = np.cos(p[2]), np.sin(p[2]); d = q[:2] - p[:2]
    a = (q[2] - p[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], a])

rng = np.random.default_rng(1); steps = np.arange(0, 256, 0.5)   # two laps, 2 photos a metre
truth = np.array([along(d) for d in steps])
spot = rng.uniform(0, 128, 900); side = rng.choice([-1.5, 1.5], 900) + rng.normal(0, 0.1, 900)
word = rng.integers(0, 5000, 900)                                # what each mark looks like
twin = np.flatnonzero((spot > 10) & (spot < 22))                 # a hotel: two identical corridors
spot[(spot > 74) & (spot < 86)] = 200
spot = np.r_[spot, spot[twin] + 64]; side = np.r_[side, side[twin]]; word = np.r_[word, word[twin]]
keep = spot < 150; spot, side, word = spot[keep], side[keep], word[keep]
near = np.array([along(d) for d in spot])                        # posters, doors, corners
marks = near[:, :2] + side[:, None] * np.c_[-np.sin(near[:, 2]), np.cos(near[:, 2])]

def look(p):
    """Which marks the robot sees, and where, from itself. The farther, the less precise"""
    d = marks - p[:2]; c, s = np.cos(p[2]), np.sin(p[2])
    q = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    seen = (q[:, 0] > 0.5) & (q[:, 0] < 8) & (abs(q[:, 1]) < q[:, 0] + 1) & (abs(q[:, 1]) < 3)
    w, first = np.unique(word[seen], return_index=True); z = q[seen][first]
    return w, z + rng.normal(0, 0.015, z.shape) * np.linalg.norm(z, axis=1, keepdims=True)

def moved(A, B):
    """The movement between two photos, from the marks visible in both"""
    _, i, j = np.intersect1d(A[0], B[0], return_indices=True); a, b = B[1][j], A[1][i]
    ca, cb = a.mean(0), b.mean(0); u, v = a - ca, b - cb
    th = np.arctan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum())
    c, s = np.cos(th), np.sin(th)
    return np.array([*(cb - np.array([[c, -s], [s, c]]) @ ca), th])

photos = [look(p) for p in truth]; path = [truth[0]]
for A, B in zip(photos, photos[1:]): path.append(join(path[-1], moved(A, B)))
path = np.array(path); error = np.linalg.norm(path[:, :2] - truth[:, :2], axis=1)
for m in (10, 40, 128): print(f"after {m:3} metres: {error[steps == m][0]:.2f} m of error")
print(f"over the two laps: {error.mean():.2f} m on average, at worst {error.max():.2f} m")
```
```text
after  10 metres: 0.06 m of error
after  40 metres: 0.66 m of error
after 128 metres: 1.34 m of error
over the two laps: 1.40 m on average, at worst 3.65 m
```

![Il percorso stimato e quello vero](figures/drift.it.svg)

Dopo 10 metri l'errore è di 6 centimetri, dopo 40 è di 66, e nel punto peggiore supera i tre metri e mezzo. Ogni movimento, preso da solo, è quasi perfetto. Sono 511, uno in fila all'altro.

Guarda che cosa fa più danno: gli **angoli**. Un grado sbagliato in una curva, dopo 40 metri di corridoio, vale 70 centimetri.

### Passo 4: ci sono già stato?

Per ogni foto cerchiamo tra quelle vecchie la più simile, contando quanti segni hanno in comune. Sopra la metà, diciamo "stesso posto". Ma abbiamo messo una trappola: è un albergo, e due tratti di corridoio sono **identici**, stessi quadri, stesse porte.

```python
def alike(A, B): return len(np.intersect1d(A[0], B[0])) / len(np.union1d(A[0], B[0]))

loops = []
for j in range(60, len(photos), 4):                              # one in four, against the old ones
    score = [alike(photos[i], photos[j]) for i in range(j - 50)]; i = int(np.argmax(score))
    if score[i] > 0.5: loops.append((i, j))
real = [np.linalg.norm(truth[i][:2] - truth[j][:2]) < 3 for i, j in loops]
print(f"places recognised: {len(loops)}, true {sum(real)}, false {len(real) - sum(real)}")
i, j = loops[real.index(False)]
print(f"photo {j} looks like photo {i} ({alike(photos[i], photos[j]):.0%}), "
      f"but they are {np.linalg.norm(truth[i][:2] - truth[j][:2]):.0f} m apart")
```
```text
places recognised: 69, true 61, false 8
photo 144 looks like photo 16 (67%), but they are 34 m apart
```

Riconosce 69 posti: 61 veri e 8 falsi. La foto 144 somiglia per due terzi alla 16, ma i due posti distano 34 metri. Guardando solo le immagini, nessuno potrebbe accorgersene.

### Passo 5: assestare la catena

Teniamo per ora solo i 61 loop veri, e costruiamo il grafo: 512 pose, 511 molle per i passi, 61 per i ritorni. Il programma sposta tutte le pose insieme, finché le molle sono in pace.

```python
def tidy(path, edges, robust=False, turns=15):
    """Moves all the poses together until the movements between them agree as much as possible"""
    x = path.copy(); n = len(x)
    for _ in range(turns):
        H = np.zeros((3 * n, 3 * n)); g = np.zeros(3 * n); H[:3, :3] = np.eye(3) * 1e9    # anchor
        for i, j, m, w in edges:
            c, s = np.cos(x[i, 2]), np.sin(x[i, 2]); d = x[j, :2] - x[i, :2]
            e = between(x[i], x[j]) - m; e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
            A = np.array([[-c, -s, c * d[1] - s * d[0]], [s, -c, -c * d[0] - s * d[1]], [0, 0, -1]])
            B = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]); W = np.diag(w)
            if robust: W = W / (1 + e @ W @ e / 10) ** 2         # who disagrees a lot counts little
            I, J = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            H[I, I] += A.T @ W @ A; H[I, J] += A.T @ W @ B; g[I] += A.T @ W @ e
            H[J, I] += B.T @ W @ A; H[J, J] += B.T @ W @ B; g[J] += B.T @ W @ e
        x -= np.linalg.solve(H, g).reshape(n, 3)
    return x

def mistake(x): return np.linalg.norm(x[:, :2] - truth[:, :2], axis=1)

walk = [(k, k + 1, moved(photos[k], photos[k + 1]), (1e4, 1e4, 1e5))
        for k in range(len(photos) - 1)]
close = [(i, j, moved(photos[i], photos[j]), (1e3, 1e3, 1e4)) for i, j in loops]
good = [e for e, ok in zip(close, real) if ok]
fixed = tidy(path, walk + good); print(f"odometry only: {mistake(path).mean():.2f} m on average")
print(f"with {len(good)} true loops: {mistake(fixed).mean():.2f} m")
```
```text
odometry only: 1.40 m on average
with 61 true loops: 0.57 m
```

![Prima e dopo il loop closure](figures/closed.it.svg)

L'errore medio scende da 1,40 a 0,57 metri. Non a zero, ed è giusto così: i loop dicono che il secondo giro passa dove passava il primo, non dove si trova il primo nel mondo. Il rettangolo resta leggermente storto.

### Passo 6: gli otto falsi

E se avessimo creduto a tutti i 69?

```python
broken = tidy(path, walk + close); saved = tidy(path, walk + close, robust=True)
print(f"with the false ones too: {mistake(broken).mean():.2f} m")
print(f"false ones included, but with a robust weight: {mistake(saved).mean():.2f} m")
```
```text
with the false ones too: 16.67 m
false ones included, but with a robust weight: 0.57 m
```

![La mappa piegata dai loop falsi](figures/broken.it.svg)

16,67 metri. Otto molle false hanno tirato insieme due lati opposti dell'edificio, e la mappa si è piegata su sé stessa. È **dodici volte peggio di non correggere niente**.

Il rimedio è una riga: un peso **robusto**. Se dopo l'assestamento una molla è ancora tesissima, probabilmente mente, e le si dà meno retta. Con le stesse 69 molle si torna a 0,57. Funziona perché la maggioranza è vera e l'odometria di partenza è buona. Se i falsi fossero tanti, o tutti d'accordo tra loro, non basterebbe.

### Passo 7: guardare la mappa

L'errore rispetto al percorso vero lo conosciamo solo perché il mondo è inventato. Sul campo si guarda la mappa: lo stesso muro, visto nel primo e nel secondo giro, è disegnato una volta o due?

```python
def doubled(x):
    """The same mark drawn on lap one and on lap two: how far apart are the two copies?"""
    spots = [{}, {}]
    for k, (w, z) in enumerate(photos):
        c, s = np.cos(x[k, 2]), np.sin(x[k, 2]); here = z @ np.array([[c, s], [-s, c]]) + x[k, :2]
        for name, q in zip(w, here):
            spots[k >= 256].setdefault(name, []).append(q)
    gap = [np.linalg.norm(np.median(spots[0][w], 0) - np.median(spots[1][w], 0))
           for w in spots[0] if w in spots[1] and w not in set(word[twin])]
    return np.median(gap)

for name, x in (("odometry only", path), ("after closing the loops", fixed)):
    print(f"{name}: each wall is drawn twice, {100 * doubled(x):.0f} cm apart")
```
```text
odometry only: each wall is drawn twice, 131 cm apart
after closing the loops: each wall is drawn twice, 3 cm apart
```

Da 131 centimetri a 3. Per un robot che deve passare da una porta larga 80, è la differenza tra lavorare e restare fermo.

Per eseguirlo: `python learn.py run 34`.

## In produzione

### Le tre parti di un sistema vero

| Parte | Che cosa fa | Quanto spesso |
|---|---|---|
| Tracking | Il movimento dall'ultima foto | Ogni foto, 30 volte al secondo |
| Mappa locale | Sistema insieme le ultime pose e i punti 3D (*bundle adjustment*) | Ogni *keyframe*, una foto che aggiunge qualcosa di nuovo |
| Loop closure | Cerca posti già visti e corregge tutto | Di rado, in un processo separato |

Vanno in thread diversi, perché il tracking non può mai aspettare gli altri due.

### Quali sensori

| Sensori | Scala | Punto debole |
|---|---|---|
| Una telecamera | No | Rotazioni sul posto; muri bianchi |
| Una telecamera più IMU | Sì, dopo un po' di movimento | Va calibrata e sincronizzata bene |
| Stereo o profondità | Sì, subito | Portata limitata a pochi metri |
| LiDAR | Sì | Corridoi lunghi e lisci, tutti uguali |

La scelta più comune per droni, visori e telefoni è **una telecamera più un'IMU**. Si completano: quando la foto è mossa, l'IMU tiene il filo.

### Partire da qualcosa che esiste

Non scrivere uno SLAM per un prodotto. **RTAB-Map** si integra bene con ROS 2 e telecamere di profondità; **ORB-SLAM3** è un riferimento nella ricerca, ma ha licenza GPLv3, da leggere prima di metterlo in un prodotto chiuso. **COLMAP** ricostruisce una scena con calma, a partire da foto, e serve per creare mappe di riferimento.

Il movimento tra due foto, con OpenCV, sono poche righe:

```python
import cv2

def step(gray1, gray2, K):
    """K: the camera matrix from the calibration"""
    orb = cv2.ORB_create(2000)                                  # recognisable details
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    a = cv2.KeyPoint_convert(k1, [m.queryIdx for m in good])
    b = cv2.KeyPoint_convert(k2, [m.trainIdx for m in good])
    E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    inliers, R, t, mask = cv2.recoverPose(E, a, b, K, mask=mask)
    return R, t, inliers                                        # few inliers: do not trust it
```

La riga con `0.75` tiene una coppia solo se la migliore è *nettamente* meglio della seconda: due finestre uguali vengono scartate subito.

### Misurare

- **ATE** (*absolute trajectory error*): la distanza media dal percorso vero, dopo aver sovrapposto i due percorsi. Dice se la mappa è giusta.
- **RPE** (*relative pose error*): l'errore su tratti brevi, per esempio ogni 10 metri. Dice quanto è buona l'odometria.
- **Quante volte si perde**, e in quanto tempo si ritrova. Per un prodotto è spesso il numero che conta di più.

Lo strumento `evo` li calcola. La verità arriva da dataset pubblici, come TUM RGB-D e KITTI, e poi da un percorso **tuo**: segni sul pavimento, misurati con il metro.

### Quando si perde

Succederà: luce spenta, qualcuno davanti all'obiettivo, il robot sollevato di peso. Serve un comportamento deciso prima.

1. Accorgersene: pochi inlier, o l'IMU che non è d'accordo.
2. Fermarsi, o proseguire piano con ruote e IMU.
3. Cercare un posto conosciuto (*relocalization*).
4. Se non lo trova, chiedere aiuto. Mai inventare una posizione.

### La mappa di oggi e quella di domani

I mobili si spostano, i negozi cambiano vetrina. Una mappa va aggiornata, con regole: che cosa si aggiunge, che cosa si dimentica, chi approva. E una mappa dell'interno di una casa è un dato personale: decidi dove sta, e se deve proprio uscire dal robot.

## Errori tipici

- **Girare sul posto.** Con una sola telecamera e nessuno spostamento, i punti 3D non si possono calcolare. Muoviti un po' anche di lato.
- **Muri bianchi e buio.** Niente dettagli, niente coppie. Conta gli inlier e avvisa sotto una soglia.
- **Persone e auto.** Se metà dell'immagine è un autobus che parte, RANSAC può credere che sia tu a muoverti. Escludi gli oggetti mobili con un detector.
- **Un loop accettato solo perché le foto si somigliano.** Verifica anche la geometria, e chiedi tre conferme di fila.
- **La posizione che salta.** Dopo un loop closure la mappa si corregge di colpo. Chi guida il robot deve usare la posizione continua dell'odometria, non quella corretta.
- **Calibrazione vecchia.** Una lente cambiata o un obiettivo rimesso a fuoco e tutto deriva di più, senza errori nei log.
- **Provare sempre lo stesso corridoio.** Prova con luce diversa, in senso inverso, dopo una settimana.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Visual odometry | Ricavare il proprio movimento dalle immagini |
| SLAM | Capire dove sei e disegnare la mappa insieme |
| Posa | Posizione e direzione in un certo momento |
| Matrice essenziale | La tabella che lega le due viste di una scena |
| RANSAC | Molti tentativi con pochi dati a caso; vince quello con più consensi |
| Inlier | Una coppia d'accordo con il movimento trovato |
| Triangolazione | Trovare un punto 3D da due direzioni |
| Deriva (*drift*) | L'errore che si accumula passo dopo passo |
| Loop closure | Riconoscere un posto e correggere il percorso |
| Pose graph | Pose legate da movimenti misurati |
| Bundle adjustment | Sistemare insieme pose e punti 3D |
| Keyframe | Una foto tenuta perché aggiunge informazioni |

## Esercizio: Da due foto a una mappa

Scrivi i pezzi che portano dai punti riconosciuti a un percorso corretto.

- **`essential`** trova la matrice `E` da almeno 8 coppie. *Suggerimento: ogni coppia dà la riga `outer([b, 1], [a, 1])`; prendi l'ultima riga di `Vt` della SVD, poi rendi `E` valida con valori singolari 1, 1, 0.*
- **`triangulate`** trova il punto 3D visto da due telecamere.
- **`ransac`** resiste alle coppie sbagliate. *Suggerimento: usa `distance`, già scritta, per contare chi è d'accordo.*
- **`compose`** e **`relative`** uniscono e confrontano pose in due dimensioni. *Suggerimento: sono una l'inverso dell'altra, e l'angolo va riportato tra −π e π.*
- **`close_loop`** distribuisce l'errore di chiusura lungo il percorso. *Suggerimento: alla posa `i` di `n` tocca la quota `i / (n - 1)`.*
- **`ate`** misura l'errore dopo aver sovrapposto i due percorsi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 34
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Quanto regge RANSAC?** Porta le coppie false dal 30% al 50% e al 70%. *Suggerimento: calcola prima quanti tentativi servono, con $0{,}5^8$ e $0{,}3^8$.*
2. **Meno loop.** Tieni solo un loop, l'ultimo. Quanto migliora la mappa? *Suggerimento: spesso il primo loop fa la maggior parte del lavoro.*
3. **Una bussola.** Aggiungi alle pose una misura della direzione assoluta, con 2 gradi di errore. *Suggerimento: è una molla che tocca una sola posa. Guarda quanto cala la deriva, anche senza loop.*
4. **Dati veri.** Scarica una sequenza di TUM RGB-D, usa `step` su foto vicine, unisci i movimenti e confronta con la verità usando `evo`. *Suggerimento: con una sola telecamera, fai allineare anche la scala con `evo_ape tum --align --correct_scale`.*

**Hai finito quando** sai spiegare perché la scala non si vede, le coppie false non rovinano il movimento, la deriva è misurata in percentuale dei metri percorsi, un loop falso non piega la mappa, e il robot sa che cosa fare quando si perde.

## Mettiti alla prova

**1. Con una sola telecamera, che cosa non puoi sapere del movimento tra due foto?**

- **A.** Di quanto è ruotata
- **B.** In che direzione si è spostata
- **C.** Quanti metri ha percorso

<details>
<summary>Risposta</summary>

**C.** Una stanza vera e il suo modellino, con passi in proporzione, danno foto identiche. La scala deve arrivare da un altro sensore.

</details>

**2. Il 30% delle coppie di punti è sbagliato. Che cosa fa RANSAC?**

- **A.** Fa la media di tutte
- **B.** Prova con poche coppie a caso, molte volte, e tiene il movimento con cui più coppie sono d'accordo
- **C.** Chiede a una persona

<details>
<summary>Risposta</summary>

**B.** Le coppie giuste sono d'accordo tra loro. Quelle sbagliate, ognuna per conto suo.

</details>

**3. Perché la visual odometry, da sola, sbaglia sempre di più?**

- **A.** Ogni passo parte dalla fine del precedente, e i piccoli errori si accumulano
- **B.** La telecamera si sporca
- **C.** Le foto sono troppe

<details>
<summary>Risposta</summary>

**A.** Un errore di mezzo grado in una curva sposta tutto quello che viene dopo.

</details>

**4. Che cos'è un loop closure?**

- **A.** La fine del programma
- **B.** Riconoscere un posto già visto e usarlo per correggere tutto il percorso
- **C.** Un giro di prova

<details>
<summary>Risposta</summary>

**B.** Nel nostro esempio, i muri disegnati due volte passano da 131 a 3 centimetri di distanza.

</details>

**5. Due corridoi di un albergo sono identici. Che cosa succede se il robot li scambia?**

- **A.** Niente, si corregge da solo
- **B.** Perde un po' di tempo
- **C.** Pochi loop falsi bastano a piegare l'intera mappa

<details>
<summary>Risposta</summary>

**C.** Con 8 falsi su 69 l'errore sale da 1,40 a 16,67 metri: molto peggio che non correggere niente.

</details>

## Per approfondire

- [Introduction to Visual SLAM (free book)](https://github.com/gaoxiang12/slambook-en)
- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- [evo: measuring a trajectory](https://github.com/MichaelGrupp/evo)

---

[← 33. Sensor fusion: telecamera, LiDAR, radar e IMU insieme](../33-sensor-fusion/README.it.md) &nbsp;·&nbsp; [35. Attention: come le parole si influenzano a vicenda →](../../06-transformers-and-multimodal-models/35-attention/README.it.md)
