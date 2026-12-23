[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# La geometria della fotocamera

Dal mondo ai pixel e ritorno: proiezione, calibrazione, omografia.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry)

## A cosa serve

Un detector dice "auto al pixel 812, 430". L'azienda vuole sapere a quanti metri si trova e a che velocità va. Per passare dai pixel ai metri serve la geometria, che nessuna quantità di dati può sostituire e che spesso si riduce a quattro punti e un sistema lineare.

## Come funziona

Il modello di base è quello **pinhole**: un punto `(X, Y, Z)` finisce nel pixel `u = f·X/Z + cx`, `v = f·Y/Z + cy`. La prospettiva sta tutta nella divisione per `Z`: più un oggetto è lontano, più appare piccolo.

- **Parametri intrinseci**: la focale `f` e il centro `(cx, cy)`, che dipendono dalla fotocamera.
- **Parametri estrinseci**: rotazione e traslazione, cioè dove si trova la fotocamera.
- **Distorsione**: le lenti incurvano le linee, quindi va corretta prima di misurare.

Se i punti che ti interessano stanno su un **piano**, come una strada o un campo da gioco, per passare dai pixel ai metri basta una matrice 3×3 chiamata **omografia**, che si calcola con quattro corrispondenze. Se alcune corrispondenze sono sbagliate si usa **RANSAC**, che prova molti gruppi di quattro punti e tiene quello con cui sono d'accordo più punti.

## Scriviamo il codice

Una fotocamera virtuale inquadra una strada. Stimiamo l'omografia da punti noti, alcuni dei quali sbagliati, e misuriamo la velocità di un'auto.

```python
import numpy as np
rng = np.random.default_rng(0)

# Camera 6 m above the road, tilted down by 20 degrees
f, cx, cy = 1000, 640, 360
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
a = np.deg2rad(20)
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

def project(ground):                                   # ground = (x right, z forward) in metres
    P = np.c_[ground[:, 0], np.full(len(ground), 6.0), ground[:, 1]]   # y points down, road at +6
    q = P @ R.T @ K.T
    return q[:, :2] / q[:, 2:]                         # perspective division

def homography(src, dst):                              # direct linear transform with normalisation
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
        return np.c_[p, np.ones(len(p))] @ T.T, T
    (s, Ts), (d, Td) = norm(src), norm(dst)
    A = []
    for (x, y, _), (u, v, _) in zip(s, d):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)     # the null direction
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]

def apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]

def ransac(src, dst, tol, tries=500):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        i = rng.choice(len(src), 4, replace=False)
        ok = np.linalg.norm(apply(homography(src[i], dst[i]), src) - dst, axis=1) < tol
        if ok.sum() > best.sum(): best = ok
    return homography(src[best], dst[best]), best

ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(ground) + rng.normal(0, 0.5, (30, 2))
pixels[:6] += rng.uniform(80, 200, (6, 2))              # six wrong correspondences

car = project(np.array([[1.0, 40.0], [1.0, 30.0]]))     # 10 m in 0.5 s = 72 km/h
def speed(H): p = apply(H, car); return np.linalg.norm(p[1] - p[0]) / 0.5 * 3.6

H_all = homography(pixels, ground)
H, inliers = ransac(pixels, ground, tol=0.5)
print("car moved", np.linalg.norm(car[1] - car[0]).round(), "pixels")
print(f"true 72.0 km/h | all points {speed(H_all):.1f} | RANSAC {speed(H):.1f} using {inliers.sum()} of 30 points")
```

Per eseguirlo: `python learn.py run 4`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
car moved 51.0 pixels
true 72.0 km/h | all points 62.7 | RANSAC 71.7 using 24 of 30 points
```

## In produzione

Calibra ogni telecamera con una scacchiera e una ventina di scatti (`cv2.calibrateCamera`), poi conserva i parametri insieme allo stream. Per ogni oggetto usa il punto in cui **tocca terra**, cioè il centro del lato inferiore del bounding box: è l'unico che sta davvero sul piano. Ogni tanto ricontrolla qualche punto fisso, perché basta un urto per falsare tutte le misure.

## Errori tipici

- **Misurare lontano dai punti di calibrazione.** Vicino all'orizzonte un pixel vale metri e l'errore esplode.
- **Ridimensionare senza aggiornare `K`.** Se dimezzi l'immagine, si dimezzano anche focale e centro.
- **Ignorare la distorsione dei grandangoli.** Ai bordi le strade risultano curve.

## Esercizio: Ricavare la profondità da due viste

Da una sola immagine non puoi sapere a che distanza si trova un punto, da due sì. Triangola un punto partendo dalla sua posizione in due fotocamere calibrate, poi usa l'errore di riproiezione per scoprire le corrispondenze sbagliate.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 4
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Riprendi un tavolo o un cortile da un'angolazione qualsiasi e ricava la vista dall'alto, in scala. **Hai finito quando** misuri tre distanze sull'immagine raddrizzata con un errore sotto il 3% rispetto al metro.

## Mettiti alla prova

**1. Da una sola immagine, senza altre informazioni, puoi sapere a che distanza si trova un punto?**

- **A.** Sì, dal pixel
- **B.** Sì, dalla lunghezza focale
- **C.** No: tutti i punti sullo stesso raggio finiscono sullo stesso pixel

<details>
<summary>Risposta</summary>

**C.** Serve un'informazione in più: un piano noto, una dimensione nota o una seconda vista.

</details>

**2. Quando un'omografia è esatta?**

- **A.** Quando i punti stanno su un piano, oppure la fotocamera ruota soltanto
- **B.** Sempre
- **C.** Solo con immagini in bianco e nero

<details>
<summary>Risposta</summary>

**A.** Gli oggetti fuori dal piano sono soggetti a parallasse e risultano deformati.

</details>

## Per approfondire

- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)

---

[← 3. Filtri, bordi e computer vision classica](../03-image-filtering/README.it.md) &nbsp;·&nbsp; [5. Gradienti e autodiff da zero →](../../02-neural-networks-from-scratch/05-gradients-autodiff/README.it.md)
