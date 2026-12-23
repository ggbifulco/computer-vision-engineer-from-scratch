[Computer Vision Engineer from scratch](../../../README.it.md) / [Vedere come una macchina](../README.it.md)

# Geometria della fotocamera

Dal mondo al pixel e ritorno: proiezione, calibrazione, omografie.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry)

## Perché ti serve

Un rilevatore dice "auto al pixel 812, 430". L'azienda vuole sapere a quanti metri è e a che velocità va. Il ponte tra pixel e metri è la geometria, che nessuna quantità di dati sostituisce e che spesso si risolve con quattro punti e un sistema lineare.

## Come funziona

Il modello di base è il **foro stenopeico**: un punto `(X, Y, Z)` finisce nel pixel `u = f·X/Z + cx`, `v = f·Y/Z + cy`. La divisione per `Z` è la prospettiva: ciò che è lontano appare piccolo.

- **Parametri interni**: focale `f` e centro `(cx, cy)`, propri della fotocamera.
- **Parametri esterni**: rotazione e traslazione, cioè dove si trova.
- **Distorsione**: le lenti curvano le linee, va corretta prima di misurare.

Se i punti di interesse stanno su un **piano**, come una strada o un campo, il passaggio pixel → metri è una matrice 3×3 chiamata **omografia**. Quattro corrispondenze bastano per calcolarla. Con corrispondenze imperfette si usa **RANSAC**: prova molti gruppi di quattro e tiene quello che mette d'accordo più punti.

## Costruiscilo

Una camera virtuale guarda una strada. Stimiamo l'omografia da punti noti, alcuni sbagliati, e misuriamo la velocità di un'auto.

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

Eseguilo: `python learn.py run 4`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
car moved 51.0 pixels
true 72.0 km/h | all points 62.7 | RANSAC 71.7 using 24 of 30 points
```

## In produzione

Calibra ogni telecamera con una scacchiera e una ventina di viste (`cv2.calibrateCamera`), poi conserva i parametri accanto al flusso video. Per un oggetto usa il punto in cui **tocca terra**, il centro del lato inferiore del riquadro: solo quello sta sul piano. Controlla periodicamente alcuni punti fissi: basta un urto perché tutte le misure slittino.

## Dove si rompe

- **Misurare lontano dai punti di calibrazione.** Verso l'orizzonte un pixel vale metri: l'errore esplode.
- **Ridimensionare senza aggiornare `K`.** Dimezzando l'immagine si dimezzano anche focale e centro.
- **Ignorare la distorsione grandangolare.** Le strade ai bordi risultano curve.

## Esercizio: Profondità da due viste

Una sola immagine non può darti la distanza; due sì. Triangola un punto dalla sua posizione in due fotocamere calibrate, poi usa l'errore di riproiezione per scoprire le corrispondenze sbagliate.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 4
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Riprendi un tavolo o un cortile da un'angolazione qualsiasi e produci la vista dall'alto in scala. **È fatto quando** misuri tre distanze sull'immagine raddrizzata con un errore sotto il 3% rispetto al metro.

## Controlla di aver capito

**1. Da una singola immagine, senza altre informazioni, puoi sapere la distanza di un punto?**

- **A.** Sì, dal pixel
- **B.** Sì, dalla lunghezza focale
- **C.** No: tutti i punti sullo stesso raggio cadono sullo stesso pixel

<details>
<summary>Risposta</summary>

**C.** Serve un vincolo: un piano noto, una dimensione nota, una seconda vista.

</details>

**2. Quando un'omografia è esatta?**

- **A.** Quando i punti stanno su un piano, o la camera ruota soltanto
- **B.** Sempre
- **C.** Solo con immagini in bianco e nero

<details>
<summary>Risposta</summary>

**A.** Oggetti fuori dal piano subiscono parallasse e risultano deformati.

</details>

## Per approfondire

- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)

---

[← 3. Filtri, bordi e visione classica](../03-image-filtering/README.it.md) &nbsp;·&nbsp; [5. Gradienti e autodiff da zero →](../../02-neural-networks-from-scratch/05-gradients-autodiff/README.it.md)
