[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# La geometria della fotocamera: dai pixel ai metri

Una telecamera sopra una strada vede un'auto spostarsi di 51 pixel. A quanti chilometri all'ora andava? Impari come il mondo finisce in un'immagine, e come tornare indietro con quattro punti misurati.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/05-camera-geometry/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/camera-geometry)

## A cosa serve

Un Comune installa una telecamera sopra una strada. Un modello trova le auto e dice dove sono nell'immagine: al primo fotogramma questa è al pixel (665, 157), mezzo secondo dopo al pixel (673, 207). Si è spostata di 51 pixel.

E quindi? Nessuno vuole sapere quanti pixel al secondo fa un'auto. La domanda è se andava a 40 o a 90 all'ora.

Per rispondere serve la geometria: capire come un punto del mondo finisce in un pixel, e fare il percorso al contrario. Nessuna rete neurale può sostituirla del tutto, e la buona notizia è che spesso bastano **quattro punti misurati con un metro** e un sistema di equazioni.

Le stesse idee servono ovunque una macchina debba misurare guardando:

- un robot che prende un oggetto deve sapere dov'è, in centimetri;
- un'app che scansiona documenti raddrizza la foto di un foglio;
- nello sport, la grafica del fuorigioco è disegnata sul campo e non sullo schermo;
- un'auto con due telecamere stima la distanza di quella davanti.

In questa lezione costruisci una telecamera virtuale e la usi per misurare la velocità.

## Come funziona

### Come nasce un'immagine

Immagina una scatola con un forellino da una parte e uno schermo dall'altra. La luce di ogni punto del mondo passa dal foro e colpisce lo schermo in un punto preciso. È il modello **pinhole** (foro di spillo), e descrive bene quasi tutte le fotocamere.

![La stessa persona, al doppio della distanza, nell'immagine è alta la metà](figures/pinhole.it.svg)

*Disegniamo l'immagine davanti all'obiettivo invece che dietro: i conti sono gli stessi, ma non è capovolta.*

I due triangoli, quello piccolo fino all'immagine e quello grande fino alla persona, hanno la stessa forma. Quindi i lati sono in proporzione:

$$\frac{\text{altezza nell'immagine}}{f} = \frac{\text{altezza vera}}{Z}$$

- $Z$ è la distanza della persona;
- $f$ è la **lunghezza focale**, la distanza tra il foro e l'immagine. Uno zoom ha $f$ grande, un grandangolo $f$ piccola. La misuriamo in pixel, così il risultato è già in pixel.

Con $f = 1000$, una persona di 1,8 m a 10 m occupa $1000 \times 1{,}8 / 10 = 180$ pixel. A 20 m ne occupa 90.

Tutta la **prospettiva** sta in quella divisione per $Z$. È il motivo per cui i binari sembrano incontrarsi: la distanza tra loro resta la stessa, ma viene divisa per un numero sempre più grande.

### Che cosa si perde

Una bambola di 18 cm a 1 metro occupa 180 pixel, esattamente come la persona a 10 metri. L'immagine non può distinguerle. Quando il mondo passa sullo schermo la distanza sparisce, e di ogni punto resta solo la direzione.

Tienilo a mente ogni volta che qualcuno ti chiede "a che distanza è?" con una foto sola. Serve un'informazione in più:

- una **misura nota**: so che le persone sono alte circa 1,7 m;
- un **piano noto**: so che le auto stanno sulla strada;
- una **seconda vista**: un'altra telecamera, spostata.

In questa lezione usiamo la seconda e la terza.

### La matrice della fotocamera

Un punto ha tre coordinate viste dalla fotocamera: $X$ verso destra, $Y$ verso il basso, $Z$ in avanti. Il suo pixel è:

$$u = f\,\frac{X}{Z} + c_x \qquad v = f\,\frac{Y}{Z} + c_y$$

$(c_x, c_y)$ è il centro dell'immagine, perché i pixel si contano dall'angolo in alto a sinistra e non dal centro. Si può scrivere come una matrice, la **matrice intrinseca**:

$$K = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

Moltiplichi $K$ per $(X, Y, Z)$, ottieni tre numeri e dividi i primi due per il terzo. Quella divisione alla fine è la prospettiva, e la ritroverai in ogni formula della lezione.

$K$ dipende solo dalla fotocamera. Poi c'è *dove* si trova e *come* è girata: una **rotazione** $R$ e uno spostamento $t$. Si chiamano **parametri estrinseci**, e cambiano se qualcuno urta il palo.

### Il piano: quattro punti bastano

Le auto stanno tutte sull'asfalto, che è (quasi) un piano. Se ci limitiamo a quel piano, a ogni pixel corrisponde **un solo** punto della strada, e il passaggio si può fare in tutti e due i versi con una matrice 3 × 3, l'**omografia** $H$:

$$\begin{bmatrix} a \\ b \\ c \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \qquad x = \frac{a}{c} \quad z = \frac{b}{c}$$

Si entra con un pixel $(u, v)$ e si esce con i metri: $x$ di lato e $z$ in avanti.

![Un trapezio nell'immagine è un rettangolo sulla strada](figures/road.it.svg)

*I quattro punti verdi sono stati misurati con un metro. Da lì in poi sappiamo raddrizzare tutto.*

Come si trova $H$? Ha 9 numeri, ma uno si può fissare a 1, perché moltiplicarli tutti per 2 non cambia i rapporti. Ne restano 8. Ogni punto noto dà due equazioni, una per $x$ e una per $z$. Quindi:

$$4 \text{ punti} \times 2 \text{ equazioni} = 8 \text{ equazioni per } 8 \text{ incognite}$$

È un sistema lineare come quelli che sai già risolvere. L'unica condizione è che tre dei quattro punti non siano in fila.

### I metri dentro un pixel

Vicino alla telecamera un pixel copre un centimetro di strada. Lontano ne copre sempre di più.

![Quanta strada c'è dentro un pixel](figures/ruler.it.svg)

*A 80 metri, sbagliare di un pixel vuol dire sbagliare di un metro.*

Questo grafico andrebbe disegnato prima di promettere qualsiasi misura. Dice fino a dove ci si può fidare.

### Quando qualche punto è sbagliato

Con più di quattro punti il risultato è più stabile, perché i piccoli errori si compensano. Ma se un punto è proprio sbagliato, per esempio perché hai confuso due strisce, non si compensa niente.

![Bastano pochi punti sbagliati per trascinare via la retta](figures/ransac.it.svg)

*La stessa idea con una retta, che è più facile da disegnare di un'omografia.*

**RANSAC** ribalta il ragionamento. Invece di accontentare tutti:

1. pesca a caso il minimo numero di punti che serve, qui quattro;
2. calcola la soluzione con quelli;
3. conta quanti altri punti sono d'accordo, cioè cadono vicino;
4. ripete qualche centinaio di volte e tiene la soluzione con più consensi.

I punti giusti raccontano tutti la stessa storia. Quelli sbagliati raccontano ognuno la propria, e non raccolgono mai molti voti.

Quante prove servono? Se il 20% dei punti è sbagliato, la probabilità di pescarne quattro buoni è circa $0{,}8^4 \approx 0{,}41$. Con dieci prove è quasi impossibile non trovarne mai: $0{,}59^{10} \approx 0{,}005$, una volta su duecento.

### Le lenti non sono fori

Le lenti vere, soprattutto i grandangoli delle telecamere di sorveglianza, incurvano le linee.

![Un grandangolo incurva le linee verso il centro](figures/lens.it.svg)

*Al centro quasi non si nota, ai bordi sì.*

Si descrive con pochi numeri. Con uno solo, $k$, e con $r$ distanza dal centro:

$$r' = r\,(1 + k\,r^2)$$

Se $k$ è negativo i punti lontani vengono tirati verso il centro. Un'omografia trasforma linee dritte in linee dritte, quindi non può correggere questa curva: bisogna toglierla prima.

### Due occhi

Chiudi un occhio, poi l'altro: il dito davanti al naso salta, la montagna sullo sfondo no.

![Il punto più vicino si sposta di più tra una vista e l'altra](figures/stereo.it.svg)

*Due telecamere affiancate. Le barre bianche sono le due immagini.*

Lo spostamento di un punto tra le due immagini si chiama **disparità**, $d$. Con le telecamere a distanza $B$ l'una dall'altra:

$$Z = \frac{f\,B}{d}$$

Tanto spostamento vuol dire vicino, poco vuol dire lontano. È il principio della **visione stereo**, usata su robot, droni e auto.

## Scriviamo il codice

### Passo 1: la divisione che fa la prospettiva

Cominciamo dalla formula più semplice.

```python
import numpy as np
rng = np.random.default_rng(0)

f = 1000                                               # focal length, in pixels
for z in (5, 10, 20, 40):
    print(f"a person 1.8 m tall at {z:>2} m is {f * 1.8 / z:.0f} pixels tall")
print("a doll 0.18 m tall at 1 m:", round(f * 0.18 / 1), "pixels")
```
```text
a person 1.8 m tall at  5 m is 360 pixels tall
a person 1.8 m tall at 10 m is 180 pixels tall
a person 1.8 m tall at 20 m is 90 pixels tall
a person 1.8 m tall at 40 m is 45 pixels tall
a doll 0.18 m tall at 1 m: 180 pixels
```

Ogni volta che la distanza raddoppia l'altezza si dimezza. E la bambola è indistinguibile dalla persona a 10 metri.

### Passo 2: una telecamera sopra la strada

Montiamo la telecamera a 6 metri di altezza, inclinata in basso di 20 gradi. `R` è la matrice di rotazione che conosci dall'algebra lineare, in versione 3D: la prima riga resta ferma perché giriamo intorno all'asse orizzontale. `project` ruota i punti, moltiplica per `K` e divide.

```python
K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])      # the camera
a = np.deg2rad(20)                                     # looking down by 20 degrees
R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
HEIGHT = 6.0                                           # metres above the road

def project(world):
    """World points (x right, y down, z forward), in metres -> pixels"""
    p = np.asarray(world, float) @ R.T @ K.T
    return p[:, :2] / p[:, 2:]                         # the division that makes perspective

def on_road(x, z):
    return np.c_[x, np.full(len(x), HEIGHT), z]

for z in (10, 20, 40):
    left, right = project(on_road(np.array([-1.75, 1.75]), np.array([z, z])))
    print(f"at {z} m the lane is {right[0] - left[0]:.0f} pixels wide, on row {left[1]:.0f}")
```
```text
at 10 m the lane is 306 pixels wide, on row 554
at 20 m the lane is 168 pixels wide, on row 302
at 40 m the lane is 88 pixels wide, on row 157
```

La corsia è larga 3,5 metri dappertutto, ma nell'immagine passa da 306 a 88 pixel. E più è lontana, più sta in alto.

### Passo 3: l'omografia da quattro punti

Adesso facciamo finta di non sapere nulla di `K` e `R`, come capita davvero. Abbiamo solo quattro segni sull'asfalto, misurati con un metro, e i loro pixel.

Le due righe aggiunte ad `A` per ogni punto vengono dalla formula di $x$: si moltiplicano i due lati per il denominatore, e quello che resta è lineare negli 8 numeri di $H$. `lstsq` risolve il sistema, e con più di quattro punti trova la soluzione che sbaglia meno.

```python
def homography(src, dst):
    """The 3 x 3 matrix that takes src to dst, from at least four pairs of points"""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0], 1).reshape(3, 3)

def move(H, points):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]

marks = np.array([[-1.75, 12], [1.75, 12], [-1.75, 30], [1.75, 30.0]])      # measured with a tape
seen = project(on_road(marks[:, 0], marks[:, 1]))
H = homography(seen, marks)
print("pixels of the four marks:\n", seen.round())
print("pixel (640, 375) is on the road at", move(H, [[640, 375]]).round(1)[0], "metres")
```
```text
pixels of the four marks:
 [[509. 475.]
 [771. 475.]
 [582. 207.]
 [698. 207.]]
pixel (640, 375) is on the road at [ 0.  15.7] metres
```

Dal pixel alla strada, senza sapere dove è montata la telecamera.

### Passo 4: a quanto andava?

I due pixel dell'inizio, trasformati in metri. Si dividono per il tempo e si moltiplicano per 3,6 per avere i chilometri all'ora.

```python
before, after = project(on_road(np.array([1.0, 1.0]), np.array([40.0, 30.0])))
metres = np.linalg.norm(np.subtract(*move(H, [before, after])))
print(f"the car moved {np.linalg.norm(after - before):.0f} pixels, that is {metres:.1f} metres")
print(f"in 0.5 seconds: {metres / 0.5 * 3.6:.0f} km/h")

print("one pixel lower is worth, on the road:")
for z in (10, 20, 40, 80):
    p = project(on_road(np.array([0.0]), np.array([z])))
    print(f"  at {z} m: {np.linalg.norm(move(H, p + [0, 1]) - move(H, p)):.2f} m")
```
```text
the car moved 51 pixels, that is 10.0 metres
in 0.5 seconds: 72 km/h
one pixel lower is worth, on the road:
  at 10 m: 0.02 m
  at 20 m: 0.07 m
  at 40 m: 0.26 m
  at 80 m: 0.98 m
```

72 km/h. Ma guarda la seconda parte: a 40 metri un pixel vale 26 centimetri. Se il rettangolo dell'auto balla di due pixel da un fotogramma all'altro, la velocità su mezzo secondo può sbagliare di circa 4 km/h. A 80 metri di circa 14. Per questo si misura vicino e su tratti più lunghi.

### Passo 5: sei punti sbagliati

Stavolta usiamo 30 punti, con mezzo pixel di incertezza. I primi sei sono abbinati male.

C'è un dettaglio importante. L'errore è nei **pixel**, perché è lì che abbiamo cliccato. Quindi stimiamo la matrice dalla strada ai pixel, dove l'errore si misura in modo uguale dappertutto, e poi la invertiamo.

```python
ground = np.c_[rng.uniform(-6, 6, 30), rng.uniform(12, 45, 30)]
pixels = project(on_road(*ground.T)) + rng.normal(0, 0.5, (30, 2)) # half a pixel off
pixels[:6] += rng.uniform(80, 200, (6, 2))                                  # six wrong pairs

def ransac(src, dst, tolerance, tries=300):
    best = np.zeros(len(src), bool)
    for _ in range(tries):
        four = rng.choice(len(src), 4, replace=False)
        miss = np.linalg.norm(move(homography(src[four], dst[four]), src) - dst, axis=1)
        if (miss < tolerance).sum() > best.sum():
            best = miss < tolerance
    return homography(src[best], dst[best]), best

def speed(H):
    return np.linalg.norm(np.subtract(*move(H, [before, after]))) / 0.5 * 3.6

H_all = homography(ground, pixels)                                       # from the road to pixels
H_ransac, good = ransac(ground, pixels, tolerance=3)                        # 3 pixels of tolerance
print(f"with all 30 points: {speed(np.linalg.inv(H_all)):.0f} km/h")
print(f"with RANSAC: {speed(np.linalg.inv(H_ransac)):.0f} km/h, keeping {good.sum()}",
      f"and dropping {np.flatnonzero(~good)}")
```
```text
with all 30 points: 16 km/h
with RANSAC: 72 km/h, keeping 24 and dropping [0 1 2 3 4 5]
```

Con tutti i punti la velocità diventa 16 km/h: una multa persa, o un'accusa ingiusta nell'altro caso. RANSAC scopre da solo i sei colpevoli, dal numero 0 al 5, e ritrova i 72.

### Passo 6: vedere la strada dall'alto

Se sappiamo dove finisce ogni pixel, possiamo ridisegnare tutta l'immagine come se la guardassimo dall'alto. È quello che fa un'app che raddrizza i documenti.

Il trucco è farlo **al contrario**. Se spostassi ogni pixel vecchio nella nuova posizione, resterebbero dei buchi dove non arriva nessuno. Invece per ogni pixel nuovo chiediamo: da dove vieni? Per questo `warp` usa la matrice inversa.

```python
v, u = np.mgrid[:720, :1280]
road = move(H, np.c_[u.ravel(), v.ravel()]).reshape(720, 1280, 2)           # metres of each pixel
x, z = road[..., 0], road[..., 1]
view = np.full((720, 1280), 95.0)
view[(abs(abs(x) - 1.75) < 0.1) & (z % 6 < 3)] = 235                        # dashed lines
view[(abs(x) < 1.2) & (abs(z - 18) < 0.5)] = 235                            # a stop line
view[(v < 5) | (z < 0) | (z > 60)] = 40

def warp(img, H_back, shape):
    """For each new pixel, ask where it comes from: this way there are no holes"""
    v, u = np.mgrid[:shape[0], :shape[1]]
    p = move(H_back, np.c_[u.ravel(), v.ravel()]).round().astype(int)
    ok = (p >= 0).all(1) & (p[:, 0] < img.shape[1]) & (p[:, 1] < img.shape[0])
    out = np.zeros(len(p))
    out[ok] = img[p[ok, 1], p[ok, 0]]
    return out.reshape(shape)

S = 20                                                                      # pixels per metre
to_road = np.array([[1 / S, 0, -5], [0, -1 / S, 36], [0, 0, 1]])            # top view -> metres
top = warp(view, np.linalg.inv(H) @ to_road, (26 * S, 10 * S))
columns = np.flatnonzero((top > 200).mean(0) > 0.3)
print("lines in the top view at", (columns / S - 5).round(1)[[0, -1]], "metres")
```
```text
lines in the top view at [-1.8  1.8] metres
```

Le due linee della corsia, che nell'immagine convergono, dall'alto sono parallele e a 3,5 metri l'una dall'altra. È il risultato che hai visto nella figura della strada.

### Passo 7: la lente

Un punto vicino al bordo, visto con una lente che incurva.

```python
def distort(pixels, k):
    """What a wide lens does: points far from the centre move inwards"""
    p = (pixels - K[:2, 2]) / f
    return p * (1 + k * (p ** 2).sum(1, keepdims=True)) * f + K[:2, 2]

def undistort(pixels, k, rounds=20):
    p = q = (pixels - K[:2, 2]) / f
    for _ in range(rounds):
        q = p / (1 + k * (q ** 2).sum(1, keepdims=True))
    return q * f + K[:2, 2]

lens = distort(project(on_road(np.array([5.0]), np.array([10.0]))), k=-0.25)
print("true position [5, 10] | ignoring the lens", move(H, lens).round(2)[0],
      "| correcting it", move(H, undistort(lens, -0.25)).round(2)[0])
```
```text
true position [5, 10] | ignoring the lens [ 4.81 10.25] | correcting it [ 5. 10.]
```

Ignorare la lente sposta il punto di oltre 30 centimetri. Per tornare indietro non c'è una formula diretta: `undistort` parte da un'ipotesi e la corregge più volte, finché non si muove più.

### Passo 8: due telecamere

Infine la visione stereo, con due telecamere a 12 centimetri l'una dall'altra. Che cosa succede se sbagliamo l'abbinamento di un solo pixel?

```python
BASE = 0.12                                                        # metres between the two eyes
for z in (1, 2, 5, 10, 20):
    shift = f * BASE / z
    wrong = f * BASE / (shift - 1)                                          # one pixel of mistake
    print(f"at {z:>2} m | shift {shift:5.1f} px | one pixel wrong: {wrong:.2f} m")
```
```text
at  1 m | shift 120.0 px | one pixel wrong: 1.01 m
at  2 m | shift  60.0 px | one pixel wrong: 2.03 m
at  5 m | shift  24.0 px | one pixel wrong: 5.22 m
at 10 m | shift  12.0 px | one pixel wrong: 10.91 m
at 20 m | shift   6.0 px | one pixel wrong: 24.00 m
```

A un metro l'errore è di un centimetro. A 20 metri è di quattro metri. L'errore cresce con il **quadrato** della distanza: il doppio più lontano, quattro volte più sbagliato. Per vedere lontano servono telecamere più distanti tra loro o una focale più lunga, e infatti $f$ e $B$ stanno al numeratore.

Per eseguirlo: `python learn.py run 5`.

## In produzione

### Calibrare una telecamera

$K$ e la distorsione si misurano una volta per ogni telecamera, con la **calibrazione**. Stampi una scacchiera, la incolli su qualcosa di rigido e la fotografi una ventina di volte da angoli diversi. OpenCV trova gli incroci e cerca i parametri che spiegano meglio dove sono finiti:

```python
import cv2, glob

board = np.zeros((9 * 6, 3), np.float32)
board[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 25          # squares of 25 mm
world, image = [], []
for name in glob.glob("board/*.jpg"):
    grey = cv2.imread(name, cv2.IMREAD_GRAYSCALE)
    found, corners = cv2.findChessboardCorners(grey, (9, 6))
    if found:
        corners = cv2.cornerSubPix(grey, corners, (11, 11), (-1, -1), (3, 30, 0.001))
        world.append(board); image.append(corners)
error, K, dist, _, _ = cv2.calibrateCamera(world, image, grey.shape[::-1], None, None)
print("average error in pixels:", round(error, 2))
```

L'ultimo numero è l'**errore di riproiezione**: rimetti i punti della scacchiera nell'immagine con i parametri trovati e misuri di quanto sbagli. Sotto mezzo pixel va bene. Sopra uno, rifai le foto: scacchiera piegata, foto mosse o tutte dalla stessa angolazione.

### Dalla strada ai numeri

Il resto lo fanno tre funzioni: `cv2.undistortPoints` toglie la distorsione, `cv2.findHomography(..., cv2.RANSAC, 3.0)` stima la matrice, `cv2.warpPerspective` raddrizza l'immagine.

Con un sistema vero, tieni a mente queste regole:

- **usa il punto che tocca terra**, cioè il centro del lato inferiore del rettangolo. È l'unico che sta davvero sul piano;
- **misura su più fotogrammi**, non su due soli: gli errori si compensano;
- **metti i punti di calibrazione dove poi misurerai**, non tutti vicini alla telecamera;
- **controlla ogni giorno** che qualche punto fisso, come un palo o una striscia, sia ancora al suo posto. Basta un colpo di vento per rendere sbagliate tutte le misure, senza nessun avviso;
- **confronta con una misura vera**: fai passare un'auto con il GPS e guarda la differenza.

### Come si misura la profondità, in pratica

| Metodo | Come funziona | Pregi | Limiti |
|---|---|---|---|
| Omografia | Un piano noto e quattro punti | Una telecamera qualsiasi | Solo per ciò che tocca il piano |
| Stereo | Due telecamere e la disparità | Funziona all'aperto | Fatica su muri lisci e lontano |
| Tempo di volo, LiDAR | Misura quanto ci mette la luce a tornare | Preciso anche al buio | Costa di più |
| Rete su immagine singola | Impara che cosa di solito è vicino o lontano | Una foto qualsiasi | Spesso senza una scala in metri |

Le reti che stimano la profondità da una foto sola non violano la regola di prima: tirano a indovinare, bene, basandosi su milioni di esempi. Come te quando guardi una fotografia.

## Errori tipici

- **Misurare lontano dai punti noti.** Verso l'orizzonte un pixel vale metri. Disegna sulla strada la zona in cui le misure sono affidabili e ignora il resto.
- **Usare il centro del rettangolo.** Il centro di un'auto è a mezzo metro da terra. L'omografia lo crede sull'asfalto, e lo mette più lontano di dove è.
- **Ridimensionare senza aggiornare `K`.** Se dimezzi l'immagine si dimezzano anche $f$, $c_x$ e $c_y$. L'omografia va rifatta o scalata allo stesso modo.
- **Ignorare la lente.** Con un grandangolo gli errori sono piccoli al centro e grandi ai bordi, quindi le prove fatte al centro sembrano perfette.
- **Punti in fila.** Se tre dei quattro punti sono sulla stessa retta il sistema non ha una soluzione unica, e il risultato è assurdo.
- **Strade in salita o con le cunette.** Non sono un piano. Dividile in tratti, ognuno con la sua omografia.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Modello pinhole | La fotocamera vista come un forellino: ogni punto manda un raggio |
| Lunghezza focale | Quanto ingrandisce la fotocamera; qui è in pixel |
| Parametri intrinseci | Focale e centro: dipendono dalla fotocamera |
| Parametri estrinseci | Dove si trova la fotocamera e come è girata |
| Omografia | La matrice 3 × 3 che porta un piano su un altro |
| RANSAC | Prova gruppetti a caso e tiene la soluzione con più consensi |
| Distorsione | La curvatura delle linee dovuta alla lente |
| Calibrazione | Misurare focale, centro e distorsione, di solito con una scacchiera |
| Errore di riproiezione | Di quanti pixel sbagli rimettendo i punti nell'immagine |
| Disparità | Di quanto si sposta un punto tra due telecamere affiancate |
| Visione stereo | Ricavare la distanza dalla disparità |

## Esercizio: Ricavare la profondità da due viste

Da una sola immagine non sai a che distanza si trova un punto. Da due sì: i due raggi si incrociano in un punto solo. Trovalo, poi scopri quali abbinamenti sono sbagliati.

- **`projection_matrix`** unisce fotocamera e posizione in una matrice 3 × 4. *Suggerimento: `np.c_[R, t]` affianca la rotazione e lo spostamento.*
- **`project`** porta i punti 3D nei pixel. *Suggerimento: aggiungi una colonna di 1, moltiplica, dividi per il terzo numero.*
- **`triangulate`** trova il punto 3D da due pixel. *Suggerimento: ogni vista dà due righe che, moltiplicate per il punto, fanno zero. L'ultima riga di `Vt` nella SVD è il vettore che ci va più vicino.*
- **`good_matches`** riconosce gli abbinamenti giusti. *Suggerimento: rimetti il punto trovato nelle due immagini. Se cade lontano dal pixel di partenza, o dietro una fotocamera, l'abbinamento è sbagliato.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 5
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Con $f = 800$, un camion alto 4 metri occupa 160 pixel. Quanto è lontano? E se l'immagine viene ridotta a metà, quanti pixel occupa e quanto vale $f$? *Suggerimento: la distanza non cambia.*
2. **Più in alto.** Porta la telecamera a 12 metri e rifai la tabella dei metri per pixel. A 40 metri la misura è più o meno precisa? *Suggerimento: cambia `HEIGHT` e ricalcola `H`.*
3. **Quanti errori regge?** Aumenta i punti sbagliati da 6 a 10, 15 e 20 su 30. Quando smette di funzionare RANSAC? *Suggerimento: aumenta anche `tries` e guarda la differenza.*
4. **Il tetto dell'auto.** Proietta un punto a 1,5 metri da terra, a 20 metri di distanza, e passalo a `H`. Dove crede che sia? *Suggerimento: in `project` la $y$ del punto è `HEIGHT - 1.5`.*

**Hai finito quando** fotografi di sbieco un tavolo o un cortile, lo raddrizzi in scala con quattro punti misurati e tre distanze lette sul risultato hanno un errore sotto il 3% rispetto al metro.

## Mettiti alla prova

**1. Una persona a 10 metri è alta 180 pixel. Quanto sarà alta a 30 metri?**

- **A.** 60 pixel
- **B.** 90 pixel
- **C.** 120 pixel

<details>
<summary>Risposta</summary>

**A.** L'altezza nell'immagine si divide per la distanza: tre volte più lontano, un terzo dell'altezza.

</details>

**2. Da una sola immagine, senza altre informazioni, puoi sapere a che distanza si trova un punto?**

- **A.** Sì, basta la posizione del pixel
- **B.** Sì, se conosci la lunghezza focale
- **C.** No: tutti i punti sullo stesso raggio finiscono sullo stesso pixel

<details>
<summary>Risposta</summary>

**C.** Una persona a 10 metri e una bambola a 1 metro possono occupare gli stessi pixel. Serve un'informazione in più.

</details>

**3. Hai l'omografia della strada. Quale punto del rettangolo di un'auto usi per sapere dove si trova?**

- **A.** Il centro del rettangolo
- **B.** Il centro del lato inferiore, dove le ruote toccano l'asfalto
- **C.** L'angolo in alto a sinistra

<details>
<summary>Risposta</summary>

**B.** L'omografia vale solo per i punti sul piano della strada. Il tetto dell'auto non ci sta.

</details>

**4. Hai 30 coppie di punti e sospetti che qualcuna sia sbagliata. Che cosa fa RANSAC?**

- **A.** Fa la media di tutte le coppie
- **B.** Butta via sempre le prime sei
- **C.** Prova molti gruppetti a caso e tiene la soluzione su cui va d'accordo il maggior numero di punti

<details>
<summary>Risposta</summary>

**C.** Prima o poi capita un gruppetto senza errori. I punti giusti sono d'accordo tra loro, quelli sbagliati ognuno per conto suo.

</details>

**5. Con due telecamere vicine, quando la distanza stimata è meno precisa?**

- **A.** Quando l'oggetto è vicino
- **B.** Quando l'oggetto è lontano, perché lo spostamento tra le due viste è di pochi pixel
- **C.** È sempre uguale

<details>
<summary>Risposta</summary>

**B.** A 20 metri lo spostamento è di 6 pixel. Sbagliarne uno sposta la stima di 4 metri.

</details>

## Per approfondire

- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)
- [OpenCV: Basic concepts of the homography explained with code](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

---

[← 4. Filtri, bordi e computer vision classica](../04-image-filtering/README.it.md) &nbsp;·&nbsp; [6. Funzioni, esponenziali e logaritmi →](../../02-neural-networks-from-scratch/06-functions-exp-log/README.it.md)
