[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Filtri, bordi e computer vision classica

Contare le pastiglie su un nastro e trovare quella rotta, senza addestrare niente. Blur, soglie, morfologia, componenti connesse e bordi: strumenti che si usano ancora ogni giorno, anche accanto alle reti neurali.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/04-image-filtering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-filtering)

## A cosa serve

In una fabbrica le pastiglie scorrono su un nastro scuro. Bisogna contarle prima che finiscano nel flacone e scartare quelle rotte. C'è una telecamera sopra il nastro, un computerino economico e pochi millisecondi per ogni foto.

La tentazione è addestrare una rete neurale. Però servirebbero migliaia di foto con le risposte scritte a mano, e forse una scheda grafica. Qui invece la situazione è semplice: telecamera ferma, luce costante, oggetti chiari su fondo scuro. Bastano poche operazioni sui pixel.

![Dall'immagine rumorosa a oggetti che si possono contare](figures/stages.it.svg)

*Quattro passaggi, nessun training. Una pastiglia è rotta e due si toccano: ce ne occuperemo.*

Questa è la **computer vision classica**, quella che esisteva prima delle reti. Vale la pena impararla per tre motivi:

- risolve ancora moltissimi problemi in fabbriche, laboratori e magazzini;
- serve a preparare le immagini per le reti e a ripulire le loro risposte;
- l'operazione alla base di tutto, il **filtro**, è la stessa che usano le reti convoluzionali. La differenza è che qui i numeri li scegli tu.

Alla fine avrai un programma che conta, misura e segnala i difetti, scritto da zero.

## Come funziona

### Il problema: il rumore

Ogni telecamera sbaglia un po'. Due pixel della stessa pastiglia dovrebbero avere lo stesso valore, invece uno segna 147 e quello accanto 220. Queste variazioni casuali si chiamano **rumore**, e aumentano quando c'è poca luce.

Se provi a separare chiaro e scuro guardando un pixel alla volta, il rumore ti rovina il risultato: qualche pixel del nastro sembra una pastiglia, qualche pixel delle pastiglie sembra nastro.

L'idea per difendersi è semplice. Gli errori sono casuali: uno è in su, uno è in giù. Se fai la media con i vicini, gli errori in buona parte si annullano, e quello che resta è il valore vero.

### Il filtro: una media che scorre

![Un filtro: moltiplica i vicini per i pesi e somma](figures/kernel.it.svg)

*Il pixel al centro valeva 200 per colpa del rumore. I vicini dicono 90.*

Prendi un quadrato di 3 × 3 pixel, moltiplica ognuno per un peso, somma tutto. Il risultato diventa il nuovo valore del pixel centrale. Poi sposti il quadrato di un pixel e ricominci, finché hai coperto tutta l'immagine.

$$\text{nuovo}(y, x) = \sum_{i}\sum_{j} \; k(i, j)\cdot \text{vecchio}(y + i,\; x + j)$$

$k$ è la tabellina dei pesi e si chiama **kernel**, $i$ e $j$ scorrono sulle sue righe e colonne. Le due somme vogliono dire solo "somma su tutti i pixel sotto la finestra".

Cambiando i pesi cambia l'effetto:

- **tutti uguali a 1/9**: una media, che sfoca e toglie rumore;
- **più grandi al centro, sempre più piccoli verso i lati**: uno sfocamento più morbido, il **blur gaussiano**. La larghezza si regola con un numero, $\sigma$ (sigma);
- **negativi da una parte e positivi dall'altra**: una differenza, che trova i bordi. Ci arriviamo tra poco.

Sfocare ha un costo: anche i contorni veri diventano meno netti. Più rumore togli, più dettagli perdi.

### La soglia: dividere in due gruppi

Conta quanti pixel ci sono per ogni livello di luminosità e disegna il risultato. Si chiama **istogramma**.

![Il blur separa i due gruppi di luminosità, e la soglia va in mezzo](figures/histogram.it.svg)

*Prima del blur nastro e pastiglie si confondono. Dopo ci sono due montagne separate.*

Dopo il blur la montagna alta è il nastro, quella bassa le pastiglie. Basta scegliere un numero nella valle: sopra è pastiglia, sotto è nastro. Quel numero è la **soglia**.

Si può anche farla scegliere al programma. Il **metodo di Otsu** le prova tutte, da 0 a 255, e tiene quella che separa meglio i due gruppi. "Meglio" si misura così:

$$\text{separazione} = w_0 \cdot w_1 \cdot (\mu_1 - \mu_0)^2$$

- $w_0$ e $w_1$ sono le quote di pixel sotto e sopra la soglia;
- $\mu_0$ e $\mu_1$ sono le luminosità medie dei due gruppi.

Il punteggio è alto quando le due medie sono lontane e nessuno dei due gruppi è quasi vuoto. Per esempio, con l'80% dei pixel a media 70 e il 20% a media 190: $0{,}8 \times 0{,}2 \times 120^2 = 2.304$.

### Pulire la maschera

La soglia produce una **maschera**: vero dove c'è una pastiglia, falso altrove. Di solito ha due difetti: puntini di troppo e buchi. Si correggono con due mosse, che insieme si chiamano **morfologia**:

- **erosione**: un pixel resta vero solo se tutto il quadratino intorno è vero. Gli oggetti si assottigliano e i puntini spariscono;
- **dilatazione**: un pixel diventa vero se almeno un vicino è vero. Gli oggetti si allargano e i buchi si chiudono.

Da sole cambiano la misura degli oggetti. In coppia no:

![L'apertura toglie i puntini, la chiusura riempie i buchi](figures/morphology.it.svg)

*Apertura: erosione e poi dilatazione. Chiusura: dilatazione e poi erosione.*

### Dai pixel agli oggetti

Una maschera dice quali pixel sono "pastiglia", ma non quante pastiglie ci sono. Per contarle si usano le **componenti connesse**. Funziona come il secchiello di un programma di disegno: parti da un pixel vero, colora quelli che lo toccano, poi quelli che toccano questi, finché non ne trovi altri. Hai finito un oggetto. Cerca un pixel vero non ancora colorato e ricomincia con un altro colore.

Adesso ogni oggetto è un elenco di pixel, e si può misurare: quanti sono (l'**area**), dov'è il centro, quanto è rotondo. Per la rotondità confrontiamo l'area con quella del cerchio più piccolo che lo contiene:

$$\text{rotondità} = \frac{\text{area}}{\pi \, r^2}$$

dove $r$ è la distanza tra il centro e il pixel più lontano. Un cerchio perfetto vale 1, mezza pastiglia molto meno.

### Oggetti che si toccano

Due pastiglie attaccate diventano un oggetto solo. Per separarle si cercano i loro "cuori": i pixel lontani dal bordo.

![Due pastiglie che si toccano si separano cercando i loro centri](figures/hearts.it.svg)

*Al centro: più il colore è acceso, più il bordo è lontano. Tenendo solo i punti più profondi restano due gruppi.*

La tabella della distanza dal bordo si chiama **trasformata di distanza**. Nel punto in cui le pastiglie si toccano la figura è stretta, quindi la distanza è piccola: è lì che si può tagliare.

### I bordi

Che cos'è un bordo? Un punto in cui la luminosità cambia di colpo. Per trovarlo basta una sottrazione: il pixel a destra meno il pixel a sinistra. Se sono uguali fa zero. Se uno è 190 e l'altro 70 fa 120.

Il filtro di **Sobel** fa proprio questo, su tre righe insieme per resistere un po' al rumore:

$$S_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$$

Su un salto da 70 a 190 dà $(1 + 2 + 1) \times (190 - 70) = 480$. Lo stesso filtro, girato di 90 gradi, trova i cambiamenti dall'alto in basso. Se $g_x$ e $g_y$ sono i due risultati, la forza del bordo è l'ipotenusa di un triangolo:

$$\text{forza} = \sqrt{g_x^2 + g_y^2}$$

![Dove la luminosità cambia di colpo c'è un bordo](figures/edge.it.svg)

*Il filtro di Sobel su una foto vera. Foto di danielbuechele, licenza CC BY 2.0.*

Con i soli bordi riconosci ancora l'edificio, anche se colori e superfici sono spariti. Ricordalo: quando guarderai dentro una rete convoluzionale, nei primi strati troverai filtri molto simili a questi, che la rete ha scoperto da sola.

## Scriviamo il codice

### Passo 1: il nastro

Costruiamo la scena, così sappiamo la risposta giusta: 10 pastiglie, una rotta e due attaccate. `yy` e `xx` contengono la riga e la colonna di ogni pixel, e l'equazione del cerchio decide quali colorare. Poi aggiungiamo il rumore.

```python
import numpy as np
rng = np.random.default_rng(3)

yy, xx = np.mgrid[:240, :360]
PILLS = [(50, 60, 22), (55, 150, 22), (48, 250, 22), (125, 75, 22), (120, 200, 22),
         (130, 243, 22), (195, 55, 22), (190, 150, 22), (185, 300, 22), (70, 320, 22)]
clean = np.full((240, 360), 70.0)                            # the belt is dark
for cy, cx, r in PILLS:
    clean[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 190     # the pills are light
clean[172:240, 150:180] = 70                                 # one pill is broken

scene = np.clip(clean + rng.normal(0, 38, clean.shape), 0, 255)
print("pills on the belt:", len(PILLS), "| image", scene.shape)
print("a row inside a pill:", scene[50, 52:60].astype(int))
```
```text
pills on the belt: 10 | image (240, 360)
a row inside a pill: [239 207 147 220 171 199 219 181]
```

Questi otto pixel dovrebbero valere tutti 190. Vanno da 147 a 239.

### Passo 2: il filtro

`np.pad` aggiunge una cornice ripetendo i pixel del bordo, altrimenti ai margini mancherebbero dei vicini. `sliding_window_view` prepara tutte le finestre 3 × 3 senza copiarle, ed `einsum` moltiplica ognuna per il kernel e somma. È la formula di prima, scritta in una riga.

```python
def filter2d(img, kernel):
    """Slide the kernel over the image; at each position multiply and add"""
    h, w = kernel.shape
    padded = np.pad(img, ((h // 2, h // 2), (w // 2, w // 2)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (h, w))
    return np.einsum("ijkl,kl->ij", windows, kernel)

def gaussian(sigma):
    r = int(3 * sigma)
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    return np.outer(g, g) / g.sum() ** 2

mean3 = np.full((3, 3), 1 / 9)
patch = np.array([[60, 80, 70], [90, 200, 60], [70, 80, 100.0]])
print("the 3 x 3 patch becomes", filter2d(patch, mean3)[1, 1])

belt = np.s_[80:100, 100:160]                                # a piece with no pills
for name, img in (("as it is", scene), ("mean 3 x 3", filter2d(scene, mean3)),
                  ("gaussian, sigma 2", filter2d(scene, gaussian(2)))):
    print(f"{name:<18} noise on the belt: {img[belt].std():5.1f}")
smooth = filter2d(scene, gaussian(2))
```
```text
the 3 x 3 patch becomes 90.0
as it is           noise on the belt:  39.0
mean 3 x 3         noise on the belt:  12.9
gaussian, sigma 2  noise on the belt:   5.3
```

La media di 9 pixel riduce il rumore di 3 volte, da 39 a 13. Non è un caso: facendo la media di $n$ valori con errori indipendenti, l'errore si divide per $\sqrt{n}$. Il blur gaussiano con $\sigma = 2$ guarda molti più pixel e scende a 5.

### Passo 3: la soglia automatica

`share` è l'istogramma, `dark` la quota di pixel fino a quel livello. La formula dentro `between` è quella della separazione, riscritta per calcolare tutte le 256 soglie in un colpo solo.

```python
def otsu(img):
    """The threshold that best separates two groups of brightness"""
    share = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    dark = share.cumsum()                                    # how many pixels are below
    total = (share * np.arange(256)).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (total[-1] * dark - total) ** 2 / (dark * (1 - dark))
    return int(np.nanargmax(between))

print("threshold:", otsu(smooth))
mask = smooth > otsu(smooth)
raw = scene > otsu(scene)
truth = clean > 130
print(f"wrong pixels without blur: {(raw != truth).mean():.1%}",
      f"| with blur: {(mask != truth).mean():.1%}")
```
```text
threshold: 125
wrong pixels without blur: 9.9% | with blur: 0.3%
```

Otsu ha scelto 125, quasi a metà strada tra 70 e 190, senza sapere nulla della scena. Con il blur i pixel sbagliati passano dal 9,9% allo 0,3%.

### Passo 4: contare

`components` è il secchiello. `todo` ricorda quali pixel mancano, `stack` è la lista di quelli da visitare.

```python
def components(mask):
    """Groups of touching pixels, each as an array of (row, column)"""
    todo, groups = mask.copy(), []
    for start in zip(*np.nonzero(mask)):
        if not todo[start]:
            continue
        todo[start] = False
        stack, pixels = [start], []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and todo[q]:
                    todo[q] = False
                    stack.append(q)
        groups.append(np.array(pixels))
    return groups

print("objects without blur:", len(components(raw)), "| with blur:", len(components(mask)))
```
```text
objects without blur: 6239 | with blur: 9
```

Senza blur il programma vede 6.239 oggetti: quasi ogni puntino di rumore viene contato. Con il blur ne vede 9. Noi ne abbiamo messi 10: manca quello attaccato al vicino.

### Passo 5: la morfologia

Qui usiamo di proposito un blur troppo debole, e aggiungiamo un riflesso scuro su una pastiglia. `shrink`, l'erosione, è scritta in modo furbo: rimpicciolire gli oggetti è come far crescere lo sfondo.

```python
def grow(mask, r=1):
    square = np.lib.stride_tricks.sliding_window_view(np.pad(mask, r), (2 * r + 1, 2 * r + 1))
    return square.any((2, 3))

def shrink(mask, r=1):
    return ~grow(~mask, r)

def opening(mask, r=1): return grow(shrink(mask, r), r)      # removes small specks
def closing(mask, r=1): return shrink(grow(mask, r), r)      # fills small holes

light = filter2d(scene, gaussian(0.7))                       # a blur that is too weak on purpose
rough = light > otsu(light)
rough[46:49, 56:59] = False                                  # a dark reflection on one pill
for name, m in (("weak blur", rough), ("+ opening", opening(rough, 2)),
                ("+ closing", closing(opening(rough, 2), 2))):
    holes = len(components(~m)) - 1                          # dark areas inside the pills
    print(f"{name:<10} objects {len(components(m)):>3} | holes {holes:>3}")
tidy = closing(opening(rough, 2), 2)
```
```text
weak blur  objects  17 | holes   1
+ opening  objects   9 | holes   1
+ closing  objects   9 | holes   0
```

L'apertura elimina gli otto puntini, la chiusura il buco del riflesso.

### Passo 6: misurare e giudicare

Come sappiamo quanto è grande una pastiglia normale? Lo chiediamo ai dati: la **mediana** delle aree, cioè il valore che sta nel mezzo dopo averle messe in ordine. Anche se una è rotta e due sono attaccate, la mediana non si lascia spostare.

```python
def describe(pixels):
    y, x = pixels.T
    centre = (x.mean().round(), y.mean().round())
    radius = np.hypot(x - centre[0], y - centre[1]).max()
    return centre, len(pixels), len(pixels) / (np.pi * radius ** 2)

typical = np.median([len(c) for c in components(tidy)])
for pixels in components(tidy):
    centre, area, round_ = describe(pixels)
    ratio = area / typical
    verdict = f"{ratio:.0f} touching?" if ratio > 1.1 else "broken?" if ratio < 0.9 else "ok"
    print(f"x {centre[0]:3.0f}, y {centre[1]:3.0f} | area {area:>4} | round {round_:.2f} {verdict}")
```
```text
x 250, y  48 | area 1513 | round 0.94 ok
x  60, y  50 | area 1516 | round 0.96 ok
x 150, y  55 | area 1504 | round 0.94 ok
x 320, y  70 | area 1510 | round 0.94 ok
x 221, y 125 | area 3063 | round 0.49 2 touching?
x  75, y 125 | area 1520 | round 0.94 ok
x 300, y 185 | area 1515 | round 0.94 ok
x 140, y 190 | area  733 | round 0.45 broken?
x  55, y 195 | area 1503 | round 0.93 ok
```

Una pastiglia intera ha un'area di circa 1.510 pixel, vicina a $\pi \times 22^2 \approx 1.521$. Quella rotta ne ha metà. L'oggetto con area doppia e rotondità 0,49 sono due pastiglie attaccate. Ogni verdetto si può spiegare con un numero: per chi controlla la qualità vale molto.

### Passo 7: separare quelle attaccate

`depth` conta quante erosioni servono prima che ogni pixel sparisca. È una distanza dal bordo un po' approssimativa, ma basta.

```python
def depth(mask):
    """How many times you can shrink the mask before each pixel disappears"""
    out, m = np.zeros(mask.shape, int), mask
    while m.any():
        out += m
        m = shrink(m)
    return out

deep = depth(tidy)
hearts = components(deep > 0.6 * deep.max())
print("deepest point:", deep.max(), "| hearts:", len(hearts), "| pills:", len(PILLS))
```
```text
deepest point: 16 | hearts: 10 | pills: 10
```

Dieci cuori, dieci pastiglie. Il valore 0,6 l'abbiamo scelto noi: se è troppo basso le due restano unite, se è troppo alto quella rotta, che è più sottile, scompare.

### Passo 8: i bordi

Prima Sobel su un bordo perfetto, per controllare il conto fatto a mano. Poi sulle pastiglie, con la direzione del cambiamento.

```python
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
step = np.array([[70, 70, 190, 190]] * 3, float)
print("on a clean border:", filter2d(step, sobel_x)[1])

def edges(img):
    gx, gy = filter2d(img, sobel_x), filter2d(img, sobel_x.T)
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))

strong, angle = edges(smooth)
print(f"strength: rim {strong[50, 38]:.0f}, inside {strong[50, 60]:.0f}, "
      f"belt {strong[90, 120]:.0f}")
print(f"direction: left rim {angle[50, 38]:.0f}, top rim {angle[28, 60]:.0f} degrees")
noisy = edges(scene)[0]
print(f"without blur: rim {noisy[50, 38]:.0f}, belt up to {noisy[belt].max():.0f}")
```
```text
on a clean border: [  0. 480. 480.   0.]
strength: rim 177, inside 25, belt 5
direction: left rim -3, top rim 91 degrees
without blur: rim 640, belt up to 459
```

Il bordo è molto più forte dell'interno e del nastro. L'angolo dice verso dove la luce aumenta: sul lato sinistro verso destra (circa 0°), in alto verso il basso (circa 90°, perché $y$ cresce scendendo).

Senza blur, però, il nastro vuoto arriva a 459 e il bordo vero a 640: quasi non si distinguono. Sottrarre pixel vicini **amplifica il rumore**, perciò prima si sfoca e poi si cercano i bordi.

### Passo 9: la luce cambia

Ultima prova. Qualcuno apre una finestra a destra del nastro.

```python
sun = clean + np.linspace(-20, 130, 360)[None]               # light coming from the right
sun = filter2d(np.clip(sun + rng.normal(0, 20, sun.shape), 0, 255), gaussian(2))
fixed = sun > otsu(sun)

def box_mean(img, r):
    """Mean over a large square, using cumulative sums: the cost does not depend on r"""
    p = np.pad(img, r, mode="edge")
    s = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / k ** 2

local = sun > box_mean(sun, 40) + 15
for name, m in (("one threshold", fixed), ("local threshold", local)):
    print(f"{name:<15} wrong pixels {(m != truth).mean():.1%}")
```
```text
one threshold   wrong pixels 31.7%
local threshold wrong pixels 0.8%
```

![Con una luce non uniforme una soglia sola non basta](figures/light.it.svg)

*A destra il nastro illuminato è più chiaro delle pastiglie in ombra.*

Con una soglia unica un pixel su tre è sbagliato. La **soglia locale** confronta ogni pixel con la media della zona intorno, e chiede "sei più chiaro dei tuoi vicini?" invece di "sei più chiaro di 125?". Gli errori scendono sotto l'1%.

`box_mean` calcola quella media con le somme cumulate. Così il costo non dipende dalla grandezza della zona, un trucco che ritroverai spesso.

Per eseguirlo: `python learn.py run 4`.

## In produzione

### Con OpenCV

Tutto quello che hai scritto esiste già in OpenCV, molto più veloce. Questa è la stessa catena, dall'immagine alle misure:

```python
import cv2

grey = cv2.imread("belt.png", cv2.IMREAD_GRAYSCALE)
smooth = cv2.GaussianBlur(grey, (0, 0), sigmaX=2)
_, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
square = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, square)
n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
for i in range(1, n):                                  # 0 is the background
    print(centres[i].round(), stats[i, cv2.CC_STAT_AREA])
```

Per i bordi si usa quasi sempre **Canny**, che parte da Sobel e aggiunge due idee: assottiglia ogni bordo a un pixel di larghezza, e tiene i bordi deboli solo se sono attaccati a uno forte. Si chiama con `cv2.Canny(smooth, 50, 150)`, dove i due numeri sono le soglie per "debole" e "forte".

### Quale strumento per quale problema

| Problema | Strumento | In OpenCV |
|---|---|---|
| Rumore fine e diffuso | Blur gaussiano | `GaussianBlur` |
| Pixel isolati bianchi o neri | **Filtro mediano**: prende il valore di mezzo invece della media | `medianBlur` |
| Luce non uniforme | Soglia locale | `adaptiveThreshold` |
| Puntini e buchi | Apertura e chiusura | `morphologyEx` |
| Oggetti che si toccano | Trasformata di distanza e **watershed** | `distanceTransform`, `watershed` |
| Linee e cerchi | **Trasformata di Hough** | `HoughLinesP`, `HoughCircles` |
| Foto sfocate | Varianza del laplaciano | `Laplacian(img, cv2.CV_64F).var()` |

L'ultima riga è un ottimo guardiano per qualsiasi modello. Il **laplaciano** è un filtro che reagisce ai dettagli fini: in una foto a fuoco le sue risposte sono molto varie, in una sfocata quasi tutte uguali. Se il numero è troppo basso chiedi un'altra foto, prima di dare una risposta sbagliata.

### Prima la luce, poi il codice

Chi fa questo mestiere in fabbrica lo ripete sempre: mezz'ora passata a sistemare la luce vale più di una settimana passata a sistemare il codice. Una lampada diffusa, un telo che copre il nastro, uno sfondo di colore diverso dagli oggetti. Se nella foto la differenza si vede bene, il programma sarà corto e affidabile.

### Regole o rete neurale?

| | Computer vision classica | Rete neurale |
|---|---|---|
| Esempi con la risposta | Quasi nessuno | Da centinaia a migliaia |
| Velocità | Pochi millisecondi su un computer economico | Spesso serve una GPU |
| Quando la scena cambia | Va ritoccata a mano | Si aggiungono esempi |
| Perché ha deciso così | Si legge nei numeri | Difficile da spiegare |
| Dove funziona | Scene controllate | Strade, case, persone |

Spesso si usano insieme: una rete trova gli oggetti, la morfologia ripulisce la maschera e le componenti connesse li misurano.

## Errori tipici

- **La soglia scritta a mano.** Quella che va bene a mezzogiorno non funziona più al tramonto. Usa Otsu o una soglia locale, e se puoi controlla la luce.
- **Otsu su un nastro vuoto.** Il metodo divide sempre in due gruppi, anche quando ce n'è uno solo: senza pastiglie "trova" il rumore. Controlla che le due medie siano abbastanza lontane.
- **Troppo blur.** I bordi si allargano, gli oggetti vicini si fondono e le misure cambiano. Usa il minimo che basta.
- **Misure in pixel.** Se sposti la telecamera di dieci centimetri tutte le aree cambiano. Usa rapporti, come abbiamo fatto con la mediana, oppure passa ai millimetri, che è il tema della prossima lezione.
- **Una regola in più ogni settimana.** Quando aggiungi la decima eccezione, il problema non è più adatto alle regole.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Rumore | Variazioni casuali dei pixel, che non c'erano nella scena |
| Filtro, kernel | La finestra che scorre sull'immagine, e la tabella dei suoi pesi |
| Blur gaussiano | Una media che pesa di più i pixel vicini al centro |
| Istogramma | Quanti pixel ci sono per ogni livello di luminosità |
| Soglia | Il numero che separa chiaro e scuro |
| Metodo di Otsu | Sceglie la soglia che separa meglio i due gruppi |
| Erosione, dilatazione | Assottigliare o allargare gli oggetti di una maschera |
| Apertura, chiusura | Le due coppie che tolgono i puntini o riempiono i buchi |
| Componenti connesse | I gruppi di pixel che si toccano, uno per oggetto |
| Trasformata di distanza | Quanto ogni pixel è lontano dal bordo |
| Sobel, Canny | Due modi di trovare i bordi |

## Esercizio: Ripulire una maschera e misurare un oggetto

Dopo la soglia restano puntini da togliere e buchi da riempire. Scrivi gli attrezzi per farlo, poi ricava dei numeri dalla maschera pulita.

- **`erode`** e **`dilate`** assottigliano e allargano. *Suggerimento: con `sliding_window_view` guardi il quadrato intorno a ogni pixel; `all` per l'erosione, `any` per la dilatazione.*
- **`opening`** toglie i puntini. *Suggerimento: prima erosione, poi dilatazione.*
- **`closing`** riempie i buchi. *Suggerimento: aggiungi una cornice larga `r` prima di cominciare e toglila alla fine, altrimenti gli oggetti sul bordo vengono mangiati.*
- **`measure`** descrive l'oggetto: area, rettangolo, centro e quanto riempie il rettangolo. *Suggerimento: `np.nonzero` restituisce prima le righe, poi le colonne.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 4
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Applica $S_x$ a tre righe uguali $[50, 50, 80]$, poi a $[50, 80, 110]$. Quale bordo è più forte, e perché? *Suggerimento: il pixel centrale ha peso zero.*
2. **Più rumore.** Porta il rumore da 38 a 70 e cerca il valore di `sigma` che dà ancora 10 cuori. *Suggerimento: prova da 1 a 5 e guarda anche i pixel sbagliati.*
3. **Granelli di sale.** Metti a 255 il 5% dei pixel a caso, poi confronta il blur gaussiano con un filtro mediano 3 × 3. *Suggerimento: `np.median(finestre, axis=(2, 3))`.*
4. **Il nastro vuoto.** Togli tutte le pastiglie e guarda che cosa conta il programma. Aggiungi un controllo che risponda "zero". *Suggerimento: confronta la distanza tra le due medie con il rumore.*

**Hai finito quando** fotografi delle monete su un foglio, il tuo programma calcola il valore totale giusto in 9 foto su 10 scattate con luci diverse, e hai scritto in quali condizioni smette di funzionare.

## Mettiti alla prova

**1. Telecamera fissa, luce controllata, pezzi scuri su un nastro chiaro. Da dove parti?**

- **A.** Da una soglia e dalle componenti connesse
- **B.** Da una rete neurale addestrata su migliaia di foto
- **C.** Da un modello multimodale

<details>
<summary>Risposta</summary>

**A.** Non servono etichette, gira in pochi millisecondi e, se sbaglia, puoi vedere in quale passo.

</details>

**2. Perché si applica un blur prima della soglia?**

- **A.** Per rendere l'immagine più piccola
- **B.** Perché il rumore spinge molti pixel dalla parte sbagliata della soglia, e la media lo riduce
- **C.** Per rendere i bordi più netti

<details>
<summary>Risposta</summary>

**B.** Nell'esempio, gli oggetti trovati passano da oltre seimila a nove.

</details>

**3. La maschera ha dei puntini isolati sullo sfondo. Quale operazione li toglie senza rimpicciolire gli oggetti?**

- **A.** La sola erosione
- **B.** La chiusura
- **C.** L'apertura: erosione e poi dilatazione

<details>
<summary>Risposta</summary>

**C.** L'erosione cancella i puntini ma assottiglia tutto. La dilatazione restituisce agli oggetti la loro misura.

</details>

**4. Un filtro di Sobel dà zero in un punto. Che cosa significa?**

- **A.** Che il pixel è nero
- **B.** Che a sinistra e a destra la luminosità è uguale
- **C.** Che c'è un bordo molto forte

<details>
<summary>Risposta</summary>

**B.** Sobel calcola una differenza. Dove non cambia niente la differenza è zero, che la zona sia chiara o scura.

</details>

**5. Dopo qualche mese il sistema ha 14 soglie e ogni nuovo prodotto ne richiede un'altra. Che cosa fai?**

- **A.** Aggiungi la quindicesima
- **B.** Raccogli esempi e provi un modello che impara: le regole hanno raggiunto il limite
- **C.** Togli il blur

<details>
<summary>Risposta</summary>

**B.** Le regole vanno bene finché la scena è sotto controllo. Quando la varietà cresce, conviene imparare dagli esempi.

</details>

## Per approfondire

- [Szeliski: Computer Vision, Algorithms and Applications (free book)](https://szeliski.org/Book/)
- [OpenCV: Image Processing tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)

---

[← 3. Come una macchina vede un'immagine](../03-image-fundamentals/README.it.md) &nbsp;·&nbsp; [5. La geometria della fotocamera: dai pixel ai metri →](../05-camera-geometry/README.it.md)
