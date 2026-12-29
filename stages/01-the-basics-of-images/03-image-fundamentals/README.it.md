[Computer Vision Engineer from scratch](../../../README.it.md) / [Le basi delle immagini](../README.it.md)

# Come una macchina vede un'immagine

Una foto è una tabella di numeri, e basta leggerla in modo un po' diverso perché un modello non la riconosca più. Pixel, colori, resize e coordinate, con gli errori che non danno nessun avviso.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/03-image-fundamentals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/image-fundamentals)

## A cosa serve

Hai un modello che riconosce i fiori. Sul tuo computer indovina quasi sempre. Un'altra persona lo mette dentro un'app e, dal primo giorno, sbaglia una foto su tre. Nessun errore, nessun avviso. Il modello è lo stesso, le foto anche.

La differenza sta nelle tre righe che leggono l'immagine.

![Lo stesso file, con rosso e blu scambiati](figures/swap.it.svg)

*Il file è identico, cambia solo l'ordine in cui si leggono i colori. Foto di vultilion, licenza CC BY 2.0.*

A sinistra c'è quello che il modello ha visto durante il training, a destra quello che riceve nell'app. Una persona se ne accorge in un istante. Il modello no: riceve numeri della forma giusta e risponde qualcosa.

Per una macchina non esistono fiori, esistono tabelle di numeri. In questa lezione impari a leggerle:

- che cosa c'è dentro una foto, pixel per pixel;
- come sono scritti i colori, e perché la stessa foto può cambiare colore;
- come si rimpicciolisce un'immagine senza inventare dettagli;
- come si prepara una foto per una rete neurale e come si torna indietro.

È la base di tutto il percorso: qualsiasi modello di computer vision, anche il più grande, comincia da qui.

## Come funziona

### Un'immagine è una tabella

Se ingrandisci una foto abbastanza, a un certo punto vedi dei quadratini. Sono i **pixel**, e ognuno ha un colore solo.

![Ingrandendo fino a vedere i pixel](figures/pixels.it.svg)

*Trentasei pixel di un petalo. Ognuno è scritto con tre numeri.*

Il colore di un pixel è una ricetta: quanta luce rossa, quanta verde e quanta blu. Ogni ingrediente va da 0 (spento) a 255 (al massimo). Il pixel nell'angolo è 203 di rosso, 138 di verde e 82 di blu, cioè un arancione.

La foto è alta 427 pixel e larga 640. In NumPy è un array con shape `(427, 640, 3)`: 427 righe, 640 colonne, 3 numeri per pixel. In tutto:

$$427 \times 640 \times 3 = 819.840 \text{ numeri}$$

Perché proprio 255? Perché ogni numero occupa un **byte**, cioè 8 cifre binarie, e con 8 cifre binarie si contano 256 valori: da 0 a 255. Il tipo si chiama `uint8`, intero senza segno a 8 bit. Occupa poco, ma ha una trappola che vedrai nel codice: dopo il 255 riparte da zero, come un contachilometri.

### Prima la riga, poi la colonna

Sulle mappe si dice prima quanto andare a destra, poi quanto andare su o giù: $(x, y)$. Nelle tabelle si fa il contrario: prima la riga, poi la colonna. Un'immagine è una tabella, quindi il pixel a $x = 220$, $y = 250$ si legge così:

`photo[250, 220]`

C'è un'altra sorpresa: la riga 0 è quella **in alto**. Più $y$ cresce, più si scende. Scambiare $x$ e $y$ è l'errore più comune di chi comincia. Se l'immagine è quadrata non ti arriva nemmeno un avviso.

### I canali

I tre strati di numeri si chiamano **canali**. Puoi guardarli uno alla volta, come tre foto in bianco e nero.

![I tre canali, ognuno disegnato in grigio](figures/channels.it.svg)

*Chiaro vuol dire "tanto di questo colore". Il fiore è pieno di rosso, e al centro il blu quasi non c'è.*

In che ordine sono? Quasi sempre rosso, verde, blu: **RGB**, dalle iniziali inglesi. OpenCV, la libreria più usata nella computer vision, li mette al contrario: **BGR**. È una scelta di molti anni fa, rimasta per non rompere i programmi già scritti. Se leggi con OpenCV e poi passi l'immagine a un modello addestrato con RGB, ottieni il fiore blu dell'inizio.

### Togliere il colore

Per passare dal colore al grigio serve un numero solo per pixel. La media dei tre canali sembra naturale, ma non rispetta i nostri occhi, che sono molto più sensibili al verde che al blu. Si usa una media pesata:

$$\text{grigio} = 0{,}299\, R + 0{,}587\, G + 0{,}114\, B$$

Il verde puro diventa un grigio chiaro (150), il blu puro un grigio scuro (29). Il petalo diventa $0{,}299 \times 203 + 0{,}587 \times 138 + 0{,}114 \times 82 \approx 151$.

Quando togli il colore perdi informazione: due oggetti di colore diverso possono diventare dello stesso grigio. Conviene farlo quando il colore non serve, per esempio per leggere un testo.

### Descrivere un colore come farebbe una persona

"203, 138, 82" non dice molto. Noi diremmo: arancione, abbastanza acceso, piuttosto chiaro. È quello che fa lo spazio colore **HSV**, con altri tre numeri:

- **tinta** (*hue*): quale colore è, come angolo su una ruota. Rosso a 0°, verde a 120°, blu a 240°;
- **saturazione** (*saturation*): quanto è acceso. Zero è un grigio;
- **valore** (*value*): quanto è luminoso.

![La tinta è un angolo su una ruota: il fiore ne occupa una piccola fetta](figures/hue.it.svg)

*Tenere i pixel con la tinta giusta basta per ritagliare il fiore, senza nessun modello.*

Il vantaggio è che la luce cambia soprattutto il terzo numero. Se la stessa foto è più buia, rosso, verde e blu calano tutti e tre, ma restano nello stesso rapporto, e la tinta non si muove. Con una regola sola, "tinta tra il rosso e l'arancione", trovi il fiore sia nella foto normale sia in quella scura.

Facciamo il conto per il petalo. Il canale più alto è il rosso (203), il più basso il blu (82), e la differenza è 121. Quando vince il rosso la formula è:

$$H = 60° \times \frac{G - B}{\text{massimo} - \text{minimo}} = 60° \times \frac{138 - 82}{121} \approx 28°$$

Se metti la foto al buio moltiplicando tutto per 0,4, il fattore 0,4 compare sia sopra sia sotto la frazione e si cancella. Per questo l'angolo resta lo stesso.

### Rimpicciolire senza inventare

Le reti lavorano su immagini piccole, spesso 224 × 224. Le foto del telefono sono enormi, quindi vanno rimpicciolite. Il modo più veloce è prendere un pixel ogni quattro e buttare gli altri. Guarda che cosa può succedere.

![Rimpicciolire la stessa immagine in due modi](figures/aliasing.it.svg)

*Al centro compaiono decine di cerchi che nell'originale non esistono.*

Questo fenomeno si chiama **aliasing**. I dettagli più fini della distanza tra un pixel preso e il successivo non spariscono: si travestono da qualcos'altro. È lo stesso effetto che fa sembrare ferme, o all'indietro, le ruote di un'auto nei film.

Il rimedio è guardare tutti i pixel prima di buttarli, per esempio facendo la media di ogni blocco 4 × 4. A destra i cerchi finti sono quasi scomparsi: dove il disegno era troppo fine c'è un grigio uniforme, che è la risposta onesta.

### I numeri salvati non sono la luce

Un pixel che vale 128 dovrebbe mandare metà della luce di uno che vale 255. Non è così: ne manda circa il 22%. Le immagini sono salvate con una curva, la correzione **gamma**, che riserva più numeri alle zone scure, dove i nostri occhi distinguono meglio.

![Quale grigio manda tanta luce quanto il disegno al centro?](figures/gamma.it.svg)

*Allontanati dallo schermo o socchiudi gli occhi: il disegno al centro assomiglia al grigio di destra.*

La curva precisa si chiama sRGB. Una buona approssimazione è:

$$\text{luce} \approx \left(\frac{\text{valore}}{255}\right)^{2{,}2}$$

Con 128: $(128 / 255)^{2{,}2} \approx 0{,}22$. Per fare una media fisicamente corretta bisognerebbe passare alla luce, fare la media e tornare indietro.

Serve sempre? No. Quasi tutte le librerie fanno la media direttamente sui numeri salvati, e i modelli sono addestrati con immagini preparate così. Conta quando misuri la luce o unisci più foto. Per il resto vale una regola che ritroverai spesso: **meglio fare come nel training che fare "giusto"**.

### Rendere quadrata una foto

La foto è 640 × 427, la rete vuole 224 × 224. Se la schiacci, il fiore diventa un uovo. L'alternativa è ridurla mantenendo le proporzioni e riempire lo spazio che avanza con due fasce grigie. Si chiama **letterbox**, come le bande nere dei film in TV.

![Due modi di rendere quadrata una foto](figures/letterbox.it.svg)

*In verde lo stesso rettangolo, prima nella foto e poi nel quadrato.*

La scala è il lato nuovo diviso per il lato più lungo:

$$s = \frac{224}{640} = 0{,}35$$

L'altezza diventa $427 \times 0{,}35 \approx 149$, quindi avanzano $224 - 149 = 75$ pixel, divisi tra sopra e sotto. Un punto della foto finisce qui:

$$x' = s\,x + \text{sinistra} \qquad y' = s\,y + \text{alto}$$

Il modello ti risponderà con coordinate nel quadrato. Per disegnarle sulla foto devi fare i passi al contrario: prima togliere le fasce, poi dividere per la scala. Sembra ovvio, ma i rettangoli spostati di qualche decina di pixel nascono quasi sempre da qui.

## Scriviamo il codice

### Passo 1: aprire una foto

Usiamo una foto libera che arriva insieme a scikit-learn. Stampiamo la forma e due pixel, poi ritagliamo il fiore: per farlo basta scegliere un intervallo di righe e uno di colonne.

```python
import numpy as np
from sklearn.datasets import load_sample_image      # two free photos; needs the pillow package

photo = load_sample_image("flower.jpg")
print("shape", photo.shape, "| type", photo.dtype, "| bytes", photo.nbytes)
print("a petal at x=220, y=250:", photo[250, 220])
print("a leaf at x=60, y=200:  ", photo[200, 60])

crop = photo[80:360, 165:450]                        # rows first, then columns
print("the flower alone:", crop.shape)
```
```text
shape (427, 640, 3) | type uint8 | bytes 819840
a petal at x=220, y=250: [203 138  82]
a leaf at x=60, y=200:   [ 0 96 95]
the flower alone: (280, 285, 3)
```

La foglia ha zero rosso, e verde e blu quasi uguali: è un verde acqua scuro.

### Passo 2: la trappola del 255

Vogliamo schiarire la foto di 60. Con `uint8` il conto può fare il giro.

```python
petal = photo[250, 220]
print("petal          ", petal)
print("petal + 60     ", petal + np.uint8(60), "<- red has gone back to zero")

def brighter(img, amount):
    return np.clip(img.astype(np.int16) + amount, 0, 255).astype(np.uint8)

print("done properly  ", brighter(petal, 60))
broken = photo + np.uint8(60)
print(f"pixels ruined in the photo: {(broken < photo).any(-1).mean():.0%}")
```
```text
petal           [203 138  82]
petal + 60      [  7 198 142] <- red has gone back to zero
done properly   [255 198 142]
pixels ruined in the photo: 18%
```

Il rosso doveva diventare 263 ed è diventato 7: il petalo arancione si è trasformato in un verde acqua. È successo al 18% dei pixel, e Python non ha detto niente.

La cura è sempre la stessa: passare a un tipo più capiente (`int16`), fare il conto, bloccare il risultato tra 0 e 255 con `clip` e tornare a `uint8`.

### Passo 3: grigio, tinta e una maschera

`to_hsv` applica la formula vista prima, con un caso diverso a seconda del canale che vince. `% 6` serve a riportare gli angoli negativi sulla ruota: −10° e 350° sono lo stesso colore.

`flower_mask` è una regola scritta a mano: tinta tra rosso e arancione, colore abbastanza acceso, non troppo buio. Restituisce vero o falso per ogni pixel, e una tabella così si chiama **maschera**.

```python
def to_grey(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])

for name, colour in (("red", [255, 0, 0]), ("green", [0, 255, 0]), ("blue", [0, 0, 255])):
    print(f"pure {name:<5} becomes grey {to_grey(np.array(colour)):.0f}")

def to_hsv(rgb):
    """Hue in degrees (0-360), saturation and value between 0 and 1"""
    x = rgb.astype(float) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    top, spread = x.max(-1), x.max(-1) - x.min(-1)
    d = np.where(spread == 0, 1, spread)
    hue = np.select([top == r, top == g], [(g - b) / d % 6, (b - r) / d + 2], (r - g) / d + 4) * 60
    return hue, spread / np.where(top == 0, 1, top), top

hue, sat, val = to_hsv(photo)
dark = (photo * 0.4).astype(np.uint8)
print("petal, normal and dark photo:", petal, dark[250, 220])
print(f"hue: {hue[250, 220]:.0f} and {to_hsv(dark)[0][250, 220]:.0f} degrees")

def flower_mask(img):
    h, s, v = to_hsv(img)
    return ((h < 45) | (h > 340)) & (s > 0.25) & (v > 0.2)

swapped = photo[..., ::-1]
for name, img in (("normal photo", photo), ("dark photo", dark), ("red and blue swapped", swapped)):
    print(f"{name:<21} flower = {flower_mask(img).mean():.1%} of the image")
```
```text
pure red   becomes grey 76
pure green becomes grey 150
pure blue  becomes grey 29
petal, normal and dark photo: [203 138  82] [81 55 32]
hue: 28 and 28 degrees
normal photo          flower = 24.0% of the image
dark photo            flower = 23.2% of the image
red and blue swapped  flower = 0.9% of the image
```

Con la foto scura i tre numeri del petalo crollano, da 203 a 81, ma la tinta resta 28° e la maschera trova quasi la stessa area. Con i canali scambiati, invece, il fiore passa dal 24% a meno dell'1%. Nel mondo reale quel numero sarebbe un allarme prezioso: se la maschera di colpo è vuota, prima di dare la colpa ai fiori controlla chi legge le foto.

### Passo 4: rimpicciolire male

Il caso peggiore possibile: righe verticali larghe un pixel, una bianca e una nera.

```python
stripes = np.zeros((64, 64)); stripes[:, ::2] = 255   # one white column, one black

def skip(img, k): return img[::k, ::k]

def average(img, k):
    h, w = img.shape[0] // k, img.shape[1] // k
    return img[:h * k, :w * k].reshape(h, k, w, k, *img.shape[2:]).mean((1, 3))

print("true average", stripes.mean())
print("one pixel in four:", skip(stripes, 4).mean(),
      "| average of the block:", average(stripes, 4).mean())
```
```text
true average 127.5
one pixel in four: 255.0 | average of the block: 127.5
```

`skip` è caduto ogni volta su una riga bianca, e ha concluso che l'immagine è tutta bianca. `average` restituisce la media vera. Il trucco del `reshape` divide la foto in blocchi `k × k`: poi si fa la media sui due assi interni.

### Passo 5: metà bianco e metà nero

Adesso la luce. `to_light` applica la curva sRGB, `to_stored` torna indietro.

```python
def to_light(stored):
    s = np.asarray(stored) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

def to_stored(light):
    return 255 * np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)

print("light of a pixel stored as 128:", to_light(128).round(3))
print("half white, half black:", (0 + 255) / 2,
      "on stored numbers,", to_stored(0.5).round(), "on light")
```
```text
light of a pixel stored as 128: 0.216
half white, half black: 127.5 on stored numbers, 188.0 on light
```

Metà della luce di un bianco si salva con il numero 188, non con 128. È il grigio di destra nella figura.

### Passo 6: resize e letterbox, andata e ritorno

Per un resize qualsiasi, anche con una scala come 0,35, il nuovo pixel di solito cade in mezzo a quelli vecchi. L'**interpolazione bilineare** guarda i quattro più vicini e fa una media: pesa di più chi è più vicino.

`(np.arange(new) + 0.5) * old / new - 0.5` serve a far coincidere i **centri** dei pixel. Il pixel 0 non è un punto nell'angolo: è un quadratino largo 1, con il centro a 0,5. Librerie diverse su questo mezzo pixel fanno scelte diverse, e i risultati cambiano un po'.

```python
def resize(img, height, width):
    """Bilinear: each new pixel looks between the four old ones around it"""
    def axis(new, old):
        pos = np.clip((np.arange(new) + 0.5) * old / new - 0.5, 0, old - 1)
        low = np.floor(pos).astype(int)
        return low, np.minimum(low + 1, old - 1), pos - low
    y0, y1, wy = axis(height, img.shape[0])
    x0, x1, wx = axis(width, img.shape[1])
    wy, wx = wy[:, None, None], wx[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy

def letterbox(img, size):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114.0)            # neutral grey bands
    out[top:top + nh, left:left + nw] = resize(img, nh, nw)
    return out, (scale, left, top)

square, (scale, left, top) = letterbox(photo, 224)
print(f"scale {scale:.2f}, bands: {left} px on the sides, {top} px above")
box = np.array([170, 85, 446, 360])                  # x1, y1, x2, y2 around the flower
small = box * scale + [left, top, left, top]
print("box in the square:", small.round(1))
print("back to the photo:", (small - [left, top, left, top]) / scale)
```
```text
scale 0.35, bands: 0 px on the sides, 37 px above
box in the square: [ 59.5  66.8 156.1 163. ]
back to the photo: [170.  85. 446. 360.]
```

Il rettangolo è tornato esattamente al suo posto. Tieni sempre insieme l'immagine preparata e i tre numeri `(scale, left, top)`: senza quelli non sai più tornare indietro.

Un'avvertenza: qui riduciamo di quasi tre volte guardando solo quattro pixel, quindi un po' di aliasing resta. Le librerie serie allargano la zona da cui fanno la media, come vedrai tra poco.

### Passo 7: quello che la rete riceve davvero

Manca l'ultimo passaggio. Le reti imparano meglio con numeri piccoli e centrati intorno allo zero, quindi per ogni canale si fa:

$$x' = \frac{x / 255 - \mu}{\sigma}$$

$\mu$ è la media di quel canale e $\sigma$ la deviazione standard, cioè di quanto i valori si allontanano di solito dalla media. I sei numeri nel codice sono stati calcolati su **ImageNet**, una raccolta di oltre un milione di foto su cui sono stati addestrati moltissimi modelli. Se usi uno di quei modelli, devi usare quei numeri.

Poi cambia l'ordine degli assi. Le librerie di immagini mettono i canali in fondo, PyTorch li vuole all'inizio: `transpose(2, 0, 1)` porta da (altezza, larghezza, canali) a (canali, altezza, larghezza). `[None]` aggiunge un asse per il numero di immagini, perché le reti lavorano a gruppi.

```python
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def preprocess(rgb, size=224):
    x = letterbox(rgb, size)[0] / 255
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)

def look(tensor):
    """The way back: what the network really receives, as an image"""
    x = tensor[0].transpose(1, 2, 0) * STD + MEAN
    return (x * 255).round().clip(0, 255).astype(np.uint8)

x = preprocess(photo)
print("shape", x.shape, x.dtype, "| from", x.min().round(2), "to", x.max().round(2))
seen = look(x)
print("petal seen by the network:", seen[int(250 * scale) + top, int(220 * scale) + left])
twice = (x[0, 0] - MEAN[0]) / STD[0]
print(f"normalised twice by mistake: red goes "
      f"from {x[0, 0].mean():.2f} to {twice.mean():.2f} on average")
```
```text
shape (1, 3, 224, 224) float32 | from -2.12 to 2.19
petal seen by the network: [204 126  71]
normalised twice by mistake: red goes from -0.84 to -5.77 on average
```

La funzione `look` è la più utile di tutta la lezione. Prende quello che entra nella rete e lo ritrasforma in una foto. Se il fiore è blu, storto o tutto grigio, lo vedi subito. Il petalo è tornato quasi uguale: le piccole differenze vengono dal resize.

L'ultima riga mostra un errore classico: normalizzare due volte, una nel dataset e una nel modello. La media del rosso finisce a −5,77, in una zona di numeri che la rete non ha mai visto. Anche qui, nessun errore a schermo.

Per eseguirlo: `python learn.py run 3`.

## In produzione

### Con le librerie

Nel lavoro di tutti i giorni questi passaggi non si scrivono a mano. Con **Pillow**, la libreria di immagini più usata in Python:

```python
from PIL import Image, ImageOps

img = Image.fromarray(photo)                 # for a file: Image.open("photo.jpg")
img = ImageOps.exif_transpose(img)           # turn it the way the phone was held
img = img.convert("RGB")                     # no transparency, no grey: always 3 channels
square = ImageOps.pad(img, (224, 224), Image.Resampling.BILINEAR, color=(114, 114, 114))
print(np.asarray(square).shape)
```

`exif_transpose` merita una spiegazione. Quando giri il telefono, spesso la foto viene salvata sempre nello stesso verso, con una nota nel file (**EXIF**) che dice "ruotami di 90°". I programmi per guardare le foto leggono la nota, le librerie di solito no. Risultato: il modello riceve persone sdraiate.

Ogni libreria ha le sue abitudini. Tieni a portata di mano questa tabella.

| Libreria | Ordine dei colori | Ordine degli assi | Per rimpicciolire bene |
|---|---|---|---|
| Pillow | RGB | altezza, larghezza, canali | lo fa da sola |
| OpenCV | **BGR** | altezza, larghezza, canali | `INTER_AREA` |
| torchvision | RGB | **canali**, altezza, larghezza | `antialias=True` |

Con OpenCV la conversione è una riga: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

### Una funzione sola, e un test che la protegge

Scrivi **una** funzione di preparazione e usala in training, in valutazione e in produzione. Se l'app è scritta in un altro linguaggio e non puoi riusarla, salva una decina di immagini insieme al tensore che dovrebbero produrre. Un test automatico controlla che l'app ottenga gli stessi numeri, con una piccola tolleranza.

È un pomeriggio di lavoro, e avrebbe evitato il fiore blu.

### Quanto pesa

Un file JPEG occupa poco perché è compresso, ma in memoria la foto torna intera. Una da 12 megapixel, cioè 12 milioni di pixel, occupa 36 MB come `uint8` e 144 MB come `float32`. Per questo si legge, si rimpicciolisce subito e si converte in `float32` solo alla fine.

## Errori tipici

- **Colori scambiati.** Il modello peggiora ma non si rompe. Guarda sempre l'immagine che esce da `look`, non il file originale.
- **`x` e `y` invertiti.** Con le immagini quadrate nessuno se ne accorge. Fai le prove con una foto rettangolare.
- **Conti in `uint8`.** Anche la differenza tra due immagini fa il giro: 10 − 20 diventa 246. Converti prima di sottrarre.
- **Oggetti schiacciati.** Se nel training le foto erano in proporzione e in produzione no, i cerchi diventano ovali e il modello non li riconosce più.
- **Rettangoli rimasti indietro.** Hai ridimensionato la foto ma non le annotazioni. Ogni trasformazione dell'immagine va applicata anche alle coordinate.
- **Normalizzazione doppia o dimenticata.** Controlla minimo e massimo del tensore: con i numeri di ImageNet devono stare tra circa −2,1 e 2,6.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Pixel | Il quadratino più piccolo di un'immagine, con un solo colore |
| Canale | Uno strato di numeri, per esempio quanto rosso c'è in ogni pixel |
| RGB, BGR | I due ordini in cui si trovano rosso, verde e blu |
| `uint8` | Un numero intero da 0 a 255, che occupa un byte |
| HSV | Un colore descritto con tinta, saturazione e luminosità |
| Maschera | Una tabella di vero e falso che dice quali pixel scegliere |
| Aliasing | Disegni inesistenti che nascono rimpicciolendo male |
| Gamma | La curva che lega il numero salvato alla luce |
| Interpolazione bilineare | Calcolare un pixel nuovo dai quattro vecchi più vicini |
| Letterbox | Aggiungere fasce per rendere quadrata una foto senza deformarla |
| Normalizzazione | Togliere la media e dividere per la deviazione standard |
| EXIF | Le note salvate nel file, tra cui il verso della foto |

## Esercizio: Resize e ritorno, preciso al pixel

Il modello riceve un quadrato e risponde con dei rettangoli. Tu devi disegnarli sulla foto originale, al posto giusto.

- **`resize_bilinear`** ridimensiona un'immagine guardando i quattro pixel più vicini. *Suggerimento: è la funzione `resize` della lezione, ma deve accettare anche immagini senza canali.*
- **`letterbox_params`** calcola la scala e lo spazio a sinistra e in alto. *Suggerimento: la scala dipende dal lato più lungo.*
- **`boxes_to_original`** riporta i rettangoli sulla foto. *Suggerimento: prima togli le fasce, poi dividi per la scala, infine taglia quello che esce dai bordi.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 3
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Una foto 1920 × 1080 va in un quadrato da 640 con le fasce. Quanto vale la scala, e quanto è alta ogni fascia? Dove finisce il punto $(960, 540)$? *Suggerimento: è il centro della foto.*
2. **Un altro colore.** Scrivi una maschera che trovi le foglie invece del fiore. *Suggerimento: stampa la tinta di qualche foglia prima di scegliere i limiti.*
3. **Differenze pericolose.** Calcola `photo - brighter(photo, 5)` in `uint8` e poi in `int16`. Quale sembra giusto? *Suggerimento: guarda il valore più frequente.*
4. **Quanto conta il metodo?** Rimpicciolisci la foto della pagoda (`china.jpg`) di 8 volte con `skip` e con `average`, poi confrontale guardando le tegole. *Suggerimento: ingrandisci i due risultati con `Image.NEAREST`.*

**Hai finito quando** hai una funzione che disegna quello che entra davvero nella rete, con i rettangoli sopra, e l'hai usata su 20 immagini di un dataset pubblico trovando almeno un'anomalia.

## Mettiti alla prova

**1. Che cosa contiene `photo[250, 220]`?**

- **A.** Il pixel alla colonna 250 e alla riga 220
- **B.** Il pixel alla riga 250 e alla colonna 220
- **C.** Il canale numero 250

<details>
<summary>Risposta</summary>

**B.** Un'immagine è una tabella: prima la riga, cioè y, poi la colonna, cioè x.

</details>

**2. Il modello funziona bene nei test in Python, ma male nell'app, che legge le immagini con OpenCV. Che cosa controlli per primo?**

- **A.** Se il modello è troppo piccolo
- **B.** Se servono altre epoche di training
- **C.** Se i canali arrivano in ordine BGR invece di RGB

<details>
<summary>Risposta</summary>

**C.** OpenCV legge i colori al contrario. Nessun errore: solo un fiore arancione che diventa blu.

</details>

**3. Sommi 60 a un pixel `uint8` che vale 203. Che cosa ottieni?**

- **A.** 7, perché dopo il 255 si riparte da zero
- **B.** 263
- **C.** 255, perché si ferma al massimo

<details>
<summary>Risposta</summary>

**A.** 203 + 60 fa 263, che supera di 8 il massimo. Il contatore riparte da zero: 263 − 256 = 7.

</details>

**4. Perché per rimpicciolire non basta prendere un pixel ogni quattro?**

- **A.** Perché ignora quello che c'è in mezzo, e i dettagli fini diventano disegni che non esistono
- **B.** Perché è troppo lento
- **C.** Perché cambia l'ordine dei canali

<details>
<summary>Risposta</summary>

**A.** Si chiama aliasing. Nell'esempio delle righe bianche e nere, il risultato era tutto bianco.

</details>

**5. Hai aggiunto le fasce grigie (letterbox) e il modello ti restituisce un rettangolo. Come lo riporti sulla foto originale?**

- **A.** Lo usi così com'è
- **B.** Togli le fasce, poi dividi per la scala
- **C.** Dividi per la scala, poi togli le fasce

<details>
<summary>Risposta</summary>

**B.** All'andata prima hai scalato, poi hai aggiunto le fasce. Al ritorno si annullano i passi in ordine inverso.

</details>

## Per approfondire

- [OpenCV: Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
- [Pillow: Concepts (modes, sizes, filters)](https://pillow.readthedocs.io/en/stable/handbook/concepts.html)
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222)

---

[← 2. Algebra lineare: che cosa fa una matrice](../02-linear-algebra/README.it.md) &nbsp;·&nbsp; [4. Filtri, bordi e computer vision classica →](../04-image-filtering/README.it.md)
