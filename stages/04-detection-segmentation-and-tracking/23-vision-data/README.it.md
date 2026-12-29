[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# I dati per la computer vision: raccogliere, etichettare, controllare

Due persone guardano lo stesso graffio e danno risposte diverse. Impari a scrivere regole chiare, trovare le etichette sbagliate, scegliere quali foto etichettare e preparare un test di cui fidarti.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/23-vision-data/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data)

## A cosa serve

Un'azienda vuole trovare i graffi sui propri pezzi. Due persone, Anna e Luca, ricevono 300 foto e un'istruzione semplice: "segna i graffi". Alla fine confrontiamo le risposte e sono d'accordo solo nel 64% dei casi.

Nessuno dei due è distratto. Per Anna un segno di 5 millimetri è un graffio, per Luca no. Nessuno aveva detto dov'è il confine.

Ora pensa al modello. Imparerà da quelle etichette, quindi vedrà lo stesso segno chiamato una volta "graffio" e una volta "niente". Nessuna architettura può rimediare: se la domanda è confusa, lo sarà anche la risposta.

In un progetto di computer vision scegliere il modello richiede un pomeriggio. Raccogliere i dati richiede mesi, e decide il risultato. In questa lezione vedrai quattro cose che valgono più di un cambio di modello:

- una regola scritta bene porta quell'accordo dal 64% al 97%;
- 60 foto giuste valgono più di altre mille uguali a quelle che hai;
- quasi tutte le etichette sbagliate si trovano riguardando un quinto delle foto;
- un modo sbagliato di dividere i dati regala un 100% che non esiste.

## Come funziona

### Che cosa si annota

**Annotare** vuol dire scrivere su ogni foto la risposta giusta. Il tipo di annotazione dipende da quello che vuoi ottenere.

![Quattro tipi di annotazione per la stessa foto](figures/kinds.it.svg)

*Da sinistra a destra le informazioni aumentano, e anche il lavoro. Foto di vultilion, CC BY 2.0.*

| Annotazione | Risponde a | Lavoro |
|---|---|---|
| **Classe** | Che cosa c'è nella foto? | Pochissimo |
| **Bounding box** | Dove sono gli oggetti, e quanti? | Qualche secondo per oggetto |
| **Maschera** | Quali pixel sono dell'oggetto? | Molto, se fatta a mano |
| **Punti** (*keypoint*) | Dove sono le parti, per esempio gomiti e ginocchia? | Dipende da quanti |

La regola è prendere **la più semplice che risolve il problema**. Per contare le auto bastano i box. Per misurare l'area di una macchia serve la maschera.

### Regole prima di tutto

Le istruzioni scritte si chiamano **linee guida di annotazione**. Per ogni classe servono una definizione con un criterio misurabile, esempi giusti, esempi sbagliati e soprattutto i **casi dubbi**, con la decisione presa: il graffio coperto a metà, il riflesso che sembra un graffio, l'auto di cui si vede solo il paraurti.

![Due persone guardano gli stessi segni: la regola toglie il disaccordo](figures/rule.it.svg)

*Ogni barretta è un segno, disposto in base alla lunghezza.*

Per sapere se le regole funzionano, fai annotare le stesse foto a due persone che non si parlano e misura l'accordo. La percentuale di risposte uguali però inganna. Se i graffi sono rari, chi dice sempre "nessun graffio" sarà quasi sempre d'accordo con chiunque. Serve togliere l'accordo che si avrebbe **per caso**. Lo fa il **kappa di Cohen**:

$$\kappa = \frac{p_o - p_c}{1 - p_c}$$

- $p_o$ è l'accordo osservato, cioè la quota di risposte uguali;
- $p_c$ è l'accordo che avresti se ognuno rispondesse a caso, con le proprie abitudini.

Vale 1 se l'accordo è perfetto e 0 se è quello del caso. Come orientamento, sopra 0,8 è molto buono, sotto 0,6 conviene riscrivere le regole.

Un conto a mano: due persone sono d'accordo su 90 foto su 100, e per caso lo sarebbero su 80. Il kappa è $(0{,}90 - 0{,}80) / (1 - 0{,}80) = 0{,}5$. Quel 90% era meno bello di quanto sembrasse.

### Coprire tutto quello che può succedere

Fai un elenco di ciò che cambia in produzione: luce, telecamera, luogo, stagione, distanza, sporco. Poi conta quante foto hai per ogni combinazione importante. Le caselle vuote sono i punti in cui il modello sbaglierà.

![Poche foto della condizione che manca contano più di tante solite](figures/slices.it.svg)

*Il totale è sempre 1.200 foto. Cambia solo la composizione.*

Il grafico dice anche quando fermarsi: passare da 300 a 600 foto di notte non serve quasi più.

### Un ciclo, non una fase

![I dati non si raccolgono una volta sola: è un ciclo](figures/loop.it.svg)

*Conviene partire con poche centinaia di foto e fare tre giri, piuttosto che etichettarne diecimila e scoprire un errore nelle regole.*

A ogni giro il modello aiuta a scegliere il lavoro successivo, in due modi:

- **trovare gli errori:** se una foto è etichettata "3" ma per il modello un 3 è quasi impossibile, vale la pena riguardarla;
- **scegliere che cosa etichettare:** le foto su cui il modello esita insegnano più di quelle che già riconosce. Si chiama **active learning**.

## Scriviamo il codice

### Passo 1: Anna, Luca e il kappa

Simuliamo 300 segni di lunghezza diversa e due persone, ognuna con il proprio confine e un po' di imprecisione nell'occhio.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
length = rng.exponential(4, 300) + 0.5                           # 300 marks on metal, in mm

def person(limit, eye):
    """Says "scratch" above their own limit; `eye` is how badly they judge the length"""
    return length + rng.normal(0, eye, len(length)) > limit

def kappa(a, b):
    """Agreement, once the agreement that chance would give is removed"""
    seen = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (seen - chance) / (1 - chance)

anna, luca = person(4, 1.5), person(9, 1.5)                      # "mark the scratches"
print(f"no rule:   same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
anna, luca = person(6, 0.4), person(6, 0.4)                      # "over 6 mm, use the ruler"
print(f"with rule: same answer {(anna == luca).mean():.0%}, kappa {kappa(anna, luca):.2f}")
lazy = np.zeros(300, bool)                                       # always "no scratch"
rare = length > 13
print(f"rare scratches, lazy person: same answer {(rare == lazy).mean():.0%},",
      f"kappa {abs(kappa(rare, lazy)):.2f}")
```
```text
no rule:   same answer 64%, kappa 0.30
with rule: same answer 97%, kappa 0.94
rare scratches, lazy person: same answer 94%, kappa 0.00
```

Con la regola "oltre 6 mm, misurati con il righello" il kappa passa da 0,30 a 0,94. L'ultima riga è l'avvertimento: con graffi rari, una persona che non guarda nemmeno le foto è d'accordo nel 94% dei casi. Il kappa se ne accorge subito.

### Passo 2: quanto vale una foto di notte

Usiamo cifre vere scritte a mano e fingiamo che una parte sia stata fotografata di notte, con poca luce e disturbo. Il numero totale di foto resta 1.200: cambia solo la composizione.

```python
X, y = load_digits(return_X_y=True)                              # real handwritten digits, 8 x 8
order = rng.permutation(len(X))
X, y = X[order] / 16, y[order]
Xa, ya, Xb, yb = X[:1200], y[:1200], X[1200:], y[1200:]

def night(photos):
    """Dim, grainy photos of the same digits"""
    return photos * 0.25 + rng.normal(0, 0.06, photos.shape)

def fit(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)

Xb_night = night(Xb)
for dark in (0, 60, 300, 600):
    mix = np.r_[night(Xa[:dark]), Xa[dark:]]                     # always 1,200 photos in all
    m = fit(mix, ya)
    print(f"{dark:>3} night photos of 1,200 | day {m.score(Xb, yb):.1%}",
          f"| night {m.score(Xb_night, yb):.1%}")
```
```text
  0 night photos of 1,200 | day 95.5% | night 34.3%
 60 night photos of 1,200 | day 95.3% | night 74.7%
300 night photos of 1,200 | day 95.3% | night 87.1%
600 night photos of 1,200 | day 95.5% | night 88.3%
```

Le prime 60 foto di notte fanno guadagnare 40 punti di notte e ne costano quasi zero di giorno. E nota la prima riga: guardando solo il test di giorno, quel modello sembrava perfetto.

### Passo 3: trovare le etichette sbagliate

Sbagliamo apposta un'etichetta su dieci. Poi un modello dà a ogni foto la probabilità dell'etichetta che ha ricevuto. Attenzione a `cross_val_predict`: divide le foto in cinque gruppi e giudica ogni gruppo con un modello addestrato **sugli altri quattro**. Un modello che ha già visto la foto potrebbe aver imparato a memoria l'errore.

```python
wrong = rng.choice(1200, 120, replace=False)                     # one label in ten is wrong
noisy = ya.copy()
noisy[wrong] = (ya[wrong] + rng.integers(1, 10, 120)) % 10

print(f"clean labels {fit(Xa, ya).score(Xb, yb):.1%}",
      f"| with errors {fit(Xa, noisy).score(Xb, yb):.1%}")
model = LogisticRegression(max_iter=2000)
p = cross_val_predict(model, Xa, noisy, cv=5, method="predict_proba")
doubt = p[np.arange(1200), noisy]                                # how plausible is the label given?
suspects = doubt.argsort()                                       # least plausible first
for look in (60, 120, 240):
    print(f"checking {look:>3}: {np.isin(suspects[:look], wrong).sum():>3} errors found,",
          f"at random about {look // 10}")
fixed = noisy.copy()
fixed[suspects[:240]] = ya[suspects[:240]]                       # a person corrects them
print(f"after correcting: {fit(Xa, fixed).score(Xb, yb):.1%}")
```
```text
clean labels 95.5% | with errors 93.0%
checking  60:  60 errors found, at random about 6
checking 120: 113 errors found, at random about 12
checking 240: 119 errors found, at random about 24
after correcting: 95.3%
```

![Le dieci etichette più sospette: sono tutte sbagliate](figures/suspects.it.svg)

*Le foto sono quelle vere del dataset, le etichette sono quelle che abbiamo rovinato.*

Le prime 60 foto sospette sono **tutte** errori. Riguardandone 240 su 1.200 se ne trovano 119 su 120, e il modello torna quasi al livello delle etichette pulite. A caso ne avresti trovati 24.

Con dati veri non sarà così netto, perché gli errori veri cadono spesso sui casi ambigui. Il metodo resta il miglior uso di un pomeriggio.

### Passo 4: scegliere le foto da etichettare

Partiamo da 20 foto e ne aggiungiamo 20 alla volta, in due modi: a caso, oppure tra quelle su cui il modello esita. Per misurare l'esitazione guardiamo la differenza tra la prima e la seconda risposta: se è piccola, è indeciso.

```python
def grow(choose, seed, start=20, batch=20, rounds=9):
    """Label 20 photos at a time; `choose` decides which"""
    r = np.random.default_rng(seed)
    have = list(r.choice(1200, start, replace=False))
    marks = []
    for _ in range(rounds):
        m = fit(Xa[have], ya[have])
        marks.append(m.score(Xb, yb))
        rest = np.setdiff1d(np.arange(1200), have)
        have += list(choose(m, rest, r, batch))
    return marks

def at_random(m, rest, r, n):
    return r.choice(rest, n, replace=False)

def most_doubtful(m, rest, r, n):
    top = np.sort(m.predict_proba(Xa[rest]), axis=1)
    margin = top[:, -1] - top[:, -2]                             # first answer minus second
    near = rest[margin.argsort()[:4 * n]]
    return r.choice(near, n, replace=False)                      # some chance, for variety

curves = {f.__name__: np.mean([grow(f, s) for s in range(8)], 0)
          for f in (at_random, most_doubtful)}
for i in (0, 2, 4, 8):
    print(f"{20 + 20 * i:>3} labels | " + " | ".join(f"{k} {v[i]:.1%}" for k, v in curves.items()))
```
```text
 20 labels | at_random 57.9% | most_doubtful 57.9%
 60 labels | at_random 81.3% | most_doubtful 84.5%
100 labels | at_random 87.6% | most_doubtful 90.6%
180 labels | at_random 90.9% | most_doubtful 94.4%
```

![Scegliere quali foto etichettare rende di più a parità di lavoro](figures/active.it.svg)

*Ogni curva è la media di otto prove.*

Con 100 etichette scelte bene si arriva quasi dove il caso arriva con 180. `most_doubtful` non prende semplicemente le più incerte: pesca a caso tra le prime 80. Senza questo accorgimento rischi di etichettare venti foto quasi identiche.

### Passo 5: il 100% che non esiste

Trecento video da dieci fotogrammi quasi uguali. Li dividiamo in training e test in due modi.

```python
def frames(photo, n=10):
    """Ten frames of one video: almost the same photo, ten times"""
    return photo + rng.normal(0, 0.03, (n, 64))

videos = np.concatenate([frames(p) for p in X[:300]])            # 300 short videos
label, video = np.repeat(y[:300], 10), np.repeat(np.arange(300), 10)

def test_with(in_test):
    m = KNeighborsClassifier(1).fit(videos[~in_test], label[~in_test])
    return m.score(videos[in_test], label[in_test])

print(f"split by frame: {test_with(rng.random(3000) < 0.2):.1%}")
print(f"split by video: {test_with(np.isin(video, rng.choice(300, 60, replace=False))):.1%}")
```
```text
split by frame: 100.0%
split by video: 95.2%
```

![Ogni riga è un video, ogni rettangolo un frame](figures/leak.it.svg)

*A sinistra ogni foto di test ha una gemella nel training.*

Si chiama **leakage**: un'informazione del test è scappata nel training. Il modello non riconosce la cifra, riconosce il fotogramma. Nella realtà il salto è spesso molto più grande dei 5 punti di qui, perché i video veri hanno meno varietà.

La domanda da farsi è: **quale gruppo non deve essere spezzato?** Video, paziente, macchina, giorno, luogo. Se il modello dovrà funzionare in un negozio nuovo, il test deve contenere negozi mai visti.

### Passo 6: quanto grande deve essere il test

Hai provato 20 foto e ne ha indovinate 18. Quanto puoi fidarti di quel 90%?

```python
def interval(right, n):
    """95% interval for the true accuracy (Wilson)"""
    z, p = 1.96, right / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

for n in (20, 100, 1000):
    low, high = interval(0.9 * n, n)
    print(f"90% right on {n:>4} photos: the truth is between {low:.0%} and {high:.0%}")
```
```text
90% right on   20 photos: the truth is between 70% and 97%
90% right on  100 photos: the truth is between 83% and 94%
90% right on 1000 photos: the truth is between 88% and 92%
```

Con 20 foto la verità può essere tra il 70% e il 97%: non dice quasi niente. E vale **per ogni condizione** che ti interessa. Se vuoi un numero serio per la notte, servono centinaia di foto di notte nel test, non venti.

Per eseguirlo: `python learn.py run 23`.

## In produzione

### Gli strumenti

**CVAT** e **Label Studio** sono open source e si installano sui propri server. Permettono di dividere il lavoro tra più persone, far controllare ogni foto a chi non l'ha annotata e usare un modello per proporre box e maschere. Con **SAM**, che vedrai nella lezione sulla segmentazione, una maschera si ottiene con un clic e qualche correzione.

Le proposte automatiche fanno risparmiare molto tempo, ma hanno un rischio: chi ha fretta conferma. Ogni tanto inserisci una foto con una proposta **sbagliata apposta** e guarda quante volte viene corretta.

### I formati

Due sono ovunque, e si confondono facilmente:

```json
{"images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
 "annotations": [{"image_id": 1, "category_id": 3, "bbox": [100, 50, 120, 250]}],
 "categories": [{"id": 3, "name": "car"}]}
```

- **COCO**: un file JSON per tutto il dataset. Il box è `x, y, larghezza, altezza` in pixel.
- **YOLO**: un file di testo per ogni foto. Ogni riga è `classe centro_x centro_y larghezza altezza`, tutto diviso per i lati della foto. Il box sopra diventa `2 0.25 0.3646 0.1875 0.5208`, se l'auto è la terza classe e si conta da zero.

Dopo ogni conversione **disegna i box su 20 foto** e guardale. Costa cinque minuti e trova la maggior parte dei disastri.

### Dati sintetici

Quando un caso è raro o pericoloso, le immagini si possono generare: con un motore 3D, incollando oggetti ritagliati su sfondi diversi, o con un modello generativo. Le annotazioni arrivano perfette e gratis. Usale per **riempire le caselle vuote**, mescolate con foto vere. Il test deve contenere solo foto vere.

### Persone, licenze, versioni

- **Privacy.** Volti e targhe sono dati personali. In Europa serve una base legale già per raccoglierli. Spesso la soluzione migliore è sfocarli appena arrivano, o non salvarli affatto.
- **Licenze.** Una foto trovata sul web non è libera solo perché è pubblica. Annota da dove viene ognuna e a quali condizioni.
- **Versioni.** Se il dataset cambia, i risultati di ieri non sono più confrontabili. Strumenti come DVC salvano una versione dei dati insieme al codice.
- **Scheda del dataset.** Una pagina con origine, periodo, condizioni coperte, regole usate e limiti noti. Tra sei mesi sarai tu a ringraziarti.

## Errori tipici

- **Oggetti non annotati.** Se in una foto ci sono cinque auto e ne segni tre, il modello viene punito quando trova le altre due. Meglio togliere la foto che annotarla a metà.
- **Mille fotogrammi dello stesso video.** Sembrano mille foto, ne valgono dieci. Prendi un fotogramma ogni tanto, da tanti video.
- **Nessuna foto vuota.** Se ogni immagine contiene un difetto, il modello imparerà che un difetto c'è sempre.
- **Cambiare le regole a metà.** Le foto etichettate prima vanno ricontrollate, altrimenti hai due dataset in uno.
- **Correggere solo gli errori del test.** Se ripulisci il test guardando dove il modello sbaglia, finisci per favorire quel modello. Controlla anche le foto su cui aveva ragione.
- **Media unica.** Un 95% complessivo può nascondere un 34% di notte. Riporta sempre il risultato per condizione.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Annotazione | La risposta giusta scritta su una foto |
| Linee guida | Le regole per annotare, casi dubbi compresi |
| Kappa di Cohen | L'accordo tra due persone, tolto quello dovuto al caso |
| Condizione (*slice*) | Un gruppo di foto con qualcosa in comune, per esempio la notte |
| Active learning | Far scegliere al modello quali foto etichettare |
| Margine | La differenza tra la prima e la seconda risposta del modello |
| Leakage | Informazioni del test finite nel training |
| Dati sintetici | Immagini generate, con annotazioni già pronte |
| COCO, YOLO | Due formati diffusi per salvare le annotazioni |
| Scheda del dataset | Una pagina che dice da dove vengono i dati e che limiti hanno |

## Esercizio: Trovare le foto quasi uguali

Due frame ripresi a un secondo di distanza sono quasi la stessa foto. Se uno finisce nel training e l'altro nel test, il voto del modello è gonfiato e nessuna metrica te lo dice. Scrivi lo strumento che li trova.

- **`dhash`** riassume una foto in 64 valori vero/falso: la rimpicciolisce a 8 righe e 9 colonne, poi chiede a ogni cella "quella alla tua destra è più chiara?". Due foto quasi uguali danno risposte quasi uguali. *Suggerimento: fai la media dei pixel di ogni blocco con `gray[r0:r1, c0:c1].mean()`; i bordi dei blocchi te li dà `np.linspace`.*
- **`groups`** mette insieme le foto collegate. Se A somiglia a B, e B a C, tutte e tre vanno nello stesso gruppo, anche se A e C sono diverse. *Suggerimento: parti da una foto senza gruppo, trova le vicine, poi le vicine delle vicine, finché non ne restano. Una lista di foto "da visitare" basta.*
- **`leaks`** elenca le foto del test che hanno una quasi-copia nel training. *Suggerimento: per ogni foto del test conta quanti valori differiscono da ognuna del training, e guarda il minimo.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Due persone sono d'accordo su 170 foto su 200. Per caso lo sarebbero su 150. Quanto vale il kappa? *Suggerimento: trasforma prima i due numeri in percentuali.*
2. **Errori più credibili.** Nel passo 3 sbaglia solo tra cifre simili, per esempio 3 con 8 e 1 con 7. Quanti errori trovi riguardando 240 foto? *Suggerimento: usa un dizionario che per ogni cifra dice con quale confonderla.*
3. **Un'altra combinazione.** Nel passo 4 parti da un gruppo iniziale senza nessun 5. Quale strategia lo scopre prima? *Suggerimento: conta quanti 5 ci sono in `have` a ogni giro.*
4. **Convertire un box.** Scrivi la funzione che da COCO passa a YOLO, e controllala con l'esempio della lezione. *Suggerimento: prima il centro, poi dividi per i lati della foto.*

**Hai finito quando** hai scritto le linee guida per un caso ambiguo, per esempio "stanza in disordine", hai fatto annotare 50 foto a due persone e il kappa supera 0,7 dopo al massimo tre revisioni delle regole.

## Mettiti alla prova

**1. Due persone danno la stessa risposta nel 94% dei casi, ma il kappa è 0. Com'è possibile?**

- **A.** Il kappa è stato calcolato male
- **B.** Il difetto è raro, e una delle due dice sempre "nessun difetto"
- **C.** Le due persone sono molto brave

<details>
<summary>Risposta</summary>

**B.** Con difetti rari si è d'accordo quasi sempre anche senza guardare. Il kappa toglie proprio l'accordo che si avrebbe per caso.

</details>

**2. Hai 1.200 foto di giorno e il modello va male di notte. Che cosa conviene fare?**

- **A.** Raccogliere altre 1.200 foto di giorno
- **B.** Cambiare architettura
- **C.** Aggiungere qualche decina di foto di notte e rimisurare

<details>
<summary>Risposta</summary>

**C.** Nell'esempio della lezione 60 foto di notte su 1.200 hanno portato il risultato dal 34% al 75%.

</details>

**3. Come si trovano le etichette sbagliate senza riguardarle tutte?**

- **A.** Si guardano per prime quelle che un modello, addestrato sulle altre foto, considera poco plausibili
- **B.** Si guardano le prime della cartella
- **C.** Si buttano via le classi più piccole

<details>
<summary>Risposta</summary>

**A.** Deve essere un modello che non ha visto quella foto nel training, altrimenti potrebbe aver imparato a memoria l'errore.

</details>

**4. Dividi a caso i fotogrammi di 300 video e ottieni il 100%. Che cosa pensi?**

- **A.** Il modello è pronto
- **B.** Fotogrammi quasi uguali sono finiti sia nel training sia nel test
- **C.** Servono più fotogrammi

<details>
<summary>Risposta</summary>

**B.** È leakage: il modello ha già visto la risposta. Bisogna dividere per video.

</details>

**5. Perché il test set non va scelto con l'active learning?**

- **A.** Perché costa troppo
- **B.** Perché sarebbe troppo piccolo
- **C.** Perché conterrebbe solo casi difficili e non somiglierebbe al lavoro vero

<details>
<summary>Risposta</summary>

**C.** Il test deve rispondere alla domanda "quanto sbaglierà in produzione?", quindi va preso a caso da lì.

</details>

## Per approfondire

- [CVAT: open source annotation tool](https://docs.cvat.ai/)
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068)

---

[← 22. Precision, recall e le altre metriche](../../03-classifying-images/22-classification-metrics/README.it.md) &nbsp;·&nbsp; [24. Object detection: trovare gli oggetti e dire dove sono →](../24-object-detection/README.it.md)
