[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Misurare un detector: AP, mAP e quello che nascondono

Un detector può sbagliare in cinque modi diversi. Calcoli l'AP con carta e penna, scopri perché lo stesso modello può valere 0,93 o 0,34 e impari a scegliere con i numeri che servono al cliente.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/25-detection-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/detection-metrics)

## A cosa serve

Hai provato due detector per contare i pezzi su un nastro. Il primo ha "mAP 0,63", il secondo "mAP 0,46". Scegli il primo?

Forse no. Il primo perde il 30% dei pezzi, ma quando ne trova uno il box è perfetto. Il secondo li trova quasi tutti, con box un po' imprecisi. Per **contare** serve il secondo, senza discussioni. Il numero più alto era la scelta sbagliata.

Con un classificatore era facile: la risposta è giusta o no. Un detector può sbagliare in tanti modi.

![Cinque tipi di errore, con cinque rimedi diversi](figures/errors.it.svg)

*In bianco l'oggetto vero, in rosso l'errore.*

In questa lezione calcoli a mano la misura più usata, l'**AP**. Poi la metti in difficoltà, per scoprire che cosa dice e che cosa tace. Alla fine saprai leggere la tabella dei risultati di qualsiasi articolo, e soprattutto saprai quali numeri chiedere per il tuo problema.

## Come funziona

### Prima domanda: quali box sono giusti?

Prendiamo un caso piccolo: quattro oggetti veri e sei previsioni, ognuna con la sua confidenza.

![In bianco i quattro oggetti veri, tratteggiate le sei previsioni](figures/example.it.svg)

*Le previsioni sono in ordine di confidenza, dalla più sicura.*

Si procede dalla più sicura alla meno sicura. Per ognuna si cerca l'oggetto vero, tra quelli **non ancora presi**, con cui ha la IoU più alta. Se la IoU è almeno 0,5 la previsione è giusta e l'oggetto è preso. Altrimenti è sbagliata.

La regola del "non ancora presi" spiega la numero 3: il box è buono, ma quell'oggetto l'ha già trovato la 1. È un doppione, e conta come errore. La 6 tocca un oggetto vero, ma troppo poco.

### Seconda domanda: precision e recall

- **Precision**: dei box che ho dato, quanti sono giusti?
- **Recall**: degli oggetti veri, quanti ne ho trovati?

$$\text{precision} = \frac{\text{giusti}}{\text{box dati}} \qquad \text{recall} = \frac{\text{giusti}}{\text{oggetti veri}}$$

Sono in tensione. Se dai solo i box sicurissimi la precision è alta, ma perdi oggetti. Se li dai tutti la recall sale, e con lei gli errori.

Quindi non c'è **un** valore di precision e recall: ce n'è uno per ogni soglia. Scorriamo l'elenco e li calcoliamo dopo ogni previsione:

| Previsione | Esito | Precision | Recall |
|---|---|---|---|
| 1 | giusta | 1/1 = 1,00 | 1/4 = 0,25 |
| 2 | giusta | 2/2 = 1,00 | 2/4 = 0,50 |
| 3 | doppione | 2/3 = 0,67 | 0,50 |
| 4 | niente lì | 2/4 = 0,50 | 0,50 |
| 5 | giusta | 3/5 = 0,60 | 3/4 = 0,75 |
| 6 | spostata | 3/6 = 0,50 | 0,75 |

### Un numero solo: l'AP

Mettiamo la recall in orizzontale e la precision in verticale. L'**Average Precision** è l'area sotto la curva.

![Precision e recall dopo ogni previsione: l'AP è l'area blu](figures/curve.it.svg)

*L'area si ferma a 0,75 perché un oggetto non è mai stato trovato.*

Per convenzione, a ogni recall si prende la precision migliore **da lì in poi**: per questo il secondo gradino è piatto a 0,60. Il conto è facile, sono due rettangoli:

$$\text{AP} = 0{,}50 \times 1{,}00 + 0{,}25 \times 0{,}60 = 0{,}65$$

L'AP è 1 solo se trovi tutto e nessun errore è più sicuro di una risposta giusta. In pratica valuta **l'ordine**: premia un modello che è sicuro quando ha ragione e incerto quando sbaglia.

### Le sigle che troverai

- **AP50**: un box è giusto se la IoU è almeno 0,5.
- **AP75**: serve almeno 0,75, cioè un box ben fatto.
- **AP50-95**: la media di dieci AP, con IoU richiesta di 0,5, 0,55, fino a 0,95. È la misura principale del dataset COCO, e quasi sempre è quella chiamata semplicemente "mAP" o "AP".
- **mAP**: la *m* sta per *mean*, la media tra le classi.
- **APs, APm, APl**: solo sugli oggetti piccoli (*small*), medi o grandi (*large*).

Un modello con mAP50-95 di 0,55 è ottimo su COCO: non leggerlo come "ne indovina il 55%".

## Scriviamo il codice

### Passo 1: decidere che cosa è giusto

`verdicts` applica la regola di prima. `np.where(taken, -1, …)` mette −1 al posto degli oggetti già presi, così nessuno può sceglierli di nuovo.

```python
import numpy as np
rng = np.random.default_rng(0)

def iou(a, b):
    """Boxes x1, y1, x2, y2: (n, 4) and (m, 4) -> (n, m)"""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)

real = np.array([[10, 10, 50, 50], [60, 10, 100, 50], [10, 60, 50, 100], [60, 60, 100, 100.]])
guess = np.array([[11, 10, 51, 50], [61, 12, 101, 52], [12, 11, 52, 51], [120, 80, 150, 110],
                  [10, 65, 50, 105], [75, 75, 115, 115.]])
score = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.30])

def verdicts(guess, score, real, limit=0.5):
    """True for each guess that finds an object nobody has found yet, best confidence first"""
    taken, right = np.zeros(len(real), bool), []
    for i in np.argsort(-score, kind="stable"):
        overlap = np.where(taken, -1, iou(guess[i][None], real)[0])
        best = overlap.argmax()
        right.append(overlap[best] >= limit)
        if right[-1]:
            taken[best] = True                                   # an object counts only once
    return np.array(right, bool)

right = verdicts(guess, score, real)
for n, (s, ok) in enumerate(zip(score, right), 1):
    hits = right[:n].sum()
    print(f"{s:.2f} {'right' if ok else 'wrong':<6}",
          f"precision {hits}/{n} = {hits / n:.2f} | recall {hits}/4 = {hits / 4:.2f}")
```
```text
0.95 right  precision 1/1 = 1.00 | recall 1/4 = 0.25
0.90 right  precision 2/2 = 1.00 | recall 2/4 = 0.50
0.80 wrong  precision 2/3 = 0.67 | recall 2/4 = 0.50
0.70 wrong  precision 2/4 = 0.50 | recall 2/4 = 0.50
0.60 right  precision 3/5 = 0.60 | recall 3/4 = 0.75
0.30 wrong  precision 3/6 = 0.50 | recall 3/4 = 0.75
```

È la tabella che abbiamo fatto a mano.

### Passo 2: l'area

`np.maximum.accumulate` tiene il massimo incontrato finora. Applicato all'elenco al contrario, dà la precision migliore "da lì in poi".

```python
def average_precision(right, total):
    """Area under the precision-recall curve; `right` is ordered by confidence"""
    hits = np.cumsum(right)
    recall, precision = hits / total, hits / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]     # the best from here onwards
    return (np.diff(recall, prepend=0) * precision).sum()

print(f"AP of the example: {average_precision(right, 4):.3f}")
```
```text
AP of the example: 0.650
```

### Passo 3: due detector con difetti opposti

Ora 200 foto con 5 oggetti ciascuna. Inventiamo due detector: uno perde il 30% degli oggetti ma ha box quasi perfetti, l'altro ne perde il 3% ma i suoi box tremano di qualche pixel. In più, entrambi danno un falso allarme per foto.

Attenzione a `evaluate`: gli abbinamenti si fanno **foto per foto**, ma la classifica per confidenza è **unica per tutto il dataset**. Calcolare un'AP per foto e poi fare la media è un errore comune, e dà un altro numero.

```python
def boxes(n, small=30, large=80):
    c, side = rng.uniform(50, 450, (n, 2)), rng.uniform(small, large, (n, 2))
    return np.c_[c - side / 2, c + side / 2]

truth = [boxes(5) for _ in range(200)]                           # 200 photos, 5 objects each

def detector(misses, wobble):
    """A made-up detector: how many objects it misses, how imprecise its boxes are"""
    out = []
    for real in truth:
        seen = real[rng.random(len(real)) > misses]
        found = seen + rng.normal(0, wobble, seen.shape)
        lost = boxes(1)                                          # one false alarm per photo
        out.append((np.r_[found, lost],
                    np.r_[rng.uniform(0.4, 1, len(found)), rng.uniform(0, 0.7, 1)]))
    return out

def evaluate(guesses, limit, truth=truth):
    """AP over the whole dataset: matches are photo by photo, the ranking is for all together"""
    score, right = [], []
    for (g, s), real in zip(guesses, truth):
        score.append(np.sort(s)[::-1])
        right.append(verdicts(g, s, real, limit))
    order = np.argsort(-np.concatenate(score), kind="stable")
    return average_precision(np.concatenate(right)[order], sum(map(len, truth)))

LIMITS = np.arange(0.5, 1.0, 0.05)
careful, sloppy = detector(0.30, 0.8), detector(0.03, 4.5)
for name, d in (("misses 30%, exact boxes", careful), ("misses 3%, rough boxes ", sloppy)):
    ap = [evaluate(d, limit) for limit in LIMITS]
    print(f"{name} | AP50 {ap[0]:.2f} | AP75 {ap[5]:.2f} | AP50-95 {np.mean(ap):.2f}")
```
```text
misses 30%, exact boxes | AP50 0.67 | AP75 0.67 | AP50-95 0.63
misses 3%, rough boxes  | AP50 0.93 | AP75 0.34 | AP50-95 0.46
```

![Il migliore dipende da quanto precisi devono essere i box](figures/faults.it.svg)

*Le due curve si incrociano: non esiste "il migliore" senza dire per che cosa.*

Se guardi AP50 vince il secondo, se guardi AP50-95 vince il primo. Hanno ragione entrambe. Per contare pezzi basta la IoU 0,5. Per guidare un braccio che li afferra servono box esatti.

### Passo 4: due trappole

Proponiamo ogni box due volte, come succede se si dimentica la NMS. Poi, separatamente, togliamo prima del calcolo i box con confidenza sotto 0,6.

```python
twice = [(np.r_[g, g + 0.5], np.r_[s, s - 0.001]) for g, s in sloppy]
cut = [(g[s > 0.6], s[s > 0.6]) for g, s in sloppy]
print(f"as it is:                 {evaluate(sloppy, 0.5):.2f}")
print(f"every box proposed twice: {evaluate(twice, 0.5):.2f}")
print(f"cut at confidence 0.6:     {evaluate(cut, 0.5):.2f}")
```
```text
as it is:                 0.93
every box proposed twice: 0.47
cut at confidence 0.6:     0.63
```

![Tagliare i box incerti fa perdere una parte dell'area](figures/cutting.it.svg)

*Lo stesso detector, prima e dopo il taglio.*

I doppioni dimezzano il risultato. Il taglio fa perdere 30 punti, anche se il modello è identico: se due articoli riportano numeri diversi per lo stesso modello, spesso la causa è questa. Per misurare l'AP si usa una soglia bassissima, di solito 0,001. La soglia vera si sceglie **dopo**.

### Passo 5: che cosa vedrà il cliente

In funzione ci sarà una soglia sola. Scegliamola guardando i numeri che contano.

```python
def in_use(guesses, threshold, truth=truth):
    """What the customer will see, once a threshold is chosen"""
    hits = false = 0
    for (g, s), real in zip(guesses, truth):
        ok = verdicts(g[s > threshold], s[s > threshold], real)
        hits, false = hits + ok.sum(), false + (~ok).sum()
    return hits / sum(map(len, truth)), hits / (hits + false), false

print("threshold   recall   precision   false alarms")
for threshold in (0.2, 0.4, 0.5, 0.6, 0.7):
    r, p, false = in_use(sloppy, threshold)
    print(f"{threshold:>9} {r:>8.0%} {p:>11.0%} {false:>14}")
```
```text
threshold   recall   precision   false alarms
      0.2      96%         86%            151
      0.4      96%         91%             96
      0.5      83%         92%             69
      0.6      64%         95%             37
      0.7      49%        100%              2
```

Passare da 0,2 a 0,4 toglie 55 falsi allarmi senza perdere niente: è gratis. Da lì in poi ogni falso allarme in meno si paga in oggetti persi. Salire a 0,7 li elimina quasi tutti, ma perde metà degli oggetti.

### Passo 6: gli oggetti piccoli

Lo stesso errore di 2 pixel, su oggetti grandi e su oggetti piccoli.

```python
truth_small = [boxes(5, 8, 16) for _ in range(200)]              # the same scenes, seen from far
def shaky(truth, wobble):
    return [(r + rng.normal(0, wobble, r.shape), rng.uniform(0.4, 1, len(r))) for r in truth]

for name, t in (("large objects", truth), ("small objects", truth_small)):
    print(f"{name}: boxes off by 2 pixels, AP50 {evaluate(shaky(t, 2), 0.5, t):.2f}",
          f"| AP75 {evaluate(shaky(t, 2), 0.75, t):.2f}")
```
```text
large objects: boxes off by 2 pixels, AP50 1.00 | AP75 0.98
small objects: boxes off by 2 pixels, AP50 0.60 | AP75 0.01
```

![Lo stesso spostamento di 2 pixel pesa molto di più su un oggetto piccolo](figures/small.it.svg)

*In entrambi i casi il box è spostato di 2 pixel in orizzontale e 2 in verticale.*

Se i tuoi oggetti sono piccoli, una mAP bassa può voler dire che il modello li trova benissimo e il metro è troppo severo. Guarda le foto prima di preoccuparti.

Per eseguirlo: `python learn.py run 25`.

## In produzione

### Usare una libreria

Il conto che hai scritto serve a capire. Per i risultati ufficiali usa una libreria già verificata, così i tuoi numeri si possono confrontare con quelli degli altri:

```python
from torchmetrics.detection import MeanAveragePrecision

metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
for photos, targets in test_loader:
    metric.update(model(photos), targets)      # lists of dicts: boxes, scores, labels
result = metric.compute()
print(result["map"], result["map_50"], result["map_small"], result["map_per_class"])
```

Piccole differenze nel terzo decimale sono normali: COCO legge la curva in 101 punti invece di calcolare l'area esatta.

### Dal modello al cliente

Tre numeri diversi, per tre domande:

| Domanda | Numero |
|---|---|
| Quale modello è migliore? | mAP, sullo stesso test e con le stesse impostazioni |
| Dove devo lavorare? | Quanti errori per tipo, per classe, per grandezza, per condizione |
| Lo installiamo? | Oggetti persi e falsi allarmi **all'ora**, alla soglia scelta |

L'ultima riga cambia le decisioni. Una telecamera a 25 fotogrammi al secondo produce 90.000 foto all'ora. Una precision "del 99,9%" suona bene, ma se c'è un falso allarme ogni mille foto sono 90 all'ora: dopo un giorno qualcuno spegnerà il sistema.

Il rimedio spesso è fuori dal modello: dare l'allarme solo se l'oggetto resta per dieci fotogrammi di fila, come vedrai nella lezione sul tracking.

### Scegliere la soglia con i costi

Se sai quanto costa ogni tipo di errore, la soglia si sceglie con un conto. Usiamo la tabella del passo 5, dove gli oggetti veri sono 1.000.

- **Un difetto perso costa 10 euro, un falso allarme 1 euro.** Con soglia 0,4 perdi circa 40 oggetti e hai 96 falsi allarmi: $40 \times 10 + 96 = 496$ euro. Con soglia 0,6 ne perdi circa 360 e hai 37 falsi allarmi: quasi 3.640 euro. Meglio 0,4.
- **Al contrario, un falso allarme costa 10 euro e un oggetto perso 1.** Con soglia 0,4 fa $40 + 960 = 1.000$ euro, con soglia 0,7 circa $510 + 20 = 530$. Meglio 0,7.

Il modello è lo stesso, i risultati anche. A cambiare la decisione è solo il prezzo degli errori, e quel prezzo non lo conosce chi ha scritto il codice. Chiedilo a chi userà il sistema, anche se risponderà con una stima: "un pezzo difettoso consegnato è grave come venti controlli inutili" basta per scegliere.

Se nessuno sa rispondere, mostra tre soglie diverse sullo stesso video. Guardando gli errori veri la preferenza viene fuori in cinque minuti.

### Dividere gli errori

Prendi 100 errori a caso e assegna ognuno a uno dei cinque tipi visti all'inizio. Ogni tipo ha il suo rimedio:

- **persi**: più foto di quei casi, risoluzione più alta, annotazioni mancanti;
- **falsi allarmi**: foto senza oggetti, con le cose che traggono in inganno;
- **imprecisi**: regole di annotazione più chiare, una loss basata sulla IoU;
- **doppioni**: NMS da regolare;
- **classe errata**: classi troppo simili, da unire o da definire meglio.

La libreria **TIDE** fa questa divisione da sola e stima quanti punti di mAP guadagneresti risolvendo ogni gruppo. È il modo più rapido per decidere che cosa fare lunedì mattina.

### Un cambiamento è vero o è fortuna?

Se la mAP passa da 0,512 a 0,518, il test è abbastanza grande da distinguerli? Ricalcola la differenza su mille campioni di foto pescati a caso **con ripetizione** dal test, cioè con il bootstrap che hai visto in statistica. Se una parte importante dei risultati è negativa, non hai ancora un miglioramento.

## Errori tipici

- **Confrontare mAP di dataset diversi.** 0,55 su COCO e 0,90 sul tuo dataset non dicono niente l'uno dell'altro: cambia la difficoltà.
- **Scegliere la soglia sul test.** Il risultato sembrerà migliore di quello che avrai. La soglia si sceglie sulla validazione.
- **Guardare solo la media tra le classi.** Una mAP di 0,70 può nascondere una classe a 0,20, magari la più importante.
- **Confondere AP50 e AP50-95.** Sono numeri molto diversi per lo stesso modello. Scrivi sempre quale stai usando.
- **Annotazioni sbagliate nel test.** Se un oggetto non è annotato, trovarlo conta come errore. Guarda i falsi allarmi più sicuri: spesso ha ragione il modello.
- **Soglie copiate da un altro modello.** Una confidenza di 0,5 non vuol dire la stessa cosa in due modelli. Va scelta di nuovo a ogni training.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Precision | Quanti dei box dati sono giusti |
| Recall | Quanti degli oggetti veri sono stati trovati |
| Curva precision-recall | Le due misure a tutte le soglie possibili |
| AP | L'area sotto quella curva, per una classe |
| mAP | La media dell'AP tra le classi |
| AP50, AP75 | L'AP quando si chiede una IoU di almeno 0,5 o 0,75 |
| AP50-95 | La media tra dieci livelli di IoU richiesta |
| Doppione | Un secondo box su un oggetto già trovato |
| Falsi allarmi all'ora | Quello che conta per chi userà il sistema |
| TIDE | Uno strumento che divide gli errori per tipo |

## Esercizio: Dare un nome a ogni errore

Due detector con lo stesso voto possono sbagliare in modi opposti: uno vede oggetti che non ci sono, l'altro li vede ma disegna box imprecisi. Finché non sai quale dei due hai, non sai che cosa correggere. La funzione `iou` è già pronta.

- **`diagnose`** visita le predizioni dalla più sicura alla meno sicura e dà a ognuna un'etichetta: giusta, doppione, classe sbagliata, box impreciso, sfondo. Conta anche gli oggetti che nessuno ha trovato. *Suggerimento: calcola una volta sola la tabella di tutte le IoU, tieni un insieme degli oggetti già abbinati, e controlla i casi nell'ordine in cui sono scritti.*
- **`false_alarms_per_hour`** trasforma gli errori nel numero che interessa a chi usa il sistema. *Suggerimento: numero di frame diviso fps dà i secondi, diviso 3.600 le ore.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 25
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Tre oggetti veri, quattro previsioni in ordine di confidenza: giusta, sbagliata, giusta, giusta. Quanto vale l'AP? *Suggerimento: le precision sono 1, 1/2, 2/3 e 3/4. A ogni recall prendi la migliore da lì in poi.*
2. **L'ordine conta.** Nel passo 1 scambia le confidenze delle previsioni 3 e 5. Quanto diventa l'AP? *Suggerimento: i box sono gli stessi, cambia solo l'ordine.*
3. **Migliorare la confidenza.** Nel passo 3 dai ai falsi allarmi del detector impreciso una confidenza massima di 0,4. Quanto sale AP50? *Suggerimento: cambia il secondo `rng.uniform` in `detector`.*
4. **Falsi allarmi all'ora.** Con la tabella del passo 5, quanti ne avresti in un'ora a una foto al secondo, con soglia 0,5? *Suggerimento: i 69 falsi allarmi sono su 200 foto.*

**Hai finito quando** hai preso un detector vero, hai la tabella con AP50, AP50-95, APs, recall e falsi allarmi all'ora, hai diviso 100 errori per tipo, e sai spiegare a chi non è del mestiere quale soglia hai scelto e perché.

## Mettiti alla prova

**1. Due box molto sicuri cadono sullo stesso oggetto. Come si contano?**

- **A.** Uno giusto e uno sbagliato
- **B.** Due giusti
- **C.** Nessuno dei due

<details>
<summary>Risposta</summary>

**A.** Un oggetto può essere trovato una volta sola. Il secondo box è un doppione e vale come falso allarme.

</details>

**2. Un modello ha AP50 0,93 e AP75 0,34. Che cosa ne deduci?**

- **A.** Perde molti oggetti
- **B.** Trova gli oggetti, ma i box sono imprecisi
- **C.** Confonde le classi

<details>
<summary>Risposta</summary>

**B.** Quando si pretende solo una IoU di 0,5 va benissimo, quando si pretende 0,75 crolla: il difetto è nella precisione dei box.

</details>

**3. Prima di calcolare l'AP tieni solo i box con confidenza sopra 0,6. Che cosa succede?**

- **A.** L'AP sale, perché ci sono meno falsi allarmi
- **B.** L'AP non cambia
- **C.** L'AP scende, perché si perde una parte della curva

<details>
<summary>Risposta</summary>

**C.** L'AP valuta tutte le soglie insieme. Tagliando prima, gli oggetti trovati con poca sicurezza risultano persi.

</details>

**4. Lo stesso errore di 2 pixel fa scendere molto l'AP sugli oggetti piccoli. Perché?**

- **A.** Perché la IoU si misura in proporzione alla grandezza
- **B.** Perché gli oggetti piccoli sono meno importanti
- **C.** Perché la confidenza è più bassa

<details>
<summary>Risposta</summary>

**A.** Su 40 pixel, 2 sono poca cosa e la IoU resta 0,82. Su 10 sono un quinto del lato, e la IoU scende a 0,47.

</details>

**5. Che numero porti a chi deve decidere se installare il sistema?**

- **A.** La mAP50-95
- **B.** La loss di validazione
- **C.** Quanti oggetti trova e quanti falsi allarmi dà all'ora, con la soglia scelta

<details>
<summary>Risposta</summary>

**C.** La mAP serve a confrontare modelli. In funzione ci sarà una soglia sola, e contano gli errori che si vedranno.

</details>

## Per approfondire

- [COCO: how detections are evaluated](https://cocodataset.org/#detection-eval)
- [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115)
- [TorchMetrics: Mean Average Precision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html)

---

[← 24. Object detection: trovare gli oggetti e dire dove sono](../24-object-detection/README.it.md) &nbsp;·&nbsp; [26. Segmentazione: una risposta per ogni pixel →](../26-segmentation/README.it.md)
