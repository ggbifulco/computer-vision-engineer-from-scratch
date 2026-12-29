[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Dal portatile al dispositivo: ONNX, TensorRT e int8

Il modello funziona sul tuo computer, ma deve girare in una telecamera. Lo esporti, scopri perché un resize diverso rovina tutto, lo riduci a un quarto e trovi che cosa lo rallenta davvero.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/43-onnx-edge/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge)

## A cosa serve

Hai un modello che riconosce i pezzi difettosi. Sul tuo portatile funziona. Il cliente vuole montarlo in una scatola grande come un libro, sopra un nastro trasportatore, senza internet, a 40 gradi d'estate.

In quella scatola non c'è PyTorch. La memoria è poca, il processore è un altro, e il programma che prende le foto è scritto in C++ da un'altra azienda.

Si chiama **edge computing**: il calcolo avviene lì dove nascono i dati, invece che in un cloud lontano. I motivi per farlo sono concreti: risposta in pochi millisecondi, nessuna rete necessaria, e le immagini non lasciano lo stabilimento.

Molti annunci di lavoro in computer vision chiedono proprio questo. Ed è qui che molti progetti si fermano, quasi sempre per gli stessi tre motivi: il preprocessing cambia senza che nessuno se ne accorga, la compressione è fatta con i dati sbagliati, si ottimizza il pezzo sbagliato.

In questa lezione li provochi tutti e tre di proposito, così li riconoscerai.

## Come funziona

### Un formato comune

Un modello PyTorch è codice Python più un file di pesi. Per eseguirlo serve tutto l'ambiente. **ONNX** è un formato che descrive il modello come un **grafo**: un elenco di operazioni (convoluzione, somma, ReLU...) con le frecce che dicono quale risultato va dove, e i pesi dentro.

![Un file solo, tanti motori](figures/journey.it.svg)

*Esporti una volta, poi scegli il motore adatto al dispositivo.*

Chi esegue il grafo si chiama **runtime**, o motore di inference. Ogni produttore ha il suo, ottimizzato per i propri chip. **TensorRT** è quello di NVIDIA, e lo trovi in quasi tutti gli annunci che nominano **Jetson**, la famiglia di piccoli computer con GPU usata su robot e telecamere.

### Che cosa fa un motore

Prima di eseguire il grafo, lo semplifica. L'esempio classico è la batch normalization. Durante il training serve; dopo, è soltanto una moltiplicazione e una somma con numeri fissi, che si possono incorporare nei pesi della convoluzione.

![Due operazioni diventano una, con lo stesso risultato](figures/fusion.it.svg)

*Si chiama fusione. Nel passo 2 vedrai che la BatchNorm è sparita davvero dal file.*

Poi può usare numeri più piccoli:

| Formato | Byte per numero | Quando |
|---|--:|---|
| float32 | 4 | Il punto di partenza |
| float16 | 2 | Su GPU, quasi sempre senza perdite |
| int8 | 1 | Su CPU, chip dedicati e quando la velocità non basta. Richiede calibrazione |

### Il tempo di una foto

Il modello è solo una fase. Prima c'è la foto da ricevere e decodificare, poi il ridimensionamento, dopo i box da filtrare e il risultato da inviare.

$$\text{foto al secondo} = \frac{1000}{\text{millisecondi per foto}}$$

Se le fasi lavorano **in fila**, i millisecondi si sommano. Se lavorano **in parallelo**, come in una catena di montaggio, il ritmo lo dà la più lenta. In tutti e due i casi, accelerare una fase che non è la più lenta serve a poco.

## Scriviamo il codice

### Passo 1: il modello di partenza

Una piccola CNN che riconosce cifre. La cosa da tenere d'occhio è `prepare`: ingrandisce la foto e centra i valori. **Fa parte del modello**, anche se sta fuori dalla rete.

```python
import tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort, torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
folder = Path(tempfile.mkdtemp())

digits = load_digits()
raw, y = digits.images.astype(np.float32), digits.target      # 8 x 8 photos, values from 0 to 16

def prepare(photos):
    """What happens to every photo BEFORE the network: resize to 64 x 64, center the values"""
    x = F.interpolate(torch.tensor(photos)[:, None], size=(64, 64), mode="bilinear")
    return ((x / 16 - 0.3) / 0.37).numpy()

block = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
net = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
X, Y = torch.tensor(prepare(raw)), torch.tensor(y)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
for epoch in range(4):
    for i in torch.randperm(1300).split(64):
        opt.zero_grad(); F.cross_entropy(net(X[i]), Y[i]).backward(); opt.step()
net.eval()
test, answers = raw[1300:], y[1300:]
with torch.inference_mode(): right = (net(X[1300:]).argmax(1) == Y[1300:]).float().mean()
print(f"PyTorch: {right:.1%} right, {sum(p.numel() for p in net.parameters()):,} weights")
```
```text
PyTorch: 95.0% right, 242,250 weights
```

### Passo 2: esportare e controllare

`dynamic_shapes` dice che il numero di foto può cambiare. Senza, il file accetterebbe solo gruppi da 2, come quello usato nell'export. Poi confrontiamo i risultati con quelli di PyTorch.

```python
torch.onnx.export(net, (X[:2],), str(folder / "model.onnx"), input_names=["photo"],
                  output_names=["scores"], dynamic_shapes=({0: torch.export.Dim("batch")},),
                  dynamo=True, external_data=False, verbose=False)
graph = onnx.load(folder / "model.onnx").graph
print("operations:", dict(Counter(node.op_type for node in graph.node)))

def open_model(name, threads=2):
    how = ort.SessionOptions()
    how.intra_op_num_threads, how.log_severity_level = threads, 3
    s = ort.InferenceSession(str(folder / name), how, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"photo": x})[0]                # from here on, no PyTorch

model = open_model("model.onnx")
for batch in (1, 7):                                             # sizes never seen during export
    with torch.inference_mode(): mine = net(X[:batch]).numpy()
    print(f"batch {batch}: largest difference {np.abs(mine - model(X[:batch].numpy())).max():.0e}")
```
```text
operations: {'Conv': 4, 'Relu': 4, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}
batch 1: largest difference 2e-06
batch 7: largest difference 2e-06
```

La differenza è di due milionesimi: è lo stesso modello. Prova sempre con un numero di foto diverso da quello usato nell'export, perché è lì che si nascondono i problemi.

### Passo 3: il preprocessing riscritto

Il file è perfetto. Ora qualcuno riscrive `prepare` sul dispositivo, con un'altra libreria. Proviamo quattro piccole differenze.

```python
def score(model, prepare):
    return (model(prepare(test)).argmax(1) == answers).mean()

def center(x): return ((x / 16 - 0.3) / 0.37).astype(np.float32)

def corners(photos):                                  # same resize, other rule for the edges
    x = torch.tensor(photos)[:, None]
    return center(F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=True).numpy())

def nearest(photos): return center(photos.repeat(8, 1).repeat(8, 2)[:, None])      # copies pixels

ways = {"the same as in training": prepare,
        "other rule for the edges": corners,
        "pixels copied": nearest,
        "values not centered": lambda p: prepare(p) * 0.37 + 0.3,
        "values left at 0-16": lambda p: (prepare(p) * 0.37 + 0.3) * 16}
result = {name: score(model, way) for name, way in ways.items()}
for name, v in result.items(): print(f"{name:<26}{v:.1%}")
```
```text
the same as in training   95.0%
other rule for the edges  88.5%
pixels copied             12.7%
values not centered       9.3%
values left at 0-16       10.7%
```

![Stessa foto, stessa rete, tre modi di ridimensionare](figures/prepared.it.svg)

*Le prime due sembrano identiche a occhio. Costano comunque 6 punti.*

Il caso più pericoloso è il secondo. Con il 12% te ne accorgi subito. Con l'88% pensi "sul campo è più difficile" e ci convivi per mesi. Qui l'effetto è forte perché ingrandiamo di otto volte foto minuscole. Con foto normali di solito è più piccolo, ma la direzione è quella.

**La difesa:** salva dieci foto con i valori esatti che entrano nella rete e quelli che escono. Il programma sul dispositivo deve riprodurli, e il controllo deve girare a ogni modifica.

### Passo 4: int8 e la calibrazione

Per usare numeri interi da −128 a 127 il motore deve sapere tra quali valori si muovono i dati in ogni punto della rete. Lo scopre facendo passare qualche decina di foto: è la **calibrazione**. La facciamo due volte, una con foto vere e una con foto quasi nere.

```python
class Examples(CalibrationDataReader):
    """Photos from which the ranges of the values are measured"""
    def __init__(self, x): self.rows = iter([{"photo": x[i:i + 1]} for i in range(len(x))])
    def get_next(self): return next(self.rows, None)

def quantize(name, x):
    quantize_static(folder / "model.onnx", folder / name, Examples(x),
                    weight_type=QuantType.QInt8, per_channel=True)
    return open_model(name)

real = quantize("int8.onnx", prepare(raw[:100]))
dark = quantize("int8-wrong.onnx", prepare(raw[:100] * 0.1))  # calibrated on almost black photos
size = lambda name: (folder / name).stat().st_size / 1024
print(f"float32               {size('model.onnx'):>4.0f} KB   {score(model, prepare):.1%}")
print(f"int8, real photos     {size('int8.onnx'):>4.0f} KB   {score(real, prepare):.1%}")
print(f"int8, dark photos     {size('int8-wrong.onnx'):>4.0f} KB   {score(dark, prepare):.1%}")
```
```text
float32                961 KB   95.0%
int8, real photos      259 KB   94.8%
int8, dark photos      259 KB   28.6%
```

![Un quarto del peso, se calibri con le foto giuste](figures/quantized.it.svg)

*Stesso codice, stesso peso, un risultato inutilizzabile.*

Con foto buie il motore ha imparato intervalli troppo stretti, e tutti i valori più grandi vengono tagliati. È quello che succede se calibri di giorno un sistema che lavora anche di notte.

### Passo 5: misurare il tempo

Tre regole: scartare le prime esecuzioni, fare molte prove, guardare i **percentili** e non la media. "95% entro" vuol dire che solo una foto su venti impiega di più.

```python
def clock(model, runs=300, warmup=30):
    one, times = prepare(test[:1]), []
    for _ in range(warmup + runs):
        start = time.perf_counter()
        model(one)
        times.append((time.perf_counter() - start) * 1000)
    return times[0], np.percentile(times[warmup:], [50, 95])

for name in ("model.onnx", "int8.onnx"):
    first, (p50, p95) = clock(open_model(name))
    print(f"{name:<11} first {first:5.2f} ms | half within {p50:.2f} | 95% within {p95:.2f}")
```
```text
model.onnx  first  0.42 ms | half within 0.17 | 95% within 0.28
int8.onnx   first  0.38 ms | half within 0.16 | 95% within 0.17
```

Sono i tempi del mio computer: i tuoi saranno diversi, e cambieranno da una prova all'altra. Qui int8 è circa il doppio più veloce. Su un altro chip può esserlo di quattro volte, o perfino più lento.

### Passo 6: dove va il tempo

Tempi di esempio per una telecamera, fase per fase.

```python
stages = {"decode": 14.0, "resize": 6.0, "network": 9.0, "boxes": 3.0, "send": 2.0}   # ms

def speed(stages):
    in_line, in_parallel = sum(stages.values()), max(stages.values())
    return f"{1000 / in_line:.0f} photos/s in line, {1000 / in_parallel:.0f} in parallel"

print("today:                ", speed(stages))
print("network twice as fast:", speed({**stages, "network": 4.5}))
print("decode twice as fast: ", speed({**stages, "decode": 7.0}))
```
```text
today:                 29 photos/s in line, 71 in parallel
network twice as fast: 34 photos/s in line, 71 in parallel
decode twice as fast:  37 photos/s in line, 111 in parallel
```

![Dove va il tempo per ogni foto](figures/stages.it.svg)

*Raddoppiare la velocità della rete toglie 4,5 ms. Quella della decodifica ne toglie 7.*

In parallelo la lezione è ancora più netta: accelerare la rete non cambia nulla (71 foto al secondo prima e dopo), perché il limite è la decodifica.

Per eseguirlo: `python learn.py run 43`.

## In produzione

### Su un Jetson, con TensorRT

TensorRT prende il file ONNX e costruisce un **engine** per quella GPU precisa. Prova migliaia di combinazioni e tiene la più rapida, quindi ci mette qualche minuto.

```bash
# on the device itself, not on your laptop
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
trtexec --loadEngine=model.engine --iterations=1000   # prints the latencies
```

Cose da sapere prima di iniziare:

- l'engine funziona solo con la GPU e la versione di TensorRT con cui è stato creato. Conserva il file ONNX, e ricrea l'engine a ogni aggiornamento;
- parti da **fp16**: quasi gratis in accuratezza, e spesso basta;
- con int8 usa foto vere per la calibrazione, come nel passo 4;
- ogni operazione non supportata torna sulla CPU, e il viaggio avanti e indietro costa più del guadagno.

Per i modelli YOLO e simili ci sono strumenti che fanno export ed engine in un comando solo. Comodi, ma il controllo del passo 2 fallo comunque.

### Scegliere il dispositivo prima del modello

| Dispositivo | Adatto a | Motore |
|---|---|---|
| Jetson | Più telecamere, robot, detection e segmentation | TensorRT |
| Mini PC Intel | Una o due telecamere, uffici e negozi | OpenVINO |
| Telefono | App per le persone | Core ML, LiteRT |
| Raspberry Pi, con o senza acceleratore | Un compito semplice, prezzo basso | ONNX Runtime, LiteRT |
| Browser | Demo, privacy, nessuna installazione | ONNX Runtime Web |

Fallo prima del training: su certi chip alcune architetture vanno bene e altre malissimo. Prendi due o tre modelli già pronti, misurali sul dispositivo vero, poi addestra il migliore.

### Un caso, dall'inizio alla fine

Torniamo alla scatola sul nastro. I pezzi passano a 12 al secondo e quelli rotti vanno spinti via da un getto d'aria, mezzo secondo dopo la foto. I tempi sono di esempio.

1. **Il tempo a disposizione.** Con 12 pezzi al secondo ci sono 83 ms per ognuno. Il getto parte dopo 500 ms, quindi c'è margine sul ritardo, ma non sul ritmo.
2. **Prima misura**, con un modello pronto e non addestrato: 140 ms in fila. Le fasi più lente sono la rete (70) e il resize, fatto sulla CPU a piena risoluzione (45).
3. **La mossa più economica.** La telecamera può inviare un'immagine già ridotta. Il resize scende a 6 ms senza toccare il modello, e il totale a 101.
4. **fp16 con TensorRT:** la rete passa da 70 a 24 ms. Totale 55, dentro gli 83. Qui ci si ferma: int8 porterebbe altro guadagno, ma non serve, e ogni passo in più è un rischio da verificare.
5. **Il controllo finale:** 500 pezzi veri, con la scatola chiusa e calda. Si confrontano le decisioni del dispositivo con quelle di PyTorch sulle stesse foto. Le poche differenze si guardano a una a una.

L'ordine conta. Prima il tempo a disposizione, poi la misura, poi la modifica più semplice, e ci si ferma appena si rientra. Chi parte dalla quantizzazione spesso passa due settimane a guadagnare i millisecondi sbagliati.

### Il calore

![Quando si scalda, il dispositivo rallenta](figures/heat.it.svg)

*Un andamento tipico, con numeri di esempio. Il valore che conta è quello di destra.*

Un chip troppo caldo si rallenta da solo per non rompersi. Prova per almeno mezz'ora, dentro la custodia definitiva, alla temperatura del posto vero.

### Quando i dispositivi sono cento

- **Aggiornamenti da remoto:** firmati, a gruppi, prima su due dispositivi e poi sugli altri. Con la possibilità di tornare indietro da soli se qualcosa non va.
- **Versioni:** ogni risultato deve portare con sé la versione del modello, del preprocessing e del motore.
- **Salute:** foto al secondo, temperatura, memoria e ultimo segnale ricevuto, raccolti in un posto solo.
- **Casi difficili:** conserva qualche foto in cui il modello era in dubbio, con le regole sulla privacy già decise. Saranno i dati del prossimo training.

## Errori tipici

- **`if` che dipendono dai dati.** L'export registra le operazioni. Una condizione sui valori di una foto può restare congelata sulla strada presa quella volta, o bloccare l'export.
- **Rosso e blu scambiati.** Alcune librerie leggono i colori al contrario. Il modello funziona "quasi", e nessuno capisce perché.
- **Misurare sul portatile.** Sul chip di destinazione la classifica tra due modelli può ribaltarsi.
- **Misurare solo la rete.** Il cliente vede il tempo totale, dalla luce sul sensore al segnale in uscita.
- **Guardare solo la media.** Se una foto su cento impiega mezzo secondo, un braccio robotico la sentirà eccome.
- **int8 senza rifare i conti.** Dopo la quantizzazione ricalcola la metrica del compito, anche sulle classi rare: spesso sono le prime a peggiorare.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Edge | Il calcolo fatto vicino a dove nascono i dati |
| ONNX | Un formato comune per descrivere un modello |
| Grafo | L'elenco delle operazioni e di come sono collegate |
| Runtime | Il programma che esegue il grafo |
| TensorRT | Il motore di NVIDIA, usato sui Jetson |
| Fusione | Unire più operazioni in una equivalente |
| Preprocessing | Tutto quello che si fa alla foto prima della rete |
| Calibrazione | Misurare con foto vere gli intervalli dei valori, per usare int8 |
| Percentile (p95) | Il tempo entro cui finisce il 95% delle foto |
| Thermal throttling | Il rallentamento automatico di un chip troppo caldo |

## Esercizio: Esportare, verificare, trovare la fase lenta

Sono i tre controlli da fare ogni volta che un modello lascia il tuo computer per un dispositivo.

- **`export`** crea il file ONNX, accettando un numero qualsiasi di foto alla volta. *Suggerimento: è il passo 2 della lezione. Ricordati `model.eval()`, altrimenti dropout e batch normalization si comportano come nel training.*
- **`worst_gap`** confronta PyTorch e il file ONNX su più ingressi e restituisce la differenza più grande. *Suggerimento: apri il file con `ort.InferenceSession`, e per ogni ingresso prendi `np.abs(...).max()`.*
- **`bottleneck`** riceve i tempi di ogni fase e dice qual è la più lenta, quanto pesa e quante foto al secondo si ottengono, in fila e in parallelo. *Suggerimento: scarta i primi frame, poi usa la mediana, che non si fa ingannare da un singolo rallentamento.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 43
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Le fasi durano 10, 5 e 25 ms. Quante foto al secondo in fila? E in parallelo? Se la fase più lenta scende a 8 ms? *Suggerimento: nel secondo caso il limite diventa un'altra fase.*
2. **Colori e scala.** Aggiungi a `ways` una versione con i valori invertiti (`16 - p`) e una con la foto spostata di un pixel. Quale fa più danni? *Suggerimento: `np.roll(p, 1, axis=2)`.*
3. **Quante foto per calibrare.** Prova con 1, 5, 20 e 100. Da quante in poi non cambia più niente? *Suggerimento: cambia `raw[:100]`.*
4. **Il test di accettazione.** Scrivi una funzione che riceve un modello e dieci foto salvate con i loro risultati, e dà errore se una differisce di più di 0,001. *Suggerimento: `np.savez` per salvare, `np.abs(...).max()` per confrontare.*

**Hai finito quando** hai portato un detector su un dispositivo vero (Raspberry Pi, telefono o browser), hai una tabella con i tempi di ogni fase dopo mezz'ora di lavoro e hai dimezzato la più lenta.

## Mettiti alla prova

**1. A che cosa serve ONNX?**

- **A.** Ad addestrare modelli più in fretta
- **B.** A descrivere un modello in un formato comune, che motori diversi sanno eseguire
- **C.** A comprimere le foto

<details>
<summary>Risposta</summary>

**B.** Il file contiene operazioni e pesi. Chi lo esegue non ha bisogno di PyTorch né del tuo codice.

</details>

**2. L'export coincide con PyTorch, ma sul dispositivo l'accuratezza passa dal 95 all'88%. Che cosa controlli per primo?**

- **A.** Il learning rate
- **B.** Il numero di classi
- **C.** Il preprocessing: resize, ordine dei colori, normalizzazione

<details>
<summary>Risposta</summary>

**C.** Sul dispositivo quella parte di solito è riscritta con un'altra libreria. Nel passo 3 basta una regola diversa sui bordi.

</details>

**3. Quali foto usi per calibrare un modello int8?**

- **A.** Foto vere, varie, simili a quelle che vedrà il dispositivo
- **B.** Rumore casuale, così non c'è bias
- **C.** Una sola foto, basta quella

<details>
<summary>Risposta</summary>

**A.** La calibrazione misura tra quali valori si muovono i numeri. Con foto sbagliate, i valori veri vengono tagliati.

</details>

**4. La rete impiega 9 ms su 34 e la rendi due volte più veloce. Quanto guadagna il sistema in fila?**

- **A.** Diventa due volte più veloce
- **B.** Circa il 15%, perché il resto del tempo non cambia
- **C.** Niente

<details>
<summary>Risposta</summary>

**B.** Da 34 a 29,5 ms. Conviene prima misurare tutte le fasi, poi toccare la più lenta.

</details>

**5. Perché una prova di due minuti sul dispositivo non basta?**

- **A.** Perché ONNX impiega un'ora a caricarsi
- **B.** Perché servono due persone
- **C.** Perché scaldandosi il chip rallenta per proteggersi

<details>
<summary>Risposta</summary>

**C.** Si chiama thermal throttling. Prova almeno mezz'ora, dentro la custodia vera.

</details>

## Per approfondire

- [PyTorch: torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [Ultralytics: NVIDIA Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)

---

[← 42. Quantizzazione: modelli più piccoli](../42-quantization/README.it.md) &nbsp;·&nbsp; [44. C++ per la computer vision: quello che serve davvero →](../44-cpp-for-vision/README.it.md)
