[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Quantizzazione: modelli più piccoli

Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia.

[English](README.md) · Italiano &nbsp;|&nbsp; 95 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/42-quantization/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/quantization)

## A cosa serve

Vuoi usare un modello open da 8 miliardi di pesi sul tuo portatile. Scarichi il file: 16 GB. Il computer ne ha 16 in tutto, e non parte nemmeno.

Ogni peso è un numero con la virgola, scritto con 16 bit. Un **bit** è una cifra che vale 0 o 1, e con 16 bit si possono distinguere circa 65.000 valori. Ma serve davvero tutta quella precisione? Se un peso è 0,3127, cambia qualcosa a scrivere 0,3?

Quasi niente, a quanto pare. Scrivendo ogni peso con 4 bit, cioè con soli **16 valori possibili**, il modello scende a 4 GB, sta nel portatile, e su molti compiti risponde quasi come prima. Questa compressione si chiama **quantizzazione**, ed è il motivo per cui oggi si possono usare modelli linguistici su un telefono.

C'è anche un secondo vantaggio. Per scrivere ogni token, un LLM deve leggere **tutti** i suoi pesi dalla memoria. Se sono quattro volte più piccoli, si leggono quattro volte più in fretta.

In questa lezione vedrai:

- come si trasforma un numero con la virgola in un intero piccolo, e viceversa;
- quanto errore si introduce, a seconda dei bit;
- perché un solo valore anomalo può rovinare un'intera matrice;
- che cosa succede davvero a una rete, misurandolo;
- come insegnare a una rete a sopportare l'arrotondamento.

Ti servono le lezioni sulle matrici e sulla prima rete neurale.

## Come funziona

### Il conto della memoria

$$
\text{byte} = \frac{\text{numero di pesi} \times \text{bit per peso}}{8}
$$

Si divide per 8 perché un byte è fatto di 8 bit. Con 8 miliardi di pesi: 16 GB a 16 bit, 8 GB a 8 bit, 4 GB a 4 bit.

### Un righello con poche tacche

Quantizzare è come misurare con un righello che ha solo poche tacche: ogni valore viene spostato sulla tacca più vicina.

![Ogni peso si sposta sulla posizione più vicina](figures/ruler.it.svg)

*Nel file si salvano gli interi in basso, più la distanza tra due tacche.*

La distanza tra due tacche si chiama **scala** ($s$). Per andare dal peso $w$ all'intero $q$ e tornare indietro:

$$
q = \text{arrotonda}\left(\frac{w}{s}\right) \qquad\qquad \hat{w} = q \cdot s
$$

- $q$ è il numero intero che si salva;
- $\hat{w}$ (si legge "w cappello") è il peso ricostruito, quasi uguale all'originale.

E la scala? Con 4 bit gli interi vanno da −7 a 7. Vogliamo che il peso più grande finisca sull'ultima tacca:

$$
s = \frac{\max |w|}{2^{\,b-1} - 1}
$$

Con $b = 4$ il denominatore fa $2^3 - 1 = 7$. Se il peso più grande, senza segno, è 0,70, la scala è 0,10. Il peso 0,31 diventa $0{,}31 / 0{,}10 = 3{,}1$, arrotondato a 3. Tornando indietro: 0,30. Errore: 0,01.

L'errore massimo è **mezza tacca**, cioè $s/2$. Tutto il gioco sta quindi nell'avere scale piccole.

### Quanti bit?

![Meno bit, meno livelli, più errore](figures/bits.it.svg)

*L'errore è quello medio sui pesi, rispetto alla loro dimensione.*

Ogni bit in meno dimezza le tacche, e quindi raddoppia circa l'errore. A 8 bit è trascurabile. A 4 bit è il 20% sui singoli pesi: sembra enorme, ma una rete somma centinaia di contributi, e gli errori, un po' in più e un po' in meno, in gran parte si compensano. Sotto i 4 bit la compensazione non basta più.

### Il nemico: un valore anomalo

La scala dipende dal peso **più grande**. Basta un solo valore molto alto per allargare tutte le tacche:

![Un peso troppo grande rovina tutti gli altri](figures/loud.it.svg)

*In alto quasi tutti i pesi cadono sulla tacca dello zero: la loro informazione è persa.*

Nelle reti vere succede spesso: certi canali hanno valori molto più grandi degli altri. Il rimedio è usare **più scale**:

| | Una scala per… | Dove si usa |
|---|---|---|
| per tensore | tutta la matrice | quasi mai, per i pesi |
| per canale | ogni riga | a 8 bit |
| per gruppo | 32 o 128 pesi consecutivi | a 4 bit |

Un conto a mano, con 4 bit. Quattro pesi: 0,10, −0,05, 0,07 e **2,80**.

- **Una scala sola.** Il più grande è 2,80, quindi la scala è $2{,}80 / 7 = 0{,}40$. Il primo peso diventa $0{,}10 / 0{,}40 = 0{,}25$, che si arrotonda a 0. Anche gli altri due piccoli diventano 0. Tre pesi su quattro sono spariti.
- **Due gruppi da due.** Nel primo gruppo il più grande è 0,10, e la scala è $0{,}10 / 7 \approx 0{,}014$. Il peso 0,10 diventa 7 ed è esatto, −0,05 diventa −4 e torna −0,057. Nel secondo gruppo c'è ancora 2,80, e 0,07 va perso.

Il valore anomalo rovina ancora qualcuno, ma soltanto i compagni del suo gruppo. Più i gruppi sono piccoli, meno vittime ci sono, e più scale bisogna salvare.

### E i valori che passano nella rete?

Oltre ai pesi si possono quantizzare le **attivazioni**, cioè i valori intermedi. Hanno due difficoltà in più.

La prima: spesso non sono simmetriche. Dopo una ReLU sono tutte positive o nulle, e metà delle tacche resterebbe inutilizzata.

![Con valori mai negativi, metà delle posizioni sarebbe inutile](figures/asymmetric.it.svg)

*Si sposta il righello: l'intero che rappresenta lo zero si chiama* zero point*.*

La seconda: cambiano a ogni ingresso, quindi non si conosce in anticipo il valore più grande. Si fanno passare alcune centinaia di esempi veri e si osserva: è la **calibrazione**.

### Prima o dopo il training?

- **Dopo** (PTQ, *post-training quantization*): si prende un modello finito e lo si arrotonda. Richiede minuti. È la scelta normale.
- **Durante** (QAT, *quantization-aware training*): la rete si allena vedendo già i pesi arrotondati, e impara a conviverci. Costa un training in più, ma recupera qualità quando i bit sono pochissimi.

## Scriviamo il codice

### Passo 1: quanto spazio

```python
def gigabytes(billions, bits): return billions * bits / 8

print("billions of weights   16 bit    8 bit    4 bit")
for size in (1, 8, 32, 70):
    print(f"{size:12d}         " + " ".join(f"{gigabytes(size, b):5.1f} GB" for b in (16, 8, 4)))
```
```text
billions of weights   16 bit    8 bit    4 bit
           1           2.0 GB   1.0 GB   0.5 GB
           8          16.0 GB   8.0 GB   4.0 GB
          32          64.0 GB  32.0 GB  16.0 GB
          70         140.0 GB  70.0 GB  35.0 GB
```

Un modello da 70 miliardi passa da una macchina con più GPU a una sola scheda da 48 GB.

### Passo 2: cinque pesi, a mano

Gli stessi numeri del righello.

```python
import numpy as np

w = np.array([0.31, -0.70, 0.02, 0.55, -0.12])
top = 7                                          # with 4 bits, integers from -7 to 7
scale = np.abs(w).max() / top
q = np.round(w / scale).astype(int)
print("scale    ", round(scale, 3))
print("weights  ", w)
print("integers ", q)
print("back     ", (q * scale).round(2))
print("error    ", (q * scale - w).round(2), " at most", round(scale / 2, 2))
```
```text
scale     0.1
weights   [ 0.31 -0.7   0.02  0.55 -0.12]
integers  [ 3 -7  0  6 -1]
back      [ 0.3 -0.7  0.   0.6 -0.1]
error     [-0.01  0.   -0.02  0.05  0.02]  at most 0.05
```

Il peso 0,02 è diventato zero: più piccolo di mezza tacca, è sparito. Il peso più grande, −0,70, è esatto per costruzione.

### Passo 3: l'errore al variare dei bit

`quantize` fa andata e ritorno in un colpo solo e restituisce i pesi arrotondati. `error` confronta la norma della differenza con quella dell'originale. `np.where(peak == 0, 1, peak)` evita di dividere per zero se una riga è tutta nulla.

```python
rng = np.random.default_rng(0)

def quantize(w, bits, axis=None):
    """One scale for everything (axis None) or per row (axis 1). Returns the rounded weights."""
    top = 2 ** (bits - 1) - 1
    peak = np.abs(w).max(axis=axis, keepdims=axis is not None)
    scale = np.where(peak == 0, 1, peak) / top
    return np.clip(np.round(w / scale), -top, top) * scale

def error(w, w_hat): return np.linalg.norm(w - w_hat) / np.linalg.norm(w)

weights = rng.normal(0, 0.05, (256, 256))
for bits in (8, 6, 4, 3, 2):
    levels = len(np.unique(quantize(weights, bits)))
    print(f"{bits} bits: {levels:3d} levels, error {error(weights, quantize(weights, bits)):6.1%}")
```
```text
8 bits: 208 levels, error   1.1%
6 bits:  56 levels, error   4.4%
4 bits:  15 levels, error  19.5%
3 bits:   7 levels, error  45.7%
2 bits:   3 levels, error  97.0%
```

A 2 bit restano tre valori soltanto: meno uno, zero, uno (moltiplicati per la scala). L'errore è grande quasi quanto i pesi stessi.

### Passo 4: una riga che rovina le altre

Moltiplichiamo una sola riga per 40 e guardiamo l'errore sulle **altre** 255, che non abbiamo toccato.

```python
def grouped(w, bits, size=32):                   # one scale for every 32 weights in a row
    return quantize(w.reshape(-1, size), bits, axis=1).reshape(w.shape)

loud = weights.copy()
loud[7] *= 40                                    # one row with values 40 times larger
quiet = np.arange(256) != 7                      # we look at the error on the other 255
print("error on the 255 normal rows    one scale   one per row   one per 32 weights")
for bits in (8, 4):
    got = [error(loud[quiet], f(loud, bits)[quiet])
           for f in (quantize, lambda w, b: quantize(w, b, axis=1), grouped)]
    print(f"{bits} bits                          " + "      ".join(f"{e:7.1%}" for e in got))
for size in (32, 128):
    print(f"a 16-bit scale every {size} weights costs {16 / size:.2f} extra bits each")
```
```text
error on the 255 normal rows    one scale   one per row   one per 32 weights
8 bits                            22.8%         0.7%         0.5%
4 bits                           100.0%        12.8%         9.8%
a 16-bit scale every 32 weights costs 0.50 extra bits each
a 16-bit scale every 128 weights costs 0.12 extra bits each
```

Con una scala unica, a 4 bit, l'errore è del **100%**: tutti gli altri pesi sono diventati zero. Con una scala per riga il problema sparisce, e con una ogni 32 pesi si scende ancora. Le scale vanno salvate anche loro: una da 16 bit ogni 32 pesi aggiunge mezzo bit a peso. Per questo un file "a 4 bit" ne occupa in realtà 4,5 circa.

### Passo 5: le attivazioni

Valori mai negativi, a 8 bit. Poi un esperimento sulla calibrazione: i limiti sono stati scelti con dati "di giorno", e la rete lavora "di notte", con valori tre volte più grandi.

```python
def affine(x, bits=8):
    """Asymmetric: from minimum to maximum. The zero point is the integer that stands for 0."""
    low, high = min(x.min(), 0), max(x.max(), 0)
    scale = (high - low) / (2 ** bits - 1)
    zero = round(-low / scale)
    return (np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1) - zero) * scale

activations = np.maximum(rng.normal(0, 1, 100_000), 0)      # after a ReLU: never negative
print(f"symmetric  {error(activations, quantize(activations, 8)):.2%}")
print(f"asymmetric {error(activations, affine(activations)):.2%}")
night, day = activations * 3, activations                   # calibrated on day, used on night
limit = day.max()
print(f"calibrated on the wrong data: {np.mean(night > limit):.1%} of the values are cut off, "
      f"error {error(night, np.minimum(night, limit)):.0%}")
```
```text
symmetric  0.97%
asymmetric 0.48%
calibrated on the wrong data: 7.8% of the values are cut off, error 24%
```

Spostando il righello l'errore si dimezza: è come guadagnare un bit gratis. Nell'ultima riga si vede il rischio: l'8% dei valori viene **tagliato** al limite, e l'errore passa da mezzo punto al 24%. È quello che rischia una telecamera calibrata solo con immagini diurne.

### Passo 6: che cosa cambia per una rete vera?

Finora abbiamo guardato i pesi. Ma quello che conta è il compito. Addestriamo una rete su 1.200 cifre scritte a mano e contiamo quante delle altre 597 riconosce, prima e dopo.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

X, y = load_digits(return_X_y=True)              # 1,797 handwritten digits, 8x8 pixels
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
order = torch.randperm(len(X)); train, test = order[:1200], order[1200:]

net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for _ in range(300):
    loss = nn.functional.cross_entropy(net(X[train]), y[train])
    opt.zero_grad(); loss.backward(); opt.step()

def accuracy(weights):
    hidden = torch.relu(X[test] @ weights[0].T + net[0].bias)
    return ((hidden @ weights[1].T + net[2].bias).argmax(1) == y[test]).float().mean().item()

trained = [net[0].weight.detach(), net[2].weight.detach()]
print(f"original: {accuracy(trained):.1%}")
for bits in (8, 4, 3, 2):
    small = [torch.tensor(quantize(w.numpy(), bits, axis=1), dtype=torch.float32) for w in trained]
    print(f"{bits} bits:   {accuracy(small):.1%}")
```
```text
original: 96.3%
8 bits:   96.3%
4 bits:   95.6%
3 bits:   95.0%
2 bits:   81.1%
```

A 8 bit non cambia niente. A 4 bit l'errore sui pesi è notevole, eppure la rete perde meno di un punto. A 2 bit crolla.

Attenzione a non generalizzare: è una rete minuscola, con un compito facile. L'andamento è tipico, i numeri no.

### Passo 7: allenarsi con l'arrotondamento

Arrotondare è una funzione a gradini: la sua pendenza è zero quasi ovunque, quindi il gradiente non passa e la rete non può imparare. Il trucco si chiama **straight-through estimator**: in avanti si arrotonda, all'indietro si fa finta di niente. In codice è `w + (rounded - w).detach()`: il valore è quello arrotondato, ma per il gradiente resta solo `w`.

```python
def fake_quant(w, bits):
    """Rounded going forward; going back, the gradient passes as if we had not rounded."""
    top = 2 ** (bits - 1) - 1
    scale = w.detach().abs().max(dim=1, keepdim=True).values / top
    rounded = torch.clamp(torch.round(w / scale), -top, top) * scale
    return w + (rounded - w).detach()

aware = [w.clone().requires_grad_() for w in trained]
opt = torch.optim.Adam(aware, lr=0.002)
for _ in range(300):
    hidden = torch.relu(X[train] @ fake_quant(aware[0], 2).T + net[0].bias.detach())
    out = hidden @ fake_quant(aware[1], 2).T + net[2].bias.detach()
    loss = nn.functional.cross_entropy(out, y[train])
    opt.zero_grad(); loss.backward(); opt.step()

after = [fake_quant(w, 2).detach() for w in aware]
left = np.unique(after[0][0].numpy().round(2))
print("values left in the first row:", left)
print(f"2 bits, rounded after training:   {accuracy(small):.1%}")
print(f"2 bits, rounding during training: {accuracy(after):.1%}")
```
```text
values left in the first row: [-0.97  0.    0.97]
2 bits, rounded after training:   81.1%
2 bits, rounding during training: 94.6%
```

![Cifre riconosciute, a seconda dei bit](figures/accuracy.it.svg)

*Con soli tre valori possibili per peso, la rete addestrata apposta torna quasi al livello di partenza.*

Dall'81% al 95%, con gli stessi 2 bit. La rete ha trovato una soluzione diversa, che funziona anche con pesi grossolani. È costato un altro giro di training, con i dati originali: per questo si fa solo quando serve.

Per eseguirlo: `python learn.py run 42`.

## In produzione

### Di solito, scarichi un modello già pronto

Per i modelli open più usati, altri li hanno già quantizzati e pubblicati. Il formato dipende da dove lo userai:

| Dove | Che cosa cercare |
|---|---|
| portatile, CPU, Mac | **GGUF**, con llama.cpp e i programmi che lo usano |
| server con GPU | un modello già quantizzato per il tuo server, per esempio AWQ, GPTQ o a 8 bit |
| esperimenti in Python, QLoRA | bitsandbytes, quantizzato durante il caricamento |
| telefono, videocamera | gli strumenti del produttore del chip, o ONNX Runtime |

Con la libreria Transformers bastano poche righe:

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)
```

Questo campo cambia in fretta. Prima di scegliere una libreria controlla che sia ancora sviluppata: nel 2026, per esempio, torchao ha annunciato che riduce le novità e si limita a mantenere ciò che esiste.

### Metodi più furbi dell'arrotondamento

**GPTQ** arrotonda i pesi uno alla volta e corregge i successivi per compensare l'errore appena fatto. **AWQ** osserva quali canali contano di più, guardando le attivazioni, e li protegge. Entrambi usano alcuni esempi per calibrare e, a 4 bit, vanno meglio dell'arrotondamento semplice che hai scritto tu. Li costruisci da zero nella lezione "Quantizzazione avanzata" del percorso AI Engineer.

### Misurare sul proprio compito

La media inganna. Un modello a 4 bit può perdere mezzo punto in generale e dieci nella matematica, nel codice o nelle lingue meno presenti nel training, italiano compreso. Rifai le **tue** eval su originale e compresso, e leggi i casi in cui solo il secondo sbaglia.

### Più piccolo non vuol dire sempre più veloce

I pesi a 4 bit si leggono più in fretta, ma prima di moltiplicarli vanno riportati a una forma che la scheda sa usare. Se l'hardware ha istruzioni adatte, si guadagna. Altrimenti si risparmia memoria e basta. L'unico modo per saperlo è misurare sulla macchina vera.

### Un piano semplice

Parti da 8 bit: quasi sempre indistinguibile. Se non basta, passa a 4 bit per gruppi, con un metodo che calibra. Se la qualità scende troppo, chiediti se un modello **più piccolo** a 8 bit non sia meglio di uno grande a 3.

## Errori tipici

**Calibrare con dati qualsiasi.** Frasi inglesi di Wikipedia per un modello che risponderà a clienti italiani. Usa esempi presi dal tuo caso, anche solo 200.

**Quantizzare tutto.** Il primo e l'ultimo layer sono spesso i più delicati, e pesano poco sul totale. Lasciarli a 16 bit costa quasi niente.

**Contare solo i pesi.** Con conversazioni lunghe, la memoria usata per ricordarle (la KV cache) può superare quella dei pesi compressi.

**Quantizzare due volte.** Convertire un file già a 4 bit in un altro formato somma gli errori. Riparti sempre dall'originale.

**Fine-tuning su pesi arrotondati, poi fusione.** Un adapter QLoRA va fuso con il modello originale a 16 bit e quantizzato di nuovo, non sommato a quello a 4 bit.

**Overflow negli interi.** 100 × 100 non sta in 8 bit. I prodotti si accumulano in interi a 32 bit: è ciò che farai nell'esercizio.

**Fidarsi di una sola domanda.** "Gli ho chiesto la capitale della Francia e ha risposto bene." Le differenze compaiono nei casi difficili.

## Le parole da ricordare

| Termine | Che cosa vuol dire |
|---|---|
| **Quantizzazione** | Scrivere i numeri con meno bit, arrotondandoli a pochi valori. |
| **Scala** | La distanza tra due valori vicini. |
| **Zero point** | L'intero che rappresenta lo zero, quando il righello è spostato. |
| **Per canale / per gruppo** | Una scala per ogni riga, oppure ogni pochi pesi. |
| **Valore anomalo (outlier)** | Un numero molto più grande degli altri. |
| **Calibrazione** | Osservare dati veri per scegliere i limiti. |
| **PTQ / QAT** | Quantizzare dopo il training, oppure tenerne conto durante. |
| **Straight-through estimator** | Arrotondare in avanti e ignorare l'arrotondamento all'indietro. |
| **GGUF** | Un formato di file per modelli compressi, molto usato sui computer personali. |

## Esercizio: Quantizzazione con zero point

Dopo una ReLU i valori non sono mai negativi: con un righello simmetrico, metà delle posizioni andrebbe sprecata. Scrivi la versione con lo **zero point**, che sposta il righello.

- **`affine_params`** trova scala e zero point per i 256 valori da 0 a 255. Lo zero reale va rappresentato in modo **esatto**: per questo l'intervallo si allarga sempre fino a comprenderlo, e lo zero point è un intero.
- **`quantize`** e **`dequantize`** fanno andata e ritorno. Chi supera i limiti si ferma al limite: in `uint8`, senza `clip`, 256 diventerebbe 0.
- **`int_matmul`** moltiplica due matrici di interi, come fa un chip. *Suggerimento: togli prima i due zero point e fai il conto in `int32`. Alla fine moltiplica per le due scale.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 42
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Facile.** Quantizza a mano, a 3 bit, i pesi 0,9, −0,3, 0,5 e 0,1. Poi controlla con il codice. *Suggerimento: con 3 bit gli interi vanno da −3 a 3, quindi la scala è 0,3.*
2. **Facile.** Nel passo 4 prova gruppi da 16, 64 e 256 pesi. Come cambiano l'errore e lo spazio in più? *Suggerimento: `grouped(loud, 4, size=…)`. Metti i due valori in una tabella.*
3. **Media.** Invece del valore massimo usa come limite il percentile 99,9 dei pesi, tagliando chi lo supera. A 4 bit l'errore scende? *Suggerimento: tagliare pochi valori grandi rende più fini tutte le altre tacche. Prova anche 99 e 95.*
4. **Difficile.** Prendi un piccolo modello open, a 16 bit e a 4. Confronta spazio, velocità e risultato su 100 domande del tuo compito. *Suggerimento: cerca almeno cinque casi in cui l'originale risponde bene e il compresso no. Che cos'hanno in comune?*

**Hai finito quando** hai una tabella con dimensione, tempo e qualità, e sai dire se la versione compressa va bene per il tuo caso.

## Mettiti alla prova

**1. Quanti GB occupano i pesi di un modello da 8 miliardi di parametri a 4 bit?**

- **A.** 32
- **B.** 4
- **C.** 16

<details>
<summary>Risposta</summary>

**B.** 8 miliardi × 4 bit = 32 miliardi di bit, cioè 4 miliardi di byte.

</details>

**2. Un solo peso è 40 volte più grande degli altri e usi una scala unica. Che cosa succede?**

- **A.** Niente, è solo uno
- **B.** Quel peso viene tagliato
- **C.** La scala si adatta a lui, e quasi tutti gli altri diventano zero

<details>
<summary>Risposta</summary>

**C.** Le posizioni disponibili si distribuiscono fino al valore più grande, e gli altri cadono tutti vicino a zero.

</details>

**3. Perché i formati a 4 bit usano una scala ogni 32 o 128 pesi?**

- **A.** Perché ogni gruppo ha la scala adatta ai suoi valori
- **B.** Per rendere il file più piccolo
- **C.** Per evitare i numeri negativi

<details>
<summary>Risposta</summary>

**A.** Le scale occupano un po' di spazio in più, ma l'errore scende.

</details>

**4. Che cos'è la calibrazione?**

- **A.** Rifare il training da capo
- **B.** Far passare esempi veri per vedere tra quali valori si muovono le attivazioni
- **C.** Scegliere il numero di bit

<details>
<summary>Risposta</summary>

**B.** Se gli esempi non somigliano a quelli della produzione, i limiti saranno sbagliati.

</details>

**5. Hai quantizzato il modello a 4 bit. Come decidi se va bene?**

- **A.** Guardi se il file è più piccolo
- **B.** Rifai le tue eval e confronti con l'originale
- **C.** Ti fidi della tabella dell'autore

<details>
<summary>Risposta</summary>

**B.** La perdita dipende dal compito: spesso è piccola in media e grande in certi casi.

</details>

## Per approfondire

- [Hugging Face: Quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [AWQ](https://arxiv.org/abs/2306.00978)

---

[← 41. OCR: leggere testi e documenti](../../06-transformers-and-multimodal-models/41-ocr-documents/README.it.md) &nbsp;·&nbsp; [43. Dal portatile al dispositivo: ONNX, TensorRT e int8 →](../43-onnx-edge/README.it.md)
