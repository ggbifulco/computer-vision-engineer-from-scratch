[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Transfer learning: partire da una rete che sa già guardare

Hai dieci foto per ogni pezzo da riconoscere e una rete da zero sbaglia una volta su quattro. Riusi una rete addestrata su altre immagini e arrivi al 98%, senza raccogliere niente.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/20-transfer-learning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/transfer-learning)

## A cosa serve

Un'azienda produce pezzi metallici. Da lunedì ne arrivano tre nuovi sul nastro, e una telecamera deve distinguerli. Hai dieci foto per ognuno: trenta in tutto.

![Che cosa la rete ha già visto, e che cosa deve imparare](figures/parts.it.svg)

*A sinistra i pezzi vecchi, con migliaia di foto. A destra quelli nuovi.*

Addestri una rete da zero su quelle trenta foto e ottieni il 75% di risposte giuste. Un pezzo su quattro finisce nella scatola sbagliata.

Pensa però a come impara una persona. Chi lavora da anni su quel nastro riconosce un pezzo nuovo dopo averlo visto due volte. Non riparte da zero: sa già che cos'è un bordo, un angolo, una linea storta, e che le macchie del nastro non contano.

Il **transfer learning** fa la stessa cosa. Prendi una rete che ha già imparato a guardare su tante altre immagini, e le insegni solo quello che le manca. In questa lezione, con le stesse trenta foto, passi dal 75% al 98%.

È il modo in cui nasce quasi ogni progetto di computer vision. Quasi nessuno addestra una rete da zero.

## Come funziona

### Che cosa si trasferisce

Una rete per immagini si divide in due pezzi:

- il **backbone** trasforma la foto in un vettore, cioè un elenco di numeri che la descrive. Quei numeri si chiamano **feature**;
- la **head** guarda il vettore e sceglie la risposta. Spesso è un solo layer lineare.

Nei primi layer il backbone cerca bordi, in quelli dopo forme, poi parti di oggetti. I bordi di un cane e quelli di una saldatura sono fatti allo stesso modo, quindi gran parte del lavoro è riutilizzabile. La head no: è fatta su misura per le vecchie risposte, e va buttata.

Chiamiamo **pre-training** il primo addestramento, quello grande e fatto da altri. Quello sui tuoi dati, se tocca anche il backbone, si chiama **fine-tuning**.

### Guardare con i suoi occhi

Per capire se un backbone è adatto, basta dargli le foto nuove e vedere dove finiscono i vettori. Qui sotto li abbiamo ridotti a due numeri con la PCA, la tecnica che hai visto con l'algebra lineare.

![I pezzi nuovi, come li vedono le due reti: ogni punto è una foto](figures/vectors.it.svg)

*Ogni colore è un pezzo. La rete a destra non ha mai visto nessuno dei tre.*

A sinistra i colori sono mescolati. A destra si separano quasi da soli: la rete ha imparato a guardare linee e angoli su altri pezzi, e questo basta. A quel punto per distinguerli serve solo qualche linea di confine, e per tracciarla bastano poche foto.

### Tre livelli

![Tre livelli: che cosa resta fermo e che cosa si addestra](figures/levels.it.svg)

*Più scendi, più cose si muovono: serve più tempo e servono più dati.*

1. **Feature congelate.** Il backbone non cambia. Trasformi tutte le foto in vettori **una volta sola** e addestri la head su quelli. Dura secondi, anche senza GPU.
2. **Ultimi stadi.** Sblocchi la parte finale, che è la più legata al vecchio problema.
3. **Tutta la rete.** Si aggiorna ogni peso, ma piano.

Quel "piano" è importante. I pesi del backbone sono già vicini a una buona soluzione, mentre la head parte da numeri a caso. Quindi due velocità diverse:

$$\text{lr}_{\text{backbone}} = \frac{\text{lr}_{\text{head}}}{10} \quad \text{circa, fino a } \frac{1}{100}$$

C'è anche un ordine da rispettare: **prima la head, poi il resto**. All'inizio la head sbaglia a caso, e i gradienti che manda indietro sono grandi e senza senso. Se il backbone li ascolta, rovina quello che sapeva.

### Come si sceglie

![Da dove partire, in base a quante foto hai e a quanto sono diverse](figures/decide.it.svg)

*"Simili" vuol dire simili alle immagini del pre-training, di solito fotografie comuni.*

Le domande sono due: quante foto hai, e quanto sono diverse da quelle del pre-training. Il caso difficile è in alto a destra: poche immagini e molto diverse, come ecografie o termografie. Lì spesso conviene cercare un modello già addestrato su immagini più vicine alle tue.

In ogni caso **parti dal livello 1**. Costa poco e ti dà un numero da battere. Se il fine-tuning non lo supera, non ti serve.

### Le scorciatoie

C'è un pericolo che cresce proprio quando i dati sono pochi. Se qualcosa di facile va sempre insieme alla risposta giusta, la rete impara quello.

![Se la luce va sempre insieme alla risposta, la rete impara la luce](figures/trap.it.svg)

*Nessuno l'ha fatto apposta: le X sono state fotografate vicino alla finestra.*

Si chiama **shortcut learning**, imparare una scorciatoia (da non confondere con la scorciatoia delle ResNet, che è una cosa buona). Lupi riconosciuti dalla neve sullo sfondo, malattie riconosciute dal tipo di macchina che ha fatto la radiografia: di casi veri ce ne sono molti. Il guaio è che un test raccolto nello stesso modo contiene la stessa scorciatoia, e ti dà un voto altissimo.

## Scriviamo il codice

### Passo 1: pezzi vecchi e pezzi nuovi

Per non scaricare niente ci facciamo il pre-training in casa. `part` disegna un pezzo con posizione, dimensione e luce a caso, su un nastro pieno di disturbo. Sette forme per il pre-training, tre nuove per il nostro problema.

```python
import copy, time, torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
KNOWN = ["square", "disc", "bar -", "bar |", "bar \\", "ring", "half"]
NEW = ["plus", "cross", "corner"]

def part(kind, light=None):
    """A metal part seen from above: any place, size and light, on a noisy belt"""
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = yy - cy, xx - cx
    box, far = (dy.abs() < r) & (dx.abs() < r), dy ** 2 + dx ** 2
    flat, tall = dy.abs() < 2, dx.abs() < 2
    down, up = (dy - dx).abs() < 2, (dy + dx).abs() < 2
    shape = {"square": box, "disc": far < r * r, "bar -": box & flat, "bar |": box & tall,
             "bar \\": box & down, "ring": (far < r * r) & (far > (r - 2) ** 2),
             "half": box & (dy > 0), "plus": box & (flat | tall), "cross": box & (down | up),
             "corner": box & (dy > dx)}[kind]
    light = 0.8 + 0.4 * torch.rand(()) if light is None else light
    return (torch.randn(SIZE, SIZE) * 0.5 + shape * light)[None]

def album(kinds, each):
    x = torch.stack([part(k) for k in kinds for _ in range(each)])
    return x, torch.arange(len(kinds)).repeat_interleave(each)

X_known, y_known = album(KNOWN, 500)                             # many photos of old parts
X_test, y_test = album(NEW, 300)                                 # the parts we care about
print("old parts:", len(X_known), "photos | new parts:", 3 * 10, "photos to learn from")
```
```text
old parts: 3500 photos | new parts: 30 photos to learn from
```

### Passo 2: il pre-training

`backbone` restituisce 64 numeri per foto. Sopra ci mettiamo una head da 7 risposte e addestriamo tutto sulle 3.500 foto. Poi teniamo solo `big[0]`, il backbone. In un progetto vero questo passo l'ha già fatto qualcun altro, con milioni di foto e molte GPU.

```python
def step(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

def backbone():
    """Photo in, 64 numbers out"""
    return nn.Sequential(step(1, 16), nn.MaxPool2d(2), step(16, 32), nn.MaxPool2d(2),
                         step(32, 64), nn.AdaptiveMaxPool2d(1), nn.Flatten())

def fit(net, X, y, groups, steps):
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(steps):
        i = torch.randint(0, len(X), (min(64, len(X)),))
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

big = nn.Sequential(backbone(), nn.Linear(64, 7))
fit(big, X_known, y_known, [{"params": big.parameters(), "lr": 3e-3}], 900)
pretrained = big[0]
print(f"on the old parts: {accuracy(big, *album(KNOWN, 100)):.1%}")
```
```text
on the old parts: 99.6%
```

### Passo 3: da zero, con dieci foto

Il termine di paragone. Dato che con dieci foto si può essere fortunati, `average` ripete tutto cinque volte con foto diverse e mostra anche il caso peggiore e il migliore.

```python
def few(each, seed):
    torch.manual_seed(seed)
    return album(NEW, each)

def from_scratch(X, y, steps=200):
    net = nn.Sequential(backbone(), nn.Linear(64, 3))
    return fit(net, X, y, [{"params": net.parameters(), "lr": 3e-3}], steps)

def average(method, each=10, runs=5):
    """Five draws of the few photos: one alone could be lucky"""
    marks = [accuracy(method(*few(each, seed)), X_test, y_test) for seed in range(runs)]
    return f"{sum(marks) / runs:.1%} (from {min(marks):.0%} to {max(marks):.0%})"

print("from scratch:", average(from_scratch))
```
```text
from scratch: 75.0% (from 72% to 76%)
```

### Passo 4: feature congelate

Il backbone passa sulle foto una volta sola. Da lì in poi si lavora su una tabella di 30 righe e 64 colonne.

```python
def frozen_features(X, y, steps=300):
    """The backbone only translates photos into numbers; we train one linear layer"""
    with torch.no_grad():
        vectors = pretrained(X)                                  # once, not at every step
    head = nn.Linear(64, 3)
    fit(head, vectors, y, [{"params": head.parameters(), "lr": 1e-2}], steps)
    return nn.Sequential(pretrained, head).eval()

X_few, y_few = few(10, 0)
print("shape of the vectors:", tuple(pretrained(X_few).shape))
print("frozen features:", average(frozen_features))
```
```text
shape of the vectors: (30, 64)
frozen features: 96.2% (from 95% to 97%)
```

Dal 75% al 96%, addestrando 195 numeri: 64 pesi per ognuna delle tre risposte, più tre bias. Guarda anche l'intervallo tra parentesi: è stretto, quindi il risultato dipende poco da quali foto ti sono capitate.

### Passo 5: fine-tuning, a due velocità

Partiamo dalla head già addestrata e liberiamo anche il backbone. Prima piano, poi, per vedere che cosa succede, cento volte più in fretta.

```python
def fine_tuned(X, y, slow=3e-4, steps=200):
    """Start from the frozen version, then let the backbone move too, but slowly"""
    head = copy.deepcopy(frozen_features(X, y)[1])
    net = nn.Sequential(copy.deepcopy(pretrained), head)
    return fit(net.train(), X, y, [{"params": net[0].parameters(), "lr": slow},
                                   {"params": head.parameters(), "lr": 3e-3}], steps)

print("fine-tuned, backbone at 0.0003:", average(fine_tuned))
print("fine-tuned, backbone at 0.03:  ", average(lambda X, y: fine_tuned(X, y, slow=3e-2)))
```
```text
fine-tuned, backbone at 0.0003: 98.1% (from 98% to 98%)
fine-tuned, backbone at 0.03:   94.1% (from 91% to 97%)
```

Piano guadagna altri due punti. In fretta ne perde due rispetto alle feature congelate: abbiamo pagato di più per avere meno. È l'errore più comune di chi comincia, perché usare un solo learning rate per tutto sembra naturale.

### Passo 6: quante foto servono?

La stessa gara con 3, 10, 30 e 100 foto per pezzo. È un grafico che vale la pena di fare anche nei progetti veri, prima di chiedere a qualcuno di raccogliere altre foto.

```python
print("photos per part    from scratch   frozen features   fine-tuned")
for each in (3, 10, 30, 100):
    methods = (from_scratch, frozen_features, fine_tuned)
    marks = [average(m, each, runs=2).split()[0] for m in methods]
    print(f"{each:>15} {marks[0]:>15} {marks[1]:>17} {marks[2]:>12}")
```
```text
photos per part    from scratch   frozen features   fine-tuned
              3           56.7%             94.5%        95.9%
             10           74.0%             96.6%        98.1%
             30           94.9%             97.4%        99.0%
            100           97.8%             98.0%        99.2%
```

![Risposte giuste sui pezzi nuovi, in base a quante foto hai](figures/curve.it.svg)

*Il vantaggio è enorme con poche foto, e sparisce quando ce ne sono tante.*

Con **tre** foto per pezzo la rete pre-addestrata fa meglio di quella da zero con trenta. Con cento foto le due strade arrivano quasi allo stesso punto. Il transfer learning non rende la rete più intelligente: le risparmia le foto che servirebbero per imparare le basi.

### Passo 7: congelato, ma non troppo

Mettiamo `requires_grad = False` su tutto e facciamo passare qualche foto scura, senza nessun optimizer.

```python
net = copy.deepcopy(big)
for p in net.parameters():
    p.requires_grad = False                                      # "frozen"...
before = accuracy(net.eval(), X_known, y_known)
net.train()                                                      # ...but still in training mode
with torch.no_grad():
    for _ in range(100):
        net(X_test[torch.randint(0, 900, (64,))] * 0.1)          # dark photos go by
print(f"same weights: {before:.1%} before, {accuracy(net.eval(), X_known, y_known):.1%} after")
```
```text
same weights: 100.0% before, 96.9% after
```

I pesi sono identici, ma il modello è peggiorato di tre punti. La batch norm era in modalità training e ha aggiornato le sue medie con le foto scure. Per congelare davvero servono tutte e due le cose: `requires_grad = False` **ed** `eval()`.

### Passo 8: la scorciatoia

Due pezzi, sessanta foto. Tutte le X sono state fatte con più luce. Proviamo il modello su un test raccolto allo stesso modo e su uno in cui la luce è casuale.

```python
def shortcut_album(each, linked):
    """Photos of two parts; if `linked`, all the crosses were taken in stronger light"""
    x, y = [], []
    for k, name in enumerate(("plus", "cross")):
        for _ in range(each):
            strong = k == 1 if linked else torch.rand(()) < 0.5
            x.append(part(name, light=1.0) + (0.5 if strong else 0.0))
            y.append(k)
    return torch.stack(x), torch.tensor(y)

torch.manual_seed(0)
model = frozen_features(*shortcut_album(30, linked=True))
print(f"test taken like the training: {accuracy(model, *shortcut_album(200, linked=True)):.1%}")
print(f"light no longer linked to it: {accuracy(model, *shortcut_album(200, linked=False)):.1%}")
```
```text
test taken like the training: 100.0%
light no longer linked to it: 63.5%
```

100% e 63,5%. Lo stesso modello. Nessuna metrica calcolata sul primo test avrebbe potuto avvisarti: serviva un test in cui le due cose, forma e luce, fossero **separate**.

Per eseguirlo: `python learn.py run 20`.

## In produzione

### In pratica, con timm

```python
import timm, torch
from sklearn.linear_model import LogisticRegression

backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).eval()
config = timm.data.resolve_model_data_config(backbone)
prepare = timm.data.create_transform(**config, is_training=False)

with torch.inference_mode():
    vectors = torch.cat([backbone(prepare(photo)[None]) for photo in photos]).numpy()
head = LogisticRegression(C=1.0, max_iter=1000).fit(vectors, labels)
```

`num_classes=0` toglie la head e restituisce il vettore. `create_transform` applica il preprocessing con cui il modello è stato addestrato: usarne un altro è un modo silenzioso di perdere molti punti.

Per il livello 3, due gruppi nell'optimizer bastano:

```python
head_parameters = list(model.get_classifier().parameters())
known = {id(p) for p in head_parameters}
optimizer = torch.optim.AdamW([
    {"params": [p for p in model.parameters() if id(p) not in known], "lr": 1e-5},
    {"params": head_parameters, "lr": 1e-3},
], weight_decay=0.05)
```

### Quale pre-training

| Tipo | Esempio | Quando sceglierlo |
|---|---|---|
| **Supervisionato** | ResNet o ConvNeXt su ImageNet | Un punto di partenza solido e leggero |
| **Self-supervised** | DINOv2, DINOv3 | Feature congelate molto forti, anche per trovare e contornare oggetti |
| **Immagini e testo** | CLIP, SigLIP | Vuoi cercare con le parole, o hai pochissimi esempi |
| **Dello stesso settore** | Modelli per immagini mediche o dal satellite | Le tue immagini non sembrano fotografie |

Gli ultimi due tipi li costruirai nel modulo 5.

Controlla sempre la **licenza dei pesi**, che può essere diversa da quella del codice: alcuni modelli non si possono usare in prodotti commerciali.

### Un piano di lavoro

1. **Un pomeriggio.** Prendi due o tre backbone diversi, estrai i vettori e addestra un classificatore lineare su ognuno. Tieni il migliore: è il tuo punto di partenza.
2. **Il giorno dopo.** Guarda le foto sbagliate. Se sono sbagliate le etichette o manca una condizione, sistema i dati. Rende quasi sempre più del passo successivo.
3. **Solo dopo, il fine-tuning.** Prima gli ultimi stadi, poi tutta la rete, con data augmentation e fermandoti quando la validazione smette di migliorare.
4. **Alla fine, il conto.** Un backbone più grande può valere un punto in più e costare quattro volte tanto in produzione, a ogni foto. Decidi con i due numeri davanti.

C'è anche un vantaggio pratico nelle feature congelate: se hai cinque problemi sulle stesse foto, il backbone gira **una volta sola** e le cinque head costano quasi niente.

### Come non farsi ingannare

- **Dividi per oggetto, non per foto.** Se di ogni pezzo hai cinque scatti, devono stare tutti dalla stessa parte. Altrimenti il modello riconosce quel pezzo, non quel tipo di pezzo.
- **Guarda dove guarda.** Copri a turno una zona della foto con un quadrato grigio e osserva quando la risposta cambia. Se cambia coprendo lo sfondo, hai una scorciatoia.
- **Misura su più divisioni.** Con 20 foto di test, una sola vale 5 punti.
- **Prepara foto scomode**: le X al buio e le croci alla luce, il difetto fotografato di giorno, l'animale su un altro sfondo.

## Errori tipici

- **Preprocessing diverso.** Colori in un altro ordine o normalizzazione sbagliata, e le feature perdono significato. Il modello non dà errore, risponde male.
- **Learning rate unico e alto.** In poche decine di passi cancella quello che il pre-training aveva costruito.
- **Dimenticare la batch norm.** Un backbone "congelato" in modalità training continua a cambiare.
- **Risoluzione troppo bassa.** Un graffio largo 3 pixel in una foto 4000 × 3000 sparisce quando la riduci a 224. Meglio ritagliare la zona giusta che cambiare modello.
- **Fidarsi dei dataset famosi.** Se il tuo test è fatto di immagini pubbliche, il modello potrebbe averle già viste nel pre-training.
- **Saltare il livello 1.** Senza quel numero non sai se settimane di fine-tuning sono servite.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Transfer learning | Riusare quello che una rete ha imparato su altri dati |
| Pre-training | Il primo addestramento, grande e generale |
| Fine-tuning | Continuare l'addestramento sui propri dati, toccando il backbone |
| Backbone | La parte che trasforma la foto in un vettore |
| Head | L'ultimo pezzo, che dal vettore sceglie la risposta |
| Feature | I numeri che descrivono la foto |
| Congelare | Impedire che una parte della rete cambi, batch norm compresa |
| Linear probe | Un classificatore lineare sopra feature congelate |
| Shortcut learning | Imparare qualcosa di facile che va insieme alla risposta, invece della risposta |

## Esercizio: Una velocità diversa per ogni parte della rete

I primi layer sanno già riconoscere i bordi e devono cambiare pochissimo. La head non sa ancora niente e deve correre. Prepara l'optimizer di conseguenza, e congela il backbone sul serio.

- **`parameter_groups`** dà a ogni stadio il suo learning rate, via via più basso andando verso l'ingresso. *Suggerimento: l'ultimo ha `lr`, il penultimo `lr * decay`, quello prima `lr * decay**2`. Bias e normalizzazioni, che hanno una sola dimensione, vanno senza weight decay.*
- **`Frozen`** avvolge un backbone in modo che niente possa cambiarlo. *Suggerimento: chi usa il modello chiamerà `.train()` su tutto; il tuo compito è rimettere il backbone in `eval()` ogni volta.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Quanti numeri?** Un backbone restituisce 384 valori e hai 12 classi. Quanti parametri ha la head? *Suggerimento: pesi più bias.*
2. **Solo l'ultimo stadio.** Scrivi la versione di livello 2: congela i primi due `step` e addestra il terzo e la head. Dove si mette tra le altre? *Suggerimento: `net[0][4]` è l'ultimo `step`; ricorda la batch norm degli altri.*
3. **Un pre-training sbagliato.** Rifai il pre-training con una sola forma e tante luci diverse (indovinare se è chiara o scura). Quanto aiuta sui pezzi nuovi? *Suggerimento: usa `light` per creare le etichette.*
4. **Rompere la scorciatoia.** Nel passo 8 aggiungi alle foto di training una luce casuale. Quanto recuperi sul secondo test? *Suggerimento: è la data augmentation della lezione precedente.*

**Hai finito quando** hai fotografato con il telefono tre categorie a tua scelta, 30 foto ciascuna, hai confrontato feature congelate e fine-tuning su cinque divisioni, e hai provato a ingannare il modello cambiando sfondo.

## Mettiti alla prova

**1. Perché una rete addestrata su altre immagini aiuta a riconoscere i tuoi pezzi?**

- **A.** Perché bordi, linee e forme servono anche per gli oggetti nuovi
- **B.** Perché aveva già visto i tuoi pezzi
- **C.** Perché ha meno pesi

<details>
<summary>Risposta</summary>

**A.** I primi layer imparano cose generali. Quello che cambia da un problema all'altro è soprattutto l'ultimo pezzo.

</details>

**2. Hai 20 foto per classe, simili a quelle del pre-training. Da dove parti?**

- **A.** Riaddestri tutta la rete con un learning rate alto
- **B.** Feature congelate e un classificatore lineare
- **C.** Una rete nuova, da zero

<details>
<summary>Risposta</summary>

**B.** È veloce, regge con pochi dati e ti dà un numero da battere prima di provare altro.

</details>

**3. Nel fine-tuning, perché il backbone ha un learning rate più basso della head?**

- **A.** Perché ha più layer
- **B.** Per risparmiare memoria
- **C.** Perché contiene già pesi buoni, e passi grandi li rovinerebbero

<details>
<summary>Risposta</summary>

**C.** La head parte da numeri a caso e deve muoversi tanto. Il backbone va solo ritoccato.

</details>

**4. Hai messo `requires_grad = False` su tutto il backbone, ma il suo risultato cambia lo stesso. Perché?**

- **A.** L'optimizer ignora quella impostazione
- **B.** La batch norm continua ad aggiornare le sue medie finché è in modalità training
- **C.** I pesi si consumano con l'uso

<details>
<summary>Risposta</summary>

**B.** Le medie accumulate non sono parametri e non hanno gradienti. Per fermarle serve `eval()`.

</details>

**5. Accuracy del 100% sul test, 63% in fabbrica. Le foto dei pezzi difettosi erano state fatte tutte di sera. Che cosa è successo?**

- **A.** Il modello ha imparato a riconoscere la luce, non il difetto
- **B.** Il test era troppo grande
- **C.** Il pre-training era vecchio

<details>
<summary>Risposta</summary>

**A.** Se qualcosa di facile va sempre insieme alla risposta, il modello usa quello. E un test raccolto nello stesso modo non se ne accorge.

</details>

## Per approfondire

- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)
- [CS231n: Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)

---

[← 19. Data augmentation: insegnare che cosa non conta](../19-image-augmentation/README.it.md) &nbsp;·&nbsp; [21. Dividere i dati ed evitare il leakage →](../21-data-splits-leakage/README.it.md)
