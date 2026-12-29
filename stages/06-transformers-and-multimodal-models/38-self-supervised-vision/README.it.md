[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Imparare dalle foto senza etichette

Le foto abbondano, le etichette no. Addestri una rete senza dirle mai che cosa sta guardando, e con 5 etichette per classe arrivi al 94%. Poi vedi le idee dietro DINO e MAE.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/38-self-supervised-vision/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/self-supervised-vision)

## A cosa serve

Una fabbrica ha una telecamera che scatta una foto al secondo da due anni: 60 milioni di immagini. Quelle etichettate sono 300. Il classificatore vede le 300 e ignora tutto il resto.

È uno spreco. Un bambino non ha bisogno che qualcuno gli dica "sedia" diecimila volte. Prima guarda il mondo per mesi, capisce che gli oggetti restano gli stessi anche se cambi punto di vista, e quando arriva la parola bastano un paio di esempi.

Il **self-supervised learning** fa la stessa cosa. Inventa un esercizio la cui soluzione è già nei dati, e per risolverlo la rete è costretta a capire le immagini. Le etichette arrivano dopo, e ne servono poche.

Non è una curiosità da laboratorio: modelli come **DINO** nascono così, e i loro vettori spesso funzionano meglio di quelli addestrati con le etichette, soprattutto su foto lontane da quelle del web.

In questa lezione addestri una rete su cifre scritte a mano senza mai dirle quali sono. Poi le dai **una sola etichetta** per cifra: ne riconosce il 76%, contro il 65% di chi parte dai pixel.

## Come funziona

### Prima idea: riconoscere la gemella

Prendi una foto e modificala due volte a caso: girala un po', spostala, aggiungi disturbo. Ottieni due **viste**. Tu sai che vengono dalla stessa foto, e non hai dovuto chiederlo a nessuno.

![Girata, spostata, sporcata: è sempre la stessa cifra](figures/views.it.svg)

*Nessuna di queste viste è identica all'originale, ma una persona riconosce la cifra.*

L'esercizio per la rete è: tra tutte queste foto, trova la gemella. Per riuscirci deve dare vettori vicini alle due viste, e lontani alle altre foto.

![Il compito: avvicinare le gemelle, allontanare le altre](figures/pull.it.svg)

*È lo stesso apprendimento contrastivo di CLIP. Lì la coppia era foto e frase, qui sono due viste.*

Il metodo più noto si chiama **SimCLR**. La loss è una cross-entropy: "tra le 511 candidate, qual è la mia gemella?".

Che cosa impara? Tutto quello che resta uguale tra le due viste (la forma della cifra) e niente di quello che cambia (posizione, inclinazione, disturbo). Quindi **sei tu a decidere che cosa conta**, scegliendo le trasformazioni. È il punto più importante della lezione.

### Il collapse

C'è una scorciatoia pericolosa. Se la rete desse a tutte le foto lo **stesso vettore**, le gemelle sarebbero vicinissime. Esercizio risolto senza capire niente: si chiama **collapse**. Nel metodo contrastivo sono le altre foto a impedirlo, perché devono restare lontane.

### Seconda idea: student e teacher

Le altre foto però costano, perché ne servono tante insieme. E se due sono molto simili, allontanarle è sbagliato. **DINO** ne fa a meno, con due copie della stessa rete.

![Lo student impara, il teacher lo segue lentamente](figures/teacher.it.svg)

*Solo lo student viene addestrato.*

Lo **student** guarda una vista, il **teacher** un'altra, e lo student deve dare la stessa risposta. Il teacher non si addestra: a ogni passo i suoi pesi si spostano di pochissimo verso quelli dello student.

$$\text{teacher} \leftarrow 0{,}996 \times \text{teacher} + 0{,}004 \times \text{student}$$

È una media lenta, quindi più stabile. Per evitare il collapse si aggiungono piccoli accorgimenti alle risposte del teacher, che impediscono a una sola risposta di prevalere sulle altre.

Spesso allo student si dà un ritaglio piccolo e al teacher quasi tutta la foto. Lo student deve indovinare il tutto da una parte: vede un orecchio e deve rispondere come chi vede il cane.

### Terza idea: riempire i buchi

**MAE** (*masked autoencoder*) copre il 75% delle patch e chiede alla rete di ricostruirle. È quello che fanno i modelli di linguaggio, quando indovinano le parole nascoste.

Perché coprirne così tante? Se ne nascondi poche basta copiare dai pixel vicini. Con tre quarti coperti bisogna capire che cosa c'è nella foto.

### Come si dà un voto

La loss non dice se le feature servono a qualcosa. Si congela l'encoder e si usa uno di questi esami:

- **linear probe**: un classificatore lineare addestrato con le etichette;
- **k-NN**: si guarda se le foto più vicine appartengono alla stessa classe.

## Scriviamo il codice

### Passo 1: due viste

`view` ruota, ridimensiona, sposta e sporca ogni foto in modo diverso. Le etichette `y` esistono, ma le useremo solo per l'esame finale.

```python
import copy
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)
rng = np.random.default_rng(0)

digits = load_digits()
X = torch.tensor(digits.images / 16).float()[:, None]
y = digits.target                                                # only for the final exam

def view(x):
    """The same photos, turned, resized, moved and dirtied a little: the digit is still that one"""
    n = len(x)
    angle, scale = (torch.rand(n) - 0.5) * 0.7, 1 + (torch.rand(n) - 0.5) * 0.4
    dx, dy = ((torch.rand(2, n) - 0.5) * 0.5)
    rows = [torch.stack([scale * angle.cos(), -scale * angle.sin(), dx], 1),
            torch.stack([scale * angle.sin(), scale * angle.cos(), dy], 1)]
    grid = F.affine_grid(torch.stack(rows, 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False) + 0.1 * torch.randn_like(x)

two = view(X[:1]), view(X[:1])
print("two views of the same photo:", tuple(two[0].shape),
      f"| average difference {(two[0] - two[1]).abs().mean():.2f}")
```
```text
two views of the same photo: (1, 1, 8, 8) | average difference 0.16
```

### Passo 2: la loss

Mettiamo le due serie di viste in un unico elenco e confrontiamo ogni vettore con tutti gli altri. Se la foto 0 è alla riga 0, la sua gemella è alla riga $n$.

```python
def contrast(a, b, heat=5.0):
    """Each view must recognise its twin among all the others"""
    z = F.normalize(torch.cat([a, b]), dim=1)                    # 2n vectors of length 1
    table = z @ z.T * heat
    table.fill_diagonal_(-1e9)                                # comparing with yourself is cheating
    n = len(a)
    twin = torch.cat([torch.arange(n) + n, torch.arange(n)])     # where my other view is
    return F.cross_entropy(table, twin)

v = torch.eye(4)                                                 # 4 photos, 4 different vectors
print(f"twins equal, others different: loss {contrast(v, v):.2f}")
print(f"everything equal:              loss {contrast(v * 0 + 1, v * 0 + 1):.2f}")
print(f"twins mixed up:                loss {contrast(v, v.roll(1, 0)):.2f}")
```
```text
twins equal, others different: loss 0.04
everything equal:              loss 1.95
twins mixed up:                loss 5.04
```

Guarda la riga di mezzo. Quando tutti i vettori sono uguali la loss è 1,95, molto più alta di 0,04: il collapse non conviene.

### Passo 3: il training

L'encoder è una piccola CNN. La **head** serve soltanto durante il training e poi si butta: è un'esperienza ripetuta in molti lavori che i vettori **prima** della head funzionano meglio, perché la head ha già scartato informazioni che a te potrebbero servire.

```python
def layer(a, b): return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]

encoder = nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 64),
                        nn.AdaptiveAvgPool2d(2), nn.Flatten())   # 256 numbers per photo
untrained = copy.deepcopy(encoder)
head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))

opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-3)
for epoch in range(31):
    total = 0
    for i in torch.randperm(1792).split(256):
        loss = contrast(head(encoder(view(X[i]))), head(encoder(view(X[i]))))
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() / 7
    if epoch % 10 == 0: print(f"epoch {epoch:>2}: loss {total:.2f}")
```
```text
epoch  0: loss 5.30
epoch 10: loss 3.52
epoch 20: loss 3.33
epoch 30: loss 3.23
```

In nessun punto di questo codice compare `y`.

### Passo 4: l'esame

Un classificatore lineare con 1, 5 o 20 etichette per cifra. Lo mettiamo sopra tre descrizioni diverse della stessa foto. La rete **non addestrata** serve da controllo: ci dice quanto merito va all'architettura e quanto al training.

```python
@torch.no_grad()
def describe(net):
    f = net.eval()(X).numpy()
    return (f - f.mean(0)) / (f.std(0) + 1e-6)

def exam(f, labels, tries=20):
    """A linear classifier that sees only a few labels per digit"""
    got = []
    for _ in range(tries):
        a = [rng.choice(np.where(y == d)[0], labels, replace=False) for d in range(10)]
        a = np.concatenate(a)
        b = np.setdiff1d(np.arange(len(y)), a)
        model = LogisticRegression(max_iter=2000, C=0.1).fit(f[a], y[a])
        got.append(model.score(f[b], y[b]))
    return np.mean(got)

ways = {"pixels as they are": X.flatten(1).numpy(), "untrained network": describe(untrained),
        "self-supervised": describe(encoder)}
result = {name: [exam(f, n) for n in (1, 5, 20)] for name, f in ways.items()}
print(f"{'labels per digit':<20}{1:>7}{5:>7}{20:>7}")
for name, row in result.items(): print(f"{name:<20}" + "".join(f"{v:>7.1%}" for v in row))
```
```text
labels per digit          1      5     20
pixels as they are    65.0%  83.1%  90.5%
untrained network     59.6%  84.7%  93.6%
self-supervised       75.9%  93.7%  97.7%
```

![Le stesse poche etichette, tre modi di descrivere la foto](figures/exam.it.svg)

*Meno etichette hai, più conta aver guardato prima le foto.*

Con 5 etichette per cifra, 50 in tutto, si arriva al 94%. Ai pixel non ne bastano 200.

### Passo 5: trovare foto simili

Modifichiamo ogni foto e chiediamo quale originale le assomiglia di più.

```python
torch.manual_seed(5)
turned = view(X)                                              # the same digits, photographed badly

@torch.no_grad()
def nearest(net):
    """For each badly taken photo, the most similar among the original ones (not itself)"""
    a = F.normalize(net(turned).flatten(1), dim=1)
    b = F.normalize(net(X).flatten(1), dim=1)
    return (a @ b.T).fill_diagonal_(-1).argmax(1).numpy()

for name, net in (("pixels as they are", nn.Identity()), ("untrained network", untrained),
                  ("self-supervised", encoder)):
    print(f"{name:<20} the most similar is the same digit: {(y[nearest(net)] == y).mean():.1%}")
```
```text
pixels as they are   the most similar is the same digit: 63.4%
untrained network    the most similar is the same digit: 60.1%
self-supervised      the most similar is the same digit: 91.2%
```

![I pixel confrontano le posizioni, la rete le forme](figures/neighbours.it.svg)

*Cinque casi in cui i pixel sbagliano e la rete no.*

Dal 63% al 91%, senza un'etichetta. Con questo si costruiscono ricerca per immagini, pulizia dei duplicati e raggruppamenti automatici.

### Passo 6: completare le foto

Ora la terza idea. La rete riceve la foto bucata e la mappa dei buchi, e deve indovinare i pixel mancanti. La loss guarda **solo le parti nascoste**.

```python
def hide(x, share=0.75, p=2):
    """Cover a share of the 2 x 2 patches with zeros, as MAE does"""
    b, _, h, w = x.shape
    n = (h // p) * (w // p)
    order = torch.rand(b, n).argsort(1)
    seen = (order < round(n * (1 - share))).float().view(b, 1, h // p, w // p)
    seen = F.interpolate(seen, scale_factor=p)                   # from patches to pixels
    return x * seen, seen

torch.manual_seed(0)
painter = nn.Sequential(*layer(2, 64), *layer(64, 64), *layer(64, 64), *layer(64, 64),
                        nn.Conv2d(64, 1, 1))
opt = torch.optim.AdamW(painter.parameters(), lr=3e-3)
for epoch in range(30):
    for i in torch.randperm(1500).split(128):
        part, seen = hide(X[i])
        miss = (painter(torch.cat([part, seen], 1)) - X[i]) ** 2 * (1 - seen)
        opt.zero_grad(); (miss.sum() / (1 - seen).sum()).backward(); opt.step()

part, seen = hide(X[1500:])
with torch.no_grad(): full = painter.eval()(torch.cat([part, seen], 1))
error = lambda guess: (((guess - X[1500:]) ** 2 * (1 - seen)).sum() / (1 - seen).sum()).item()
print(f"error on the hidden pixels: always grey {error(X[:1500].mean()):.3f},",
      f"average digit {error(X[:1500].mean(0)):.3f}, network {error(full):.3f}")
```
```text
error on the hidden pixels: always grey 0.145, average digit 0.073, network 0.057
```

![Tre quarti nascosti, e la rete li completa](figures/mae.it.svg)

*Nella prima colonna immagina qualcosa che somiglia a un 7, ma era un 3. Con così pochi pixel, sbaglieresti anche tu.*

Fa meglio della cifra media, quindi ha capito qualcosa della forma. Il disegno non è il fine: anche qui, a lavoro finito, si tiene la parte che legge la foto e si butta quella che disegna.

Per eseguirlo: `python learn.py run 38`.

## In produzione

### Usa quello che c'è già

Addestrare da zero un modello così richiede milioni di foto e molte GPU. Qualcuno l'ha già fatto per te.

| Modello | Metodo | Buono per |
|---|---|---|
| **DINOv2** | Student e teacher | Punto di partenza generale, licenza Apache 2.0 |
| **DINOv3** | Student e teacher, su più dati | Vettori molto precisi per ogni patch. Ha una licenza propria, da leggere |
| **MAE** | Ricostruzione | Base per un fine-tuning completo |
| **CLIP, SigLIP** | Foto e testo | Quando serve anche il linguaggio |

```python
import torch
from transformers import AutoImageProcessor, AutoModel

name = "facebook/dinov2-small"
prepare, net = AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval()
with torch.inference_mode():
    out = net(**prepare(images=photos, return_tensors="pt")).last_hidden_state
whole, pieces = out[:, 0], out[:, 1:]        # one vector per photo, one per patch
```

### I vettori delle patch

È la parte più utile di DINO, e quella meno sfruttata. Ogni patch ha il suo vettore, e patch che mostrano **la stessa cosa** hanno vettori vicini, anche in foto diverse. Con questo, senza training, puoi:

- **trovare difetti**: salva i vettori di qualche decina di pezzi buoni. Una patch lontana da tutti quelli salvati è sospetta. È l'idea di metodi come PatchCore, molto usati nel controllo qualità, dove le foto dei difetti sono pochissime;
- **segmentare con un esempio**: segni un oggetto in una foto e cerchi le patch simili nelle altre;
- **trovare punti corrispondenti** tra due foto dello stesso oggetto.

### Un caso, dall'inizio alla fine

Un'azienda produce tappi e vuole scartare quelli rovinati. Ha migliaia di foto di tappi buoni e solo 12 di tappi difettosi. Con 12 esempi un classificatore non si addestra. Con i vettori di DINO si può partire subito:

1. **Raccogli 100 foto di tappi buoni**, scattate in giorni e turni diversi, e calcola i vettori delle loro patch. Questo archivio descrive "come è fatto un tappo normale".
2. **Per ogni nuovo tappo** calcola i vettori e, per ogni patch, la distanza dalla più vicina dell'archivio.
3. **Il voto del tappo** è la distanza più grande tra le sue patch. Un graffio produce una zona che non somiglia a niente di già visto.
4. **Scegli la soglia** su altre 200 foto buone, decidendo quanti scarti inutili puoi accettare, e verifica che i 12 difettosi la superino.
5. **Mostra dove**: le distanze, rimesse sulla griglia, formano una mappa che indica il punto sospetto. Chi lavora sulla linea si fida molto di più di una macchia rossa sul difetto che di un numero.

Nessun training e nessuna maschera disegnata a mano. Il limite è che trova **qualunque** novità, anche un'ombra diversa: la luce va tenuta costante, e l'archivio aggiornato quando cambia qualcosa di normale.

### Quando continuare il training

Se le tue immagini non assomigliano a niente di quello che si trova sul web (radiografie, infrarosso, microscopio), i vettori pronti possono non bastare. Allora si **riparte dai pesi esistenti** e si continua il training self-supervised sulle proprie foto non etichettate. Prima però fai il linear probe con i pesi così come sono: spesso basta quello, e hai risparmiato settimane.

### Scegliere le trasformazioni

Fatti una domanda sola: *se cambio questo, la risposta che cerco cambia?*

| Problema | Da non modificare |
|---|---|
| Maturazione della frutta | Colore |
| Lettere e cifre | Specchio, rotazioni ampie |
| Graffi molto piccoli | Sfocatura, ritagli troppo ridotti |
| Foto dal satellite | Quasi niente: si può anche ruotare di 180 gradi |

## Errori tipici

- **Trasformazioni che cancellano la risposta.** È l'errore numero uno. La rete impara a ignorare proprio ciò che ti serve, e nessuna loss te lo dirà.
- **Fidarsi della loss.** Può scendere mentre le feature peggiorano. Ogni tanto, durante il training, fai un linear probe.
- **Archivi pieni di duplicati.** Due fotogrammi quasi uguali vengono trattati come foto diverse e allontanati. Togli i doppioni prima.
- **Collapse non visto.** Controlla quanto variano i vettori tra una foto e l'altra. Se la variazione va verso zero, è successo.
- **Foto di test nel training.** Anche senza etichette, se la rete ha già visto le foto del test il risultato è un po' gonfiato. Qui l'abbiamo fatto per semplicità. In un progetto vero tienile fuori.
- **Confronti senza controllo.** Senza la riga "rete non addestrata" avresti dato al training anche il merito dell'architettura.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Self-supervised learning | Imparare da un esercizio la cui soluzione è già nei dati |
| Vista | Una versione modificata della stessa foto |
| SimCLR | Il metodo che riconosce la gemella tra tante foto |
| Collapse | Quando la rete dà la stessa risposta a tutto |
| Student e teacher | Due copie della rete: una impara, l'altra la segue lentamente |
| DINO | Una famiglia di modelli addestrati con student e teacher |
| MAE | Un modello che impara ricostruendo le parti nascoste |
| Linear probe | Un classificatore lineare usato come esame per le feature |
| Head | La parte finale, usata nel training e poi buttata |

## Esercizio: I pezzi di MAE e DINO

Costruisci tre componenti dei modelli che imparano senza etichette: la maschera che nasconde le patch, il teacher che segue lo student, l'esame che giudica le feature.

- **`random_mask`** tiene a caso una parte delle patch di ogni foto e ricorda come rimettere tutto in ordine. *Suggerimento: dai a ogni patch un numero casuale e ordina con `argsort`: le prime `keep` restano visibili. L'`argsort` di quell'ordine è il percorso di ritorno.*
- **`rebuild`** ricostruisce la fila completa, con lo stesso vettore "qui manca qualcosa" in ogni buco. *Suggerimento: metti prima le patch visibili e poi i vettori dei buchi, e riordina con `gather`.*
- **`ema_update`** sposta di poco i pesi del teacher verso quelli dello student. *Suggerimento: lavora sul posto con `mul_` e `add_`. Le statistiche della batch normalization (`buffers`) si copiano.*
- **`knn_accuracy`** classifica ogni foto con un voto tra le `k` più simili. Nessun training. *Suggerimento: normalizza i vettori, usa `topk`, poi conta i voti con `F.one_hot(...).sum(1)`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 38
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Il teacher ha un peso che vale 10, lo student lo stesso peso a 20. Quanto vale il peso del teacher dopo un passo con 0,9 e 0,1? E dopo due, se lo student resta a 20? *Suggerimento: applica la formula due volte.*
2. **Una trasformazione sbagliata.** Aggiungi a `view` la rotazione di 180 gradi metà delle volte. Quali cifre inizia a confondere? *Suggerimento: `x.flip(2, 3)`, e pensa a 6 e 9.*
3. **Il dettaglio della head.** Rifai l'esame usando `head(encoder(X))` al posto di `encoder(X)`. Meglio o peggio? *Suggerimento: crea `nn.Sequential(encoder, head)` e passalo a `describe`.*
4. **Quanto nascondere.** Nel passo 6 prova a coprire il 25% e il 90%. In quale caso l'errore si avvicina di più a quello della cifra media? *Suggerimento: cambia `share`.*

**Hai finito quando** hai preso un dataset specialistico, hai confrontato i vettori di CLIP, di DINO e di un modello addestrato con etichette usando 1, 5 e 20 esempi per classe, e hai un grafico con la variabilità tra le prove e una raccomandazione scritta.

## Mettiti alla prova

**1. Nel training self-supervised da dove arriva la risposta giusta?**

- **A.** Da un gruppo di annotatori
- **B.** Dai dati stessi: per esempio, quale vista è la gemella di questa
- **C.** Da un modello più grande

<details>
<summary>Risposta</summary>

**B.** Siamo noi a creare le due viste, quindi sappiamo già che vengono dalla stessa foto.

</details>

**2. Devi distinguere pomodori acerbi e maturi. Quale trasformazione è pericolosa?**

- **A.** Specchiare la foto
- **B.** Spostare il ritaglio
- **C.** Cambiare molto i colori

<details>
<summary>Risposta</summary>

**C.** La rete impara a ignorare tutto quello che cambia tra le due viste. Qui ignorerebbe proprio il colore, cioè la risposta.

</details>

**3. La rete dà lo stesso vettore a tutte le foto. Come si chiama, e chi lo impedisce nel metodo contrastivo?**

- **A.** Collapse; lo impediscono le altre foto, che devono restare lontane
- **B.** Overfitting; lo impedisce il dropout
- **C.** Drift; lo impedisce il teacher

<details>
<summary>Risposta</summary>

**A.** Se tutto è uguale non si riconosce più la gemella tra le altre, e la loss sale.

</details>

**4. Come si valuta un encoder addestrato senza etichette?**

- **A.** Guardando se la loss è bassa
- **B.** Contando i suoi pesi
- **C.** Congelandolo e addestrando sopra un classificatore lineare con poche etichette

<details>
<summary>Risposta</summary>

**C.** Si chiama linear probe: se basta una linea retta per separare le classi, le feature sono buone.

</details>

**5. Hai 50.000 foto al microscopio senza etichette e 300 etichettate. Da dove parti?**

- **A.** Una rete da zero sulle 300
- **B.** DINO già addestrato e congelato, e solo se non basta continui il training sulle 50.000
- **C.** Etichettare tutte le 50.000

<details>
<summary>Risposta</summary>

**B.** Il primo passo costa un pomeriggio e spesso basta. Il secondo si fa quando il dominio è molto diverso dalle foto comuni.

</details>

## Per approfondire

- [A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709)
- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)
- [DINOv3](https://github.com/facebookresearch/dinov3)

---

[← 37. CLIP: riconoscere quello che sai descrivere](../37-clip-open-vocabulary/README.it.md) &nbsp;·&nbsp; [39. Modelli di diffusione: creare immagini dal rumore →](../39-diffusion/README.it.md)
