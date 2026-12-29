[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# CLIP: riconoscere quello che sai descrivere

Un classificatore conosce solo le classi del training. Costruisci un modello che confronta foto e frasi, riconosce una combinazione mai vista e sa anche dire "nessuna di queste".

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/37-clip-open-vocabulary/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/clip-open-vocabulary)

## A cosa serve

Hai addestrato un classificatore che riconosce 12 prodotti di un negozio. Funziona bene. Lunedì arriva il tredicesimo prodotto, e devi raccogliere foto, etichettarle e rifare il training. Martedì ne arrivano altri tre.

Una persona non lavora così. Se ti dico "prendi la scatola gialla con la croce", la trovi anche se non l'hai mai vista, perché sai che cosa vuol dire giallo e che cosa vuol dire croce.

**CLIP**, uscito nel 2021, porta questa capacità in una rete. Non impara un elenco di classi: impara ad **abbinare foto e frasi**. Una classe nuova è una frase nuova, e funziona subito. Si parla di riconoscimento *zero-shot*, cioè con zero esempi, e di modelli *open-vocabulary*, a vocabolario aperto.

La stessa idea serve a molto altro: cercare foto con le parole, ripulire dataset, trovare oggetti a partire da una descrizione. Ed è dentro i generatori di immagini e i modelli che rispondono a domande sulle foto, che vedrai tra poco.

In questa lezione costruisci un piccolo CLIP e lo sottoponi alla prova decisiva: riconoscere una croce gialla senza averne mai vista una.

## Come funziona

### Due lettori, uno spazio

CLIP è fatto di due reti. Una legge le foto, l'altra le frasi. Ognuna produce un vettore, e i due vettori hanno la **stessa lunghezza**, così si possono confrontare.

![Due lettori, uno spazio in comune](figures/encoders.it.svg)

*Se foto e frase dicono la stessa cosa, i due vettori puntano nella stessa direzione.*

Il confronto è il **coseno** della lezione sui vettori: 1 se la direzione è la stessa, 0 se non c'entrano niente. Se tutti i vettori hanno lunghezza 1, basta il prodotto scalare.

### Come si allena

Servono coppie foto-didascalia, e il web ne è pieno. Si prende un gruppo di coppie e si confronta ogni foto con ogni frase:

![Ogni foto con ogni didascalia: deve vincere la diagonale](figures/matrix.it.svg)

*Le similarità calcolate dal modello che costruirai. Il cerchio rosso e quello giallo si somigliano un po', com'è giusto.*

Sulla diagonale ci sono le coppie vere. Il training vuole valori alti lì e bassi ovunque. Leggi una riga: "tra queste quattro frasi, qual è quella giusta per questa foto?". È una classificazione, quindi si usa la cross-entropy. Poi si legge per colonne: "tra queste foto, qual è quella giusta per questa frase?". La loss finale è la media delle due.

Si chiama apprendimento **contrastivo**: si impara dal contrasto tra coppie giuste e sbagliate. Le sbagliate sono gratis, sono le didascalie delle altre foto. Per questo servono gruppi grandi: distinguere la frase giusta tra 4 è facile, tra 30.000 bisogna capire i dettagli.

### Da dove vengono le coppie

Il primo CLIP ha visto 400 milioni di coppie raccolte dal web: foto con il testo che le accompagnava. Nessuno le ha annotate. Sono didascalie scritte per altri motivi, spesso imprecise ("il mio weekend al lago"), eppure bastano, perché gli errori sono casuali mentre i legami veri si ripetono. La parola "lago" compare con foto di laghi migliaia di volte, con foto di trattori quasi mai.

Da qui vengono anche i suoi limiti. Conosce bene quello di cui sul web si parla molto: animali, città, cibo, oggetti di casa. Conosce male quello che nessuno fotografa e descrive in pubblico, come i difetti di un cuscinetto o le lastre di un ospedale. Prima di usarlo chiediti: **qualcuno, su internet, descriverebbe questa foto con queste parole?** Se la risposta è no, aspettati risultati deboli.

### La temperatura

I coseni stanno tra −1 e 1, e passando dalla softmax darebbero probabilità quasi uguali. Prima si moltiplicano per un numero:

$$\text{probabilità} = \text{softmax}(h \times \text{similarità})$$

![Le stesse similarità, confrontate con dolcezza o con severità](figures/heat.it.svg)

*Con h alto anche una piccola differenza diventa una scelta netta.*

$h$ è l'inverso della **temperatura**. Il modello la impara insieme al resto.

### Classificare con le parole

Quando il modello è pronto, un classificatore si costruisce così:

1. scrivi una frase per ogni classe: "una foto di un cane", "una foto di un gatto";
2. calcola i loro vettori, una volta sola;
3. per ogni foto calcola il vettore e scegli la frase più vicina.

## Scriviamo il codice

### Passo 1: la tabella dei confronti

Tre foto e tre testi con vettori inventati. `F.cross_entropy(table, arange(3))` dice: la risposta giusta per la riga 0 è la colonna 0, per la 1 la 1, e così via.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

unit = lambda v: F.normalize(v, dim=-1)                          # length 1: only direction counts

photos = unit(torch.tensor([[0.9, 0.1, 0.2], [0.1, 1.0, 0.0], [0.2, 0.1, 0.8]]))
texts = unit(torch.tensor([[1.0, 0.0, 0.1], [0.0, 0.9, 0.2], [0.1, 0.0, 1.0]]))
table = photos @ texts.T                                         # each photo with each caption
print(table.numpy().round(2))
for heat in (1, 10):
    chance = (table * heat).softmax(1)[0]
    print(f"photo 1, scores x {heat:<2}: caption probabilities", chance.numpy().round(2))
print(f"loss {F.cross_entropy(table * 10, torch.arange(3)):.3f}")
```
```text
[[0.99 0.15 0.31]
 [0.1  0.97 0.01]
 [0.34 0.33 0.98]]
photo 1, scores x 1 : caption probabilities [0.51 0.22 0.26]
photo 1, scores x 10: caption probabilities [1. 0. 0.]
loss 0.002
```

Le stesse similarità: moltiplicate per 1 la frase giusta prende il 51%, per 10 quasi il 100%.

### Passo 2: foto e didascalie

Quattro colori e tre forme, cioè dodici combinazioni. Una, la **croce gialla**, non comparirà mai nel training. Attenzione: il modello vedrà altre croci e altre cose gialle, mai le due insieme.

```python
COLOURS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0)}
SHAPES = ["square", "circle", "cross"]
WORDS = {w: i for i, w in enumerate(["a", *COLOURS, *SHAPES])}
SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")

def draw(colour, shape):
    r = torch.randint(5, 8, ()).item()
    cy, cx = torch.randint(r, SIZE - r, (2,)).tolist()
    dy, dx = (yy - cy).abs(), (xx - cx).abs()
    where = {"square": (dy < r) & (dx < r), "circle": dy ** 2 + dx ** 2 < r * r,
             "cross": ((dy < 2) & (dx < r)) | ((dx < 2) & (dy < r))}[shape]
    ink = torch.tensor(COLOURS[colour]).float()[:, None, None]
    return torch.randn(3, SIZE, SIZE) * 0.15 + where * ink

def read(*words): return torch.tensor([WORDS[w] for w in ("a", *words)])

pairs = [(c, s) for c in COLOURS for s in SHAPES]
NEW = ("yellow", "cross")                                        # never shown in training
seen = [p for p in pairs if p != NEW]
print(f"{len(pairs)} combinations, {len(seen)} in training. A caption is {read(*NEW).tolist()}")
```
```text
12 combinations, 11 in training. A caption is [0, 4, 7]
```

### Passo 3: il training

`eye` è una piccola CNN, `reader` trasforma tre parole in un vettore. A ogni passo diamo quattro foto diverse per ogni didascalia.

C'è un dettaglio importante. Se nel gruppo mettessimo due volte la stessa frase, la seconda conterebbe come risposta **sbagliata** per la foto della prima. Per questo ogni didascalia compare una volta sola e `owner` ricorda a quale appartiene ogni foto.

```python
def layer(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.ReLU())

eye = nn.Sequential(layer(3, 32), layer(32, 64), layer(64, 64), nn.Flatten(), nn.Linear(576, 32))
reader = nn.Sequential(nn.Embedding(len(WORDS), 32), nn.Flatten(), nn.Linear(96, 32))
log_heat = nn.Parameter(torch.tensor(2.0))                       # learned as well
opt = torch.optim.AdamW([*eye.parameters(), *reader.parameters(), log_heat], lr=2e-3)

captions = torch.stack([read(*p) for p in seen])
owner = torch.arange(len(seen)).repeat_interleave(4)             # 4 photos for each caption
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=1201)
for step in range(1201):
    x = torch.stack([draw(*seen[k]) for k in owner.tolist()])
    table = unit(eye(x)) @ unit(reader(captions)).T * log_heat.exp()
    photo_to_text = F.cross_entropy(table, owner)
    text_to_photo = -table.log_softmax(0)[torch.arange(len(x)), owner].mean()
    loss = (photo_to_text + text_to_photo) / 2
    opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    if step % 400 == 0: print(f"step {step}: loss {loss.item():.3f}, heat {log_heat.exp():.1f}")
```
```text
step 0: loss 3.387, heat 7.4
step 400: loss 1.331, heat 8.7
step 800: loss 0.778, heat 10.6
step 1200: loss 0.729, heat 11.2
```

La loss non può arrivare a zero: ogni frase ha quattro foto giuste, e la lettura per colonne può darne al massimo il 25% a ognuna. Il minimo qui è circa 0,69.

### Passo 4: la prova decisiva

```python
@torch.no_grad()
def look(*what, n=60): return unit(eye(torch.stack([draw(*what) for _ in range(n)])))

with torch.no_grad(): classes = unit(reader(torch.stack([read(*p) for p in pairs])))

def accuracy(p): return ((look(*p) @ classes.T).argmax(1) == pairs.index(p)).float().mean().item()

print(f"combinations seen in training: {sum(map(accuracy, seen)) / len(seen):.0%}")
print(f"'a {' '.join(NEW)}', never seen: {accuracy(NEW):.0%} (at random {1 / len(pairs):.0%})")
```
```text
combinations seen in training: 99%
'a yellow cross', never seen: 77% (at random 8%)
```

![Imparare colori e forme separati permette combinazioni nuove](figures/combos.it.svg)

*Per riconoscerla deve aver capito "giallo" e "croce" come due idee separate.*

Il 77%, contro l'8% di chi tira a caso, su qualcosa che non ha mai visto. Un classificatore normale farebbe zero per definizione, perché quella classe non esisterebbe.

### Passo 5: cercare con le parole

Con gli stessi vettori si ottiene un motore di ricerca. I vettori delle foto si calcolano una volta, poi ogni ricerca è un solo prodotto tra matrici.

```python
gallery = [pairs[k] for k in torch.randint(0, len(pairs), (200,)).tolist()]
with torch.no_grad(): album = unit(eye(torch.stack([draw(*p) for p in gallery])))

def search(*words, k=5):
    """The photos closest to a sentence"""
    with torch.no_grad(): score = album @ unit(reader(read(*words)[None]))[0]
    return [" ".join(gallery[i]) for i in score.topk(k).indices.tolist()]

print("search 'a blue circle':", search("blue", "circle"))
```
```text
search 'a blue circle': ['blue circle', 'blue circle', 'blue circle', 'blue circle', 'blue circle']
```

### Passo 6: "nessuna di queste"

Ora un negozio conosce solo gli oggetti rossi e verdi, ma nelle foto passano anche quelli blu e gialli. Il modello sceglie comunque la classe più vicina. Guardiamo quanto era vicina davvero.

```python
some = [p for p in pairs if p[0] in ("red", "green")]            # the classes the shop knows
vectors = classes[[pairs.index(p) for p in some]]
inside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in some])
outside = torch.cat([(look(*p) @ vectors.T).amax(1) for p in pairs if p not in some])
print(f"best similarity: known things {inside.mean():.2f}, unknown things {outside.mean():.2f}")
for limit in (-1, 0.5, 0.8):
    print(f"threshold {limit:>4}: known kept {(inside > limit).float().mean():.0%},",
          f"unknown refused {(outside <= limit).float().mean():.0%}")
```
```text
best similarity: known things 0.96, unknown things 0.38
threshold   -1: known kept 100%, unknown refused 0%
threshold  0.5: known kept 100%, unknown refused 82%
threshold  0.8: known kept 100%, unknown refused 97%
```

![Le cose sconosciute hanno una similarità più bassa: una soglia può rifiutarle](figures/refuse.it.svg)

*Le soglie si scelgono così: guardando i due gruppi su dati propri.*

Senza soglia accetta tutto. Con 0,8 rifiuta il 97% delle cose sconosciute e non perde quasi nulla. Nei modelli veri i due gruppi si sovrappongono di più e i valori sono diversi: la soglia va misurata, mai copiata.

Per eseguirlo: `python learn.py run 37`.

## In produzione

### Usare un modello vero

```python
from transformers import pipeline

look = pipeline("zero-shot-image-classification", model="google/siglip2-base-patch16-224")
print(look("shelf.jpg", candidate_labels=["an empty shelf", "a full shelf", "a messy shelf"]))
```

**SigLIP 2** è un buon punto di partenza. Rispetto a CLIP usa una loss diversa, che giudica ogni coppia per conto suo invece di metterle in gara, e capisce molte lingue, italiano compreso. **OpenCLIP** raccoglie decine di modelli aperti con licenze diverse.

### Scrivere bene le frasi

Il testo conta quanto il modello.

- **Contesto:** "una foto di una gru" lascia il dubbio tra macchina e uccello. "Una gru in un cantiere" no.
- **Più frasi per classe:** calcola i vettori di "una foto di…", "un primo piano di…", "una foto sfocata di…" e fai la media. Costa niente, perché si calcolano una volta sola.
- **Lo stile delle didascalie:** il modello ha letto descrizioni dal web, non codici interni. "Difetto tipo B4" non gli dice nulla.

### Un motore di ricerca per le tue foto

È il primo progetto da fare con questi modelli, e quello che rende di più.

1. **Una volta sola:** calcola il vettore di ogni foto e salvalo con il nome del file. Con una GPU si fanno centinaia di foto al secondo.
2. **A ogni ricerca:** calcola il vettore della frase e prendi le foto più vicine. Fino a qualche centinaio di migliaia di foto basta il prodotto tra matrici del passo 5. Oltre, serve un indice vettoriale, per esempio FAISS o pgvector.
3. **Filtri normali:** data, luogo e cartella si gestiscono con un database, non con il modello. "Foto del 2024 con un cane in spiaggia" vuol dire filtrare per anno e poi cercare "un cane in spiaggia".

La stessa macchina cerca **a partire da una foto**: si usa il suo vettore al posto di quello della frase. È utile per trovare duplicati, e per la domanda più comune quando si migliora un modello: "ho questo errore, ci sono altre foto simili nel mio archivio?".

### Quanto fidarsi

Un modello che funziona senza training invita a saltare la verifica. Non farlo. Etichetta a mano 200 foto prese dal tuo caso, calcola quante ne indovina per ogni classe e prova tre o quattro modi di scrivere le frasi. Bastano un paio d'ore, e spesso la differenza tra una frase e l'altra è di 10 punti. Scegli le frasi su metà delle foto e misura sull'altra metà, altrimenti stai scegliendo quelle fortunate.

### Dalle parole ai box

La stessa idea funziona per trovare oggetti. **Grounding DINO** e **OWLv2** ricevono una foto e una frase, e restituiscono i box. **SAM 3** dà anche le maschere.

```python
find = pipeline("zero-shot-object-detection", model="IDEA-Research/grounding-dino-tiny")
print(find("site.jpg", candidate_labels=["a yellow helmet.", "a ladder."], threshold=0.35))
```

Sono modelli pesanti, difficili da far girare su una telecamera. Il modo più furbo di usarli è un altro:

![Il modello grande prepara i dati per quello piccolo](figures/workflow.it.svg)

*In pochi giorni si arriva a un detector veloce per una classe che non esisteva in nessun dataset.*

### Se hai qualche etichetta

Con 10-20 foto per classe prova un classificatore lineare sui vettori delle immagini, come nel transfer learning. Di solito supera le frasi. Una buona abitudine è partire dalle frasi per avere subito un risultato, e passare al classificatore quando arrivano le prime correzioni.

### Dove sbaglia

- **Contare:** "tre mele" e "cinque mele" hanno vettori quasi uguali.
- **Relazioni:** confonde "il cane insegue il gatto" con "il gatto insegue il cane".
- **Dettagli fini:** modelli diversi della stessa auto, difetti minuscoli.
- **Negazioni:** "una stanza senza sedie" si avvicina alle foto con le sedie.

## Errori tipici

- **Similarità lette come probabilità.** 0,27 può essere un valore altissimo. Confronta le frasi tra loro e misura le soglie sui tuoi dati.
- **Nessuna via d'uscita.** Senza una soglia o una classe "altro", un trattore diventerà sempre un cane o un gatto.
- **Testo dentro la foto.** Il modello sa leggere: una mela con attaccato il biglietto "iPod" può diventare un iPod. Attenzione se qualcuno può scriverci sopra apposta.
- **Pregiudizi del web.** Su persone, mestieri e nazionalità ha imparato stereotipi. Per decisioni che le riguardano non usarlo.
- **Vettori di modelli diversi.** Non si possono confrontare. Se cambi modello, tutto l'archivio va ricalcolato.
- **Dimenticare di normalizzare.** Senza lunghezza 1 il prodotto scalare premia i vettori lunghi, non quelli simili.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| CLIP | Un modello che mette foto e frasi nello stesso spazio |
| Encoder | La rete che trasforma una foto o una frase in un vettore |
| Spazio condiviso | Lo spazio in cui vettori di foto e testo si possono confrontare |
| Apprendimento contrastivo | Imparare avvicinando le coppie giuste e allontanando le altre |
| Temperatura | Regola quanto il confronto è severo |
| Zero-shot | Riconoscere una classe senza averne visto esempi |
| Open-vocabulary | Che accetta classi descritte a parole |
| Prompt | La frase che descrive la classe |
| Grounding DINO | Un detector che cerca oggetti a partire da una frase |

## Esercizio: Un classificatore a parole che sa dire "nessuna di queste"

Un classificatore basato su CLIP sceglie sempre una delle tue classi, anche davanti alla foto di tutt'altro. Costruiscine uno che sappia rifiutare, e misura la ricerca di foto a partire da una frase. La funzione `unit`, che porta un vettore a lunghezza 1, è già pronta.

- **`class_vectors`** crea un vettore per classe facendo la media di più frasi ("una foto di…", "un primo piano di…"). *Suggerimento: `template.format(name)` inserisce il nome. Normalizza ogni vettore, fai la media, poi normalizza di nuovo.*
- **`classify`** restituisce il nome della classe più vicina, oppure `None` se la similarità è troppo bassa. *Suggerimento: un prodotto tra matrici dà tutte le similarità insieme.*
- **`choose_minimum`** trova la soglia migliore da due gruppi di esempi: foto che appartengono a una classe e foto che non c'entrano. *Suggerimento: prova come soglia ogni valore del primo gruppo e conta le decisioni giuste.*
- **`recall_at_k`** dice quante frasi trovano la loro foto tra le prime `k`. *Suggerimento: per ogni frase conta quante foto hanno una similarità più alta di quella giusta. Devono essere meno di `k`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 37
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** I vettori (0,6, 0,8) e (0,8, 0,6) hanno lunghezza 1. Quanto vale la loro similarità? *Suggerimento: moltiplica i numeri a coppie e somma.*
2. **Togliere un colore intero.** Lascia fuori dal training tutte e tre le forme gialle. Riconosce ancora la croce gialla? Perché? *Suggerimento: che cosa può sapere della parola "yellow"?*
3. **Due combinazioni nuove.** Togline due, per esempio croce gialla e quadrato blu, e misura entrambe. *Suggerimento: trasforma `NEW` in un elenco.*
4. **La soglia giusta.** Nel passo 6 trova la soglia che massimizza la somma tra noti accettati e ignoti rifiutati. *Suggerimento: provane venti con un ciclo.*

**Hai finito quando** hai costruito un motore di ricerca per le tue foto e, su 20 ricerche scritte **prima** di vedere i risultati, la foto giusta è tra le prime cinque almeno 15 volte. Annota anche quali tipi di richiesta falliscono.

## Mettiti alla prova

**1. Che cosa impara CLIP durante il training?**

- **A.** A scrivere didascalie
- **B.** A dare vettori vicini a una foto e alla sua didascalia, e lontani alle coppie sbagliate
- **C.** A riconoscere 1.000 classi fisse

<details>
<summary>Risposta</summary>

**B.** Foto e testo finiscono nello stesso spazio, e così si possono confrontare direttamente.

</details>

**2. Vuoi aggiungere la classe "monopattino" a un classificatore basato su CLIP. Che cosa fai?**

- **A.** Raccogli mille foto e riaddestri
- **B.** Scrivi la frase, calcoli il suo vettore e lo aggiungi all'elenco
- **C.** Cambi l'encoder delle immagini

<details>
<summary>Risposta</summary>

**B.** Le classi sono frasi. Nessun training: è il vantaggio principale dell'approccio.

</details>

**3. Le tue classi sono "cane" e "gatto", e arriva la foto di un trattore. Che cosa risponde il modello?**

- **A.** Dà errore
- **B.** "Trattore"
- **C.** Uno dei due, perché sceglie sempre il più simile

<details>
<summary>Risposta</summary>

**C.** Serve una soglia sulla similarità, sotto la quale la risposta è "nessuna di queste".

</details>

**4. La similarità tra una foto e "un cane" è 0,27. Vuol dire che c'è il 27% di probabilità che sia un cane?**

- **A.** No, è un valore da confrontare con quelli delle altre frasi
- **B.** Sì
- **C.** Sì, ma solo con foto nitide

<details>
<summary>Risposta</summary>

**A.** In CLIP 0,27 può essere una similarità alta. Conta il confronto, e per una soglia bisogna misurare su dati propri.

</details>

**5. Hai 20 foto etichettate per classe. Che cosa conviene provare?**

- **A.** Un classificatore lineare sui vettori delle immagini
- **B.** Un CLIP addestrato da zero
- **C.** Solo il confronto con le frasi

<details>
<summary>Risposta</summary>

**A.** Quando hai anche poche etichette, un classificatore lineare sulle stesse feature di solito batte le frasi.

</details>

## Per approfondire

- [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)
- [SigLIP 2](https://arxiv.org/abs/2502.14786)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

---

[← 36. Vision Transformer: leggere una foto come una frase](../36-vision-transformer/README.it.md) &nbsp;·&nbsp; [38. Imparare dalle foto senza etichette →](../38-self-supervised-vision/README.it.md)
