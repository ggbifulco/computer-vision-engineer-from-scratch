[Computer Vision Engineer from scratch](../../../README.it.md) / [Posa, 3D e azioni](../README.it.md)

# Capire i video: riconoscere le azioni nel tempo

Da una sola foto non sai se una persona si sta sedendo o alzando. Costruisci reti che guardano 16 frame insieme, scopri quando l'ordine conta e trovi le azioni dentro un video lungo.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-pose-3d-and-actions/30-video-understanding/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/video-understanding)

## A cosa serve

Una casa di riposo vuole un avviso quando qualcuno cade. Hai già un sistema che trova le persone e le segue. Il primo tentativo è semplice: se il box è più largo che alto, la persona è a terra. Il primo giorno arrivano 40 allarmi. Gente sdraiata sul divano, qualcuno che si allaccia le scarpe, una persona che fa stretching.

Il problema è che "persona distesa" e "persona **che cade**" sono due cose diverse. La seconda è un movimento: conta che cosa c'era prima e quanto in fretta è cambiato.

![Dal frame centrale non si capisce](figures/strips.it.svg)

*Sopra una persona si siede, sotto si alza. Il fotogramma nel riquadro è quasi uguale.*

Riconoscere che cosa succede in un video si chiama **action recognition**. In questa lezione misuri quanto si perde guardando un frame solo, insegni a una rete a guardare nel tempo in due modi, calcoli il movimento senza reti, e trovi inizio e fine di un'azione dentro un video lungo.

La lezione sui video in produzione, più avanti, ti insegnerà a leggere e distribuire i flussi delle telecamere. Qui ci occupiamo del significato.

## Come funziona

### Un video è una pila di foto

Per una rete un video è un tensore con una dimensione in più: canali, **frame**, righe, colonne. Il problema è la quantità. Un secondo in Full HD a 25 frame al secondo contiene 156 milioni di numeri. Nessuno li usa tutti: si rimpicciolisce l'immagine e si prendono pochi frame, spesso 16.

### Tre modi di guardare nel tempo

**1. Un frame alla volta, poi la media.** Si applica una normale rete per immagini a ogni frame e si fa la media dei risultati. È economico e spesso basta: per distinguere "nuoto" da "calcio" serve l'acqua, non il movimento. Ma la media di 1, 2, 3 è uguale a quella di 3, 2, 1. **L'ordine si perde.**

**2. Convoluzioni 3D.** Il filtro diventa un cubetto: 3 pixel × 3 pixel × 3 frame. Guarda la stessa zona nel frame prima, in quello attuale e in quello dopo.

![Un filtro 3D guarda anche i frame vicini](figures/kernel.it.svg)

*In arancione i frame visti dal filtro.*

Quanti pesi in più? Un filtro 2D ha $3 \times 3 = 9$ numeri, uno 3D ne ha $3 \times 3 \times 3 = 27$. Tre volte tanto, e tre volte più conti.

**3. Attention nel tempo.** Il video viene tagliato in cubetti e ogni cubetto può guardare tutti gli altri, anche lontani. È la strada dei modelli più recenti, e la capirai bene nel prossimo modulo, sui transformer.

### Il movimento, misurato direttamente

Il **flusso ottico** (*optical flow*) dà a ogni punto una freccia: di quanto si è spostato tra due frame. Si basa su un'ipotesi: un punto cambia posizione ma non luminosità. Se lo spostamento $(p, q)$ è piccolo, vale:

$$g_x\, p + g_y\, q \approx a - b$$

- $g_x$ e $g_y$ dicono quanto cambia la luminosità andando a destra e in basso: sono i gradienti che conosci dalla lezione sui filtri;
- $a - b$ è la differenza tra il primo frame e il secondo nello stesso pixel;
- $p$ e $q$ sono le incognite: lo spostamento a destra e in basso.

Un pixel dà un'equazione con due incognite: non basta. Ma se tutti i pixel di una zona si muovono insieme, le equazioni sono centinaia e si risolvono con i minimi quadrati. È il metodo di **Lucas e Kanade**, del 1981, ancora usato.

## Scriviamo il codice

### Passo 1: piccoli video di persone

Una persona vista da lontano è una testa, un corpo e una mano: tre macchie luminose. Cinque azioni: si siede, si alza, resta seduta, resta in piedi, saluta. Le prime due sono fatte apposta per essere una il contrario dell'altra.

```python
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

ACTIONS = ["sits down", "stands up", "stays down", "stays up", "waves"]
T, SIZE = 16, 24                                                 # 16 frames of 24 x 24 pixels

def clips(n):
    """Small videos of a person seen from far away: a head, a body and a hand"""
    kind = torch.randint(0, 5, (n,))
    t = torch.linspace(0, 1, T)[None]
    start, long = torch.empty(n, 1).uniform_(0.1, 0.4), torch.empty(n, 1).uniform_(0.3, 0.5)
    down = ((t - start) / long).clamp(0, 1)                      # 0 = standing, 1 = sitting
    down = torch.stack([down, 1 - down, down * 0 + 1, down * 0, down * 0])[kind, torch.arange(n)]
    x = torch.empty(n, 1).uniform_(8, 16) + 0.3 * torch.randn(n, T)
    top = 3 + torch.empty(n, 1).uniform_(0, 3) + 8 * down
    swing = torch.where(kind[:, None] == 4, 1.0, 0.0) * torch.sin(t * 25 + 6 * torch.rand(n, 1))
    r = torch.arange(SIZE).float()
    dot = lambda cx, cy, s: torch.exp(-((r - cx[..., None, None]) ** 2
                                        + (r[:, None] - cy[..., None, None]) ** 2) / s)
    video = dot(x, top, 4) + dot(x, top + 6, 10) + dot(x + 4 + 2.5 * swing, top + 2, 2)
    return (video + 0.25 * torch.randn(n, T, SIZE, SIZE))[:, None], kind

X, y = clips(1200)
Xt, yt = clips(500)
print("videos:", tuple(X.shape), "= videos, channels, frames, rows, columns")
print("one second at 1080p, 25 frames:", f"{1920 * 1080 * 3 * 25 / 1e6:.0f} million numbers")
```
```text
videos: (1200, 1, 16, 24, 24) = videos, channels, frames, rows, columns
one second at 1080p, 25 frames: 156 million numbers
```

### Passo 2: tre reti, tre modi di guardare

L'architettura è sempre la stessa. Cambia solo `time`, lo spessore del filtro, e quanti frame riceve. `Net(1)` con un filtro spesso 1 guarda ogni frame per conto suo, poi `mean` fa la media.

```python
def block(i, o, time):
    """time=1 looks at each frame on its own, time=3 also at the frame before and the one after"""
    return nn.Sequential(nn.Conv3d(i, o, (time, 3, 3), (1, 2, 2), (time // 2, 1, 1), bias=False),
                         nn.BatchNorm3d(o), nn.ReLU())

class Net(nn.Module):
    def __init__(self, time):
        super().__init__()
        self.see = nn.Sequential(block(1, 12, time), block(12, 24, time), block(24, 48, time))
        self.last = nn.Linear(48, len(ACTIONS))
    def forward(self, x):
        return self.last(self.see(x).mean((2, 3, 4)))            # average over time too

def train(net, x, epochs=8):
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(32):
            loss = F.cross_entropy(net(x[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def answers(net, x): return net(x).argmax(1)

middle = lambda x: x[:, :, T // 2:T // 2 + 1]                    # only the central frame
photo, bag, video = train(Net(1), middle(X)), train(Net(1), X), train(Net(3), X)
right = lambda a, k=None: (a == yt)[slice(None) if k is None else yt == k].float().mean()
for name, a in (("one frame", answers(photo, middle(Xt))),
                ("16 frames, no order", answers(bag, Xt)),
                ("16 frames, with 3D", answers(video, Xt))):
    print(f"{name:<20}{right(a):.0%} | sits down {right(a, 0):.0%},",
          f"stands up {right(a, 1):.0%}")
```
```text
one frame           50% | sits down 63%, stands up 20%
16 frames, no order 84% | sits down 86%, stands up 40%
16 frames, with 3D  100% | sits down 100%, stands up 100%
```

![Quanto si riconosce guardando nel tempo](figures/order.it.svg)

*Le barre grigie dicono 84%, un buon risultato. Quella arancione racconta il problema.*

Con un frame solo la rete ne indovina metà. Con 16 frame senza ordine sale all'84%: riconosce chi saluta e chi sta fermo. Ma "si alza" è giusto nel 40% dei casi, perché tra sedersi e alzarsi tira a indovinare. **È il motivo per cui si guarda sempre la precisione classe per classe.** La rete 3D le riconosce tutte.

### Passo 3: la prova del video al contrario

Un test semplice, che puoi fare su qualunque modello per video: riproduci tutto all'indietro. Se la risposta non cambia mai, il modello non sta guardando il movimento.

```python
back = Xt.flip(2)                                                # the same videos, played backwards
for name, net in (("no order", bag), ("with 3D", video)):
    a, b = answers(net, Xt), answers(net, back)
    swapped = (b[(yt == 0) & (a == 0)] == 1).float().mean()
    print(f"{name:<9} same answer backwards {(a == b).float().mean():.0%}",
          f"| 'sits down' becomes 'stands up' {swapped:.0%}")
```
```text
no order  same answer backwards 100% | 'sits down' becomes 'stands up' 0%
with 3D   same answer backwards 58% | 'sits down' becomes 'stands up' 100%
```

La rete senza ordine dà il 100% di risposte identiche. Quella 3D, davanti a una persona che si siede al contrario, risponde sempre "si alza". Ha capito.

### Passo 4: guardare nel tempo senza pesi in più

Il 3D costa il triplo dei pesi. Esiste un trucco elegante, il **temporal shift**: prima di una normale convoluzione 2D si prendono in prestito alcuni canali dal frame precedente e altri dal successivo.

```python
count = lambda net: sum(p.numel() for p in net.parameters())
print("weights with 3 x 3 filters:", count(Net(1)), "| with 3 x 3 x 3:", count(Net(3)))

class Shift(nn.Module):
    """No extra weights: a few channels are borrowed from the previous and the next frame"""
    def forward(self, x):
        k, out = x.shape[1] // 4, x.clone()
        out[:, :k, 1:], out[:, :k, 0] = x[:, :k, :-1], 0         # from the past
        out[:, k:2 * k, :-1], out[:, k:2 * k, -1] = x[:, k:2 * k, 1:], 0     # from the future
        return out

shifted = Net(1)
shifted.see = nn.Sequential(block(1, 12, 1), Shift(), block(12, 24, 1), Shift(), block(24, 48, 1))
a = answers(train(shifted, X), Xt)
print(f"with the shift: {count(shifted)} weights, {right(a):.0%} right")
```
```text
weights with 3 x 3 filters: 13481 | with 3 x 3 x 3: 39617
with the shift: 13481 weights, 100% right
```

![Pochi canali presi dai frame vicini, gratis](figures/shift.it.svg)

*Ogni riga è un canale, ogni colonna un frame. I numeri dicono da quale frame arriva l'informazione.*

Stesso risultato della rete 3D con un terzo dei pesi: spostare dati in memoria non richiede moltiplicazioni. È utile quando il modello deve girare su un dispositivo piccolo.

### Passo 5: calcolare il movimento senza reti

`flow` risolve le equazioni di prima per l'immagine intera, con un solo spostamento. La funzione `lstsq` è quella dei minimi quadrati della lezione sull'algebra lineare.

```python
def flow(a, b):
    """Lucas-Kanade: one movement (right, down) that best explains how a becomes b"""
    gy, gx = np.gradient((a + b) / 2)
    A = np.c_[gx.ravel(), gy.ravel()]
    return np.linalg.lstsq(A, (a - b).ravel(), rcond=None)[0]

r = np.arange(SIZE)
blob = lambda x, y: np.exp(-((r - x) ** 2 + (r[:, None] - y) ** 2) / 5)
print("moved by (0.5, -0.3), found", flow(blob(12, 12), blob(12.5, 11.7)).round(2))
print("moved by (6, 0),      found", flow(blob(9, 12), blob(15, 12)).round(2))
vertical = np.array([[flow(v[i], v[i + 1])[1] for i in range(T - 1)] for v in Xt[:, 0].numpy()])
for k in (0, 1, 3):
    print(f"{ACTIONS[k]:<10} average vertical movement {vertical[yt == k].mean():+.2f}")
```
```text
moved by (0.5, -0.3), found [ 0.56 -0.33]
moved by (6, 0),      found [ 0.58 -0.  ]
sits down  average vertical movement +0.10
stands up  average vertical movement -0.10
stays up   average vertical movement -0.00
```

![Sommando il movimento verticale le due azioni si separano](figures/flow.it.svg)

*Chi si siede scende, chi si alza sale. Nessuna rete, nessun training.*

Mezzo pixel viene ritrovato bene. Sei pixel no, perché l'ipotesi "spostamento piccolo" non vale più. Il rimedio è la **piramide**: si comincia dalla foto rimpicciolita, dove 6 pixel diventano meno di uno, poi si rifinisce salendo di grandezza.

Attento al segno: nelle immagini le righe si contano dall'alto, quindi +0,10 vuol dire verso il basso.

### Passo 6: quali frame scegliere

Prima ancora del modello, conta che cosa gli mostri. Una caduta dura circa 0,8 secondi. Simuliamo diecimila cadute in momenti casuali e contiamo quanti dei 16 frame ci finiscono dentro.

```python
fps, seconds, fall = 25, 60, 0.8                                 # a fall lasts 0.8 seconds
rng = np.random.default_rng(0)
when = rng.uniform(0, seconds - fall, 10000)
for frames, window in ((16, 60), (16, 10), (16, 2)):
    step = window / frames                                       # seconds between two frames
    inside = np.floor((when + fall) / step) - np.floor(when / step)
    print(f"{frames} frames over {window:>2} s: one every {step:.2f} s,",
          f"in a fall there are {inside.mean():.1f}, none in {(inside == 0).mean():.0%} of cases")
```
```text
16 frames over 60 s: one every 3.75 s, in a fall there are 0.2, none in 80% of cases
16 frames over 10 s: one every 0.62 s, in a fall there are 1.3, none in 0% of cases
16 frames over  2 s: one every 0.12 s, in a fall there are 6.4, none in 0% of cases
```

![Pochi frame su un tempo lungo possono mancare l'evento](figures/sampling.it.svg)

*Tre modi di distribuire gli stessi 16 frame.*

Su un minuto intero, 8 cadute su 10 non compaiono in nessun frame. Su 10 secondi ce n'è uno solo, e abbiamo appena visto che da uno solo non si capisce. Su 2 secondi ce ne sono 6. La finestra va scelta in base alla **durata dell'azione**, non alla comodità.

### Passo 7: trovare l'azione in un video lungo

Nella realtà nessuno ti dà clip già tagliate. Facciamo scorrere una finestra di 16 frame, spostandola di 4 ogni volta, e uniamo le finestre vicine che danno la stessa risposta con sicurezza. Per il voto si usa la **IoU nel tempo**: parte in comune diviso parte totale, come per i box ma su una riga sola.

```python
torch.manual_seed(5)
def long_video():
    """Clips glued together: 3 quiet, one action, 3 quiet..."""
    parts, truth, at = [], [], 0
    for wanted in (3, 3, 0, 2, 2, 1, 3, 3, 4, 4, 3, 0, 2):
        x, k = clips(60); i = (k == wanted).nonzero()[0, 0]
        parts.append(x[i]); truth.append((at, at + T, wanted)); at += T
    return torch.cat(parts, 1), truth

movie, truth = long_video()
starts = range(0, movie.shape[1] - T + 1, 4)                     # a window every 4 frames
with torch.no_grad():
    p = video(torch.stack([movie[:, s:s + T] for s in starts])).softmax(1)

def segments(p, k, limit=0.6):
    """Consecutive windows sure of action k become a single event"""
    out = []
    for s, sure in zip(starts, p[:, k] > limit):
        if not sure: continue
        if out and s <= out[-1][1]: out[-1][1] = s + T
        else: out.append([s, s + T])
    return out

def iou(a, b):
    both = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / (a[1] - a[0] + b[1] - b[0] - both)

for k in (0, 1, 4):
    real = [q[:2] for q in truth if q[2] == k]
    if k == 4: real = [(real[0][0], real[-1][1])]
    for s in segments(p, k):
        print(f"{ACTIONS[k]:<10} frames {s[0]:>3}-{s[1]:<3} IoU {max(iou(s, q) for q in real):.2f}")
```
```text
sits down  frames  28-52  IoU 0.67
sits down  frames 172-196 IoU 0.67
stands up  frames  72-100 IoU 0.57
waves      frames 124-164 IoU 0.80
```

![Le azioni trovate in un video lungo, sopra quelle vere](figures/timeline.it.svg)

*Trovate tutte, con i bordi un po' larghi: una finestra che contiene metà azione dice già di sì.*

Tutti gli eventi sono stati trovati, senza falsi allarmi. I bordi sono imprecisi di qualche frame. Per un avviso di caduta va benissimo. Per contare i secondi di un esercizio no, e lì servono modelli che stimano direttamente inizio e fine.

Per eseguirlo: `python learn.py run 30`.

## In produzione

### Da dove partire

| Situazione | Che cosa provare per primo |
|---|---|
| L'azione si capisce da una foto (nuoto, cucina) | Un modello per immagini su 4-8 frame, poi la media |
| Conta il movimento, e hai qualche centinaio di clip | Fine-tuning di un modello per video già pronto |
| Gesti del corpo, sfondi sempre diversi | Prima la posa, poi una piccola rete sui punti nel tempo |
| Dispositivo piccolo | Modelli leggeri come X3D o con temporal shift |
| Domande libere ("che cosa succede dopo?") | Un vision-language model che accetta video |

La terza riga è spesso la più intelligente. Se riduci ogni persona a 17 punti, la rete non può imparare il colore del divano. Servono molti meno dati e non devi conservare immagini delle persone.

### Usare un modello già pronto

I modelli moderni sono addestrati prima senza etichette, a indovinare le parti nascoste di milioni di video, e poi rifiniti su un elenco di azioni. Questo è V-JEPA 2 rifinito su Something-Something, un dataset pensato proprio per azioni in cui conta l'ordine, come "spingere da sinistra a destra":

```python
import numpy as np
import torch
from torchcodec.decoders import VideoDecoder
from transformers import AutoModelForVideoClassification, AutoVideoProcessor

name = "facebook/vjepa2-vitl-fpc16-256-ssv2"
model = AutoModelForVideoClassification.from_pretrained(name, device_map="auto")
processor = AutoVideoProcessor.from_pretrained(name)

video = VideoDecoder("clip.mp4")
which = np.linspace(0, len(video) - 1, model.config.frames_per_clip).astype(int)
frames = video.get_frames_at(indices=which).data                 # frames, channels, rows, columns
inputs = processor(frames, return_tensors="pt").to(model.device)
with torch.no_grad():
    best = model(**inputs).logits.argmax(-1).item()
print(model.config.id2label[best])
```

**Usa sempre lo stesso modo di scegliere i frame in training e in produzione.** Se il modello ha imparato con un frame ogni 80 millesimi di secondo e gliene dai uno ogni mezzo secondo, tutto gli sembra velocissimo.

### Pochi dati? Attento allo sfondo

Le clip di "calcio" hanno l'erba, quelle di "nuoto" l'acqua. Una rete può arrivare al 90% senza guardare le persone. Due controlli:

- la **prova del video al contrario**, come nel passo 3;
- la **prova del frame solo**: se con un frame ottieni quasi lo stesso risultato, stai pagando una rete per video che non ti serve, oppure il tuo dataset ha un problema.

### Dal singolo frame all'allarme

Un modello con pochissimi errori per finestra può essere comunque insopportabile. Con una finestra al secondo ci sono 86.400 decisioni al giorno: se una su mille è sbagliata, sono 86 falsi allarmi. Per questo la decisione finale combina più segnali:

- l'azione è sicura per più finestre di seguito;
- **dopo** la caduta la persona resta a terra per qualche secondo;
- non è una zona in cui è normale sdraiarsi, come un letto.

### Un caso, dall'inizio alla fine

La casa di riposo. Il caso e i numeri sono inventati, il percorso è realistico.

1. **La misura che conta:** quante cadute si scoprono entro 30 secondi, e quanti falsi allarmi al giorno per stanza. Oltre uno, il personale smette di guardare.
2. **I dati:** le cadute vere sono pochissime. Si parte da video recitati, più centinaia di ore di vita normale, che sono la parte più importante.
3. **Primo modello, sui pixel:** ottimo sui video recitati, pessimo nelle stanze vere. Aveva imparato il materassino.
4. **Secondo tentativo, sulla posa:** 17 punti per 32 frame, una rete minuscola. Regge anche in stanze nuove.
5. **La regola sul dopo** ("resta a terra per 5 secondi") porta i falsi allarmi da 6 a 0,4 al giorno per stanza.
6. **La privacy:** tutto è elaborato in un dispositivo nella stanza. Esce solo l'avviso, con la figura stilizzata. Il progetto parte dopo il parere di chi si occupa di protezione dei dati e il consenso delle persone.

## Errori tipici

- **Clip dello stesso video in training e test.** Stessa persona, stesso sfondo, stessa luce: il risultato è gonfiato. Dividi per video, e meglio ancora per persona e per luogo.
- **Frame rate diversi.** 16 frame a 25 fps sono 0,6 secondi, a 60 fps sono 0,27. Ragiona in secondi, non in numero di frame.
- **Specchiare le azioni con un verso.** "Da sinistra a destra" allo specchio diventa il contrario. È lo stesso errore della posa con destra e sinistra.
- **Decodifica più lenta del modello.** Leggere e decomprimere i video può richiedere più tempo della rete. Misura prima dove va il tempo.
- **Media delle risposte su tutto il video.** Un evento di un secondo sparisce nella media di un minuto. Per eventi rari usa il massimo, o le finestre.
- **La classe "niente" dimenticata.** Se il modello conosce solo cinque azioni, davanti a una sesta ne sceglierà una delle cinque. Nel training serve tanta vita normale.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Action recognition | Riconoscere che cosa succede in una clip |
| Clip | Un pezzo breve di video, spesso 16 o 32 frame |
| Convoluzione 3D | Un filtro che guarda righe, colonne e frame |
| Temporal shift | Prendere in prestito alcuni canali dai frame vicini |
| Flusso ottico | Lo spostamento di ogni punto tra due frame |
| Piramide | Lavorare prima sull'immagine piccola, poi su quella grande |
| Campionamento dei frame | Scegliere quali frame dare alla rete |
| Localizzazione temporale | Trovare inizio e fine di un'azione |
| IoU temporale | Parte in comune diviso parte totale, tra due intervalli |
| fps | Frame al secondo |

## Esercizio: Dalle finestre agli eventi

Un modello guarda un video a finestre e per ognuna dice quanto è sicuro che ci sia una caduta. Trasforma quei numeri in eventi con un inizio e una fine, e scopri quanti sono giusti.

- **`windows`** dà il frame iniziale di ogni finestra. L'ultima deve arrivare alla fine del video, anche se il passo non torna. *Suggerimento: usa `range` e aggiungi l'ultima se manca.*
- **`events`** unisce le finestre sicure che si toccano o si sovrappongono, e scarta gli eventi con meno di `least` finestre. *Suggerimento: tieni inizio, fine e numero di finestre dell'evento aperto.*
- **`iou`** confronta due intervalli: parte in comune diviso parte totale. *Suggerimento: la parte in comune non può essere negativa.*
- **`score_events`** conta eventi trovati, falsi allarmi ed eventi persi. Ogni evento vero può essere abbinato una volta sola. *Suggerimento: per ogni evento predetto cerca il miglior evento vero ancora libero.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 30
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un'azione vera va dal frame 40 al 60, il modello dice da 50 a 80. Quanto vale la IoU temporale? *Suggerimento: parte in comune 10, parte totale da calcolare.*
2. **Due frame bastano?** Addestra la rete 3D dandole solo il primo e l'ultimo frame. Distingue sedersi da alzarsi? *Suggerimento: usa `x[:, :, [0, -1]]`.*
3. **Movimenti grandi.** Correggi `flow` con una piramide: rimpicciolisci le due immagini di 8 volte, stima, sposta, rifinisci. Ritrova i 6 pixel? *Suggerimento: `scipy.ndimage.zoom` e `shift`.*
4. **Allarme più prudente.** Nel passo 7 richiedi tre finestre di seguito e una sicurezza dell'80%. Quali eventi perdi? *Suggerimento: conta le finestre dentro ogni segmento.*

**Hai finito quando** hai un programma che trova una tua azione, per esempio bere da un bicchiere, in dieci minuti di video girati in due stanze diverse, e hai riportato eventi trovati, eventi persi e falsi allarmi all'ora.

## Mettiti alla prova

**1. Una rete fa la media dei 16 frame e poi decide. Quali azioni confonde per forza?**

- **A.** Sedersi e alzarsi
- **B.** Stare in piedi e salutare con la mano
- **C.** Nessuna

<details>
<summary>Risposta</summary>

**A.** Sono gli stessi frame in ordine inverso, e la media non cambia se cambi l'ordine.

</details>

**2. Che cosa cambia tra una convoluzione 3 × 3 e una 3 × 3 × 3?**

- **A.** La seconda usa tre colori
- **B.** La seconda è tre volte più veloce
- **C.** La seconda guarda anche il frame prima e quello dopo

<details>
<summary>Risposta</summary>

**C.** Il terzo numero è il tempo. In cambio i pesi sono circa il triplo.

</details>

**3. Una caduta dura 0,8 secondi. Prendi 16 frame distribuiti su un minuto. Che cosa succede?**

- **A.** Va bene, 16 frame bastano sempre
- **B.** Quattro volte su cinque nessun frame cade dentro la caduta
- **C.** La rete diventa troppo lenta

<details>
<summary>Risposta</summary>

**B.** C'è un frame ogni 3,75 secondi. Nessuna rete può riconoscere ciò che non le hai mostrato.

</details>

**4. Il flusso ottico trova bene uno spostamento di mezzo pixel e male uno di 6. Come si rimedia?**

- **A.** Si aumenta il contrasto
- **B.** Si parte dalla foto rimpicciolita, dove lo spostamento è piccolo, e poi si rifinisce
- **C.** Si usa un solo frame

<details>
<summary>Risposta</summary>

**B.** È il metodo a piramide: a un ottavo della grandezza, 6 pixel diventano meno di uno.

</details>

**5. Hai 300 clip tagliate da 10 video lunghi. Come dividi tra training e test?**

- **A.** A caso, clip per clip
- **B.** Metà e metà di ogni video
- **C.** Tenendo video interi solo nel test

<details>
<summary>Risposta</summary>

**C.** Clip dello stesso video hanno stessa persona e stesso sfondo: la rete imparerebbe quelli, non l'azione.

</details>

## Per approfondire

- [V-JEPA 2 in transformers](https://huggingface.co/docs/transformers/model_doc/vjepa2)
- [TSM: Temporal Shift Module](https://arxiv.org/abs/1811.08383)
- [TorchCodec: decoding videos for PyTorch](https://github.com/pytorch/torchcodec)

---

[← 29. Profondità e nuvole di punti: vedere in tre dimensioni](../29-depth-3d/README.it.md) &nbsp;·&nbsp; [31. Attention: come le parole si influenzano a vicenda →](../../06-transformers-and-multimodal-models/31-attention/README.it.md)
