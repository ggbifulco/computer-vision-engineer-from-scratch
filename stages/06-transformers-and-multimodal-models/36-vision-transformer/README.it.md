[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Vision Transformer: leggere una foto come una frase

Tagli una foto in quadratini, li metti in fila e li dai al transformer del testo. Lo costruisci, scopri che senza posizioni non sa dove sono i pezzi e capisci quando una CNN resta la scelta migliore.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/36-vision-transformer/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-transformer)

## A cosa serve

Nella lezione sull'attention hai visto come un transformer legge una frase: ogni parola guarda le altre e decide quali contano. Nel 2020 qualcuno si è fatto una domanda semplice. E se le "parole" fossero pezzi di una foto?

![Una foto diventa una frase di patch](figures/patches.it.svg)

*Qui la foto è divisa in 49 pezzi, quella vera in 196. Foto di vultilion, CC BY 2.0.*

Funziona, quasi senza cambiare niente. Si chiama **Vision Transformer**, o **ViT**, e oggi è dentro quasi tutto quello che incontrerai nel resto del modulo: CLIP, DINO, SAM, i modelli che rispondono a domande sulle foto. Il motivo è pratico: se testo e immagini usano la stessa rete, metterli insieme diventa facile.

Non è però sempre la scelta giusta. In questa lezione ne costruisci uno e lo metti a confronto con una CNN: con 50 foto la CNN ne indovina l'89% e il ViT il 45%. Capire perché ti dirà quando usare l'uno e quando l'altra.

## Come funziona

### Dalla foto ai token

Un transformer vuole una sequenza di vettori. Una foto 224 × 224 ha 50.176 pixel, troppi per confrontarli tutti tra loro. Quindi la si taglia in **patch**, quadratini da 16 × 16 pixel:

$$\frac{224}{16} \times \frac{224}{16} = 14 \times 14 = 196 \text{ patch}$$

Ogni patch contiene $16 \times 16 \times 3 = 768$ numeri. Un layer lineare li trasforma in un vettore più comodo, per esempio di 384 numeri: è il **token**. Da qui in poi una foto è una "frase" di 196 parole.

### Dire dove si trova ogni pezzo

L'attention confronta i **contenuti** dei token e non sa in che ordine sono arrivati. Per una foto è grave: un occhio sopra la bocca è un viso, sotto è un'altra cosa.

Il rimedio è sommare a ogni token un vettore che rappresenta la sua **posizione**. Ce n'è uno per ogni casella della griglia, e la rete li impara durante il training come tutti gli altri pesi.

### Il percorso completo

![ViT-Small, dalla foto alla risposta](figures/pipeline.it.svg)

*Sotto ogni passaggio, quanti vettori ci sono e quanto sono lunghi.*

I blocchi sono quelli dei transformer: attention, poi una piccola rete applicata a ogni token, con la scorciatoia della ResNet intorno a entrambe. C'è una differenza rispetto a un modello che scrive testo: **non c'è la maschera**. Quello non può guardare le parole future. Una foto è già tutta lì, quindi ogni patch vede tutte le altre.

Alla fine servono poche righe: si fa la media dei 196 vettori e un layer lineare dà la risposta. Molti ViT usano al posto della media un token in più, il **class token**, che raccoglie le informazioni dagli altri.

### Che cosa cambia rispetto a una CNN

![Che cosa può guardare il punto arancione, in un solo passo](figures/sight.it.svg)

*Una CNN allarga la vista layer dopo layer, un ViT vede tutto dal primo.*

| | CNN | ViT |
|---|---|---|
| Che cosa sa prima di cominciare | I pixel vicini contano, e una forma è la stessa ovunque | Quasi niente |
| Con pochi dati | Va bene | Va male |
| Con moltissimi dati | Va molto bene | Spesso va meglio |
| Costo quando la foto cresce | Proporzionale ai pixel | Cresce con il quadrato dei token |
| Unirlo al testo | Scomodo | Naturale |

La prima riga spiega tutte le altre. Una convoluzione ha già dentro due verità sulle foto. Il ViT deve scoprirle guardando esempi: con pochi non ci riesce, con milioni impara anche cose che la convoluzione non permetterebbe.

### Che cosa succede dentro un blocco

Segui una patch sola, per esempio un petalo in alto a sinistra. Nell'attention confronta il suo token con gli altri 195 e dà a ognuno un peso: alto per gli altri petali, basso per lo sfondo. Poi si aggiorna con la media pesata di quello che ha visto. Ora non è più "una macchia arancione", è "una macchia arancione circondata da altre uguali".

La piccola rete che segue lavora su ogni token da solo, senza guardare gli altri, ed elabora quello che ha raccolto. Attention per **scambiare** informazioni, rete per **pensarci sopra**: dodici blocchi vuol dire ripetere questi due gesti dodici volte.

Tutto avviene in più copie parallele, le **head**. In un ViT-Small sono 6, e ognuna può specializzarsi: una segue i colori simili, un'altra la patch accanto, un'altra il contorno. Nessuno decide i ruoli, nascono dal training.

Nei nomi dei modelli trovi due informazioni. La lettera è la grandezza (Tiny, Small, Base, Large), il numero è il lato della patch. **ViT-B/16** è un Base con patch da 16 pixel, **ViT-L/14** un Large con patch da 14. A parità di lettera, un numero più piccolo vuol dire più token, più dettagli e più calcoli.

### Quanto costa

Ogni token si confronta con tutti gli altri. Con $N$ token sono $N^2$ confronti. Se raddoppi il lato della foto i token diventano 4 volte tanti, e i confronti 16.

![Raddoppiare il lato vuol dire sedici volte i confronti](figures/cost.it.svg)

*Patch più piccole costano come una foto più grande.*

## Scriviamo il codice

### Passo 1: tagliare

`reshape` divide righe e colonne in gruppi da `p` pixel, `permute` avvicina i pixel della stessa patch, e il secondo `reshape` li mette in fila. Lo proviamo sul fiore.

```python
import numpy as np
import torch
from sklearn.datasets import load_digits, load_sample_image
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def cut(x, p):
    """(photos, channels, height, width) -> (photos, patches, numbers in a patch)"""
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // p, p, w // p, p)                    # rows and columns of patches
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)

photo = torch.tensor(load_sample_image("flower.jpg")[:384, 130:514] / 255).float()
photo = F.interpolate(photo.permute(2, 0, 1)[None], size=(224, 224), mode="area")
patches = cut(photo, 16)
print("photo:", tuple(photo.shape), "-> patches:", tuple(patches.shape))
print("first patch, average colour:", (patches[0, 0].view(3, -1).mean(1) * 255).int().tolist())
```
```text
photo: (1, 3, 224, 224) -> patches: (1, 196, 768)
first patch, average colour: [7, 34, 26]
```

### Passo 2: la rete

Un ViT completo in trenta righe. `need_weights=False` dice a PyTorch che non ci servono i punteggi dell'attention, così può usare una versione più veloce.

```python
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.look = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.think = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        q = self.n1(x)
        x = x + self.look(q, q, q, need_weights=False)[0]        # no mask: everyone sees everyone
        return x + self.think(self.n2(x))

class ViT(nn.Module):
    def __init__(self, size=8, patch=2, channels=1, dim=64, depth=3, heads=4, classes=10,
                 places=True):
        super().__init__()
        self.patch, self.n = patch, (size // patch) ** 2
        self.enter = nn.Linear(channels * patch * patch, dim)    # a patch becomes a token
        self.places = nn.Parameter(torch.randn(1, self.n, dim) * 0.02) if places else 0
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, order=None):
        t = cut(x, self.patch)
        if order is not None: t = t[:, order]                    # shuffle the pieces, as a test
        return self.out(self.blocks(self.enter(t) + self.places).mean(1))

net = ViT()
print("patches of a digit:", net.n, "| answer:", tuple(net(torch.zeros(1, 1, 8, 8)).shape))
big = ViT(224, 16, 3, dim=384, depth=12, heads=6, classes=1000)
weights = sum(p.numel() for p in big.parameters())
print(f"ViT-Small for 224 x 224 photos: {weights / 1e6:.1f} million weights")
```
```text
patches of a digit: 16 | answer: (1, 10)
ViT-Small for 224 x 224 photos: 22.0 million weights
```

Con gli stessi mattoni, solo più grandi, si ottiene il vero ViT-Small: 22 milioni di pesi.

### Passo 3: le posizioni servono davvero?

Addestriamo due ViT sulle cifre 8 × 8, uno con le posizioni e uno senza. Poi li mettiamo alla prova con le patch **mescolate**.

```python
digits = load_digits()
X, y = torch.tensor(digits.images / 16).float()[:, None], torch.tensor(digits.target)
mix = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train, test = mix[:1400], mix[1400:]

def fit(net, idx, steps=600):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)     # with warm-up
    for _ in range(steps):
        i = idx[torch.randint(len(idx), (64,))]
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, **kw): return (net(X[test], **kw).argmax(1) == y[test]).float().mean()

order = torch.randperm(16)
nets = {}
for places in (True, False):
    torch.manual_seed(1)
    net = nets[places] = fit(ViT(places=places), train)
    print(f"positions {places!s:<5} accuracy {accuracy(net):.1%}",
          f"| with shuffled patches {accuracy(net, order=order):.1%}")
```
```text
positions True  accuracy 96.7% | with shuffled patches 33.5%
positions False accuracy 77.8% | with shuffled patches 77.8%
```

![Senza posizioni mescolare non cambia nulla: l'ordine non lo sapeva](figures/shuffle.it.svg)

*La cifra mescolata è illeggibile anche per te.*

Il secondo modello fa il 77,8% in entrambi i casi, identico al decimale. Per lui la foto è un sacchetto di pezzi. Che arrivi quasi al 78% fa riflettere: spesso i pezzi bastano per indovinare.

### Passo 4: la fame di dati

Stesso numero di passi, stesso dataset, sempre meno foto.

```python
def cnn():
    layer = lambda a, b: [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 96),
                         nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(384, 10))

size = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights: ViT {size(ViT()):,}, CNN {size(cnn()):,}")
curve = {}
for n in (50, 200, 1400):
    row = []
    for make in (ViT, cnn):
        got = []
        for seed in range(2):
            torch.manual_seed(seed)
            some = train[torch.randperm(len(train))[:n]]
            got.append(accuracy(fit(make(), some, 300)).item())
        row.append(np.mean(got))
    curve[n] = row
    print(f"{n:>5} photos: ViT {row[0]:.1%} | CNN {row[1]:.1%}")
```
```text
weights: ViT 152,074, CNN 78,442
   50 photos: ViT 45.2% | CNN 88.9%
  200 photos: ViT 82.2% | CNN 97.9%
 1400 photos: ViT 93.8% | CNN 99.4%
```

![Con poche foto la CNN è molto avanti](figures/data.it.svg)

*La distanza si riduce con i dati. Con milioni di foto si annulla o si inverte.*

La CNN ha metà dei pesi e vince sempre. Con 50 foto il distacco è di oltre 40 punti, con 1.400 di circa 6. L'articolo originale del ViT racconta la stessa storia in grande: con un milione di immagini restava dietro alle ResNet, con 300 milioni le superava.

### Passo 5: il conto dei confronti

```python
for side, p in ((224, 16), (448, 16), (896, 16), (224, 8)):
    n = (side // p) ** 2
    print(f"photo {side}, patch {p:>2}: {n:>5,} tokens, {n * n / 1e6:>5.2f} million comparisons")
```
```text
photo 224, patch 16:   196 tokens,  0.04 million comparisons
photo 448, patch 16:   784 tokens,  0.61 million comparisons
photo 896, patch 16: 3,136 tokens,  9.83 million comparisons
photo 224, patch  8:   784 tokens,  0.61 million comparisons
```

### Passo 6: cambiare risoluzione

Il ViT ha imparato 16 posizioni, su una griglia 4 × 4. Se gli dai cifre più grandi i token sono 36: quali posizioni usa? Si prende la griglia e la si **stira** a 6 × 6, come se fosse una piccola immagine.

```python
net = nets[True]
larger = F.interpolate(X[test], scale_factor=1.5, mode="bilinear")               # 12 x 12 digits
grid = net.places.detach().reshape(1, 4, 4, -1).permute(0, 3, 1, 2)
stretched = F.interpolate(grid, size=(6, 6), mode="bicubic").permute(0, 2, 3, 1).reshape(1, 36, -1)
wrong = torch.cat([net.places.detach(), torch.zeros(1, 20, 64)], 1)              # just add zeros

@torch.no_grad()
def with_places(places):
    t = net.enter(cut(larger, 2)) + places
    return (net.out(net.blocks(t).mean(1)).argmax(1) == y[test]).float().mean()

print(f"larger digits, 36 tokens: positions stretched {with_places(stretched):.1%}",
      f"| padded with zeros {with_places(wrong):.1%}")
```
```text
larger digits, 36 tokens: positions stretched 66.8% | padded with zeros 10.1%
```

Con le posizioni stirate il modello riconosce ancora il 67% di cifre più grandi, che non aveva mai visto. Se aggiungi zeri in fondo tira a caso. Per recuperare il resto di solito basta un breve fine-tuning alla nuova risoluzione.

Per eseguirlo: `python learn.py run 36`.

## In produzione

### Non partire mai da zero

Hai visto che cosa succede con poche foto. Un ViT si usa **già addestrato**, e ha senso scegliere quello giusto:

| Backbone | Addestrato | Adatto a |
|---|---|---|
| ViT con etichette | A riconoscere le classi di ImageNet | Classificazione di foto comuni |
| CLIP, SigLIP | Ad abbinare foto e didascalie | Ricerca, classi nuove, unione con il testo |
| DINOv2, DINOv3 | Senza etichette | Segmentazione, confronti, foto insolite |

```python
import timm

model = timm.create_model("vit_small_patch16_224.augreg_in21k", pretrained=True,
                          num_classes=5, img_size=336)     # timm stretches the positions
```

Per il training valgono le regole del transfer learning, con due attenzioni in più: learning rate basso, spesso intorno a $10^{-5}$ sul backbone, e sempre qualche centinaio di passi di **warm-up**. I transformer partono peggio delle CNN se il primo passo è troppo lungo.

### CNN o ViT?

Prendi una decisione con tre domande.

1. **Quante foto hai, e che backbone c'è?** Se ne trovi uno già addestrato adatto, il ViT è un'ottima scelta. Se devi partire da zero, usa una CNN.
2. **Dove girerà?** Su un telefono o una telecamera le CNN sono spesso più veloci a parità di precisione, perché i chip sono ottimizzati per le convoluzioni. Misura sul dispositivo vero.
3. **Quanto sono piccoli gli oggetti?** Servono foto grandi, e lì il costo dell'attention esplode.

### Le vie di mezzo

- **Swin** limita l'attention a finestre locali, che si spostano da un blocco all'altro. Il costo torna proporzionale ai pixel e si ottengono mappe a più scale, comode per detection e segmentazione.
- **Reti ibride**: convoluzioni all'inizio, quando la mappa è grande, attention alla fine, quando è piccola.
- **ConvNeXt**: una CNN rifatta con le ricette di training dei transformer. Va quasi altrettanto bene, segno che buona parte del vantaggio veniva dal training e non dall'attention.

### Usare i singoli token

La media finale serve a classificare. Ma ogni token descrive **la sua zona** della foto, e per molti lavori è proprio quello che interessa. Se togli l'ultimo pezzo della rete resta una griglia 14 × 14 di vettori, e con quella puoi:

- aggiungere un piccolo decoder e fare segmentazione;
- confrontare le patch di due foto e trovare gli stessi punti;
- cercare la patch più diversa dalle altre, cioè un possibile difetto.

È il motivo per cui un solo ViT congelato può servire cinque prodotti diversi.

### I token strani

Nei ViT grandi alcune patch di sfondo, un pezzo di cielo per esempio, raccolgono moltissima attention senza motivo apparente. La rete le usa come foglietti per appunti. Aggiungere 4 token vuoti fatti apposta, i **register**, risolve il problema e pulisce le mappe. DINOv3 li usa.

## Errori tipici

- **Dettagli più piccoli di una patch.** Un graffio di 3 pixel in una patch da 16 si mescola a 253 altri pixel già al primo layer. Ingrandisci la foto o usa patch da 8.
- **Lato non divisibile per la patch.** 230 pixel non si dividono per 16. Molte librerie tagliano il resto senza avvisare.
- **Niente warm-up.** La loss esplode nei primi passi o resta ferma. Controllalo prima di dare la colpa ai dati.
- **Normalizzazione sbagliata.** CLIP, DINO e i ViT di ImageNet usano medie diverse. Prendi sempre quella del modello.
- **Mappe di attention come spiegazione.** Mostrano da dove arrivano le informazioni, non perché la risposta è quella. Belle da vedere, facili da fraintendere.
- **Confronti ingiusti.** Un ViT già addestrato batte una CNN da zero, ma vince il pre-training, non l'architettura.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| ViT | Un transformer che riceve pezzi di immagine al posto delle parole |
| Patch | Un quadratino della foto, di solito 16 × 16 pixel |
| Token | Il vettore che rappresenta una patch |
| Positional embedding | Il vettore che dice dove si trova la patch |
| Class token | Un token in più che raccoglie il riassunto della foto |
| Bias induttivo | Quello che un'architettura dà per scontato prima di vedere i dati |
| Warm-up | Partire con un learning rate piccolo e alzarlo nei primi passi |
| Swin | Un ViT con l'attention limitata a finestre locali |
| Register | Token vuoti che la rete usa come appunti |

## Esercizio: Tagliare una foto in patch e ricomporla

Un vision transformer legge una foto come una fila di quadratini. Scrivi le operazioni che lo permettono, compresa quella che serve quando vuoi usare foto più grandi di quelle del training.

- **`patchify`** taglia un gruppo di foto in patch, in ordine di lettura: da sinistra a destra, poi la riga sotto. *Suggerimento: con `reshape` dividi altezza e larghezza in (quante patch, lato della patch), con `permute` avvicini le dimensioni giuste, poi un altro `reshape`.*
- **`unpatchify`** fa il percorso inverso. *Suggerimento: gli stessi passaggi, al contrario. Se `unpatchify(patchify(x))` ridà `x`, hai finito.*
- **`resize_positions`** adatta i vettori di posizione a una griglia nuova. Vanno trattati come una piccola immagine da ridimensionare. Il primo, il class token, non ha una posizione e si copia com'è. *Suggerimento: `F.interpolate` vuole i canali prima di altezza e larghezza.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 36
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Una foto 384 × 384 con patch da 16: quanti token? E quanti confronti in ogni layer? *Suggerimento: prima le patch per lato, poi il quadrato, poi ancora il quadrato.*
2. **Patch più grandi.** Prova `patch=4` sulle cifre. Quanti token restano, e come cambia il risultato? *Suggerimento: ogni patch ora è un quarto della cifra.*
3. **Guardare le posizioni.** Prendi `nets[True].places` e calcola il coseno tra la posizione 5 e tutte le altre. I vicini si assomigliano di più? *Suggerimento: rimetti i 16 risultati in una tabella 4 × 4.*
4. **Aiutare il ViT.** Aggiungi la data augmentation, con spostamenti di un pixel, e rifai il passo 4 con 200 foto. Quanto recupera? *Suggerimento: `torch.roll` sposta le righe o le colonne.*

**Hai finito quando** hai confrontato un ViT-S e una ResNet-50 già addestrati sul tuo dataset con l'1%, il 10% e il 100% dei dati, e hai misurato la velocità di entrambi sulla macchina dove gireranno.

## Mettiti alla prova

**1. Una foto 224 × 224 viene tagliata in patch da 16. Quanti token diventano?**

- **A.** 196
- **B.** 224
- **C.** 3.136

<details>
<summary>Risposta</summary>

**A.** 224 / 16 = 14 patch per lato, e 14 × 14 = 196.

</details>

**2. Mescoli le patch di una foto e un ViT senza posizioni dà la stessa risposta. Perché?**

- **A.** Ha imparato a rimetterle in ordine
- **B.** Per lui le patch erano già un mucchio senza ordine
- **C.** Le patch si assomigliano tutte

<details>
<summary>Risposta</summary>

**B.** L'attention confronta i contenuti, non i posti. Se l'ordine conta bisogna aggiungerlo ai token.

</details>

**3. Perché con 50 foto la CNN batte nettamente il ViT?**

- **A.** Perché ha più pesi
- **B.** Perché usa una GPU
- **C.** Perché sa già che i pixel vicini vanno guardati insieme; il ViT deve scoprirlo dai dati

<details>
<summary>Risposta</summary>

**C.** È la conoscenza scritta nell'architettura. Con milioni di foto il vantaggio sparisce.

</details>

**4. Raddoppi il lato della foto, da 224 a 448. Di quanto crescono i confronti nell'attention?**

- **A.** 2 volte
- **B.** 16 volte
- **C.** 4 volte

<details>
<summary>Risposta</summary>

**B.** I token diventano 4 volte tanti, e i confronti crescono con il loro quadrato: 4 × 4 = 16.

</details>

**5. Hai un ViT addestrato a 224 pixel e vuoi usarlo a 336. Che cosa va adattato?**

- **A.** Le posizioni, stirandole sulla nuova griglia
- **B.** Tutti i pesi dell'attention
- **C.** Niente

<details>
<summary>Risposta</summary>

**A.** L'attention funziona con qualsiasi numero di token. Le posizioni imparate invece sono una per patch, quindi vanno interpolate.

</details>

## Per approfondire

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

[← 35. Attention: come le parole si influenzano a vicenda](../35-attention/README.it.md) &nbsp;·&nbsp; [37. CLIP: riconoscere quello che sai descrivere →](../37-clip-open-vocabulary/README.it.md)
