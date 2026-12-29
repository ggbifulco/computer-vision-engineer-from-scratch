[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# ResNet: come addestrare reti molto profonde

Aggiungi layer a una rete e invece di migliorare peggiora, perfino sulle foto che ha studiato. Scopri perché, e la riga di codice che ha risolto il problema: x + f(x).

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/18-resnet/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/resnet)

## A cosa serve

Devi riconoscere cinque cartelli stradali da foto minuscole, storte e a volte quasi buie.

![Due foto per ognuno dei cinque cartelli](figures/signs.it.svg)

*Sono immagini generate dal codice della lezione, con luce, sfondo e disturbo diversi ogni volta.*

Una rete piccola, da 6 layer, risponde quasi sempre giusto. Il ragionamento viene da sé: con più layer si possono riconoscere forme più complicate, quindi con 34 andrà ancora meglio.

Invece crolla. E non sulle foto nuove: sbaglia sulle **stesse foto con cui si è addestrata**. Il 100% di risposte giuste diventa 78%.

È strano, se ci pensi. La rete da 34 layer potrebbe copiare quella da 6 e lasciare gli altri 28 senza far niente. Farebbe almeno altrettanto bene. Eppure il training non trova quella soluzione.

Nel 2015 questo era il muro contro cui sbatteva la computer vision. Lo ha abbattuto un'idea che sta in una riga:

```python
output = x + f(x)
```

Oggi quella riga è in quasi tutte le reti: ResNet, transformer, modelli che generano immagini. In questa lezione vedi il problema con i tuoi occhi, lo risolvi, e costruisci una ResNet completa.

## Come funziona

### Non è overfitting

Quando una rete grande va male, il primo sospetto è l'**overfitting**: ha imparato a memoria gli esempi e non sa generalizzare. Ma in quel caso andrebbe benissimo sul training e male sul test. Qui va male **sul training**. Non ha imparato troppo, ha imparato troppo poco.

Il problema è quindi l'ottimizzazione: la soluzione buona esiste, ma il gradient descent non ci arriva. Per capire perché, guardiamo che cosa succede ai numeri dentro una rete profonda. Succedono due cose.

### Primo problema: i numeri scappano

Ogni layer moltiplica i valori che riceve per i suoi pesi. Se in media li ingrandisce di 1,3 volte, dopo 30 layer sono cresciuti di $1{,}3^{30} \approx 2.600$ volte. Se li rimpicciolisce a 0,7, dopo 30 layer è rimasto $0{,}7^{30} \approx 0{,}00002$. In entrambi i casi il training non va da nessuna parte.

La **batch norm** (*batch normalization*) rimette ordine dopo ogni convoluzione. Per ogni canale calcola media $\mu$ e varianza $\sigma^2$ su tutte le foto del batch e tutte le posizioni, poi:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \qquad y = \gamma\,\hat{x} + \beta$$

- la prima formula porta il canale a media 0 e ampiezza 1. Il piccolo $\varepsilon$ evita di dividere per zero;
- la seconda lascia alla rete la libertà di cambiare scala: $\gamma$ e $\beta$ sono due numeri imparati, uno per canale.

![Batch norm: tre canali su scale molto diverse finiscono sulla stessa](figures/norm.it.svg)

*Ogni curva mostra come sono distribuiti i valori di un canale.*

C'è una domanda a cui rispondere: in produzione arriva una foto sola, su quale batch si calcola la media? Su nessuno. Durante il training la batch norm tiene da parte una **media accumulata** di quelle viste, e in valutazione usa quella. È il motivo per cui PyTorch ha due modalità, `model.train()` e `model.eval()`. Dimenticarsene è uno degli errori più comuni di tutta la computer vision, e tra poco vedrai che effetto fa.

### Secondo problema: ogni layer rimescola tutto

Con la batch norm le reti da 20 layer si addestrano, ma quelle da 34 continuano a peggiorare. Perché?

Pensa al gioco del telefono senza fili. Ogni persona sente una frase e la ripete, e basta che ognuno la cambi un po' perché dopo trenta passaggi non ne resti niente. Ogni layer fa lo stesso: riceve dei valori e ne produce di **completamente nuovi**. Per lasciar passare l'informazione così com'è dovrebbe imparare a copiarla con precisione, e partendo da pesi a caso è difficile.

Vale anche al ritorno. Il gradiente dice a ogni layer come correggersi, e per arrivare al primo deve attraversare tutti gli altri. Per la chain rule, a ogni passaggio viene moltiplicato.

### La scorciatoia

L'idea della **residual connection** è di non chiedere al blocco il risultato, ma solo la **correzione** da aggiungere all'ingresso.

![Un blocco residuo: l'ingresso si somma all'uscita di due convoluzioni](figures/block.it.svg)

*"Residuo" è quello che manca per arrivare al risultato: uscita meno ingresso.*

È la differenza tra riscrivere un testo a memoria e correggerlo a penna. Se il testo va già bene, chi corregge non scrive niente.

- **All'andata:** se il blocco non serve, basta che $f(x)$ sia zero. Portare dei pesi vicino a zero è molto più facile che imparare a copiare.
- **Al ritorno:** la derivata di $x + f(x)$ rispetto a $x$ è

$$\frac{\partial}{\partial x}\bigl(x + f(x)\bigr) = 1 + f'(x)$$

Quell'1 cambia tutto. Anche se $f'(x)$ è piccolissima, il gradiente passa lo stesso, perché ha una strada in cui nessuno lo moltiplica.

### Quando le forme non coincidono

Per sommare $x$ e $f(x)$ devono avere la stessa forma. Se il blocco dimezza il lato o raddoppia i canali, anche la scorciatoia va adattata. Si usa una convoluzione **1 × 1**: guarda un pixel alla volta, quindi non cerca forme, si limita a ricombinare i canali. Con stride 2 dimezza anche il lato.

### Una ResNet intera

Una **ResNet** (*residual network*) è fatta di blocchi raggruppati in **stadi**. Dentro uno stadio la forma non cambia. Passando al successivo il lato si dimezza e i canali raddoppiano.

![L'immagine si rimpicciolisce e i canali aumentano, finché resta un vettore](figures/stages.it.svg)

*La versione che costruisci in questa lezione: tre stadi da due blocchi.*

Perché raddoppiare i canali? A ogni riduzione le posizioni diventano un quarto. Si perde precisione sul *dove*, e in cambio si dà più spazio al *che cosa*: nei primi stadi bastano pochi canali per bordi e colori, negli ultimi ne servono molti per ruote, scritte, facce.

La parte fino al vettore finale si chiama **backbone**, spina dorsale. È quella che si riusa: lo stesso backbone può classificare, trovare oggetti o disegnarne i contorni, cambiando solo l'ultimo pezzo, la **head**.

## Scriviamo il codice

### Passo 1: le foto

Disegniamo i cartelli con qualche disuguaglianza: un cerchio è `x² + y²` minore di un raggio, un rombo è `|x| + |y| < 1`. Dimensione, posizione, sfondo e luce cambiano ogni volta. 2.000 foto per il training e 1.000 per il test.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

SIZE = 24
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
NAMES = ["yield", "danger", "stop", "no entry", "priority"]

def sign(kind):
    """One road sign, a little moved, resized, faded and noisy"""
    r = 7 + 3 * torch.rand(())
    cy, cx = SIZE / 2 + 4 * (torch.rand(2) - 0.5)
    y, x = (yy - cy) / r, (xx - cx) / r
    up = (y < 0.8) & (y > 2.2 * x.abs() - 1)                     # triangle, point up
    down = (-y < 0.8) & (-y > 2.2 * x.abs() - 1)
    eight = (x.abs() < 0.9) & (y.abs() < 0.9) & (x.abs() + y.abs() < 1.27)
    disc, bar = x ** 2 + y ** 2 < 0.9, (y.abs() < 0.2) & (x.abs() < 0.65)
    letters = (y.abs() < 0.3) & (x.abs() < 0.7) & (((x + 0.7) / 0.2).floor() % 2 == 0)
    shape = [down, up, eight, disc, x.abs() + y.abs() < 1][kind]
    inner = [(-y < 0.55) & (-y > 2.2 * x.abs() - 0.5), (y < 0.55) & (y > 2.2 * x.abs() - 0.5),
             letters, bar, x.abs() + y.abs() < 0.6][kind]
    red = torch.tensor([0.8, 0.1, 0.1]); white = torch.tensor([0.9, 0.9, 0.9])
    img = torch.rand(3)[:, None, None] * torch.ones(3, SIZE, SIZE)          # any background
    img = torch.where(shape, (white if kind == 4 else red)[:, None, None], img)
    fill = torch.tensor([0.9, 0.75, 0.1]) if kind == 4 else white
    img = torch.where(inner, fill[:, None, None], img)
    return img * (0.3 + 0.9 * torch.rand(())) + 0.15 * torch.randn(3, SIZE, SIZE)

def album(n):
    y = torch.randint(0, 5, (n,))
    return torch.stack([sign(k) for k in y.tolist()]), y

X, y = album(2000)
X_test, y_test = album(1000)
print("photos", tuple(X.shape), "| signs", NAMES)
```
```text
photos (2000, 3, 24, 24) | signs ['yield', 'danger', 'stop', 'no entry', 'priority']
```

### Passo 2: la batch norm

Le due formule, riga per riga. `(0, 2, 3)` vuol dire: fai la media su foto, righe e colonne, e tieni separati i canali.

```python
def batch_norm(x, gamma, beta, eps=1e-5):
    """x (photos, channels, H, W): bring each channel to mean 0 and spread 1, then let it move"""
    mean = x.mean((0, 2, 3), keepdim=True)
    var = x.var((0, 2, 3), keepdim=True, unbiased=False)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta

wild = 50 * torch.randn(16, 4, 12, 12) + 200                     # numbers far too large
calm = batch_norm(wild, 1.0, 0.0)
print(f"before: mean {wild.mean():.0f}, spread {wild.std():.0f}")
print(f"after:  mean {abs(calm.mean()):.0f}, spread {calm.std():.0f}")
print("same as PyTorch:", torch.allclose(calm, nn.BatchNorm2d(4)(wild), atol=1e-4))
```
```text
before: mean 201, spread 50
after:  mean 0, spread 1
same as PyTorch: True
```

### Passo 3: più layer, risultati peggiori

`Block` contiene due convoluzioni. Per ora lo usiamo senza scorciatoia. `tower` ne mette in fila quanti vogliamo, tutti della stessa larghezza, così l'unica differenza tra le reti è la profondità.

```python
class Block(nn.Module):
    """Two convolutions, with or without the shortcut"""
    def __init__(self, inside, outside, stride=1, shortcut=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(outside)
        self.conv2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(outside)
        self.shortcut = shortcut
        self.adapt = nn.Identity()
        if shortcut and (stride != 1 or inside != outside):      # x and f(x) must have one shape
            self.adapt = nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False),
                                       nn.BatchNorm2d(outside))

    def forward(self, x):
        f = self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x)))))
        return F.relu(self.adapt(x) + f) if self.shortcut else F.relu(f)

def tower(depth, shortcut, width=16):
    """A network with `depth` layers, all of the same width"""
    start = [nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
    blocks = [Block(width, width, shortcut=shortcut) for _ in range((depth - 2) // 2)]
    return nn.Sequential(*start, *blocks,
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 5))

def train(net, epochs=6, lr=3e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(X)).split(64):
            loss = F.cross_entropy(net(X[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

@torch.no_grad()
def accuracy(net, X, y):
    return (net(X).argmax(1) == y).float().mean().item()

def compare(shortcut, depths=(6, 18, 34)):
    for depth in depths:
        torch.manual_seed(0)
        net = train(tower(depth, shortcut))
        print(f"{depth:>2} layers | training {accuracy(net, X, y):.0%}",
              f"| test {accuracy(net, X_test, y_test):.0%}")

compare(shortcut=False)
```
```text
 6 layers | training 100% | test 98%
18 layers | training 97% | test 96%
34 layers | training 78% | test 76%
```

Leggi la colonna del training. La rete da 34 layer ha quasi sei volte i layer della prima, e sbaglia una foto su cinque tra quelle che ha già visto.

### Passo 4: la stessa rete, con la scorciatoia

Cambia una sola cosa: `F.relu(x + f)` al posto di `F.relu(f)`.

```python
compare(shortcut=True)
```
```text
 6 layers | training 97% | test 97%
18 layers | training 100% | test 98%
34 layers | training 99% | test 99%
```

![Risposte giuste sulle foto di training, con reti sempre più profonde](figures/depth.it.svg)

*La profondità smette di fare danni.*

Stesso numero di pesi, stesso tempo, stesse foto. Con 6 layer la differenza non c'è, perché il problema non esiste ancora. Con 34 si passa dal 78% al 99%.

Un'avvertenza da persona onesta: i numeri esatti cambiano con il caso. Rifacendo la prova con altri due seed, la rete da 34 senza scorciatoia ha fatto 60% e 80%, quella con la scorciatoia 99% e 100%. Il disegno generale resta lo stesso.

### Passo 5: guardare il gradiente

Controlliamo la spiegazione, invece di fidarci. Prendiamo due reti appena create, facciamo un solo backward e misuriamo quanto è grande il gradiente in ogni blocco.

```python
def signal(shortcut, depth=34):
    """How strongly the first block hears the error, compared with the last one"""
    torch.manual_seed(0)
    net = tower(depth, shortcut)
    F.cross_entropy(net(X[:64]), y[:64]).backward()
    blocks = [m for m in net if isinstance(m, Block)]
    return [m.conv1.weight.grad.norm().item() for m in blocks]

for shortcut in (False, True):
    g = signal(shortcut)
    print(f"shortcut {shortcut!s:<5} | gradient: first block {g[0]:.3f}, last {g[-1]:.3f}",
          f"| ratio {g[0] / g[-1]:.0f}")

lazy = Block(16, 16)
nn.init.zeros_(lazy.norm2.weight)                                # f(x) = 0
x = torch.rand(2, 16, 12, 12)
print("a block that has learned nothing passes x through:", torch.equal(lazy(x), x))
```
```text
shortcut False | gradient: first block 21.726, last 0.153 | ratio 142
shortcut True  | gradient: first block 1.367, last 0.412 | ratio 3
a block that has learned nothing passes x through: True
```

![Grandezza del gradiente in ogni blocco di una rete da 34 layer](figures/gradient.it.svg)

*La scala verticale va di dieci in dieci volte.*

Senza scorciatoia il primo blocco riceve un gradiente 142 volte più grande dell'ultimo. Qui cresce; in reti senza batch norm spesso succede il contrario e svanisce. Il guaio è lo stesso: un learning rate giusto per un layer è sbagliato per l'altro. Con la scorciatoia il rapporto è 3.

L'ultima riga verifica l'altra promessa. Se il blocco non ha imparato niente ($\gamma = 0$, quindi $f(x) = 0$), l'ingresso esce identico. Una rete profonda può partire comportandosi come una corta, e usare gli altri layer solo se servono.

### Passo 6: una ResNet completa

Tre stadi da due blocchi. All'inizio del secondo e del terzo lo stride 2 dimezza il lato, e la scorciatoia si adatta da sola con la convoluzione 1 × 1.

```python
def resnet(widths=(16, 32, 64), blocks=2):
    layers = [nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
    inside = widths[0]
    for stage, width in enumerate(widths):
        for b in range(blocks):
            stride = 2 if stage > 0 and b == 0 else 1            # each new stage halves the side
            layers.append(Block(inside, width, stride))
            inside = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(inside, 5))

torch.manual_seed(0)
net = resnet()
x = X[:1]
for layer in net:
    x = layer(x)
    if isinstance(layer, (Block, nn.Linear)):
        print(f"{type(layer).__name__:<7}{tuple(x.shape[1:])}")
print(f"{sum(p.numel() for p in net.parameters()):,} numbers to learn")
```
```text
Block  (16, 24, 24)
Block  (16, 24, 24)
Block  (32, 12, 12)
Block  (32, 12, 12)
Block  (64, 6, 6)
Block  (64, 6, 6)
Linear (5,)
174,933 numbers to learn
```

### Passo 7: il risultato, cartello per cartello

Una sola percentuale nasconde troppo. Guardiamo ogni cartello e con che cosa viene confuso.

```python
train(net)
print(f"training {accuracy(net, X, y):.1%} | test {accuracy(net, X_test, y_test):.1%}")
with torch.no_grad():
    guess = net(X_test).argmax(1)
for k, name in enumerate(NAMES):
    mine = y_test == k
    wrong = guess[mine & (guess != y_test)]
    worst = NAMES[wrong.mode().values] if len(wrong) else "nothing"
    print(f"{name:<9} right {(guess[mine] == k).float().mean():6.1%} | mostly taken for {worst}")
```
```text
training 99.5% | test 98.4%
yield     right  98.0% | mostly taken for stop
danger    right  98.0% | mostly taken for stop
stop      right 100.0% | mostly taken for nothing
no entry  right  98.0% | mostly taken for stop
priority  right  97.9% | mostly taken for yield
```

Gli errori sono 16 su 1.000, e 10 cadono nel quarto di foto più scure: quelle in cui faresti fatica anche tu.

### Passo 8: il tranello di eval()

Il modello è montato su un'auto. I fotogrammi arrivano di seguito, quindi in un gruppo di 16 c'è sempre lo stesso cartello. Che cosa cambia se ci si dimentica `eval()`?

```python
@torch.no_grad()
def one_sign_at_a_time(net):
    """Photos arrive as in a video: 16 frames in a row of the same sign"""
    right = [(net(X_test[y_test == k][:16]).argmax(1) == k).float() for k in range(5)]
    return torch.cat(right).mean().item()

state = {name: value.clone() for name, value in net.state_dict().items()}
net.eval()
print(f"eval():  {one_sign_at_a_time(net):.0%} right")
net.train()
print(f"train(): {one_sign_at_a_time(net):.0%} right, same weights and same photos")
net.load_state_dict(state)                                       # it had even changed the averages
net.eval()
```
```text
eval():  100% right
train(): 30% right, same weights and same photos
```

Dal 100% al 30%, senza toccare un peso. In modalità training la batch norm calcola la media sul gruppo che ha davanti. Con 16 cartelli uguali, quello che hanno in comune, cioè proprio la forma del cartello, finisce nella media e viene **sottratto**.

E c'è un danno in più: in quella modalità anche solo guardare le foto aggiorna le medie accumulate. Per questo prima abbiamo salvato lo stato e poi lo abbiamo ripristinato.

Per eseguirlo: `python learn.py run 18`.

## In produzione

### Non scriverla, scaricala

In un progetto vero parti da un backbone già addestrato su milioni di immagini. La libreria `timm` ne contiene centinaia, con la stessa interfaccia:

```python
import timm, torch

model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=5).eval()
config = timm.data.resolve_model_data_config(model)
prepare = timm.data.create_transform(**config, is_training=False)   # the preprocessing it was trained with
with torch.inference_mode():
    scores = model(prepare(photo)[None]).softmax(1)
```

Con `num_classes=5` la libreria toglie la head originale e ne mette una nuova, ancora da addestrare. Come si fa bene è il tema della lezione sul transfer learning.

### Quale scegliere

| Famiglia | Punto di forza | Quando sceglierla |
|---|---|---|
| **ResNet-50** | Semplice, supportata ovunque | Il punto di partenza e di confronto |
| **ConvNeXt** | Una ResNet aggiornata con le idee dei transformer | Vuoi più precisione e hai una GPU |
| **EfficientNet** | Molta precisione con pochi parametri | Memoria limitata |
| **MobileNet** | Convoluzioni separabili, molto leggera | Telefoni e dispositivi piccoli |
| **Vision transformer** | Ottimo con pre-training enormi | Lo vedrai nel modulo 5 |

Le ResNet da 50 layer in su usano un blocco un po' diverso, il **bottleneck**: una 1 × 1 riduce i canali, una 3 × 3 lavora su quelli ridotti, un'altra 1 × 1 li riporta al numero iniziale. Costa meno a parità di canali.

### Misura il tempo, non le operazioni

Il numero di operazioni inganna: due modelli con le stesse operazioni possono avere tempi molto diversi, perché conta come l'hardware le esegue e quanto si muovono i dati in memoria. Misura sul dispositivo finale, con la risoluzione vera, dopo qualche giro di riscaldamento, e guarda anche i casi lenti oltre alla media.

### Un trucco del deploy

In valutazione la batch norm usa numeri fissi: una moltiplicazione e una somma per canale. Quindi si può **fondere** nella convoluzione che la precede, cambiandone i pesi. Il risultato è identico, con un layer in meno. Lo fanno quasi tutti gli strumenti di esportazione, e lo scriverai tu nell'esercizio della repo.

### Batch piccoli

Con 2 foto per batch, media e varianza sono stime pessime. Capita con immagini molto grandi, per esempio nell'object detection. Le soluzioni sono due: tenere congelate le statistiche di un backbone già addestrato, oppure usare la **group norm**, che calcola la media dentro la singola foto e non dipende dalle altre.

## Errori tipici

- **Dimenticare `model.eval()`.** Lo hai visto: stessi pesi, risultati disastrosi. Se il risultato di una foto cambia a seconda delle altre nel batch, la causa è questa.
- **Congelare i pesi ma non la batch norm.** Le medie accumulate si aggiornano senza gradienti. Il modello "congelato" cambia comunque, finché non lo metti in `eval()`.
- **Ridurre troppo presto.** Le ResNet classiche dimezzano due volte prima ancora del primo blocco. Un difetto largo 6 pixel lì diventa un pixel e mezzo.
- **Sommare forme sbagliate.** Se cambi canali o stride senza adattare la scorciatoia hai un errore, nel caso fortunato. In quello sfortunato il broadcasting somma lo stesso e non te ne accorgi.
- **Profondità come prima mossa.** Se il modello sbaglia, prima guarda le foto sbagliate, i dati e la risoluzione. Altri layer sono quasi sempre l'ultima cosa da provare.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Batch norm | Riporta ogni canale a media 0 e ampiezza 1, poi lascia alla rete la scala |
| Media accumulata | La media vista nel training, usata in valutazione |
| Residual connection | La scorciatoia che somma l'ingresso all'uscita del blocco |
| Residuo | La correzione f(x) che il blocco aggiunge |
| Blocco | Due o tre convoluzioni con la loro scorciatoia |
| Stadio | Un gruppo di blocchi alla stessa risoluzione |
| Convoluzione 1 × 1 | Ricombina i canali di un pixel, senza guardare i vicini |
| Bottleneck | Un blocco che riduce i canali, lavora e li riporta su |
| Backbone | La parte che trasforma l'immagine in feature |
| Head | L'ultimo pezzo, diverso per ogni compito |
| Group norm | Una normalizzazione che non dipende dal batch |

## Esercizio: Fondere la batch norm nella convoluzione

In valutazione la batch norm è solo una moltiplicazione e una somma per canale. Puoi incorporarla nella convoluzione che la precede: stesso risultato, un layer in meno. È quello che fanno gli strumenti di deploy.

- **`fuse`** crea una nuova convoluzione che dà lo stesso risultato delle due insieme. *Suggerimento: moltiplica i pesi di ogni kernel per `gamma / sqrt(var + eps)`, poi ricava il bias sostituendo nella formula.*
- **`fuse_all`** cerca le coppie dentro un modello e le sostituisce. *Suggerimento: al posto della batch norm metti `nn.Identity()`, così gli indici non cambiano.*
- **`stage_plan`** elenca i blocchi di una ResNet e dice quali hanno bisogno di adattare la scorciatoia. *Suggerimento: serve solo quando cambiano lo stride o i canali.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 18
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Quanti pesi ha una convoluzione 3 × 3 da 256 a 256 canali? E un bottleneck che scende a 64 canali e risale? *Suggerimento: somma una 1 × 1, una 3 × 3 e un'altra 1 × 1, senza bias.*
2. **Senza batch norm.** Sostituisci la batch norm con `nn.Identity()` e rifai i passi 3 e 4. Quale delle due reti ne soffre di più? *Suggerimento: prova anche un learning rate più basso.*
3. **Partire da zero.** Metti a zero `norm2.weight` in tutti i blocchi della rete da 34 layer prima del training. Impara più in fretta? *Suggerimento: stampa la loss a ogni epoca.*
4. **Le foto scure.** Dividi il test in foto chiare e scure e misura l'accuracy sui due gruppi. *Suggerimento: usa la media dei pixel di ogni foto e tagliala alla mediana.*

**Hai finito quando** hai addestrato su CIFAR-10 una rete da 20 layer e una da 56, con e senza residual connection, e il tuo grafico mostra che solo la rete profonda senza scorciatoia ha un errore di *training* più alto.

## Mettiti alla prova

**1. Una rete da 34 layer sbaglia più di una da 6 anche sulle foto di training. È overfitting?**

- **A.** Sì, ha troppi parametri
- **B.** Sì, serve più data augmentation
- **C.** No: con l'overfitting andrebbe benissimo sul training. Qui non riesce nemmeno a imparare

<details>
<summary>Risposta</summary>

**C.** Sbagliare sul training vuol dire che l'ottimizzazione non ha funzionato, non che la rete ha imparato a memoria.

</details>

**2. In un blocco residuo, che cosa devono imparare le due convoluzioni se l'ingresso va già bene?**

- **A.** A copiare l'ingresso, pixel per pixel
- **B.** A produrre zero
- **C.** A produrre uno

<details>
<summary>Risposta</summary>

**B.** L'uscita è x + f(x). Con f(x) = 0 il blocco lascia passare x senza toccarlo, ed è una cosa facile da imparare.

</details>

**3. Perché alcune scorciatoie contengono una convoluzione 1 × 1?**

- **A.** Perché x e f(x) devono avere la stessa forma per essere sommati
- **B.** Per vedere più lontano
- **C.** Per togliere il rumore

<details>
<summary>Risposta</summary>

**A.** Quando il blocco dimezza il lato o cambia i canali, anche x va portato a quella forma.

</details>

**4. Il modello va bene nei test, ma sul video di una telecamera dà risposte assurde. Che cosa controlli per prima cosa?**

- **A.** Che la telecamera sia a colori
- **B.** Che qualcuno abbia chiamato `model.eval()`
- **C.** Che il learning rate sia abbastanza basso

<details>
<summary>Risposta</summary>

**B.** In modalità training la batch norm usa la media delle foto nel batch. Con 16 fotogrammi quasi uguali la media è tutta sbilanciata.

</details>

**5. Quale modello scegli per un telefono?**

- **A.** Quello con meno parametri sulla carta
- **B.** Quello più recente
- **C.** Quello più veloce tra quelli abbastanza precisi, misurato su quel telefono

<details>
<summary>Risposta</summary>

**C.** Parametri e operazioni non dicono quanto tempo ci mette: dipende da come l'hardware esegue ogni layer.

</details>

## Per approfondire

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545)
- [timm: PyTorch Image Models](https://huggingface.co/docs/timm)

---

[← 17. Reti convoluzionali: riconoscere una cosa ovunque si trovi](../17-convolutions/README.it.md) &nbsp;·&nbsp; [19. Data augmentation: insegnare che cosa non conta →](../19-image-augmentation/README.it.md)
