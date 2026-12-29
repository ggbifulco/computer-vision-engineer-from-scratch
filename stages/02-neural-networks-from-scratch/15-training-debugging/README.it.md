[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# La rete non impara: come trovare il problema

Le reti neurali si rompono in silenzio: nessun errore, solo un modello mediocre. Impari sei controlli da fare sempre nello stesso ordine, e li metti alla prova su cinque reti difettose.

[English](README.md) · Italiano &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/15-training-debugging/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging)

## A cosa serve

Dimentichi una parentesi e Python si ferma, indicandoti la riga. Sbagli qualcosa in una rete neurale e **non succede niente**. Il training parte, la loss scende un po', alla fine hai un modello che indovina 7 volte su 10. E tu pensi: "Forse servono più dati".

Forse. Oppure le etichette sono sfasate di una riga, la normalizzazione è diversa tra training e validation, un layer non riceve nessuna correzione. La rete è così brava ad adattarsi che impara qualcosa *nonostante* il difetto, e così lo nasconde.

Chi ha poca esperienza cambia cose a caso: un altro optimizer, più layer, un learning rate diverso. Può andare avanti settimane. Chi ha esperienza segue sempre la stessa lista, dal controllo che costa meno a quello che costa di più, e si ferma al primo che non passa.

In questa lezione costruirai quella lista. Useremo cifre scritte a mano, vere, e reti rotte apposta. Imparerai:

- a sapere quanto deve valere la loss **prima** di cominciare;
- a usare otto esempi per scoprire un difetto in pochi secondi;
- a leggere i gradienti layer per layer;
- a capire dalle curve se servono più dati o una rete più grande.

## Come funziona

### La lista, dal controllo più economico

![I sei controlli in ordine](figures/ladder.it.svg)

*I primi quattro richiedono pochi minuti. Fai partire un training lungo solo quando passano tutti.*

### 1. Guarda i dati come li vede la rete

Non il file originale: quello che arriva al primo layer, **dopo** il ritaglio, la normalizzazione e tutto il resto. Con la sua etichetta accanto.

![Dieci cifre come le vede la rete](figures/digits.it.svg)

*Se sotto la figura di un 6 ci fosse scritto 2, lo vedresti in un secondo. Nessuna metrica te lo direbbe.*

Guarda almeno venti esempi presi a caso. Controlla anche il valore minimo e massimo e quanti esempi ha ogni classe. Molti dei problemi che si incontrano in pratica finiscono qui.

### 2. La prima loss ha un valore previsto

Una rete appena nata non sa niente, quindi dovrebbe dare la stessa probabilità a tutte le $K$ classi. La cross-entropy è il logaritmo della probabilità data alla risposta giusta, con il segno meno:

$$
L_0 = -\ln\frac{1}{K} = \ln K
$$

Con 10 classi $\ln 10 \approx 2{,}30$, con 2 classi 0,69, con 1.000 classi 6,91. Se il primo valore è molto più **alto**, la rete parte già sicura di risposte sbagliate: di solito i pesi iniziali o i dati in ingresso sono troppo grandi. Se è molto più **basso**, sta succedendo qualcosa di strano: forse la risposta è finita tra gli ingressi.

### 3. Imparare a memoria otto esempi

Prendi un solo batch minuscolo e addestra la rete solo su quello, senza dropout né altri freni. La loss deve scendere quasi a zero. Imparare a memoria è facile: con migliaia di pesi e otto esempi deve riuscirci chiunque.

Se non ci riesce, il problema è **nel codice**. Non nei dati, non nella dimensione della rete, non nella pazienza. È il controllo con il miglior rapporto tra costo e informazione che esista.

### 4. A tutti arriva una correzione?

Dopo `backward()` ogni peso ha un gradiente. Guardane la dimensione media, layer per layer. Due situazioni sono sospette.

**Un layer con gradiente zero.** Non impara nulla. Forse un `detach()` ha tagliato il collegamento, forse quel layer non è mai usato.

**Gradienti che si spengono verso l'inizio.** Tornando indietro, la chain rule moltiplica un numero per ogni layer. Se quei numeri sono piccoli, il prodotto crolla. La pendenza della sigmoide vale al massimo 0,25, quindi dopo $n$ layer il segnale è al più

$$
0{,}25^{\,n}
\qquad\text{per esempio}\qquad
0{,}25^{7} \approx 0{,}00006
$$

(moltiplicato per l'effetto dei pesi). Si chiamano **vanishing gradients**.

![I gradienti layer per layer con sigmoide e ReLU](figures/grads.it.svg)

*Con la sigmoide il primo layer riceve un segnale un milione di volte più debole dell'ultimo. Con ReLU la linea è molto più piatta.*

Per questo le reti moderne usano ReLU e le sue varianti, una **inizializzazione** studiata, layer di normalizzazione e **collegamenti residui**, scorciatoie che portano il segnale indietro senza attenuarlo.

### 5. Il passo è della misura giusta?

Il learning rate si giudica guardando di quanto cambiano i pesi a ogni step, rispetto a quanto sono grandi:

$$
r = \frac{\lVert \Delta w \rVert}{\lVert w \rVert}
$$

$\lVert w \rVert$ è la lunghezza del vettore dei pesi, $\Delta w$ la modifica appena fatta. Un ordine di grandezza comune è **un millesimo**. Molto meno, e la rete dorme. Molto di più, e rischia di rompersi. È un'indicazione, non una legge: le reti piccole sopportano passi più lunghi.

![La loss al variare del learning rate](figures/lr.it.svg)

*La zona buona è larga, ma finisce con uno scalino: appena oltre, il training si rompe.*

### 6. Solo adesso, le curve

Se tutto il resto passa, il codice è sano e ha senso ragionare sulle curve.

![Le quattro forme tipiche](figures/shapes.it.svg)

*Impara a riconoscerle: ognuna chiede una cura diversa.*

| Che cosa vedi | Che cosa vuol dire | Che cosa provi |
|---|---|---|
| Due curve basse e vicine | Va bene | Niente, o qualche rifinitura |
| Training basso, validation alta | **Overfitting**: ha imparato a memoria | Più dati, data augmentation, dropout, weight decay |
| Entrambe alte e vicine | **Underfitting**: la rete è troppo semplice | Rete più grande, più epoche, feature migliori |
| Ferme al valore iniziale | Non impara | Torna al punto 1 |

Aggiungere dati a una rete troppo semplice non serve. Ingrandire una rete che impara a memoria peggiora le cose. Prima la diagnosi, poi la cura.

## Scriviamo il codice

### Passo 1: guardare

`load_digits` contiene 1.797 cifre scritte a mano, piccole: 8 pixel per 8. Stampiamo la prima con dei caratteri, esattamente come arriva alla rete.

```python
import math, torch
from sklearn.datasets import load_digits
from torch import nn
torch.manual_seed(0)

digits = load_digits()                                     # 1,797 handwritten digits, 8 x 8 pixels
X = torch.tensor(digits.data, dtype=torch.float32) / 16    # from 0-16 to 0-1
y = torch.tensor(digits.target)
order = torch.randperm(len(X))
X, y = X[order], y[order]
Xtr, ytr, Xva, yva = X[:1200], y[:1200], X[1200:], y[1200:]

for row in Xtr[0].view(8, 8):                              # exactly what the network receives
    print("".join(" .:*#"[int(v * 4)] * 2 for v in row))
print("label:", ytr[0].item(), "  smallest and largest pixel:", X.min().item(), X.max().item())
print("examples per class:", torch.bincount(ytr).tolist())
```
```text
      ::**
    ::**::
    ##
    **
  ..**  ..::
    ******::**
    ::##....**
      ::****::
label: 6   smallest and largest pixel: 0.0 1.0
examples per class: [125, 121, 125, 124, 113, 124, 119, 117, 113, 119]
```

È un 6, e l'etichetta dice 6. I pixel vanno da 0 a 1. Le classi hanno più o meno lo stesso numero di esempi. Bastano dieci secondi, e tre possibili guai sono già esclusi.

Nota la riga `X, y = X[order], y[order]`: ingressi ed etichette si mescolano con **lo stesso** ordine. Più avanti vedremo che cosa succede altrimenti.

### Passo 2: la prima loss

Una rete sana e una con i pesi dell'ultimo layer 50 volte più grandi.

```python
loss_fn = nn.CrossEntropyLoss()

def network(scale=1.0):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    with torch.no_grad():
        net[2].weight *= scale                             # scale 1 is what PyTorch does
    return net

print(f"ten classes at random: ln 10 = {math.log(10):.2f}")
for scale in (1, 50):
    print(f"scale {scale:2d}: first loss {loss_fn(network(scale)(Xtr), ytr).item():.2f}")
```
```text
ten classes at random: ln 10 = 2.30
scale  1: first loss 2.31
scale 50: first loss 8.77
```

La rete sana parte da 2,31, quasi esattamente $\ln 10$. L'altra da 8,77: prima di imparare qualcosa dovrà disimparare le proprie certezze.

### Passo 3: otto immagini a memoria

`memorise` addestra per 200 step sempre sulle stesse otto cifre. Proviamo la rete sana e una con un errore molto comune: la softmax applicata dentro il modello, quando la loss la applica già.

```python
def memorise(net, x, y, steps=200, lr=1e-2):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return loss.item()

print(f"8 images, healthy network: {memorise(network(), Xtr[:8], ytr[:8]):.4f}")

class WithSoftmax(nn.Module):                              # a classic slip: softmax twice
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net(x).softmax(1)

print(f"8 images, softmax twice:   {memorise(WithSoftmax(), Xtr[:8], ytr[:8]):.4f}")
```
```text
8 images, healthy network: 0.0002
8 images, softmax twice:   1.4612
```

La prima arriva a 0,0002. La seconda si ferma a 1,46 e non può scendere oltre. Il motivo è nei numeri: dopo la prima softmax tutti i punteggi stanno tra 0 e 1, quindi la seconda non può mai essere davvero sicura. La loss minima possibile è $\ln(1 + 9/e) \approx 1{,}46$.

In un training normale avresti visto una loss che scende e un'accuracy discreta. Qui il difetto salta fuori in un secondo.

### Passo 4: i gradienti layer per layer

Otto layer uno dopo l'altro, prima con la sigmoide e poi con ReLU. `:.0e` scrive i numeri in forma compatta: `1e-08` vuol dire 0,00000001.

```python
def deep(activation):
    torch.manual_seed(0)
    layers = [nn.Linear(64, 32), activation()]
    for _ in range(6):
        layers += [nn.Linear(32, 32), activation()]
    return nn.Sequential(*layers, nn.Linear(32, 10))

def gradients(net):
    net.zero_grad()
    loss_fn(net(Xtr[:256]), ytr[:256]).backward()
    return [p.grad.abs().mean().item() for name, p in net.named_parameters() if "weight" in name]

for activation in (nn.Sigmoid, nn.ReLU):
    print(f"{activation.__name__:8s}", " ".join(f"{g:.0e}" for g in gradients(deep(activation))))
```
```text
Sigmoid  1e-08 9e-08 5e-07 4e-06 2e-05 2e-04 1e-03 2e-02
ReLU     1e-05 1e-05 1e-05 9e-06 1e-05 6e-05 9e-05 5e-04
```

Leggi la prima riga da destra a sinistra, il verso in cui viaggia la correzione: 0,02, poi 0,001, e così via fino a 0,00000001. I primi layer, quelli che guardano i pixel, resteranno quasi come sono nati. Con ReLU la differenza tra il primo e l'ultimo è di 50 volte, non di un milione.

### Passo 5: quattro learning rate

Per ognuno facciamo 100 step e misuriamo il rapporto $r$ e la loss sulla validation.

```python
def ratios(lr, steps=100):
    net = network()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    for step in range(steps):
        rows = torch.randint(0, 1200, (64,))
        optimizer.zero_grad()
        loss_fn(net(Xtr[rows]), ytr[rows]).backward()
        before = net[0].weight.detach().clone()
        optimizer.step()
    change = (net[0].weight - before).norm() / before.norm()
    return change.item(), loss_fn(net(Xva), yva).item()

print("learning rate   change per step   validation loss")
for lr in (0.0001, 0.01, 0.3, 30):
    change, loss = ratios(lr)
    print(f"{lr:13g}   {change:15.1e}   {loss:15.2f}")
```
```text
learning rate   change per step   validation loss
       0.0001           6.1e-06              2.30
         0.01           5.6e-04              2.24
          0.3           1.1e-02              0.32
           30           0.0e+00              8.34
```

- **0,0001**: ogni step cambia i pesi di 6 parti su un milione. La loss è ancora 2,30, come all'inizio. Dorme.
- **0,01**: si muove, ma lentamente.
- **0,3**: 1% per step, e la loss scende a 0,32. È più del famoso millesimo, e in questa rete piccola va benissimo.
- **30**: loss 8,34, e cambiamento **zero**. La rete non è ferma perché ha imparato: è morta. Un passo enorme ha spento tutti i neuroni ReLU, che ora rispondono zero a qualsiasi immagine e non ricevono più gradienti.

### Passo 6: cinque reti, quattro difetti

Mettiamo insieme i controlli su cinque casi: una rete sana, pesi iniziali enormi, softmax doppia, un `detach()` di troppo ed etichette mescolate per conto loro. "Silent tensors" conta i pesi che non ricevono correzione.

```python
def fit(net, x, y, epochs=60, lr=3e-3, zero=True):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    curve = []
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(64):
            if zero: optimizer.zero_grad()
            loss = loss_fn(net(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            curve.append((loss_fn(net(x), y).item(), loss_fn(net(Xva), yva).item()))
    return curve

class Cut(nn.Module):                                      # a detach() in the wrong place
    def __init__(self):
        super().__init__()
        self.net = network()
    def forward(self, x): return self.net[2](torch.relu(self.net[0](x)).detach())

def examine(name, make, answers):
    first = loss_fn(make()(Xtr), answers).item()
    small = memorise(make(), Xtr[:8], answers[:8])
    net = make()
    loss_fn(net(Xtr), answers).backward()
    silent = sum(p.grad is None or not p.grad.any() for p in net.parameters())
    trained = make()
    fit(trained, Xtr, answers, epochs=20)
    hits = (trained(Xva).argmax(1) == yva).float().mean()
    print(f"{name:15s} {first:5.2f}  {small:9.4f}  {silent:14d}  {hits:10.1%}")

print("                first  one batch  silent tensors  validation")
examine("healthy", network, ytr)
examine("bad start", lambda: network(50), ytr)
examine("softmax twice", WithSoftmax, ytr)
examine("detach", Cut, ytr)
examine("shuffled labels", network, ytr[torch.randperm(1200)])
```
```text
                first  one batch  silent tensors  validation
healthy          2.31     0.0002               0       96.8%
bad start        8.77     0.0000               0       96.6%
softmax twice    2.30     1.4612               0       95.6%
detach           2.31     0.0900               2       85.4%
shuffled labels  2.31     0.0008               0        5.9%
```

Leggi la tabella per colonne: ogni controllo scopre un difetto **diverso**.

- La prima loss smaschera solo i pesi enormi.
- Le otto immagini a memoria smascherano la softmax doppia, ferma a 1,46.
- I gradienti smascherano il `detach()`: due tensori non ricevono nulla. La memoria dà solo un indizio debole, 0,09.
- L'ultima colonna, quella che tutti guardano, dà 96,6% e 95,6% a due reti difettose. Penseresti che vadano bene.

E le etichette mescolate? Passano **tutti** i controlli automatici: la rete impara a memoria anche le assurdità. Sulla validation fa 5,9%, peggio che tirare a caso. L'unico modo per capire perché è tornare al passo 1 e guardare.

### Passo 7: leggere le curve

Tre situazioni con codice sano: una rete con due soli neuroni interni, una normale con 60 immagini, una normale con tutte.

```python
def small(width):
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))

curves = {"tiny network": fit(small(2), Xtr, ytr, 80),
          "60 images": fit(small(64), Xtr[:60], ytr[:60], 200),
          "all the images": fit(small(64), Xtr, ytr, 80)}
for name, curve in curves.items():
    print(f"{name:15s} training {curve[-1][0]:.3f}  validation {curve[-1][1]:.3f}")
```
```text
tiny network    training 0.936  validation 0.966
60 images       training 0.008  validation 0.751
all the images  training 0.006  validation 0.094
```

![Le curve delle tre reti](figures/real.it.svg)

*A sinistra la rete è troppo semplice. Al centro impara a memoria. A destra ha tutto quello che le serve.*

La rete minuscola ha due curve alte e quasi uguali: darle altre immagini non cambierebbe nulla. Quella con 60 immagini ha 0,008 da una parte e 0,751 dall'altra: ingrandirla sarebbe inutile, le servono esempi.

Per eseguirlo: `python learn.py run 15`.

## In produzione

### I controlli diventano un test

I passi 2, 3 e 4 durano pochi secondi e girano su CPU. Mettili tra i test automatici del progetto: chi modifica il modello scopre il difetto prima di occupare una GPU per una notte.

```python
def test_model_can_learn():
    model, (x, y) = build_model(), next(iter(train_loader))
    x, y = x[:8], y[:8]
    first = loss_fn(model(x), y)
    assert abs(first.item() - math.log(NUM_CLASSES)) < 0.7, "strange first loss"
    first.backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert not silent, f"no gradient for {silent}"
    assert memorise(model, x, y) < 0.05, "cannot memorise eight examples"
```

Il test parte da un batch del **vero** DataLoader, così controlla anche la preparazione dei dati.

### Che cosa registrare durante un training lungo

| Ogni quanto | Che cosa | Che cosa ti dice |
|---|---|---|
| Ogni 10-50 step | Loss, learning rate, norma dei gradienti | Se sta per rompersi |
| Ogni epoca | Loss e metriche sulla validation | Se sta imparando a memoria |
| Ogni epoca | Le stesse 16 predizioni, con immagine o testo | Che cosa sbaglia davvero |
| Ogni tanto | Tempo per step, utilizzo della GPU | Se stai sprecando soldi |

Le predizioni concrete sono le più sottovalutate. Una loss che scende può nascondere un modello che risponde sempre con la classe più frequente: guardando sedici esempi te ne accorgi subito.

### Se la loss diventa NaN

`NaN` vuol dire "non è un numero", e una volta comparso si propaga a tutto. Le cause più frequenti: learning rate troppo alto, una divisione per zero, il logaritmo di zero, un valore mancante nei dati. Procedi così:

1. controlla che gli ingressi non contengano già NaN: `torch.isfinite(x).all()`;
2. abbassa il learning rate di dieci volte;
3. attiva `torch.autograd.set_detect_anomaly(True)`, che indica l'operazione colpevole. Rallenta molto, quindi spegnilo dopo.

### Parti da qualcosa che funziona

Prima di inventare un'architettura, riproduci un esempio noto e controlla di ottenere i suoi numeri. Poi cambia **una cosa alla volta**, tenendo un registro. È più lento per un giorno e più veloce per tutto il resto del progetto.

## Errori tipici

**Cambi tre cose insieme.** Se migliora non sai perché, se peggiora nemmeno. Una modifica, un training, una riga nel registro.

**Preprocessing diverso tra training e validation.** Normalizzi solo il primo, e la validation crolla. Sembra overfitting, e invece sono due formati diversi. Stampa minimo, massimo e media di un batch di ciascuno.

**Impari a memoria con il dropout acceso.** Il controllo fallisce anche se la rete è sana. Spegni dropout, weight decay e data augmentation prima di provare.

**Ti fidi dell'accuracy finale.** Nel passo 6 due reti rotte superavano il 95%. Su un problema più difficile quei difetti ti costerebbero punti preziosi, e non lo sapresti mai.

**Aumenti il numero di epoche sperando.** Se dopo qualche centinaio di step la loss è ancora $\ln K$, non basterà la pazienza. Torna al passo 1.

**Non fissi il seed mentre cerchi un difetto.** Se ogni esecuzione è diversa, non puoi sapere se la modifica ha avuto effetto. Fissalo durante la ricerca, poi verifica con altri.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| ln K | La loss di chi tira a caso tra K classi |
| Overfit su un batch | Far imparare a memoria pochi esempi, per controllare il codice |
| Vanishing gradients | Correzioni che si spengono andando verso i primi layer |
| Inizializzazione | I valori dei pesi prima di cominciare |
| Collegamento residuo | Una scorciatoia che salta un layer e fa passare il segnale |
| Rapporto di aggiornamento | Di quanto cambiano i pesi a ogni step, rispetto alla loro grandezza |
| Neurone morto | Un neurone ReLU che risponde sempre zero e non impara più |
| Overfitting | Imparare gli esempi invece della regola |
| Underfitting | Una rete troppo semplice per il problema |
| Data augmentation | Creare varianti degli esempi, per esempio ruotando un'immagine |
| NaN | "Non è un numero": il risultato di un calcolo impossibile |

## Esercizio: Tre strumenti per una rete che non impara

- **`dead_units`** trova i neuroni spenti: quelli che dopo la ReLU danno zero per **tutti** gli esempi del batch. Restituisce la percentuale per ogni layer ReLU. *Suggerimento: un forward hook è una funzione che PyTorch chiama quando un layer ha finito. Toglili tutti alla fine, con `try` / `finally`, altrimenti restano attaccati al modello.*
- **`update_ratios`** confronta la dimensione della correzione con quella del peso: `lr * |gradiente| / |peso|`. Intorno a 0,001 va bene, molto di più è instabile, molto di meno non impara. *Suggerimento: considera solo i parametri con almeno due dimensioni, cioè le matrici, e salta quelli senza gradiente.*
- **`disconnected`** elenca i parametri che non influenzano la loss, per esempio un layer creato e mai usato. Non deve modificare i gradienti già calcolati. *Suggerimento: `torch.autograd.grad(..., allow_unused=True)` restituisce i gradienti senza scriverli in `.grad`; per i parametri scollegati dà `None`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 15
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Una rete deve scegliere tra 50 classi. Quale loss ti aspetti all'inizio? E se trovassi 0,3? *Suggerimento: $\ln 50 \approx 3{,}91$; una loss troppo bella all'inizio è sospetta.*
2. **Dati non normalizzati.** Nel passo 1 togli la divisione per 16 e moltiplica per 100. Quale controllo se ne accorge? *Suggerimento: comincia dalla prima loss.*
3. **Salvare la rete con la sigmoide.** Aggiungi `nn.LayerNorm(32)` dopo ogni layer nascosto di `deep` e rimisura i gradienti. *Suggerimento: basta inserirlo nella lista `layers`, prima dell'attivazione.*
4. **Un sesto difetto.** Inventane uno (per esempio un'etichetta sfasata di una riga: `answers.roll(1)`) e aggiungi una riga alla tabella del passo 6. Quale colonna lo scopre? *Suggerimento: forse nessuna.*

**Hai finito quando** hai preso una tua rete che funziona, ne hai fatte tre copie con un difetto diverso ciascuna e qualcun altro (o tu, tra una settimana) le trova in meno di quindici minuti usando solo questa lista.

## Mettiti alla prova

**1. Una rete per 10 classi parte con una loss di 8,77. Che cosa pensi?**

- **A.** È normale, deve ancora imparare
- **B.** Qualcosa non va prima ancora di cominciare: chi tira a caso ha 2,30
- **C.** Servono più dati

<details>
<summary>Risposta</summary>

**B.** Una loss più alta di ln K vuol dire che la rete parte già sicura di risposte sbagliate.

</details>

**2. La rete non riesce a imparare a memoria nemmeno 8 esempi. Che cosa fai?**

- **A.** Cerchi un errore nel codice
- **B.** Raccogli più dati
- **C.** Aggiungi dropout

<details>
<summary>Risposta</summary>

**A.** Otto esempi li impara a memoria chiunque. Se non ci riesce, un pezzo è montato male: più dati non aiutano.

</details>

**3. La loss sul training è 0,008, sulla validation 0,75. Che problema è?**

- **A.** La rete è troppo piccola
- **B.** Il learning rate è troppo basso
- **C.** Overfitting: servono più dati, o una rete più frenata

<details>
<summary>Risposta</summary>

**C.** Sul training è perfetta, quindi sa imparare. Il difetto è che ha imparato gli esempi e non la regola.

</details>

**4. Ingressi ed etichette sono stati mescolati ognuno per conto suo. Quale controllo lo rivela?**

- **A.** La prima loss
- **B.** Guardare qualche esempio con la sua etichetta accanto
- **C.** I gradienti dei layer

<details>
<summary>Risposta</summary>

**B.** Tutti i controlli automatici passano: la rete impara a memoria perfino etichette assurde. Solo guardando i dati te ne accorgi subito.

</details>

**5. In una rete profonda i primi layer hanno gradienti di 0,00000001 e gli ultimi di 0,02. Che cosa succede?**

- **A.** I primi layer quasi non imparano: il segnale si spegne tornando indietro
- **B.** I primi layer hanno già imparato tutto
- **C.** Il batch è troppo grande

<details>
<summary>Risposta</summary>

**A.** Sono i vanishing gradients. ReLU, una buona inizializzazione, normalizzazione e collegamenti residui li evitano.

</details>

## Per approfondire

- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
- [PyTorch: Debugging and visualisation with TensorBoard](https://docs.pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)

---

[← 14. Il training loop in PyTorch](../14-pytorch-training-loop/README.it.md) &nbsp;·&nbsp; [16. Reti convoluzionali: riconoscere una cosa ovunque si trovi →](../../03-classifying-images/16-convolutions/README.it.md)
