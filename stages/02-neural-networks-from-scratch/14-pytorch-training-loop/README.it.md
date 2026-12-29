[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Il training loop in PyTorch

Cinque righe che si ripetono migliaia di volte: è così che impara quasi ogni rete neurale. Le scrivi una per una, aggiungi validation e checkpoint, e impari a riprendere un training interrotto.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/14-pytorch-training-loop/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop)

## A cosa serve

Hai già costruito una rete neurale con NumPy, scrivendo a mano ogni derivata. È stato utile, ma provaci con una rete da cento layer: non finiresti più. **PyTorch** calcola le derivate al posto tuo e, se hai una scheda grafica, fa i conti decine di volte più in fretta.

Quello che non fa è organizzare il lavoro. Mostrare gli esempi, misurare l'errore, correggere i pesi, controllare se la rete sta davvero imparando: questa sequenza si chiama **training loop**, e la scrivi tu.

La buona notizia è che è sempre la stessa. Il ciclo che riconosce cifre scritte a mano e quello che addestra un modello linguistico hanno le stesse cinque righe. Cambiano i dati, il modello e la quantità di hardware.

In questa lezione scriverai un training loop da riusare in ogni progetto. Imparerai:

- a che cosa servono tensori, `Dataset` e `DataLoader`;
- le cinque operazioni di ogni step, e perché sono in quell'ordine;
- a controllare la validation e a tenere il modello migliore;
- la differenza tra modalità `train` ed `eval`;
- a riprendere un training interrotto come se niente fosse.

## Come funziona

### Tensori: array con la memoria lunga

Un **tensore** è l'array di NumPy che già conosci, con due capacità in più. Può vivere sulla **GPU** (la scheda grafica, che fa migliaia di moltiplicazioni insieme). E può **ricordare** da quali operazioni è nato: se scrivi `requires_grad=True`, PyTorch annota ogni calcolo in un grafo, e quando chiami `backward()` lo ripercorre all'indietro con la chain rule. È il motore di autograd che hai costruito a mano, in versione industriale.

### Batch ed epoche

Con 1.600 esempi non si fa un passo per ognuno, né uno solo per tutti. Si usano gruppetti, i **batch** (o mini-batch). Un giro completo su tutti gli esempi si chiama **epoca**.

![Un'epoca divisa in 25 batch](figures/batches.it.svg)

*Ogni batch è una tabella: 64 righe, una per esempio, e 10 colonne, una per numero.*

Se ci sono $n$ esempi e batch da $B$, ogni epoca ha

$$
\text{step per epoca} = \left\lceil \frac{n}{B} \right\rceil
$$

Le parentesi con gli angoli in alto vogliono dire "arrotonda per eccesso": l'ultimo batch può essere più piccolo. Con 1.600 e 64 vengono 25 step.

In PyTorch se ne occupano due oggetti:

- il **`Dataset`** sa dare l'esempio numero *i*;
- il **`DataLoader`** pesca gli esempi, li mescola a ogni epoca, li raggruppa in batch.

Mescolare conta. Se le prime mille righe sono tutte della classe 0, la rete impara a rispondere sempre 0, poi incontra la classe 1 e dimentica tutto.

### Le cinque operazioni

![Le cinque operazioni di ogni step](figures/cycle.it.svg)

*Il giro si ripete per ogni batch, migliaia di volte.*

1. **`optimizer.zero_grad()`** cancella i gradienti del batch precedente. PyTorch li somma invece di sostituirli.
2. **`scores = model(x)`** calcola le risposte (forward).
3. **`loss = loss_fn(scores, y)`** misura l'errore con un numero solo.
4. **`loss.backward()`** calcola il gradiente di ogni peso. I pesi non cambiano ancora.
5. **`optimizer.step()`** sposta i pesi. Nella versione più semplice, $w \leftarrow w - \eta \, \nabla_w L$; con AdamW la formula è quella che hai visto nella lezione sull'ottimizzazione.

L'ordine non è un capriccio. Azzerare dopo `backward()` butterebbe via il lavoro appena fatto. Chiamare `step()` prima correggerebbe con i gradienti vecchi.

### Due fasi, due comportamenti

A fine epoca controlli la rete sulla **validation**, cioè su esempi che non usa per imparare. In quella fase devi cambiare due cose.

**La modalità.** Alcuni layer lavorano in modo diverso mentre la rete impara. Il più famoso è il **dropout**, che a ogni step spegne a caso una parte dei neuroni. Serve a evitare che la rete si affidi a pochi di loro, un po' come una squadra che si allena ogni volta senza due giocatori. Durante la partita vera però si gioca in undici.

![Il dropout durante il training e durante l'uso](figures/dropout.it.svg)

*`model.train()` lo accende, `model.eval()` lo spegne.*

**I gradienti.** Se non devi correggere i pesi, annotare le operazioni è spreco. `torch.inference_mode()` spegne il registratore: meno memoria, più velocità.

### Quando fermarsi

![Le due curve di loss](figures/curves.it.svg)

*È il training della lezione. Dopo l'epoca 11 la rete migliora solo su ciò che ha già visto.*

La loss sul training scende quasi sempre. Quella sulla validation a un certo punto si ferma e risale: è l'**overfitting**, la rete sta imparando a memoria anche il rumore. Due contromisure:

- salvi una copia dei pesi, un **checkpoint**, ogni volta che la validation migliora;
- ti fermi se non migliora per un certo numero di epoche. È l'**early stopping**, e quel numero si chiama *patience*, "pazienza".

### Riprendere davvero da dove eri

Un training di due giorni può interrompersi: salta la corrente, il server a noleggio viene richiesto da altri. Se hai salvato solo i pesi riparti, ma non è la stessa cosa. AdamW ricorda, per ogni peso, una media dei gradienti passati e una dei loro quadrati. E il generatore di numeri casuali decide quali esempi arrivano dopo.

![Un training interrotto e ripreso](figures/resume.it.svg)

*Con tutto lo stato salvato, le epoche 4, 5 e 6 sono identiche numero per numero.*

## Scriviamo il codice

### Passo 1: farsi calcolare le derivate

Due pesi, due ingressi, una risposta desiderata: 4. A mano la chain rule dà $2 \cdot (\text{previsione} - 4) \cdot x$. Vediamo se PyTorch è d'accordo.

```python
import torch
from torch import nn
torch.manual_seed(0)

w = torch.tensor([2.0, -1.0], requires_grad=True)          # two weights to learn
x = torch.tensor([3.0, 1.0])
prediction = (w * x).sum()
loss = (prediction - 4) ** 2                               # we wanted 4
loss.backward()                                            # the chain rule, done for us
print("prediction", prediction.item(), " loss", loss.item())
print("gradient", w.grad.tolist(), " by hand", [2 * (5 - 4) * 3, 2 * (5 - 4) * 1])
```
```text
prediction 5.0  loss 1.0
gradient [6.0, 2.0]  by hand [6, 2]
```

Stesso risultato. `.item()` estrae il numero da un tensore con un solo valore. Il gradiente finisce in `w.grad`, accanto al peso a cui si riferisce.

### Passo 2: i dati, a gruppetti

Creiamo 2.000 esempi con una regola che una rete lineare non può imparare: c'è un **prodotto** tra le prime due colonne. Un po' di rumore rende la prova realistica.

```python
from torch.utils.data import DataLoader, TensorDataset, random_split

X = torch.randn(2000, 10)                                  # 2,000 examples, 10 numbers each
rule = X[:, 0] * X[:, 1] + X[:, 2]                         # what the network must discover
y = (rule + 0.5 * torch.randn(2000) > 0).long()            # class 0 or 1, with a bit of chance
train, val = random_split(TensorDataset(X, y), [1600, 400])
train_dl = DataLoader(train, batch_size=64, shuffle=True)
val_dl = DataLoader(val, batch_size=400)

xb, yb = next(iter(train_dl))                              # the first batch
print("batches per epoch:", len(train_dl))
print("one batch:", tuple(xb.shape), xb.dtype, "  answers:", tuple(yb.shape), yb.dtype)
```
```text
batches per epoch: 25
one batch: (64, 10) torch.float32   answers: (64,) torch.int64
```

Controlla sempre queste due righe. Gli ingressi devono essere `float32`, le risposte di una classificazione `int64`, cioè il numero della classe. La maggior parte degli errori del primo giorno nasce da qui.

### Passo 3: la rete

`nn.Sequential` mette i layer in fila. La loss è `CrossEntropyLoss`, che contiene già la softmax: vuole i punteggi grezzi, non le probabilità.

```python
def new_model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2))

model = new_model()
for name, p in model.named_parameters():
    print(f"{name:9s} {str(tuple(p.shape)):9s} {p.numel():4d} numbers")
loss_fn = nn.CrossEntropyLoss()                            # wants the raw scores, not probabilities
print(f"first loss {loss_fn(model(xb), yb).item():.2f}, a coin gives {torch.tensor(2.).log():.2f}")
```
```text
0.weight  (64, 10)   640 numbers
0.bias    (64,)       64 numbers
3.weight  (2, 64)    128 numbers
3.bias    (2,)         2 numbers
first loss 0.76, a coin gives 0.69
```

In tutto 834 numeri da trovare. La prima loss è 0,76, vicina allo 0,69 di chi risponde a caso tra due classi: è il primo segnale che i pezzi sono montati bene. Nella prossima lezione questo controllo diventerà un'abitudine.

### Passo 4: le cinque righe

Tre step sullo stesso batch, poi una prova: che cosa succede se si dimentica la prima riga?

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
for step in range(3):
    optimizer.zero_grad()                                  # 1. forget the old gradients
    scores = model(xb)                                     # 2. answer
    loss = loss_fn(scores, yb)                             # 3. measure the mistake
    loss.backward()                                        # 4. find who is to blame
    optimizer.step()                                       # 5. correct the weights
    print(f"step {step}: loss {loss.item():.3f}")

size = lambda: model[0].weight.grad.norm().item()
for forget in (False, True):
    model.zero_grad()
    for _ in range(3):
        if not forget: model.zero_grad()
        loss_fn(model.eval()(xb), yb).backward()
    print("without zero_grad" if forget else "with zero_grad   ", f"gradient size {size():.3f}")
```
```text
step 0: loss 0.766
step 1: loss 0.732
step 2: loss 0.707
with zero_grad    gradient size 0.172
without zero_grad gradient size 0.516
```

La loss scende a ogni step. Senza `zero_grad()`, dopo tre `backward()` il gradiente è **esattamente il triplo**. Nessun errore, nessun avviso: solo un training che si comporta in modo strano.

A volte questo effetto si sfrutta apposta. Se in memoria entrano solo 16 esempi ma ne vuoi 64, fai quattro `backward()` e un solo `step()`: si chiama **gradient accumulation**.

### Passo 5: il ciclo completo

Ora tutto insieme: 80 epoche, validation a ogni giro, checkpoint quando migliora. `clip_grad_norm_` accorcia i gradienti troppo lunghi, come hai visto nella lezione sull'ottimizzazione.

```python
def evaluate(model):
    model.eval()                                           # dropout off
    with torch.inference_mode():                           # no bookkeeping for gradients
        loss = sum(loss_fn(model(x), t).item() * len(x) for x, t in val_dl) / len(val)
        right = sum((model(x).argmax(1) == t).sum().item() for x, t in val_dl)
    return loss, right / len(val)

def train_epoch(model, optimizer):
    model.train()                                          # dropout on
    total = 0.0
    for x, t in train_dl:
        optimizer.zero_grad()
        loss = loss_fn(model(x), t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no step can be too violent
        optimizer.step()
        total += loss.item() * len(x)                      # .item(): the number, not the graph
    return total / len(train)

model = new_model()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
best, history = 9.0, []
for epoch in range(80):
    learned, (loss, hits) = train_epoch(model, optimizer), evaluate(model)
    history.append((learned, loss, hits))
    if loss < best:
        best, best_epoch = loss, epoch
        torch.save(model.state_dict(), "best.pt")          # keep the best, not the last
    if epoch in (0, 5, 10, 20, 40, 79):
        print(f"epoch {epoch:2d}  training {learned:.3f}  "
              f"validation {loss:.3f}  accuracy {hits:.1%}")
model.load_state_dict(torch.load("best.pt", weights_only=True))
print(f"best epoch {best_epoch}: accuracy {evaluate(model)[1]:.1%}")
```
```text
epoch  0  training 0.607  validation 0.524  accuracy 77.5%
epoch  5  training 0.320  validation 0.313  accuracy 88.8%
epoch 10  training 0.266  validation 0.293  accuracy 88.5%
epoch 20  training 0.240  validation 0.285  accuracy 89.0%
epoch 40  training 0.224  validation 0.294  accuracy 87.5%
epoch 79  training 0.213  validation 0.327  accuracy 88.5%
best epoch 11: accuracy 89.0%
```

Leggi le due colonne di loss. Quella del training scende fino alla fine, da 0,607 a 0,213. Quella della validation tocca il minimo all'epoca 11 e poi risale a 0,327. Senza checkpoint avremmo tenuto il modello peggiore.

L'accuracy, invece, resta quasi ferma intorno all'88-89%. La loss si accorge prima dei problemi, perché vede anche una rete che sbaglia con sempre più sicurezza. È il motivo per cui il checkpoint si decide sulla loss.

Un dettaglio: `loss.item()` nel totale. Se sommassi `loss`, PyTorch terrebbe in memoria il grafo di ogni step, finché la memoria finisce.

### Passo 6: train ed eval

Lo stesso esempio, quattro volte di fila.

```python
one = X[:1]
model.train()
print("dropout on: ", [round(model(one)[0, 0].item(), 2) for _ in range(4)])
model.eval()
print("dropout off:", [round(model(one)[0, 0].item(), 2) for _ in range(4)])
```
```text
dropout on:  [-1.16, -1.83, -1.61, -1.66]
dropout off: [-1.39, -1.39, -1.39, -1.39]
```

Con il dropout acceso la risposta cambia ogni volta, spento è sempre la stessa. Se dimentichi `model.eval()` in produzione, lo stesso cliente riceverà due risposte diverse aggiornando la pagina.

### Passo 7: la corrente salta all'epoca 3

Confrontiamo tre training da sei epoche: uno senza interruzioni, uno ripreso con tutto lo stato, uno ripreso con i soli pesi.

```python
def start():
    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    torch.manual_seed(7)
    return model, optimizer

model, optimizer = start()
for epoch in range(6):
    straight = train_epoch(model, optimizer)               # six epochs without stopping
    if epoch == 2:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "random": torch.get_rng_state()}, "checkpoint.pt")

for everything in (True, False):                           # the power went out after epoch 3
    model, optimizer = start()
    saved = torch.load("checkpoint.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    if everything:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["random"])
    for epoch in range(3):
        resumed = train_epoch(model, optimizer)
    print("everything saved:" if everything else "weights only:    ",
          f"loss {resumed:.6f}, without stopping {straight:.6f}")
```
```text
everything saved: loss 0.321915, without stopping 0.321915
weights only:     loss 0.322976, without stopping 0.321915
```

Con tutto lo stato la loss coincide fino alla sesta cifra decimale. Con i soli pesi è diversa. Qui la differenza è piccola, ma in un training lungo la loss fa un salto visibile a ogni ripartenza.

`weights_only=True` è una protezione: un file di checkpoint può contenere codice nascosto, e questa opzione accetta solo dati. Non aprire mai senza di essa un file preso da internet.

Per eseguirlo: `python learn.py run 14`.

## In produzione

### Lo stesso ciclo su una GPU

Le cinque righe restano quelle. Si aggiungono lo spostamento dei dati sulla scheda e la **mixed precision**: quasi tutti i calcoli usano numeri a 16 bit invece di 32, più veloci e più leggeri.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.compile(new_model().to(device))              # compiled: slower first step, then faster
train_dl = DataLoader(train, batch_size=256, shuffle=True, num_workers=4,
                      pin_memory=True, persistent_workers=True)

for x, t in train_dl:
    x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        loss = loss_fn(model(x), t)
    loss.backward()
    optimizer.step()
```

### È lento? Guarda prima i dati

Una GPU che aspetta costa quanto una che lavora. Apri `nvidia-smi` durante il training: se l'utilizzo resta basso, quasi sempre i batch non arrivano abbastanza in fretta.

![La GPU che aspetta i dati e quella sempre occupata](figures/waiting.it.svg)

*Con `num_workers` alcuni processi preparano i batch successivi mentre la GPU calcola.*

In ordine di guadagno, di solito: `num_workers` e `pin_memory`, mixed precision, batch più grande, `torch.compile`. Misura dopo ogni modifica, una alla volta.

### Che cosa mettere in un checkpoint

| Che cosa | Perché |
|---|---|
| Pesi | Sono il modello |
| Stato dell'optimizer | Le medie di Adam |
| Stato dello scheduler e numero dello step | Il learning rate giusto al momento giusto |
| Generatori casuali | Lo stesso ordine degli esempi |
| Configurazione e versione del codice | Fra tre mesi vorrai sapere com'era fatto |
| Miglior loss di validation | Altrimenti dopo la ripresa sovrascrivi un modello migliore |

Scrivi il file con un nome provvisorio e rinominalo alla fine. Se il processo muore a metà scrittura, il checkpoint precedente resta intatto.

### Risultati ripetibili

`torch.manual_seed(0)` rende ripetibile il training sulla stessa macchina. Su GPU alcune operazioni restano leggermente variabili, e cambiare versione di PyTorch può cambiare le ultime cifre. L'obiettivo realistico non è l'identità al bit, è ottenere lo stesso risultato **entro l'oscillazione normale**. Per conoscerla, lancia il training con tre seed diversi.

### Non riscriverlo ogni volta

Quando il ciclo è chiaro, puoi affidarlo a una libreria: Lightning, Accelerate o il `Trainer` di Hugging Face si occupano di più GPU, precisione e checkpoint. Conviene usarle dopo averne scritto uno a mano, perché quando qualcosa va storto dovrai sapere dove guardare.

## Errori tipici

**La validation gira in modalità train.** Il dropout resta acceso, i numeri sembrano peggiori e cambiano a ogni misura. Metti `eval()` dentro la funzione di valutazione, e `train()` all'inizio di ogni epoca.

**Applichi la softmax prima della loss.** `CrossEntropyLoss` la fa già. Farla due volte non dà errori: la rete impara, ma lentamente e male.

**Accumuli tensori invece di numeri.** `totale += loss` conserva tutta la storia dei calcoli. La memoria cresce a ogni step e il training si ferma dopo un'ora. Usa `loss.item()`.

**Dimentichi `shuffle=True`.** I dati ordinati per classe insegnano una cosa alla volta, e ogni lezione cancella la precedente.

**Modello e dati su dispositivi diversi.** L'errore dice "expected all tensors to be on the same device". Sposta entrambi con `.to(device)`, e crea l'optimizer dopo aver spostato il modello.

**La media delle loss è sbagliata.** L'ultimo batch è spesso più piccolo. Per questo nella lezione si moltiplica per `len(x)` e si divide per il totale degli esempi.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Tensore | Un array che può stare sulla GPU e ricordare da quali calcoli è nato |
| Training loop | Il ciclo che mostra esempi, misura l'errore e corregge i pesi |
| Batch | Il gruppetto di esempi usato per un passo |
| Epoca | Un giro completo su tutti gli esempi |
| DataLoader | L'oggetto che mescola gli esempi e li raggruppa in batch |
| Optimizer | L'oggetto che decide di quanto spostare ogni peso |
| Dropout | Spegnere a caso alcuni neuroni durante il training |
| Checkpoint | Una copia salvata dello stato del training |
| Early stopping | Fermarsi quando la validation non migliora più |
| Gradient accumulation | Sommare i gradienti di più batch prima di correggere |
| Mixed precision | Usare numeri a 16 bit dove bastano |

## Esercizio: Interrompere, riprendere, ottenere la stessa curva

I pezzi di un training loop che deve durare ore.

- **`learning_rate`** dice quale learning rate usare a ogni passo: sale in linea retta durante il warmup, poi scende seguendo un mezzo coseno fino a `floor`. *Suggerimento: dopo il warmup calcola a che frazione `t` del percorso sei, da 0 a 1, e usa `(1 + cos(pi * t)) / 2`, che va da 1 a 0.*
- **`EarlyStopping`** guarda la loss di validation e dice due cose: se è la migliore finora e se è ora di fermarsi. Conta come miglioramento solo un calo maggiore di `min_delta`. *Suggerimento: ogni confronto con `NaN` è falso, quindi scrivi la condizione in modo che un `NaN` finisca tra i peggioramenti.*
- **`save`** e **`load`** scrivono e rileggono un checkpoint. Devono contenere modello, optimizer, numero del passo **e** stato del generatore casuale. Se ne manca uno, il training riparte ma la curva è diversa. *Suggerimento: `torch.get_rng_state()` e `torch.set_rng_state()`; per leggere usa `weights_only=True`, che non esegue codice nascosto nel file.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 14
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Hai 10.000 esempi e batch da 128. Quanti step fa un'epoca? Quanti esempi ha l'ultimo batch? *Suggerimento: 78 batch pieni fanno 9.984 esempi.*
2. **Gradient accumulation.** Modifica `train_epoch` in modo che corregga i pesi ogni 4 batch. *Suggerimento: dividi la loss per 4, e chiama `step()` e `zero_grad()` solo quando il contatore è multiplo di 4.*
3. **Senza dropout.** Togli `nn.Dropout` e riprova il passo 5. A quale epoca comincia l'overfitting? *Suggerimento: confronta `best_epoch` nei due casi, con tre seed.*
4. **Early stopping.** Ferma il ciclo se la validation non migliora per 10 epoche. Quante epoche risparmi? *Suggerimento: un contatore che torna a zero a ogni miglioramento.*

**Hai finito quando** hai uno script che accetta un dataset qualsiasi, lo interrompi a metà, lo fai ripartire e ottieni la stessa curva di un training senza interruzioni.

## Mettiti alla prova

**1. Che cosa succede se dimentichi optimizer.zero_grad()?**

- **A.** I gradienti nuovi si sommano a quelli vecchi e i passi diventano sbagliati
- **B.** PyTorch si ferma con un errore
- **C.** Niente, lo fa già backward()

<details>
<summary>Risposta</summary>

**A.** PyTorch accumula i gradienti senza avvisare. Nella lezione, dopo tre volte il gradiente è tre volte più grande.

</details>

**2. A che cosa serve model.eval()?**

- **A.** Calcola l'accuracy
- **B.** Mette in modalità di utilizzo i layer che in training si comportano in modo diverso, come il dropout
- **C.** Cancella i gradienti

<details>
<summary>Risposta</summary>

**B.** Senza eval() il dropout continua a spegnere neuroni a caso, e la stessa immagine riceve risposte diverse.

</details>

**3. La loss sul training scende ancora, quella sulla validation risale da venti epoche. Quale modello tieni?**

- **A.** L'ultimo, perché ha studiato di più
- **B.** Il primo
- **C.** Quello con la loss più bassa sulla validation

<details>
<summary>Risposta</summary>

**C.** Da quel punto in poi la rete sta imparando a memoria. Per questo si salva un checkpoint a ogni miglioramento.

</details>

**4. Vuoi riprendere un training esattamente da dove si era fermato. Che cosa salvi?**

- **A.** Solo i pesi
- **B.** I pesi, lo stato dell'optimizer e quello del generatore casuale
- **C.** Il file con il codice

<details>
<summary>Risposta</summary>

**B.** Adam ricorda le medie dei gradienti passati. Se le perdi, riparte come se fosse il primo step.

</details>

**5. La GPU lavora al 30% durante il training. Qual è il primo sospetto?**

- **A.** La GPU è rotta
- **B.** Il learning rate è troppo basso
- **C.** I batch arrivano troppo lentamente dalla CPU o dal disco

<details>
<summary>Risposta</summary>

**C.** La GPU aspetta. Di solito basta preparare i batch in parallelo con num_workers.

</details>

## Per approfondire

- [PyTorch: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [PyTorch: Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

---

[← 13. La tua prima rete neurale completa](../13-neural-network/README.it.md) &nbsp;·&nbsp; [15. La rete non impara: come trovare il problema →](../15-training-debugging/README.it.md)
