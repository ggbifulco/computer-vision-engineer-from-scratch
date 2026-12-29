[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Ottimizzazione: dal gradient descent ad Adam

Sai calcolare il gradiente. Ora impari a usarlo bene: quanto deve essere lungo il passo, perché si usano pochi esempi alla volta e che cosa fa Adam, il metodo più usato per addestrare i modelli.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/12-optimization/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/optimization)

## A cosa serve

Sei in montagna, nella nebbia, e devi scendere a valle. Vedi solo il terreno sotto i tuoi piedi. Senti da che parte scende, fai un passo, ti fermi, senti di nuovo. Prima o poi arrivi in basso.

È il **gradient descent**, che hai già usato nella lezione sulle derivate e in quella precedente. Il gradiente dice da che parte sale il terreno, tu vai dalla parte opposta. Però restano molte decisioni da prendere. Quanto deve essere lungo ogni passo? Se è troppo corto arrivi domani, se è troppo lungo scavalchi la valle e ti ritrovi sul versante di fronte, più in alto di prima. Se la valle è lunga e stretta, conviene rimbalzare da un lato all'altro? E se finisci in una conca che non è il fondovalle?

Non sono dettagli. **Lo stesso modello, con gli stessi dati, può imparare benissimo o non imparare niente a seconda di come fai i passi.** Quando un training va male, il primo sospettato è quasi sempre qui.

L'insieme di queste tecniche si chiama **ottimizzazione**, e il metodo che decide come spostare i pesi si chiama **optimizer**. In questa lezione li costruisci uno dopo l'altro, e ognuno nasce per risolvere un difetto del precedente:

- il gradient descent semplice, e il ruolo del **learning rate**;
- il **momentum**, che non si lascia distrarre dai rimbalzi;
- i **mini-batch**, che rendono possibile il training su milioni di esempi;
- **Adam**, l'optimizer con cui si addestrano quasi tutti i modelli linguistici;
- il **learning rate schedule**, cioè come cambiare la lunghezza del passo durante il viaggio.

Alla fine, davanti a una riga come `AdamW(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)`, saprai che cosa significa ogni numero.

## Come funziona

### Il gradient descent, con i numeri

La regola è una riga sola. A ogni passo si toglie al peso il suo gradiente, moltiplicato per il learning rate $\eta$ ("eta"):

$$
w_{t+1} = w_t - \eta\,\nabla L(w_t)
$$

$w_t$ è il peso al passo $t$, $L$ è la loss. Prendiamo la valle più semplice che ci sia, $L(w) = w^2$, con il fondo in $w = 0$. La derivata è $2w$. Partiamo da $w = 4$ con $\eta = 0{,}1$:

- primo passo: $4 - 0{,}1 \cdot 8 = 3{,}2$
- secondo passo: $3{,}2 - 0{,}1 \cdot 6{,}4 = 2{,}56$
- terzo passo: $2{,}56 - 0{,}1 \cdot 5{,}12 = 2{,}048$

Ogni volta il valore viene moltiplicato per 0,8. Nota che i passi si accorciano da soli: vicino al fondo il terreno è meno ripido, quindi il gradiente è più piccolo. Il learning rate non è la lunghezza del passo, ma il numero per cui si moltiplica la pendenza.

### Quanto deve essere grande il learning rate

Sostituiamo la derivata nella regola, e per $w^2$ si vede tutto con chiarezza:

$$
w_{t+1} = w_t - \eta \cdot 2 w_t = (1 - 2\eta)\,w_t
$$

A ogni passo il peso viene moltiplicato per $(1 - 2\eta)$. Da questo numero dipende tutto:

| $\eta$ | Fattore | Che cosa succede |
|--:|--:|---|
| 0,01 | 0,98 | scende, ma lentissimo: dopo 20 passi è ancora a 2,67 |
| 0,4 | 0,2 | in 5 passi è praticamente arrivato |
| 0,95 | −0,9 | salta da un lato all'altro, avvicinandosi piano |
| 1,05 | −1,1 | salta da un lato all'altro **allontanandosi**: dopo 20 passi è a 27 |

![Tre learning rate sulla stessa valle](figures/learning-rate.it.svg)

*Troppo piccolo: non arriva mai. Giusto: pochi passi. Troppo grande: ogni passo scavalca il fondo e finisce più in alto.*

Il confine è preciso. Se la valle è $\frac{a}{2}w^2$, dove $a$ è la **curvatura** (quanto è stretta e ripida), il gradient descent funziona solo se:

$$
\eta < \frac{2}{a}
$$

Una valle stretta richiede passi piccoli. Il problema è che una loss vera non ha una sola curvatura: ne ha una diversa in ogni direzione.

### Il problema della valle stretta

Immagina un canyon lungo e stretto. Le pareti sono ripide, il fondo scende appena. Il gradiente punta quasi tutto verso la parete di fronte, e pochissimo lungo il canyon. Per non rimbalzare sempre più in alto devi fare passi corti, adatti alle pareti. Ma con passi così corti, lungo il fondo non avanzi.

![Gradient descent, momentum e Adam nella stessa valle stretta](figures/valley.it.svg)

*La valle vista dall'alto, 25 volte più ripida in verticale che in orizzontale. Il gradient descent va a zigzag, gli altri due molto meno.*

Il rapporto tra la direzione più ripida e quella più dolce si chiama **numero di condizionamento**. Nella figura vale 25. Nelle reti neurali può valere migliaia. Tutti i metodi che seguono sono risposte a questo problema.

C'è anche una soluzione che viene prima dell'optimizer: **portare gli ingressi sulla stessa scala**. Se una colonna contiene età tra 0 e 100 e un'altra redditi tra 0 e 100.000, la valle è strettissima già in partenza. Standardizzare i dati, come hai fatto nella lezione di statistica, la rende più rotonda.

### Il momentum: una palla che rotola

Una persona nella nebbia riparte da ferma a ogni passo. Una palla che rotola, invece, conserva la velocità: se una spinta la manda a sinistra e la successiva a destra, le due si annullano, mentre se tutte vanno in avanti la palla accelera.

Il **momentum** fa così. Tiene in memoria una velocità $v$, che a ogni passo conserva una parte $\beta$ ("beta") di quella precedente e aggiunge il nuovo gradiente:

$$
v_t = \beta\,v_{t-1} + \nabla L(w_t) \qquad\qquad w_{t+1} = w_t - \eta\,v_t
$$

Il valore tipico è $\beta = 0{,}9$: si conserva il 90% della velocità. Che cosa succede se il gradiente è sempre lo stesso, $g$? La velocità cresce, $g$, poi $1{,}9g$, poi $2{,}71g$, fino a stabilizzarsi su:

$$
v = \frac{g}{1 - \beta} = 10\,g
$$

Dieci volte più veloce, nella direzione in cui la spinta è costante. Nella direzione dei rimbalzi, invece, i gradienti cambiano segno a ogni passo e quasi si cancellano. È proprio quello che serve in un canyon.

### Pochi esempi alla volta: SGD

Finora il gradiente era esatto. In un training vero la loss è una media su tutto il dataset, e il gradiente pure. Con un milione di esempi, ogni passo richiederebbe un milione di forward e di backward. Troppo.

La lezione di statistica offre la soluzione: per stimare una media non serve tutta la popolazione, **basta un campione**. A ogni passo si prendono pochi esempi a caso, per esempio 32, e si usa la media dei loro gradienti. Questo gruppo si chiama **mini-batch**, e il metodo **SGD**, *stochastic gradient descent* ("stocastico" significa "con una parte di caso").

La stima è imprecisa, ma ricordi la formula dell'errore standard? L'errore cala con la radice di $n$. Un batch 100 volte più grande dà un gradiente solo 10 volte più preciso, e costa 100 volte tanto. Conviene fare molti passi approssimativi invece di pochi passi perfetti.

![La loss in base agli esempi visti, per tre dimensioni del batch](figures/batches.it.svg)

*A parità di esempi visti. Con un esempio alla volta si impara in fretta ma con molto rumore. Con 2.000 alla volta si fanno solo quattro passi. Con 32 si ha il meglio dei due.*

Tre parole che incontrerai sempre:

- il **batch size** è il numero di esempi per passo;
- uno **step** è un aggiornamento dei pesi;
- un'**epoca** è un giro completo su tutto il dataset. Con 2.000 esempi e batch da 32, un'epoca dura circa 63 step.

Per i modelli moderni c'è anche una ragione pratica: una scheda video elabora 32 esempi quasi nello stesso tempo in cui ne elabora uno. Per questo si sceglie di solito il batch più grande che entra in memoria.

### Adam: un passo su misura per ogni peso

Il momentum usa ancora lo stesso learning rate per tutti i pesi. Ma in una rete alcuni ricevono gradienti grandi e altri minuscoli. In un modello linguistico, per esempio, i pesi legati a una parola rara ricevono un gradiente solo quando quella parola compare. Con un unico learning rate, o i primi esplodono o i secondi restano fermi.

**Adam** (da *adaptive moment estimation*) tiene due medie per ogni peso. La prima è quella dei gradienti, come nel momentum. La seconda è quella dei loro **quadrati**, e misura quanto sono grandi di solito, senza badare al segno:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\,g_t \qquad\qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\,g_t^2
$$

Poi divide la prima per la radice della seconda:

$$
w_{t+1} = w_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Guarda che cosa produce quella frazione. Se i gradienti di un peso sono sempre 0,001, il rapporto è circa 1. Se sono sempre 1.000, è ancora circa 1. **Quello che conta non è più quanto è grande il gradiente, ma quanto è costante la sua direzione.** Ogni peso si muove al massimo di circa $\eta$ per passo. È per questo che Adam funziona bene con valori simili di learning rate su modelli molto diversi. $\epsilon$ ("epsilon") è un numero minuscolo, $10^{-8}$, che serve solo a non dividere per zero.

I cappelli su $\hat m$ e $\hat v$ indicano una correzione. Le due medie partono da zero, quindi nei primi passi sono troppo piccole. Al primo passo, con $\beta_1 = 0{,}9$, si avrebbe $m_1 = 0{,}1\,g$, un decimo del valore giusto. Per rimediare si divide:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t} \qquad\qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}
$$

Al primo passo il denominatore è 0,1 e tutto torna a posto. Dopo qualche decina di passi vale quasi 1, e la correzione sparisce. Senza, il primo passo sarebbe circa tre volte troppo lungo: $\frac{0{,}1}{\sqrt{0{,}001}} \approx 3{,}2$.

### AdamW e il weight decay

Pesi molto grandi sono spesso il segno di un modello che sta imparando a memoria. Il **weight decay** li tiene sotto controllo, riducendoli tutti di una piccola frazione $\lambda$ ("lambda") a ogni passo:

$$
w_{t+1} = w_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} - \eta\,\lambda\,w_t
$$

Se un peso non è utile, nessun gradiente lo sostiene e pian piano si avvicina a zero. **AdamW** è Adam con questa aggiunta, applicata direttamente ai pesi e non mescolata al gradiente. È la scelta standard per i modelli linguistici.

### Minimi locali, tratti piatti e selle

La nebbia nasconde un altro rischio: fermarsi in una conca che non è il punto più basso.

![Una loss con un minimo locale, un tratto quasi piatto e il minimo globale](figures/landscape.it.svg)

*Partendo da sinistra, il gradient descent semplice si ferma nella prima conca.*

Con un solo peso è un problema serio. Con milioni di pesi, sorprendentemente, lo è molto meno. Per essere intrappolato in un minimo locale il terreno deve salire in **tutte** le direzioni, e con milioni di direzioni è raro. È molto più comune la **sella**, come quella di un cavallo: si sale davanti e dietro, si scende ai lati. Una via d'uscita esiste, ma vicino al centro il terreno è quasi piatto, i gradienti sono minuscoli e si procede a fatica. Il momentum e il rumore dei mini-batch aiutano ad attraversare queste zone.

### Cambiare passo durante il viaggio

All'inizio, lontano dal fondo, conviene fare passi lunghi. Verso la fine servono passi corti, altrimenti si continua a girare attorno al minimo senza raggiungerlo. Il **learning rate schedule** decide come cambiare $\eta$ nel tempo. Il più usato ha due fasi:

![Il learning rate sale durante il warmup, poi scende seguendo un coseno](figures/schedule.it.svg)

*Prima il warmup, poi una discesa morbida fino a zero.*

- **Warmup**: il learning rate sale da zero al valore massimo. All'inizio i pesi sono casuali, i gradienti sono instabili e le medie di Adam si basano su pochi valori. Meglio andare piano.
- **Discesa a coseno**: scende seguendo mezza onda di coseno. Resta alto a lungo, poi cala, e si ferma dolcemente:

$$
\eta_t = \eta_{\max} \cdot \frac{1 + \cos(\pi\,p)}{2}
$$

dove $p$ va da 0, subito dopo il warmup, a 1, alla fine. Con $p = 0$ il coseno vale 1 e il learning rate è al massimo. Con $p = 1$ vale −1, e si arriva a zero.

### Quando un gradiente esplode

A volte un batch sfortunato produce un gradiente enorme, che in un passo solo rovina ore di training. La protezione si chiama **gradient clipping**: se la norma del gradiente supera un limite, lo si accorcia fino al limite, mantenendo la direzione.

$$
g \leftarrow g \cdot \min\left(1,\ \frac{c}{\lVert g \rVert}\right)
$$

Con $c = 1$, un gradiente lungo 500 viene diviso per 500. Uno lungo 0,5 resta com'è.

## Scriviamo il codice

### Passo 1: cinque learning rate sulla stessa valle

Partiamo da 4 e seguiamo la regola su $x^2$.

```python
import numpy as np

def descend(lr, start=4.0, steps=20):
    x, path = start, [start]
    for _ in range(steps):
        x = x - lr * 2 * x                   # the derivative of x² is 2x
        path.append(x)
    return path

for lr in (0.01, 0.1, 0.4, 0.95, 1.05):
    path = descend(lr)
    print(f"learning rate {lr:<5} after 5 steps {path[5]:8.3f}   after 20 steps {path[20]:9.4f}")
```
```text
learning rate 0.01  after 5 steps    3.616   after 20 steps    2.6704
learning rate 0.1   after 5 steps    1.311   after 20 steps    0.0461
learning rate 0.4   after 5 steps    0.001   after 20 steps    0.0000
learning rate 0.95  after 5 steps   -2.362   after 20 steps    0.4863
learning rate 1.05  after 5 steps   -6.442   after 20 steps   26.9100
```

Tra 0,95 e 1,05 la differenza sembra minima, ma il primo arriva e il secondo esplode. È il confine $\eta < \frac{2}{a}$, che qui vale esattamente 1.

### Passo 2: la valle stretta

Ora i pesi sono due, con curvature 1 e 25. Il limite è dato dalla direzione più ripida: $\frac{2}{25} = 0{,}08$.

```python
curvature = np.array([1.0, 25.0])            # gentle in one direction, steep in the other

def loss(p):
    return 0.5 * (curvature * p ** 2).sum()

def grad(p):
    return curvature * p

def gradient_descent(lr, steps=60):
    p = np.array([-4.0, 1.0]); path = [p]
    for _ in range(steps):
        p = p - lr * grad(p); path.append(p)
    return np.array(path)

for lr in (0.01, 0.075, 0.081):
    print(f"learning rate {lr}: loss after 60 steps {loss(gradient_descent(lr)[-1]):.4f}")
```
```text
learning rate 0.01: loss after 60 steps 2.3950
learning rate 0.075: loss after 60 steps 0.0007
learning rate 0.081: loss after 60 steps 241.9772
```

Con 0,01 si è ancora lontani, con 0,075 si arriva, con 0,081, appena oltre il limite, la loss sale a 242. In un training vero nessuno ti dice dov'è il confine: lo trovi provando.

### Passo 3: momentum e Adam

Le due funzioni seguono le formule riga per riga. `m` e `v` sono vettori: ogni peso ha la propria media.

```python
def momentum(lr, beta=0.8, steps=60):
    p = np.array([-4.0, 1.0]); velocity = np.zeros(2); path = [p]
    for _ in range(steps):
        velocity = beta * velocity + grad(p)     # keep part of the previous direction
        p = p - lr * velocity; path.append(p)
    return np.array(path)

def adam(lr, beta1=0.9, beta2=0.999, eps=1e-8, steps=60):
    p = np.array([-4.0, 1.0]); m, v = np.zeros(2), np.zeros(2); path = [p]
    for t in range(1, steps + 1):
        g = grad(p)
        m = beta1 * m + (1 - beta1) * g          # average of the gradients
        v = beta2 * v + (1 - beta2) * g ** 2     # average of their squares
        m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps); path.append(p)
    return np.array(path)

paths = {"gradient descent": gradient_descent(0.075), "momentum": momentum(0.04), "adam": adam(0.4)}
for name, path in paths.items():
    print(f"{name:17s} loss after 20 steps {loss(path[20]):.4f}   after 60 {loss(path[60]):.6f}")
```
```text
gradient descent  loss after 20 steps 0.4137   after 60 0.000693
momentum          loss after 20 steps 0.2354   after 60 0.000015
adam              loss after 20 steps 0.6029   after 60 0.009753
```

Il momentum, dopo 60 passi, ha una loss oltre quaranta volte più bassa del gradient descent. E Adam? Qui arriva ultimo, ed è giusto dirlo. In una valle così semplice, con un learning rate già scelto alla perfezione, i metodi semplici vincono. Adam dà il meglio quando i pesi sono milioni, i gradienti hanno grandezze molto diverse e nessuno conosce le curvature in anticipo, cioè quasi sempre.

### Passo 4: i mini-batch

Prevediamo il prezzo di una casa dalla superficie, con dati simulati. Dopo aver standardizzato le due colonne basta un solo peso. Alleniamo tre volte lo stesso modello, sempre con 8.000 esempi in tutto, ma divisi in modo diverso.

```python
rng = np.random.default_rng(0)
size = rng.uniform(50, 150, 2000)                         # square metres
price = 40 + 2.5 * size + rng.normal(0, 20, 2000)         # thousands of euros
x = (size - size.mean()) / size.std()
y = (price - price.mean()) / price.std()

def train(batch_size, lr=0.1, examples=8000):
    w, seen, history = 0.0, 0, []
    while seen < examples:
        pick = rng.integers(0, len(x), batch_size)        # a few random examples
        g = 2 * ((w * x[pick] - y[pick]) * x[pick]).mean()
        w -= lr * g
        seen += batch_size
        history.append(((w * x - y) ** 2).mean())
    return history

for batch_size in (1, 32, 2000):
    h = train(batch_size)
    print(f"batch of {batch_size:4d}: {len(h):4d} steps, final loss {np.mean(h[-3:]):.4f}")
```
```text
batch of    1: 8000 steps, final loss 0.0728
batch of   32:  250 steps, final loss 0.0708
batch of 2000:    4 steps, final loss 0.3309
```

Il numero riportato è la media degli ultimi tre passi. Con batch da 2.000 il gradiente è molto preciso, ma si fanno solo quattro passi e si resta a metà strada. Con batch da 32 si arriva quasi al minimo possibile, che qui è circa 0,071: il resto è rumore nei prezzi, che nessun modello può prevedere.

### Passo 5: warmup e coseno

La funzione restituisce il learning rate per ogni passo. Sotto i 100 passi sale in linea retta, poi scende con la formula del coseno.

```python
def schedule(step, total=1000, warmup=100, peak=3e-4):
    if step < warmup:
        return peak * step / warmup                       # climb in a straight line
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * progress))    # then down along a cosine

for step in (0, 50, 100, 550, 1000):
    print(f"step {step:4d}: learning rate {schedule(step):.6f}")
```
```text
step    0: learning rate 0.000000
step   50: learning rate 0.000150
step  100: learning rate 0.000300
step  550: learning rate 0.000150
step 1000: learning rate 0.000000
```

### Passo 6: il gradient clipping

Il primo gradiente è lungo 0,5 e passa intatto. Il secondo è lungo 500 e viene accorciato fino a 1.

```python
def clip(g, max_norm=1.0):
    size = np.linalg.norm(g)
    return g * min(1.0, max_norm / size)

print("ordinary gradient ", clip(np.array([0.3, 0.4])))
print("exploding gradient", clip(np.array([300.0, 400.0])))
```
```text
ordinary gradient  [0.3 0.4]
exploding gradient [0.6 0.8]
```

La direzione è la stessa, 3 a 4: cambia solo la lunghezza.

Per eseguirlo: `python learn.py run 12`.

## In produzione

### Il ciclo completo in PyTorch

Tutti i pezzi della lezione, uno per riga. Il commento dice quale:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=100)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=900)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[100])

for x, y in loader:                                              # mini-batch
    loss = loss_fn(model(x), y)                                  # forward
    optimizer.zero_grad()                                        # forget the old gradients
    loss.backward()                                              # backward
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # clipping
    optimizer.step()                                             # Adam
    scheduler.step()                                             # new learning rate
```

### Come scegliere il learning rate

È il numero più importante di tutto il training. Un metodo che funziona: prova 1e-5, 1e-4, 1e-3 e 1e-2 per qualche centinaio di passi. Scegli il più grande che fa scendere la loss senza salti, e riduci di 2 o 3 volte per sicurezza. Alcuni punti di partenza con AdamW:

| Situazione | Learning rate |
|---|--:|
| Rete piccola da zero | 1e-3 |
| Transformer da zero | da 1e-4 a 6e-4 |
| Fine-tuning di un modello già addestrato | da 1e-5 a 5e-5 |

Nel fine-tuning è molto più basso, perché i pesi sono già buoni e non bisogna rovinarli.

### Se cambi il batch, ricontrolla il learning rate

Un batch più grande dà un gradiente più affidabile e permette passi più lunghi. Con SGD si usa spesso una regola semplice: batch doppio, learning rate doppio. Con Adam l'aumento è di solito più prudente, intorno alla radice del rapporto.

### Che cosa registrare

A ogni passo salva la loss, il learning rate e la **norma del gradiente** prima del clipping. Se quest'ultima cresce piano per centinaia di passi, il training sta per rompersi, e te ne accorgi prima che la loss lo mostri.

## Errori tipici

**La loss diventa `nan` o esplode.** Quasi sempre il learning rate è troppo alto. Dividilo per 10. Se succede solo ogni tanto, aggiungi il gradient clipping.

**La loss non scende.** Può essere troppo basso, ma prima controlla il resto. Prova ad addestrare il modello su dieci esempi soltanto: se non riesce a impararli a memoria, c'è un bug nel codice, e cambiare optimizer non lo risolve.

**La loss scende subito e poi si ferma in alto.** Il learning rate era così grande da portare i pesi in una zona sbagliata. Prova un valore più basso o un warmup più lungo.

**Non mescoli i dati.** Se il dataset è ordinato, prima tutti i gatti e poi tutti i cani, ogni batch contiene una sola classe e il modello oscilla da una risposta all'altra. Mescola a ogni epoca.

**Confronti due learning rate con optimizer diversi.** 0,1 è normale per SGD e disastroso per Adam. Il learning rate va scelto di nuovo per ogni optimizer.

**Riprendi un training salvando solo i pesi.** Adam ha due medie per ogni peso. Se non le salvi, alla ripartenza tornano a zero e la loss fa un salto. Salva anche `optimizer.state_dict()` e lo stato dello scheduler.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Optimizer | Il metodo che decide come spostare i pesi a partire dal gradiente |
| Learning rate | Il numero per cui si moltiplica il gradiente a ogni passo |
| Curvatura | Quanto è stretta e ripida una valle in una certa direzione |
| Momentum | Conservare parte della velocità dei passi precedenti |
| Mini-batch | Il piccolo gruppo di esempi usato per un passo |
| SGD | Gradient descent con mini-batch scelti a caso |
| Step | Un aggiornamento dei pesi |
| Epoca | Un giro completo su tutto il dataset |
| Adam | Un optimizer che adatta il passo a ogni peso |
| Weight decay | Ridurre un po' tutti i pesi a ogni passo |
| Minimo locale | Un punto più basso di quelli vicini, ma non il più basso di tutti |
| Sella | Un punto piatto da cui si sale in alcune direzioni e si scende in altre |
| Schedule | Come cambia il learning rate durante il training |
| Warmup | La fase iniziale, in cui il learning rate sale da zero |
| Gradient clipping | Accorciare i gradienti troppo lunghi |

## Esercizio: Il tuo optimizer, pezzo per pezzo

Scrivi quello che sta dietro alla riga `AdamW(...)` di ogni programma di training: un passo di SGD con momentum, un passo di AdamW, il learning rate con warmup e discesa a coseno, e il gradient clipping.

I pesi arrivano come lista di array, perché una rete ne ha uno per layer, e vanno modificati sul posto con `p -= ...`. Fai attenzione a due dettagli che i test controllano. La correzione di Adam conta i passi a partire da 1. E nel clipping la norma è una sola, calcolata su tutti gli array insieme: se accorciassi ogni array per conto suo, cambieresti la direzione del passo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 12
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Prevedi, poi prova.** Per $L(w) = 5w^2$, qual è il learning rate massimo che non fa esplodere tutto? Calcolalo, poi verifica con un valore appena sotto e uno appena sopra. *Suggerimento: scrivi $5w^2$ nella forma $\frac{a}{2}w^2$ e ricava $a$.*
2. **Trova il momentum migliore.** Nella valle del passo 2 prova `beta` uguale a 0, 0,5, 0,8, 0,9 e 0,99 con `lr=0.04`. Quale arriva prima? Perché 0,99 va peggio? *Suggerimento: disegna il percorso, non guardare solo la loss finale.*
3. **Adam senza correzione.** Togli `m_hat` e `v_hat` e usa direttamente `m` e `v`. Quanto è lungo il primo passo rispetto a prima? *Suggerimento: confronta con il 3,2 calcolato nella lezione.*
4. **Fuga dalla conca.** Scrivi una funzione con un minimo locale e uno globale, come $x^4 - 4x^2 + x$. Partendo da $x = 2$, il gradient descent finisce in quello sbagliato. Riesci a uscirne con il momentum? *Suggerimento: prova diverse combinazioni di `lr` e `beta`.*

**Hai finito quando** davanti a una curva della loss che esplode, una che non scende e una che oscilla sai dire, per ognuna, che cosa cambieresti per primo.

## Mettiti alla prova

**1. La loss sale a ogni passo e dopo un po' diventa nan. Qual è la prima cosa da provare?**

- **A.** Aumentare il learning rate
- **B.** Ridurre il learning rate, per esempio di 10 volte
- **C.** Aggiungere altri dati

<details>
<summary>Risposta</summary>

**B.** È il segno tipico di passi troppo lunghi: ogni volta si scavalca il minimo e si finisce più in alto di prima.

</details>

**2. A che cosa serve il momentum in una valle stretta?**

- **A.** Rende più ripida la valle
- **B.** Trova sempre il minimo globale
- **C.** Smorza il rimbalzo da un lato all'altro e fa accelerare lungo il fondo

<details>
<summary>Risposta</summary>

**C.** Le spinte che cambiano segno si annullano nella media, quelle che puntano sempre dalla stessa parte si sommano.

</details>

**3. Perché si usano mini-batch da poche decine di esempi, invece di tutto il dataset a ogni passo?**

- **A.** Perché una stima approssimativa del gradiente costa molto meno, e permette molti più passi
- **B.** Perché il gradiente è più preciso
- **C.** Perché così si usa sempre l'intero dataset

<details>
<summary>Risposta</summary>

**A.** L'errore della stima cala solo con la radice del numero di esempi. Cento volte più dati danno un gradiente solo dieci volte più preciso.

</details>

**4. Che cosa ha di speciale Adam rispetto al gradient descent?**

- **A.** Non ha bisogno del gradiente
- **B.** Adatta la lunghezza del passo a ogni singolo peso
- **C.** Non ha bisogno di un learning rate

<details>
<summary>Risposta</summary>

**B.** Divide per la grandezza tipica dei gradienti di quel peso, così pesi con gradienti minuscoli e pesi con gradienti enormi si muovono a un ritmo simile.

</details>

**5. Perché si comincia il training con un warmup?**

- **A.** Per scaldare la scheda video
- **B.** Per vedere più dati all'inizio
- **C.** Perché all'inizio i gradienti sono instabili, e passi lunghi potrebbero rovinare tutto

<details>
<summary>Risposta</summary>

**C.** I pesi sono ancora casuali e le medie di Adam si basano su pochi passi. Si parte piano e si accelera quando la direzione è affidabile.

</details>

## Per approfondire

- [Why Momentum Really Works (interactive)](https://distill.pub/2017/momentum/)
- [An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)

---

[← 11. Backpropagation e autograd da zero](../11-gradients-autodiff/README.it.md) &nbsp;·&nbsp; [13. La tua prima rete neurale completa →](../13-neural-network/README.it.md)
