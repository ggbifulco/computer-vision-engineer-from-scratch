[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Attention: come le parole si influenzano a vicenda

Il meccanismo al centro di tutti gli LLM, costruito un passo alla volta: query, key, value, maschera causale, multi-head, posizione e KV cache.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-attention/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/attention)

## A cosa serve

Leggi queste due frasi in inglese:

- *We sat on the river **bank**.* (Ci siamo seduti sulla riva del fiume.)
- *The **bank** approved the loan.* (La banca ha approvato il prestito.)

*Bank* è scritto nello stesso modo, ma nella prima frase è una riva e nella seconda una banca. Tu non hai avuto dubbi, perché hai guardato le parole intorno: *river* da una parte, *loan* dall'altra.

Prima di entrare in una rete, ogni parola diventa una lista di numeri che ne riassume il significato: il suo **embedding**. Da solo però non basta. A ogni parola corrisponde **un vettore solo**, sempre uguale, che può essere al massimo una media tra i due significati. Serve qualcosa che prenda quel vettore generico e lo **corregga in base alla frase**.

Quel qualcosa è l'**attention**. Ogni parola guarda le altre, decide quali le interessano e ne assorbe un po' di informazione. È l'idea su cui si reggono tutti gli LLM: l'articolo del 2017 che ha dato il via a questa stagione si intitola *Attention Is All You Need*, "l'attention è tutto quello che ti serve".

Funziona con le parole, ma anche con i pezzi di un'immagine, con i suoni, con le proteine. Per questo si parla in generale di **token**: i pezzi in cui si divide quello che entra nella rete. In questa lezione vedrai:

- l'idea di base, con vettori da due numeri che puoi seguire a mente;
- che cosa sono **query**, **key** e **value**;
- perché si divide per una radice quadrata;
- come si impedisce al modello di sbirciare il futuro;
- perché si usano più "teste" insieme;
- come si fa a tener conto dell'ordine delle parole;
- perché i testi lunghi costano tanto, e come si risparmia lavoro.

Ti servono il prodotto tra matrici e la softmax.

## Come funziona

### L'idea: una media pesata

Diamo a ogni parola un vettore da due numeri. Il primo dice quanto parla di **natura**, il secondo quanto parla di **denaro**:

$$
\text{river} = [2, 0] \qquad \text{bank} = [1, 1] \qquad \text{loan} = [0, 2]
$$

*bank* sta nel mezzo, perché da sola è ambigua. Prendiamo ora la coppia *river bank* e facciamo tre passi.

**1. Quanto si assomigliano?** Calcoliamo il prodotto scalare tra *bank* e ogni parola della frase, se stessa compresa:

$$
\text{bank} \cdot \text{river} = 1 \cdot 2 + 1 \cdot 0 = 2 \qquad \text{bank} \cdot \text{bank} = 1 \cdot 1 + 1 \cdot 1 = 2
$$

**2. Trasformare i punteggi in pesi.** La softmax li converte in numeri positivi che sommano a 1. I punteggi sono uguali, quindi i pesi sono 0,5 e 0,5.

**3. Mescolare.** Il nuovo vettore di *bank* è la media delle parole, con quei pesi:

$$
0{,}5 \cdot [2, 0] + 0{,}5 \cdot [1, 1] = [1{,}5\,;\, 0{,}5]
$$

*bank* si è spostata verso la natura. Con *bank loan* lo stesso conto dà $[0{,}5\,;\, 1{,}5]$, e si sposta verso il denaro.

![Il vettore di bank si sposta verso river o verso loan](figures/bank.it.svg)

*Stessa parola di partenza, due vettori diversi all'arrivo. Il significato ora dipende dalla frase.*

Questa è l'attention, tutta: **confronta, trasforma in pesi, mescola**. Il resto della lezione la rende più potente.

### Query, key, value

Nell'esempio ogni parola usa lo stesso vettore per tre mestieri diversi: per cercare, per farsi trovare e per dare il suo contenuto. È limitante. Pensa a una biblioteca:

- hai in mente quello che cerchi, "un libro sui vulcani": è la **query**;
- ogni libro ha un'etichetta sul dorso, che serve a farsi trovare: è la **key**;
- quello che ti porti a casa è il contenuto del libro: è il **value**.

L'etichetta e il contenuto sono cose diverse, e quello che cerchi non è un libro. Allo stesso modo, in una frase, il pronome *lei* **cerca** un nome femminile; *Anna* si **presenta** come nome femminile di persona; quello che **passa** a *lei* è tutto ciò che si sa di Anna.

Allora da ogni token ricaviamo tre vettori, moltiplicando il suo embedding per tre matrici. Se $X$ è la tabella con un token per riga:

$$
Q = X W_q \qquad K = X W_k \qquad V = X W_v
$$

$W_q$, $W_k$ e $W_v$ sono **pesi**: partono casuali e si imparano con il training. È il modello a scoprire che cosa conviene cercare e che cosa conviene offrire.

![Dai token si ricavano query, key e value, poi punteggi, pesi e media](figures/qkv.it.svg)

*Query e key decidono quanto peso dare a ogni token. I value sono quello che viene mescolato.*

### La formula completa

Con le matrici, tutti i token si elaborano insieme. Il prodotto $QK^\top$ contiene il prodotto scalare di ogni query con ogni key: con $n$ token è una tabella $n \times n$. La formula più famosa del deep learning è questa:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

Leggiamola dall'interno verso l'esterno:

| Pezzo | Dimensioni | Che cosa fa |
|---|---|---|
| $QK^\top$ | $n \times n$ | confronta ogni token con ogni altro |
| $/ \sqrt{d_k}$ | $n \times n$ | tiene i punteggi a una grandezza ragionevole |
| softmax | $n \times n$ | trasforma ogni **riga** in pesi che sommano a 1 |
| $\cdot\, V$ | $n \times d_k$ | per ogni token, media pesata dei value |

$d_k$ è la lunghezza dei vettori query e key. L'unica cosa che manca da spiegare è quella radice.

### Perché si divide per la radice di d

Un prodotto scalare somma tanti termini quanti sono i numeri del vettore. Più il vettore è lungo, più la somma può andare lontano da zero. Dalla lezione sulla statistica: sommando $d$ numeri indipendenti con varianza 1, la varianza diventa $d$ e la deviazione standard $\sqrt{d}$. Con vettori da 512 numeri i punteggi oscillano tipicamente intorno a $\pm 23$.

La softmax usa l'esponenziale, e con numeri così grandi esagera: un punteggio che supera un altro di 10 riceve un peso $e^{10} \approx 22.000$ volte maggiore. Tutto il peso va a un token solo.

![I pesi con e senza la divisione per la radice di d](figures/saturation.it.svg)

*Stessi vettori. A sinistra un token si prende tutto, a destra ognuno ha la sua parte.*

Perché è un male? Quando la softmax è così netta, il suo gradiente è quasi zero: spostare un po' i pesi non cambia niente, e la rete non sa più in che direzione correggersi. Dividere per $\sqrt{d_k}$ riporta la deviazione standard a 1, qualunque sia la lunghezza dei vettori.

### La maschera causale: vietato sbirciare

Un modello linguistico impara a prevedere la parola successiva. Se durante il training gli mostriamo la frase intera, l'attention di ogni parola può guardare anche quella **dopo**, cioè la risposta. Sarebbe come fare un esame con le soluzioni sul banco.

Il rimedio è semplice: prima della softmax, si mette $-\infty$ in tutti i punteggi che riguardano token futuri. Dato che $e^{-\infty} = 0$, il loro peso diventa zero, e gli altri pesi continuano a sommare a 1.

![Pesi di attention senza e con la maschera causale](figures/mask.it.svg)

*Ogni riga è un token che guarda, ogni colonna un token guardato. Con la maschera la prima parola può guardare solo se stessa. (I pesi sono quelli di un modello non addestrato.)*

Si chiama **maschera causale**, perché il futuro non può influenzare il passato. Ha anche un vantaggio enorme: in una sola passata il modello fa una previsione valida per **ogni** posizione. Una frase di 1.000 token vale 1.000 esercizi.

Non tutti i modelli la usano. Quelli che creano embedding, per esempio, leggono il testo in entrambe le direzioni: non devono indovinare niente, quindi non c'è niente da nascondere.

### Tante teste invece di una

In una frase ci sono molte relazioni diverse, tutte insieme: il verbo con il soggetto, l'aggettivo con il nome, il pronome con la persona. Una sola attention produce una sola serie di pesi, e dovrebbe farle convivere tutte.

La soluzione è fare **più attention in parallelo**, dette *head*, "teste". Per non aumentare il costo, si divide il vettore: 32 numeri con 4 head significa 4 attention che lavorano su 8 numeri ciascuna.

![Un vettore da 32 numeri diviso tra quattro head](figures/heads.it.svg)

*Ogni head lavora sul suo pezzo, con i suoi pesi. Alla fine i risultati si rimettono in fila e un'ultima matrice li mescola.*

Nessuno assegna i compiti: si specializzano da sole durante il training. Guardando dentro un modello addestrato se ne trovano alcune che hanno imparato a cercare la risposta giusta nella frase.

### E l'ordine delle parole?

C'è un problema che forse hai già notato. I punteggi dipendono solo dai **vettori**, non da dove si trovano. Per l'attention "il cane morde l'uomo" e "l'uomo morde il cane" contengono le stesse parole, e quindi, senza altri accorgimenti, la stessa informazione.

La posizione va aggiunta a parte. I modi principali sono due.

**Sommare un vettore di posizione.** Oltre alla tabella degli embedding dei token se ne impara una seconda, con un vettore per la posizione 0, uno per la 1 e così via. Si sommano. È il metodo più semplice, usato da BERT e dai primi GPT. Il difetto è che oltre l'ultima posizione della tabella il modello non sa che cosa fare.

**Ruotare query e key: RoPE.** È il metodo usato dalla maggior parte degli LLM recenti (*rotary position embedding*). Si prendono i numeri del vettore a coppie, ogni coppia è una freccia su un piano, e la si ruota di un angolo proporzionale alla posizione.

![Ruotando query e key, l'angolo tra loro dipende solo dalla distanza](figures/rope.it.svg)

*A sinistra i token sono in posizione 5 e 2, a destra in posizione 9 e 6. In entrambi i casi la distanza è 3.*

Il prodotto scalare dipende dall'angolo **tra** le due frecce. Se entrambe ruotano, quello che resta è la differenza tra le due posizioni. Per una coppia che ruota alla velocità $\theta$:

$$
\text{angolo aggiunto} = \theta \cdot (\text{pos}_q - \text{pos}_k)
$$

È proprio quello che serve al linguaggio: "l'aggettivo sta subito prima del nome" vale a inizio pagina come a pagina 40. Coppie diverse ruotano a velocità diverse, come le lancette di un orologio: quelle veloci distinguono le parole vicine, quelle lente danno un'idea della distanza generale.

### Quanto costa

Ogni token si confronta con ogni altro. Con $n$ token i punteggi sono

$$
n \times n = n^2
$$

Con 1.000 token sono un milione, con 100.000 token **dieci miliardi**, per ogni head di ogni layer. Raddoppiare il testo quadruplica il lavoro. È uno dei motivi per cui i contesti lunghi sono costosi.

Durante la generazione, però, si può risparmiare molto. Il modello produce un token alla volta e, grazie alla maschera causale, aggiungerne uno non cambia nulla per i precedenti: le loro key e i loro value restano validi. Basta conservarli.

![Lavoro necessario per generare il sesto token, senza e con KV cache](figures/cache.it.svg)

*Senza cache si ricalcola tutta la tabella a ogni token. Con la cache serve solo l'ultima riga.*

Questa memoria si chiama **KV cache**. Fa risparmiare calcoli e in cambio occupa spazio: su un server che serve molte persone, spesso è lei a riempire la memoria della GPU, più dei pesi del modello.

## Scriviamo il codice

Scriviamo l'attention in NumPy, partendo dall'esempio di *bank* e arrivando alla versione usata nei modelli veri.

### Passo 1: rifare il conto a mano

`X @ X.T` calcola in un colpo solo tutti i prodotti scalari tra le parole della frase. La `softmax` è quella della lezione sui logaritmi: sottrae il massimo per evitare numeri enormi.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

#                    nature money
words = {"river": [2.0, 0.0], "bank": [1.0, 1.0], "loan": [0.0, 2.0]}

for sentence in ("river bank", "bank loan"):
    X = np.array([words[w] for w in sentence.split()])
    weights = softmax(X @ X.T)                       # how much each word looks at the others
    mixed = weights @ X                              # weighted average of the vectors
    i = sentence.split().index("bank")
    print(f"{sentence!r}: weights of 'bank' {weights[i].round(2)}, new vector {mixed[i].round(2)}")
```
```text
'river bank': weights of 'bank' [0.5 0.5], new vector [1.5 0.5]
'bank loan': weights of 'bank' [0.5 0.5], new vector [0.5 1.5]
```

Gli stessi numeri del conto a mano. Accanto a *river* il vettore di *bank* diventa [1,5; 0,5], accanto a *loan* diventa [0,5; 1,5].

### Passo 2: query, key e value

Ora le tre matrici di pesi. Non abbiamo ancora un modello addestrato, quindi le riempiamo di numeri casuali: i risultati non avranno un significato, ma possiamo controllare che i conti e le dimensioni tornino. Quattro token, 8 numeri ciascuno, query e key da 4.

```python
rng = np.random.default_rng(0)
n, d, dk = 4, 8, 4                                   # 4 tokens, 8 numbers each, queries of 4
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, dk)) for _ in range(3))

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(dk)
weights = softmax(scores)
out = weights @ V
print("Q", Q.shape, " scores", scores.shape, " out", out.shape)
print("weights, one row per token:\n", weights.round(2))
print("each row adds up to", weights.sum(axis=1).round(6))
```
```text
Q (4, 4)  scores (4, 4)  out (4, 4)
weights, one row per token:
 [[0.28 0.24 0.28 0.2 ]
 [0.21 0.14 0.29 0.36]
 [0.4  0.13 0.3  0.17]
 [0.19 0.27 0.24 0.3 ]]
each row adds up to [1. 1. 1. 1.]
```

`scores` è 4×4: ogni token contro ogni token. Leggi la tabella dei pesi **per righe**: la prima riga dice che il primo token prende il 28% da se stesso, il 24% dal secondo, il 28% dal terzo e il 20% dal quarto. Ogni riga somma a 1, le colonne no: un token può essere interessante per tutti o per nessuno.

### Passo 3: l'effetto della radice

Verifichiamo l'affermazione sulla radice di $d$. Confrontiamo una query casuale con dieci key casuali, ripetiamo 2.000 volte, e guardiamo due cose: quanto sono sparsi i punteggi e quanto pesa, in media, il token più importante.

```python
for d_model in (4, 64, 1024):
    q, k = rng.normal(size=(2000, d_model)), rng.normal(size=(2000, 10, d_model))
    raw = np.einsum("nd,nkd->nk", q, k)              # one query against ten keys, 2,000 times
    top = lambda s: softmax(s).max(axis=1).mean()
    print(f"d = {d_model:4d}   spread of the scores {raw.std():5.1f}   "
          f"largest weight {top(raw):.2f}, after dividing {top(raw / np.sqrt(d_model)):.2f}")
```
```text
d =    4   spread of the scores   2.0   largest weight 0.49, after dividing 0.30
d =   64   spread of the scores   8.0   largest weight 0.86, after dividing 0.32
d = 1024   spread of the scores  32.0   largest weight 0.97, after dividing 0.32
```

La dispersione è 2, 8 e 32: esattamente $\sqrt{4}$, $\sqrt{64}$ e $\sqrt{1024}$. Senza divisione, con vettori da 1.024 numeri il token più forte si prende in media il 97% del peso, anche se tutto è casuale e nessuno lo merita. Con la divisione resta intorno al 30%, qualunque sia la dimensione.

### Passo 4: nascondere il futuro

`np.triu(..., k=1)` crea una tabella che vale `True` sopra la diagonale, cioè dove la colonna (il token guardato) viene dopo la riga (il token che guarda). In quelle caselle mettiamo $-\infty$.

```python
hidden = np.triu(np.ones((n, n), bool), k=1)         # True above the diagonal: the future
masked = np.where(hidden, -np.inf, scores)
print(softmax(masked).round(2))
```
```text
[[1.   0.   0.   0.  ]
 [0.61 0.39 0.   0.  ]
 [0.48 0.16 0.36 0.  ]
 [0.19 0.27 0.24 0.3 ]]
```

Il primo token può guardare solo se stesso, quindi il peso è 1. Il secondo divide l'attenzione tra due, e così via. L'ultima riga è identica a prima: l'ultimo token vedeva già tutto.

### Passo 5: più head insieme

Mettiamo tutto in una classe. La parte delicata è `split`, che prende un vettore da 32 numeri e lo riorganizza in 4 head da 8. `reshape` taglia il vettore in pezzi, `transpose(1, 0, 2)` porta le head davanti, così il prodotto tra matrici lavora su ognuna separatamente.

Alla fine facciamo un controllo che vale più di tante spiegazioni: modifichiamo l'ultimo token e guardiamo se cambia l'output dei precedenti. Con una maschera corretta non deve cambiare.

```python
class MultiHeadAttention:
    def __init__(self, d, heads, rng):
        assert d % heads == 0
        self.heads, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                              # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.heads, self.dk).transpose(1, 0, 2)

    def __call__(self, x):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)               # (heads, n, n)
        future = np.triu(np.ones((len(x), len(x)), bool), k=1)
        weights = softmax(np.where(future, -np.inf, scores))
        joined = (weights @ v).transpose(1, 0, 2).reshape(x.shape)         # heads side by side
        return joined @ self.Wo, weights

attention = MultiHeadAttention(d=32, heads=4, rng=rng)
x = rng.normal(size=(6, 32))                         # 6 tokens of 32 numbers
out, w = attention(x)
print("output", out.shape, " weights", w.shape)

changed = x.copy()
changed[5] += 10                                     # tamper with the last token
out2, _ = attention(changed)
print("first five unchanged:", np.allclose(out[:5], out2[:5]))
print("last one changed:    ", not np.allclose(out[5], out2[5]))
```
```text
output (6, 32)  weights (4, 6, 6)
first five unchanged: True
last one changed:     True
```

L'output ha la stessa forma dell'input, (6, 32): sono sei token entrati e sei usciti, ognuno arricchito dal contesto. È importante, perché così si possono mettere più attention una dopo l'altra. I pesi sono (4, 6, 6): una tabella 6×6 per ogni head.

Il controllo è superato. Tieni da parte questo trucco del "manomettere il futuro": è il modo più rapido per scoprire una maschera sbagliata.

### Passo 6: la posizione

Prima verifichiamo il problema: togliendo la maschera e invertendo l'ordine delle parole, i risultati sono gli stessi, soltanto in ordine inverso. Poi scriviamo RoPE. `rotate` divide il vettore a metà e usa le due metà come coordinate di tante frecce, ognuna ruotata con la formula della rotazione vista in algebra lineare.

```python
def rotate(x, positions, base=10000.0):
    half = x.shape[-1] // 2
    speed = base ** (-np.arange(half) / half)        # the first pairs turn fast, the last slowly
    angle = positions[:, None] * speed
    a, b = x[:, :half], x[:, half:]
    return np.concatenate([a * np.cos(angle) - b * np.sin(angle),
                           a * np.sin(angle) + b * np.cos(angle)], axis=1)

no_mask = lambda x: softmax(x @ x.T) @ x
x = rng.normal(size=(3, 8))
print("same result with the words reversed:", np.allclose(no_mask(x)[::-1], no_mask(x[::-1])))

q, k = rng.normal(size=(1, 8)), rng.normal(size=(1, 8))
for pq, pk in ((5, 2), (105, 102), (5, 4)):
    score = (rotate(q, np.array([pq])) @ rotate(k, np.array([pk])).T).item()
    print(f"query at {pq:3d}, key at {pk:3d}: score {score:.4f}")
```
```text
same result with the words reversed: True
query at   5, key at   2: score 0.4103
query at 105, key at 102: score 0.4103
query at   5, key at   4: score -0.5601
```

Con la query in 5 e la key in 2 il punteggio è 0,4103; in 105 e 102 è **identico**, perché la distanza è sempre 3. Con la key in 4 cambia: adesso la distanza è 1. Il modello può quindi imparare regole come "guarda la parola subito prima", e applicarle in qualunque punto del testo.

Per eseguirlo: `python learn.py run 35`.

## In produzione

### In PyTorch è una riga

Nei progetti veri l'attention non si scrive a mano. PyTorch ha una funzione che sceglie da sola l'implementazione più veloce per la tua scheda (la più nota si chiama FlashAttention):

```python
import torch.nn.functional as F

out = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # q, k, v: (batch, heads, tokens, dk)
```

Fa esattamente quello che hai scritto tu, radice e maschera comprese. Puoi usarla come controprova del tuo codice.

### Quanta memoria occupa la KV cache

Per ogni token generato si conservano una key e un value, in ogni layer:

$$
\text{memoria} = 2 \cdot \text{layer} \cdot \text{head} \cdot d_k \cdot \text{token} \cdot \text{byte}
$$

Un modello con 32 layer, 32 head da 128 numeri, in precisione a 16 bit (2 byte), con 8.000 token di contesto occupa $2 \cdot 32 \cdot 32 \cdot 128 \cdot 8.000 \cdot 2 \approx 4{,}2$ GB. Per **una** conversazione. Con venti utenti insieme la cache pesa più del modello.

Per questo gli LLM recenti fanno condividere key e value a gruppi di head:

| Variante | Come funziona | Cache |
|---|---|---|
| **Multi-head** (MHA) | ogni query ha le sue key e i suoi value | 100% |
| **Grouped-query** (GQA) | per esempio 32 head di query e 8 di key e value | 25% |
| **Multi-query** (MQA) | una sola serie di key e value per tutte | circa 3% |

GQA è oggi la scelta più comune: perde pochissimo in qualità e divide la cache per quattro.

### Riutilizzare l'inizio del prompt

Se cento richieste cominciano con le stesse istruzioni, key e value di quella parte sono identici. Molti provider li conservano tra una richiesta e l'altra: si chiama **prompt caching**, e rende l'input molto più economico. Funziona solo se l'inizio è uguale **token per token**. Quindi metti prima le parti fisse e in fondo quelle che cambiano, come la domanda dell'utente.

## Errori tipici

**Maschera spostata di una posizione.** Se scrivi `k=0` invece di `k=1`, ogni token non vede nemmeno se stesso, e la prima riga è tutta $-\infty$: la softmax restituisce `nan`. Con `k=2` succede di peggio: ogni token vede quello successivo. La loss crolla che è una meraviglia, e il testo generato non ha senso. Se una loss sembra troppo bella, manometti il futuro e controlla.

**Padding non nascosto.** Per mettere nello stesso batch frasi di lunghezza diversa si aggiungono token vuoti. Se non li mascheri, si prendono una parte dei pesi, e il risultato di una frase dipende da quanto sono lunghe le **altre**.

**Softmax sulla dimensione sbagliata.** I pesi devono sommare a 1 lungo le righe, cioè sulle key (`axis=-1`). Sulle colonne il codice gira lo stesso, e il modello impara male.

**`reshape` senza `transpose`.** Passando da (n, 32) a (4, n, 8) con un solo `reshape`, i numeri di token diversi si mescolano. Le dimensioni sono giuste, il contenuto no. L'ordine corretto è prima `reshape(n, 4, 8)`, poi lo scambio degli assi.

**Usare i pesi come spiegazione.** È tentante dire "il modello ha risposto così perché ha guardato questa parola". I pesi dicono da dove è passata l'informazione in un punto della rete, non il motivo della risposta. Sono un indizio, non una prova.

**Riempire il contesto perché tanto c'è posto.** Un contesto di 200.000 token non è gratis: costa, rallenta, e le informazioni a metà di un testo lunghissimo vengono spesso trascurate. Meglio pochi token giusti.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| **Attention** | il meccanismo con cui ogni token raccoglie informazioni dagli altri, con una media pesata |
| **Self-attention** | attention tra i token dello stesso testo |
| **Query** | il vettore che dice che cosa sta cercando un token |
| **Key** | il vettore con cui un token si fa trovare |
| **Value** | l'informazione che un token passa a chi lo guarda |
| **Pesi di attention** | numeri tra 0 e 1, che sommano a 1 per ogni token che guarda |
| **Maschera causale** | il blocco che impedisce di guardare i token futuri |
| **Head** | una delle attention che lavorano in parallelo, ognuna su una parte del vettore |
| **RoPE** | *rotary position embedding*: indica la posizione ruotando query e key |
| **KV cache** | la memoria che conserva key e value dei token già elaborati |
| **GQA** | *grouped-query attention*: più head di query condividono le stesse key e gli stessi value |
| **Transformer** | l'architettura fatta di blocchi con attention e rete feed-forward: la costruisci nella prossima lezione |

## Esercizio: La KV cache

Un modello che scrive un token alla volta, se programmato in modo ingenuo, a ogni parola ricalcola l'attention di tutto il testo dall'inizio. Con la KV cache il lavoro già fatto si conserva.

Comincia dalla causal attention con una head sola, quella della lezione. Poi scrivi `CachedAttention`: ogni chiamata a `step` riceve soltanto i token **nuovi**, ne calcola key e value, li aggiunge a quelli conservati e restituisce l'output dei nuovi token. Il risultato deve coincidere con quello calcolato tutto insieme.

C'è un caso delicato. All'inizio il prompt arriva in un colpo solo, quindi i token nuovi possono essere più di uno: anche tra loro nessuno deve vedere quelli che vengono dopo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 35
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

**1. A mano.** Prendi *river* = [2, 0], *bank* = [1, 1] e *loan* = [0, 2]. Nella frase "river bank loan", quale diventa il nuovo vettore di *bank*? E quello di *river*?
*Suggerimento:* per *river* i tre punteggi sono 4, 2 e 0. Usa la softmax del Passo 1 per trasformarli in pesi.

**2. Rompi la maschera.** Nel Passo 5 cambia `k=1` in `k=2` e riesegui il controllo sul futuro. Che cosa stampa? E con `k=0`?
*Suggerimento:* guarda anche i pesi, non solo il risultato del confronto.

**3. Quanto costa il contesto.** Calcola la KV cache di un modello con 28 layer, 16 head da 128 numeri, a 16 bit, con 4.000 e con 32.000 token. Poi rifai il conto con GQA e 4 head di key e value.
*Suggerimento:* usa la formula, cambiando soltanto il numero di head.

**4. Scrivi la KV cache.** Aggiungi alla classe del Passo 5 un metodo che riceve un token alla volta e riutilizza key e value già calcolati. È anche l'esercizio con i test di questa lezione.
*Suggerimento:* l'ultima riga dei punteggi è `q_nuovo @ K_tutte.T`. Un token alla volta la maschera non serve: il futuro non esiste ancora.

**Hai finito quando** l'output calcolato un token alla volta coincide con quello calcolato sull'intera sequenza, a meno di differenze di arrotondamento (`np.allclose`).

## Mettiti alla prova

**1. Che cosa produce l'attention per ogni token?**

- **A.** Una media pesata dei value dei token che può vedere
- **B.** Il token più probabile dopo di lui
- **C.** Un numero che dice quanto il token è importante

<details>
<summary>Risposta</summary>

**A.** I pesi vengono dal confronto tra la query del token e le key di tutti gli altri. Con quei pesi si fa la media dei value.

</details>

**2. Perché i punteggi si dividono per la radice di d?**

- **A.** Per risparmiare memoria
- **B.** Perché con vettori lunghi diventano grandi, e la softmax dà tutto il peso a un token solo
- **C.** Per far sommare i pesi a 1

<details>
<summary>Risposta</summary>

**B.** Una softmax così netta ha gradienti quasi nulli, e il modello smette di imparare. A far sommare i pesi a 1 ci pensa già la softmax.

</details>

**3. A cosa serve la maschera causale?**

- **A.** A impedire a ogni token di vedere quelli che vengono dopo
- **B.** A nascondere le parole volgari
- **C.** A ignorare i token più vecchi

<details>
<summary>Risposta</summary>

**A.** Un modello che deve prevedere la parola successiva non può averla già sotto gli occhi, altrimenti copierebbe la risposta.

</details>

**4. Raddoppi la lunghezza del testo. Quanti punteggi di attention servono?**

- **A.** Il doppio
- **B.** Lo stesso numero
- **C.** Il quadruplo

<details>
<summary>Risposta</summary>

**C.** Ogni token si confronta con tutti gli altri, quindi i punteggi sono n × n.

</details>

**5. Senza informazioni sulla posizione, e senza maschera, che cosa vede l'attention in una frase?**

- **A.** Solo la prima parola
- **B.** Un insieme di parole senza ordine
- **C.** Le parole in ordine inverso

<details>
<summary>Risposta</summary>

**B.** I punteggi dipendono solo dai vettori, non da dove si trovano. Per questo la posizione va aggiunta, per esempio con RoPE.

</details>

## Per approfondire

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Jay Alammar: The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [3Blue1Brown: Attention in transformers, step by step](https://www.3blue1brown.com/lessons/attention)

---

[← 34. Visual odometry e SLAM: sapere dove sei senza GPS](../../05-actions-3d-and-robots/34-visual-odometry-slam/README.it.md) &nbsp;·&nbsp; [36. Vision Transformer: leggere una foto come una frase →](../36-vision-transformer/README.it.md)
