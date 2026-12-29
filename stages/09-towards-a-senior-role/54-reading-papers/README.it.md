[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Leggere un paper e rifarne l'esperimento

Ogni settimana esce un metodo che batte tutti. Impari a capire in cinque minuti se ti serve, a rifarne l'esperimento con dieci semi, a smontarlo pezzo per pezzo e a scoprire quanto resta con un confronto leale.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/54-reading-papers/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/reading-papers)

## A cosa serve

Lunedì qualcuno del team condivide un paper: *"Una riga di codice, +8 punti con le etichette sporche. Mettiamolo in produzione."* Le nostre etichette sono sporche. Il paper è di un laboratorio famoso. La tabella è chiarissima.

Venerdì, dopo una settimana di lavoro, i punti guadagnati sono zero.

Nessuno ha mentito. Il paper usava altri dati, un modello più grande, un training più lungo. E la baseline con cui si confrontava non è la vostra. **Un risultato vale nelle condizioni in cui è stato misurato**, e capire quali siano è un mestiere.

Nei ruoli senior questo mestiere ti viene chiesto di continuo. Escono centinaia di paper al giorno: leggerli tutti è impossibile, ignorarli è rischioso. Devi saper dire, in fretta e con argomenti:

- *non ci riguarda*, dopo cinque minuti;
- *interessante, ma non ci credo ancora*, dopo un'ora;
- *l'ho rifatto sui nostri dati, ecco quanto resta*, dopo qualche giorno.

In questa lezione fai tutto il percorso su un paper vero, **mixup** del 2017, con un esperimento che gira sul tuo computer in due minuti. La sua fine è istruttiva.

## Come funziona

### Tre letture, non una

Un paper non si legge dall'inizio alla fine. L'idea, proposta da S. Keshav, è di passarci sopra al massimo tre volte, ogni volta con una domanda diversa.

![Tre letture](figures/passes.it.svg)

**Prima lettura.** Titolo, abstract, figure, conclusioni. Alla fine devi saper completare questa frase: *"Prima si faceva così, loro cambiano questo, e dicono di guadagnare tanto su questi dati."* Se non ci riesci, il paper è scritto male o non è il tuo campo.

**Seconda lettura.** Il metodo e la tabella principale. Le formule si leggono a parole: che cosa entra, che cosa esce, che cosa c'è di nuovo rispetto a ciò che conosci.

**Terza lettura.** Solo se vuoi rifarlo. Qui conta l'appendice: learning rate, numero di epoche, come sono stati preparati i dati.

### Da un'affermazione a una prova

L'abstract contiene **affermazioni**. Per ognuna cerca la prova e scrivila in una riga.

| L'affermazione | Dove è la prova | Con che cosa si confronta | Che cosa non dice |
|---|---|---|---|
| Migliora la generalizzazione | Tabelle su immagini, voce, tabelle | Stesso modello senza mixup | Se vale con 500 esempi |
| Impara meno a memoria le etichette sbagliate | Tabella con etichette corrotte | Modello normale e dropout | Se vale con reti piccole |

È la tabella che ti serve per decidere. La quarta colonna è la più importante, perché di solito **descrive te**.

### Il metodo in due righe

Mixup prende due esempi a caso e li mescola, nella stessa proporzione, sia nell'immagine sia nella risposta:

$$\tilde{x} = \lambda \, x_i + (1 - \lambda) \, x_j \qquad \tilde{y} = \lambda \, y_i + (1 - \lambda) \, y_j$$

![Due cifre mescolate](figures/blend.it.svg)

La lettera $\lambda$ è un numero a caso tra 0 e 1, estratto da una distribuzione chiamata Beta. L'idea: se tra un 3 e un 7 la rete deve cambiare risposta **gradualmente**, non può imparare a memoria ogni singolo esempio.

### Leggere una tabella dei risultati

Parti dalla **didascalia**: dice quale metrica, su quali dati, con quanti run. Poi guarda la baseline più forte, non la prima riga. Calcola la differenza sia in punti sia in errori: passare dal 97% al 98% è un punto solo, ma toglie un errore su tre. Infine cerca ciò che manca: il costo, la variazione tra run, un dataset che gli altri usano e qui non c'è. Le assenze raccontano spesso più dei numeri.

### Quando un miglioramento è vero

Tre domande, in quest'ordine.

1. **È più grande del caso?** Lo stesso modello, con un altro seme, dà un altro numero. Serve la differenza su più run, con il suo intervallo.
2. **Il confronto è leale?** Il metodo nuovo riceve di solito molte più cure della baseline.
3. **Viene dall'idea?** Forse basta una parte del metodo, o qualcosa di più semplice che fa lo stesso effetto. Lo scopri con un'**ablation**: togli un pezzo alla volta.

## Scriviamo il codice

### Passo 1: tradurre la formula

Usiamo le cifre scritte a mano di scikit-learn: 500 per il training, 500 per le scelte, il resto per il test. Una formula di due righe diventa una funzione di due righe. Poi si controlla a occhio.

```python
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
order = torch.tensor(np.random.default_rng(0).permutation(len(X)))
tr, va, te = order[:500], order[500:1000], order[1000:]          # few examples: easy to overfit

def mix(x, t, a, rng):
    """Equation 1 of the paper: a random blend of two examples and of their two answers"""
    lam = rng.beta(a, a); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], lam * t + (1 - lam) * t[other]

rng = np.random.default_rng(1); some = tr[3:7]; t = F.one_hot(y[some], 10).float()
mx, mt = mix(X[some], t, 1.0, rng)
print("answers before:", y[some].tolist())
for row in mt: print("blended:", {k: round(v, 2) for k, v in enumerate(row.tolist()) if v > 0})
```
```text
answers before: [2, 5, 6, 6]
blended: {2: 0.42, 5: 0.58}
blended: {5: 0.42, 6: 0.58}
blended: {6: 1.0}
blended: {2: 0.58, 6: 0.42}
```

Un'immagine metà 2 e metà 5 ha una risposta metà 2 e metà 5. Due 6 mescolati restano un 6. La traduzione è giusta. Questo controllo da dieci secondi trova la maggior parte degli errori.

### Passo 2: prima la baseline

La regola che tutti vorrebbero saltare: **niente metodo nuovo finché la baseline non torna**. Dieci run identici, cambia solo il seme.

```python
def train(blend=None, seed=0, noise=0.0, epochs=60, lr=3e-3, width=256, split=te):
    """One run. `blend` receives a batch and gives back another one. Returns the accuracy"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    t = y[tr].clone(); bad = torch.tensor(rng.random(len(tr)) < noise)
    t[bad] = torch.tensor(rng.integers(0, 10, int(bad.sum())))   # some labels become random
    T = F.one_hot(t, 10).float()
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                        nn.Linear(width, 10))
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(epochs):
        for i in torch.tensor(rng.permutation(len(tr))).split(50):
            bx, bt = X[tr][i], T[i]
            if blend: bx, bt = blend(bx, bt, rng)
            loss = F.cross_entropy(net(bx), bt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return (net(X[split]).argmax(1) == y[split]).float().mean().item()

base = [train(seed=s) for s in range(10)]
print(f"baseline, ten seeds: mean {np.mean(base):.1%}, from {min(base):.1%} to {max(base):.1%}")
```
```text
baseline, ten seeds: mean 96.8%, from 96.4% to 97.1%
```

Tra il run peggiore e il migliore ci sono 0,7 punti. Chiunque dichiari un guadagno di 0,4 con un run solo non sta dicendo nulla.

### Passo 3: la prima affermazione

"Migliora la generalizzazione." Per ogni seme confrontiamo i due metodi, poi calcoliamo un intervallo sulla differenza.

```python
def compare(a, b):
    """Same seeds in both: look at the difference run by run, with a 95% range"""
    d = np.array(b) - np.array(a); r = np.random.default_rng(0)
    means = d[r.integers(0, len(d), (5000, len(d)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return f"{d.mean():+.1%} (from {lo:+.1%} to {hi:+.1%}), better in {(d > 0).sum()} of {len(d)}"

mixup = lambda x, t, rng: mix(x, t, 1.0, rng)
ours = [train(mixup, s) for s in range(10)]
print(f"clean labels: {np.mean(base):.1%} -> {np.mean(ours):.1%}, {compare(base, ours)}")
```
```text
clean labels: 96.8% -> 96.6%, -0.2% (from -0.4% to +0.1%), better in 5 of 10
```

![Dieci run per metodo](figures/seeds.it.svg)

*Un punto per ogni run. La linea bianca è la media.*

Qui mixup **non** aiuta: l'intervallo contiene lo zero. Il paper è sbagliato? No. È stato provato su reti molto più grandi e problemi più difficili. La nostra baseline è già al 97%, e resta poco da guadagnare. Il risultato corretto da riportare è: *"nelle nostre condizioni, nessuna differenza misurabile"*.

### Passo 4: la seconda affermazione

"Impara meno a memoria le etichette sbagliate." Ora il 20% o il 40% delle etichette di training viene sostituito con una cifra a caso. Il test resta pulito.

```python
noisy = {}
for share in (0.2, 0.4):
    a, b = ([train(f, s, share) for s in range(10)] for f in (None, mixup))
    noisy[share] = (a, b)
    print(f"{share:.0%} wrong labels: {np.mean(a):.1%} -> {np.mean(b):.1%}, {compare(a, b)}")
```
```text
20% wrong labels: 83.0% -> 87.8%, +4.8% (from +3.7% to +5.9%), better in 10 of 10
40% wrong labels: 67.7% -> 76.2%, +8.5% (from +7.1% to +10.3%), better in 10 of 10
```

Questa volta è netto: +8,5 punti, dieci semi su dieci. L'affermazione è **riprodotta**. Qui la maggior parte delle persone si ferma, e apre la pull request.

### Passo 5: smontarlo

Da dove vengono quegli 8,5 punti? Proviamo solo le immagini mescolate, solo le risposte mescolate, e un estraneo: un po' di rumore casuale sui pixel, che con mixup non c'entra niente.

```python
def inputs_only(x, t, rng):                                      # blends images, keeps one answer
    lam = max(l := rng.beta(1, 1), 1 - l); other = torch.tensor(rng.permutation(len(x)))
    return lam * x + (1 - lam) * x[other], t

def answers_only(x, t, rng): return x, mixup(x, t, rng)[1]       # softer answers, same images

def plain_noise(x, t, rng): return x + 0.2 * torch.randn_like(x), t

pieces = {"images only": inputs_only, "answers only": answers_only, "random noise": plain_noise}
ablation = {"nothing": noisy[0.4][0], "whole method": noisy[0.4][1]}
ablation |= {name: [train(f, s, 0.4) for s in range(10)] for name, f in pieces.items()}
for name, got in ablation.items(): print(f"{name:13}{np.mean(got):.1%}  spread {np.std(got):.1%}")
```
```text
nothing      67.7%  spread 2.9%
whole method 76.2%  spread 2.0%
images only  73.8%  spread 2.4%
answers only 78.8%  spread 5.5%
random noise 78.7%  spread 2.3%
```

![L'ablation](figures/pieces.it.svg)

*Il punto è la media, la riga mostra di quanto variano i run.*

Il rumore a caso arriva a 78,7%: **almeno quanto** il metodo intero. Quindi, su questo problema, il merito non è dell'idea elegante. Qualunque cosa renda più difficile imparare a memoria aiuta.

Il paper aveva fatto un'ablation simile, rumore compreso, e aveva trovato l'opposto: mixup nettamente migliore, il rumore quasi inutile. Con una rete profonda, su fotografie. Non c'è contraddizione. C'è la prova che un'ablation **va rifatta nelle tue condizioni**.

### Passo 6: un confronto leale

Resta un sospetto. Con etichette sbagliate, 60 epoche di training sono tante: la baseline ha tutto il tempo di impararle. E se si fermasse prima? Per ogni metodo cerchiamo il numero di epoche migliore sui 500 esempi di validation, poi torniamo al test.

```python
lengths = (3, 5, 10, 20, 60)
table = {name: {e: np.mean([train(f, s, 0.4, e, split=va) for s in range(5)]) for e in lengths}
         for name, f in (("baseline", None), ("mixup", mixup))}
for name, row in table.items(): print(f"{name:9}", {e: f"{v:.1%}" for e, v in row.items()})
fair = [[train(f, s, 0.4, max(table[n], key=table[n].get)) for s in range(10)]
        for n, f in (("baseline", None), ("mixup", mixup))]
print(f"each with its best length: {np.mean(fair[0]):.1%} -> {np.mean(fair[1]):.1%}")
print(compare(*fair))
```
```text
baseline  {3: '82.4%', 5: '88.4%', 10: '87.0%', 20: '80.9%', 60: '67.4%'}
mixup     {3: '81.4%', 5: '87.5%', 10: '90.2%', 20: '87.7%', 60: '76.9%'}
each with its best length: 88.3% -> 89.6%
+1.3% (from -0.1% to +2.7%), better in 6 of 10
```

![Epoche e risultato](figures/fairness.it.svg)

*Stessi metodi, stessi dati. Il titolo del paper dipende da dove si taglia il grafico.*

La baseline fermata a 5 epoche fa 88,3%: **venti punti** in più di prima, senza alcun metodo nuovo. Il vantaggio di mixup scende a 1,3 punti, con un intervallo che tocca lo zero.

Resta comunque qualcosa di utile: mixup perde meno se ti dimentichi di fermarti. È un pregio vero, ma è un altro rispetto a quello del titolo.

(Un dettaglio da dichiarare: la validation qui ha etichette pulite. Se anche le tue sono sporche, scegliere le epoche diventa più difficile.)

### Passo 7: il guadagno dal nulla

L'ultimo tranello non riguarda il metodo ma chi lo prova. Prendiamo due metodi **identici**. Del primo si fanno molti tentativi e si tiene il migliore. Del secondo se ne fa uno.

```python
r = np.random.default_rng(0); real, spread, trials = 0.80, 0.015, 4000       # two identical methods
for tries in (1, 5, 20, 50):
    gain = (r.normal(real, spread, (trials, tries)).max(1) - r.normal(real, spread, trials)).mean()
    print(f"best of {tries:2} attempts against a single baseline: {gain:+.1%} from nothing")
```
```text
best of  1 attempts against a single baseline: -0.0% from nothing
best of  5 attempts against a single baseline: +1.7% from nothing
best of 20 attempts against a single baseline: +2.8% from nothing
best of 50 attempts against a single baseline: +3.3% from nothing
```

![Il vantaggio dei tentativi](figures/lucky.it.svg)

*Con 20 tentativi si "guadagnano" quasi 3 punti senza aver inventato nulla.*

Non serve malafede: chi propone un metodo ci lavora per mesi, e lancia la baseline con i valori predefiniti. La regola è semplice: **stesso numero di tentativi per tutti**, e scelta sulla validation.

Per eseguirlo: `python learn.py run 54`.

## In produzione

### La scheda di un paper

Una pagina, sempre uguale, in una cartella condivisa. Dopo un anno vale più di qualsiasi rassegna.

```markdown
# mixup (2017) — letto il 12 marzo, 2 giorni
**In una frase:** mescola coppie di esempi e le loro risposte.
**Ci riguarda perché:** le etichette dei reclami sono sbagliate circa nel 15% dei casi.

| Affermazione | Da noi | Condizioni |
|---|---|---|
| Migliora con dati puliti | no, -0,2 (da -0,4 a +0,1) | 10 semi, 500 esempi |
| Regge le etichette sbagliate | sì, +8,5, ma solo +1,3 fermandosi in tempo | 40% sbagliate |

**Che cosa facciamo:** early stopping subito (gratis). Mixup da riprovare sul modello grande.
**Codice:** branch paper/mixup, `python repro.py --seeds 10`
**Riaprire se:** passiamo a una rete più profonda.
```

L'ultima riga evita di rifare la discussione tra sei mesi, o di non rifarla quando le condizioni sono cambiate.

### Rifarlo senza perderci un mese

1. **Dai un limite di tempo.** Due giorni, poi si decide se continuare.
2. **Parti dal codice ufficiale**, se esiste. Prima fallo girare com'è, poi cambia una cosa alla volta.
3. **Baseline.** Deve stare entro la variazione tra semi rispetto al numero del paper.
4. **Metodo**, sullo stesso dataset.
5. **I tuoi dati**, con la tua baseline migliore.

### Quando i numeri non tornano

| Sintomo | Prima ipotesi |
|---|---|
| Baseline più bassa | Preparazione dei dati, augmentation, meno epoche |
| Baseline più alta | Test contaminato, o metrica calcolata in modo diverso |
| Metodo identico alla baseline | Il codice nuovo non viene davvero eseguito |
| Funziona solo con il loro codice | Un trucco non scritto nel testo: confronta le configurazioni |
| Un seme su cinque esplode | Learning rate al limite, warm-up mancante |

Nel dubbio, scrivi a chi l'ha scritto. Una domanda precisa, con il tuo codice e i tuoi numeri, riceve spesso risposta.

### Scegliere che cosa leggere

Non inseguire tutto. Funzionano bene: due o tre persone di cui ti fidi, gli atti di una conferenza all'anno, un giro di lettura nel team dove una persona a settimana presenta **una scheda**, non delle slide. Dai la precedenza ai paper con codice, con più semi, con un'ablation e con una sezione di limiti scritta seriamente.

Un LLM può riassumere, trovare la tabella giusta, spiegare un simbolo. Non può dirti se il risultato vale per te. E controlla sempre sul testo i numeri che riporta.

### Quando il paper è il tuo

Che tu scriva per una conferenza o per un documento interno, vale lo stesso elenco: affermazioni e prove una accanto all'altra, più semi con intervallo, una baseline curata, un'ablation, il comando per rifare ogni tabella, e che cosa **non** ha funzionato.

## Errori tipici

- **Scegliere sul test.** Se le epoche migliori si decidono guardando il test, il guadagno è finto. Serve una validation separata.
- **Confrontare con i numeri di altri paper.** Risoluzione, dati e trucchi diversi. Rilancia la baseline nel tuo codice.
- **Una media senza dispersione.** 78,8 e 76,2 sembrano diversi. Con una variazione tra run di 5 punti non lo sono.
- **Grassetto nella tabella.** Dice chi ha il numero più alto, non se la differenza conta.
- **Ignorare il costo.** Mezzo punto in più per il triplo del calcolo. Cerca sempre la colonna che manca.
- **Un'ablation sbagliata.** Togliere un pezzo senza ricalibrare il resto può penalizzarlo ingiustamente.
- **"Non funziona."** Hai mostrato che non funziona *nel tuo caso, con la tua implementazione*. Scrivilo così.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Abstract | Il riassunto iniziale, dove stanno le affermazioni |
| Baseline | Il metodo semplice o precedente con cui ci si confronta |
| Seme (*seed*) | Il numero da cui partono tutte le scelte casuali di un run |
| Ablation | Togliere un pezzo alla volta per vedere quanto conta |
| Riproducibile | Stesso codice, stessi dati, stesso risultato |
| Replicabile | Codice e dati diversi, stessa conclusione |
| Stato dell'arte (*SOTA*) | Il risultato migliore pubblicato su un dataset |
| Early stopping | Fermare il training quando la validation smette di migliorare |
| Confronto appaiato | Differenza calcolata run per run, a parità di seme |

## Esercizio: Un confronto leale tra due metodi

Scrivi gli strumenti con cui giudicare un miglioramento, tuo o di un paper.

- **`mixup`** applica la formula del paper a un batch. *Suggerimento: usa lo stesso `lam` e lo stesso ordine per immagini e risposte.*
- **`paired`** calcola differenza media e intervallo bootstrap tra run con gli stessi semi. *Suggerimento: ripesca le differenze, non i due gruppi separatamente.*
- **`verdict`** traduce l'intervallo in una frase: "better", "worse" oppure "no evidence".
- **`fair_choice`** sceglie la configurazione sulla validation e restituisce il risultato sul test.
- **`lucky_gain`** stima quanto si guadagna, tra metodi identici, tenendo il migliore di n tentativi.
- **`ablation`** calcola quanto si perde togliendo ogni pezzo dal metodo completo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 54
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Il parametro nascosto.** Mixup dipende da `a`, che qui vale 1. Prova 0,1, 0,4, 2 e 8 con il 40% di etichette sbagliate. *Suggerimento: scegli sulla validation, poi misura una volta sul test.*
2. **Una rete più grande.** Rifai i passi 5 e 6 con `width=1024`. L'ablation cambia? *Suggerimento: bastano 5 semi per orientarsi, 10 per concludere.*
3. **Validation sporca.** Sporca anche le etichette di validation e ripeti il passo 6. Riesci ancora a scegliere le epoche giuste? *Suggerimento: l'ordine tra le opzioni conta più del valore.*
4. **Un paper tuo.** Scegline uno con codice, che si possa provare in meno di un'ora, e scrivi la scheda. *Suggerimento: parti da un'affermazione sola, la più utile per te.*

**Hai finito quando** hai una scheda di una pagina con le affermazioni accanto ai tuoi numeri, almeno cinque semi per metodo, una baseline curata quanto il metodo nuovo, un'ablation, un comando che rifà tutto, e una decisione scritta.

## Mettiti alla prova

**1. Un paper dichiara +8,5 punti sulla baseline. Qual è la prima cosa da controllare?**

- **A.** Se la baseline è stata curata quanto il metodo nuovo
- **B.** Il numero di citazioni
- **C.** Se il codice è in PyTorch

<details>
<summary>Risposta</summary>

**A.** Nel nostro esperimento, scegliendo le epoche migliori anche per la baseline, 8,5 punti diventano 1,3.

</details>

**2. Hai rifatto l'esperimento una volta e il metodo vince di 0,4 punti. Che cosa concludi?**

- **A.** Funziona
- **B.** Non funziona
- **C.** Niente: due semi diversi dello stesso metodo distano altrettanto

<details>
<summary>Risposta</summary>

**C.** Servono più run con gli stessi semi per i due metodi, e un intervallo sulla differenza.

</details>

**3. A che cosa serve un'ablation?**

- **A.** A rendere il modello più leggero
- **B.** A capire quale parte del metodo produce il miglioramento
- **C.** A ripulire i dati

<details>
<summary>Risposta</summary>

**B.** Si toglie un pezzo alla volta. A volte si scopre che basta una parte molto più semplice.

</details>

**4. Il tuo risultato è lontano da quello del paper. Da dove cominci?**

- **A.** Dal metodo nuovo
- **B.** Dalla baseline: se non torna quella, l'errore è nel tuo setup
- **C.** Scrivi che il paper è sbagliato

<details>
<summary>Risposta</summary>

**B.** La baseline è la parte più documentata. Finché non coincide, ogni confronto è inutile.

</details>

**5. Prendi il migliore di 20 tentativi e lo confronti con una baseline lanciata una volta. Che cosa ottieni?**

- **A.** Un guadagno che esiste anche tra due metodi identici
- **B.** Una stima prudente
- **C.** Lo stesso risultato della media

<details>
<summary>Risposta</summary>

**A.** Il massimo di molti numeri casuali è sempre alto. Con i nostri valori, circa 2,8 punti dal nulla.

</details>

## Per approfondire

- [mixup: beyond empirical risk minimization](https://arxiv.org/abs/1710.09412)
- [How to read a paper (S. Keshav)](https://www.cs.princeton.edu/courses/archive/fall10/cos597B/papers/howtoread-keshav.pdf)
- [Improving reproducibility in machine learning research](https://arxiv.org/abs/2003.12206)

---

[← 53. MLOps: tenere in vita un modello per anni](../../08-mlops-making-the-system-last/53-mlops/README.it.md) &nbsp;·&nbsp; [55. Profiling: dove finiscono tempo e memoria, su CPU e GPU →](../55-profiling-performance/README.it.md)
