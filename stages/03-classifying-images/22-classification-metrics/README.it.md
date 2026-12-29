[Computer Vision Engineer from scratch](../../../README.it.md) / [Classificare immagini](../README.it.md)

# Precision, recall e le altre metriche

Un modello con il 98% di accuracy può essere inutile. Impari a leggere i quattro esiti possibili, a scegliere la metrica giusta per il problema e a scoprire i gruppi che la media nasconde.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/22-classification-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/classification-metrics)

## A cosa serve

In una fabbrica una telecamera controlla i pezzi che scorrono sul nastro. Due su cento sono rotti. Un'azienda ti propone un modello con il **98% di accuracy**. Affare fatto?

Prova a scrivere tu un modello concorrente: `return "buono"`. Una riga, nessuna telecamera. Sbaglia solo sui due pezzi rotti, quindi ha anche lui il 98% di accuracy. E non ne trova nemmeno uno.

Il problema non è il modello, è la domanda. L'accuracy chiede "quante risposte sono giuste?" e tratta tutti gli errori allo stesso modo. Tu invece vuoi sapere altro. Quanti pezzi rotti mi sfuggono? Quante volte fermo il nastro per niente?

Una **metrica** è il numero con cui giudichi un modello. Sceglierla è una decisione importante, perché da quel momento tutto il team lavorerà per farla salire. Se è quella sbagliata, passerà mesi a migliorare qualcosa che non serve.

In questa lezione imparerai:

- a contare i quattro esiti possibili;
- a leggere precision, recall, F1, ROC AUC e average precision;
- a capire quale usare e quale no;
- a cercare i gruppi in cui il modello va male senza che la media lo dica.

## Come funziona

### Quattro esiti, non due

Chiamiamo **positivo** quello che stiamo cercando: qui un pezzo rotto. Non vuol dire "bello", vuol dire "trovato quello che cercavo". Per ogni pezzo può succedere una di quattro cose:

![I quattro esiti possibili](figures/matrix.it.svg)

*Questa tabella si chiama **confusion matrix**. Le due caselle in verde sono risposte giuste, le altre due sono errori diversi.*

- **TP**, *true positive*: era rotto e l'hai segnalato.
- **FP**, *false positive*: era buono e l'hai segnalato. Un falso allarme.
- **FN**, *false negative*: era rotto e non l'hai visto. È sfuggito.
- **TN**, *true negative*: era buono e l'hai lasciato passare.

Il trucco per ricordarli: la seconda parola è quello che ha detto il modello, la prima dice se aveva ragione.

### Precision e recall

Da questi quattro numeri nascono le due domande più utili:

$$
\text{precision} = \frac{TP}{TP + FP}
\qquad
\text{recall} = \frac{TP}{TP + FN}
$$

La **precision** guarda i pezzi segnalati: quanti erano davvero rotti? La **recall** guarda i pezzi rotti: quanti ne ho trovati?

Nella tabella: precision $= 2/(2+2) = 50\%$, recall $= 2/(2+1) \approx 67\%$. Una segnalazione su due è un falso allarme, e un pezzo rotto su tre arriva al cliente.

Quale conta di più? Dipende da quale errore fa più male:

| Problema | Errore che fa male | Che cosa guardi |
|---|---|---|
| Cercare un tumore in un primo esame | Non vederlo | Recall |
| Bloccare un account per frode | Bloccare un cliente onesto | Precision |
| Filtro antispam | Buttare una mail importante | Precision |
| Freni difettosi in fabbrica | Lasciarli uscire | Recall |

### Le due tirano in direzioni opposte

Il modello non risponde "rotto" o "buono", dà un punteggio. Sei tu a mettere la **soglia**.

![I punteggi dei pezzi buoni e dei pezzi rotti, con la soglia](figures/scores.it.svg)

*Le due montagne si sovrappongono: dovunque metti la soglia, qualche errore resta.*

Spostala a sinistra: trovi più pezzi rotti, ma aumentano i falsi allarmi. Spostala a destra: succede il contrario.

![Precision e recall al variare della soglia](figures/sweep.it.svg)

*Non puoi avere entrambe alte. Puoi solo scegliere dove stare, oppure costruire un modello migliore.*

Ecco perché dire "la precision è 90%" da solo non vuol dire niente: a quale recall?

### F1: un numero solo

A volte serve un numero unico, per esempio per mettere in ordine venti modelli. L'**F1** combina le due:

$$
F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

È una **media armonica**, che punisce gli squilibri. Con precision 100% e recall 2% la media normale farebbe 51%, l'F1 fa circa 4%. Il limite: dà lo stesso peso ai due errori, e nella vita quasi mai costano uguale. Se conosci i costi dei due errori usa quelli: moltiplichi ogni tipo di errore per il suo costo, sommi e scegli la soglia che costa meno.

### Giudicare il modello senza scegliere la soglia

Vuoi sapere se i punteggi sono buoni, qualunque sarà la soglia? La **curva ROC** le prova tutte. Per ogni soglia segna un punto: in verticale la recall, in orizzontale la percentuale di pezzi buoni segnalati per errore.

![La curva ROC e l'area sotto la curva](figures/roc.it.svg)

*Più la curva si avvicina all'angolo in alto a sinistra, meglio è. La diagonale è chi tira a caso.*

L'area sotto la curva si chiama **ROC AUC** (*area under the curve*) e ha un significato molto semplice. Prendi un pezzo rotto e uno buono a caso:

$$
\text{ROC AUC} = P(\text{punteggio del rotto} > \text{punteggio del buono})
$$

Vale 0,5 se il modello tira a caso, 1 se mette sempre i rotti davanti. Quindi misura l'**ordine**, non i valori: se raddoppi tutti i punteggi non cambia.

### Quando la ROC AUC inganna

La ROC AUC non sa quanto sono rari i pezzi rotti. Con un modello che segnala per errore il 16% dei buoni:

- se i rotti sono 500 e i buoni 500, i falsi allarmi sono 80;
- se i rotti sono 1 e i buoni 999, i falsi allarmi sono 160. Per trovare **un** pezzo ne controlli 161.

La recall è la stessa, la ROC AUC pure. La precision crolla. Per le classi rare conviene guardare la curva **precision-recall**, e riassumerla con l'**average precision**: la precision media ogni volta che si trova un caso vero, scorrendo la lista dal più sospetto in giù.

![La curva precision-recall con tre percentuali di pezzi rotti](figures/rarity.it.svg)

*Il modello è identico. Cambia solo quanti pezzi rotti ci sono sul nastro.*

Un riferimento utile: chi tira a caso ha ROC AUC 0,5, ma average precision pari alla **percentuale di positivi**. Un'average precision di 0,28 con l'1% di positivi è 28 volte meglio del caso.

### La media nasconde i gruppi

Un ultimo pericolo. Se il 10% dei pezzi arriva da un fornitore nuovo e lì il modello non vede quasi niente, il numero totale scende appena.

![La recall per fornitore](figures/groups.it.svg)

*Il totale sembra accettabile. Per chi compra i pezzi del fornitore nuovo non lo è affatto.*

Per questo accanto alla metrica principale si tiene una **metrica di controllo** (in inglese *guardrail*): per esempio la recall peggiore tra i gruppi importanti. La prima deve salire, la seconda non deve scendere.

## Scriviamo il codice

### Passo 1: contare su dodici pezzi

Due liste: la verità e quello che dice la telecamera. Il simbolo `&` vuol dire "e": è vero solo dove sono vere entrambe le condizioni.

```python
import numpy as np

broken = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0])    # the truth, for twelve parts
flagged = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0])   # what the camera says

TP = ((flagged == 1) & (broken == 1)).sum()                # caught
FP = ((flagged == 1) & (broken == 0)).sum()                # false alarm
FN = ((flagged == 0) & (broken == 1)).sum()                # missed
TN = ((flagged == 0) & (broken == 0)).sum()                # rightly ignored
print(f"TP {TP}  FP {FP}  FN {FN}  TN {TN}")
precision, recall = TP / (TP + FP), TP / (TP + FN)
print(f"accuracy {(TP + TN) / 12:.2f}  precision {precision:.2f}  recall {recall:.2f}  "
      f"F1 {2 * precision * recall / (precision + recall):.2f}")
```
```text
TP 2  FP 2  FN 1  TN 7
accuracy 0.75  precision 0.50  recall 0.67  F1 0.57
```

Con dodici pezzi puoi controllare a occhio. L'accuracy è 75%, ma metà delle segnalazioni è sbagliata.

### Passo 2: una giornata in fabbrica

Centomila pezzi, il 2% rotti. La telecamera dà a ogni pezzo un punteggio: intorno a 0 se è buono, intorno a 2 se è rotto, con parecchio rumore. Proviamo quattro soglie.

```python
rng = np.random.default_rng(0)

def factory(n, share):                                     # parts, and the camera's score
    y = (rng.random(n) < share).astype(int)
    return y, rng.normal(size=n) + 2 * y                   # broken parts score higher on average

def at(y, s, threshold):
    f = s >= threshold
    return (f & (y == 1)).sum() / max(f.sum(), 1), (f & (y == 1)).sum() / y.sum()

y, s = factory(100_000, 0.02)
print(f"'never broken' has an accuracy of {1 - y.mean():.1%}")
print("threshold  precision  recall  flagged")
for t in (0, 1, 2, 3):
    p, r = at(y, s, t)
    print(f"{t:9d}  {p:9.2f}  {r:6.2f}  {(s >= t).mean():7.1%}")
```
```text
'never broken' has an accuracy of 98.1%
threshold  precision  recall  flagged
        0       0.04    0.98    51.2%
        1       0.09    0.83    17.3%
        2       0.29    0.48     3.2%
        3       0.71    0.17     0.5%
```

La prima riga ricorda che dire sempre "buono" vale il 98,1%. Poi guarda la tabella dall'alto in basso: la recall scende dal 98% al 17%, la precision sale dal 4% al 71%. L'ultima colonna è il **lavoro** da fare: con soglia 0 bisogna controllare a mano metà della produzione.

Nessuna riga è "giusta". Se un controllo costa 10 centesimi e un pezzo rotto spedito costa 200 euro, la scelta sarà molto diversa rispetto al caso opposto.

### Passo 3: che cosa misura davvero la ROC AUC

La calcoliamo in due modi. Il primo segue la definizione: 100.000 coppie rotto-buono pescate a caso, e contiamo quante volte vince il rotto. Il secondo usa le **posizioni in classifica** (*rank*): è lo stesso conto, ma esatto e veloce.

```python
def roc_auc(y, s):
    rank = np.empty(len(s))
    rank[s.argsort()] = np.arange(1, len(s) + 1)           # 1 for the lowest score
    pos = y.sum()
    neg = len(y) - pos
    return (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)

a, b = rng.choice(s[y == 1], 100_000), rng.choice(s[y == 0], 100_000)
print(f"broken part above good part: {(a > b).mean():.3f} of the pairs")
print(f"ROC AUC with the ranks:      {roc_auc(y, s):.3f}")
```
```text
broken part above good part: 0.917 of the pairs
ROC AUC with the ranks:      0.919
```

0,917 e 0,919: la stessa cosa. Quando qualcuno ti dice "AUC 0,92" ora puoi tradurlo: *92 volte su 100 il pezzo rotto ha un punteggio più alto di quello buono*.

La formula con le classifiche: si sommano le posizioni dei pezzi rotti e si toglie il valore più basso possibile, quello che avrebbero se fossero tutti in fondo. Poi si divide per il numero di coppie.

### Passo 4: lo stesso modello, sempre meno pezzi rotti

```python
def average_precision(y, s):
    y = y[s.argsort()[::-1]]                               # from the most suspicious down
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                        # precision each time we find one

print("broken   ROC AUC   average precision   precision at threshold 1")
for share in (0.5, 0.1, 0.01, 0.001):
    y2, s2 = factory(200_000, share)
    print(f"{share:6.1%}  {roc_auc(y2, s2):8.3f}  {average_precision(y2, s2):18.3f}"
          f"  {at(y2, s2, 1)[0]:25.3f}")
```
```text
broken   ROC AUC   average precision   precision at threshold 1
 50.0%     0.921               0.922                      0.841
 10.0%     0.921               0.665                      0.374
  1.0%     0.917               0.281                      0.051
  0.1%     0.920               0.074                      0.005
```

La seconda colonna non si muove: 0,92 sempre. L'ultima passa dall'84% allo **0,5%**. Con un pezzo rotto su mille, 995 segnalazioni su mille sono falsi allarmi. Chi scrive "AUC 0,92" in una presentazione potrebbe non dirti mai questa parte.

Succede spesso così: provi il modello su dati bilanciati, metà e metà, perché sono comodi da raccogliere. Poi in produzione i casi rari sono davvero rari.

### Passo 5: contare quello che riesci a controllare

In fabbrica non si parla di soglie. Si dice: "Abbiamo una persona che può guardare 500 pezzi al giorno, quali le diamo?". La risposta è *i 500 più sospetti*. La **precision at k** misura quanti di questi sono davvero rotti.

```python
order = s.argsort()[::-1]
for k in (100, 500, 1000, 5000):                           # parts an inspector can look at in a day
    found = y[order[:k]].sum()
    print(f"check {k:4d} parts: {found:4d} are broken ({found / k:.0%}), "
          f"{found / y.sum():.0%} of all the broken ones")
```
```text
check  100 parts:   90 are broken (90%), 5% of all the broken ones
check  500 parts:  353 are broken (71%), 18% of all the broken ones
check 1000 parts:  548 are broken (55%), 28% of all the broken ones
check 5000 parts: 1130 are broken (23%), 58% of all the broken ones
```

Con 500 controlli si trovano 353 pezzi rotti, il 18% del totale. Controllandone dieci volte tanti se ne trovano poco più di tre volte tanti. Sono numeri che si possono portare in riunione: chi decide può scegliere quante persone mettere a controllare.

### Passo 6: il gruppo che la media nasconde

```python
small = rng.random(len(y)) < 0.1                           # one part in ten has a new supplier
s3 = s - 1.5 * (small & (y == 1))                          # the camera hardly sees its defects
for name, rows in {"all": slice(None), "old supplier": ~small, "new supplier": small}.items():
    p, r = at(y[rows], s3[rows], 1)
    print(f"{name:12s} parts {len(y[rows]):6d}  recall {r:.2f}")
```
```text
all          parts 100000  recall 0.77
old supplier parts  90143  recall 0.84
new supplier parts   9857  recall 0.26
```

La recall totale è 77%. Su nove pezzi su dieci è 84%, sul decimo è 26%. Dal solo totale non lo avresti mai scoperto. Nota anche il numero di pezzi accanto a ogni riga: va sempre scritto, perché una recall calcolata su 12 casi non vuol dire niente.

### Passo 7: più di due classi

Buono, graffiato, crepato. La confusion matrix diventa 3 per 3: ogni riga è la verità, ogni colonna la risposta. `np.add.at` aggiunge 1 nella casella giusta per ogni pezzo.

```python
truth = np.repeat([0, 1, 2], [900, 80, 20])                # good, scratched, cracked
guess = truth.copy()
guess[truth == 1] = rng.choice([0, 1], 80, p=[0.3, 0.7])
guess[truth == 2] = rng.choice([0, 1, 2], 20, p=[0.5, 0.25, 0.25])
table = np.zeros((3, 3), int)
np.add.at(table, (truth, guess), 1)                        # rows: the truth, columns: the answer
print(table)
recalls = np.diag(table) / table.sum(1)
print("recall of each class", recalls.round(2))
print(f"accuracy {np.diag(table).sum() / 1000:.3f}, macro recall {recalls.mean():.3f}")
```
```text
[[900   0   0]
 [ 26  54   0]
 [  8   5   7]]
recall of each class [1.   0.68 0.35]
accuracy 0.961, macro recall 0.675
```

L'accuracy è 96%. Eppure guarda l'ultima riga della matrice: su 20 pezzi crepati, 8 vengono dichiarati buoni e solo 7 riconosciuti.

La **recall macro** calcola la recall di ogni classe e poi fa la media, dando a ognuna lo stesso peso: 67,5%. È molto più severa, e qui molto più onesta. La **micro** invece conta tutti i pezzi insieme, e coincide con l'accuracy.

Per eseguirlo: `python learn.py run 22`.

## In produzione

### Con scikit-learn

Tutto quello che hai costruito esiste già. `classification_report` stampa precision, recall e F1 di ogni classe, con il numero di esempi.

```python
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)

print(confusion_matrix(y_test, score >= threshold))
print(classification_report(y_test, score >= threshold, target_names=["good", "broken"]))
print("ROC AUC", roc_auc_score(y_test, score))
print("average precision", average_precision_score(y_test, score), "random:", y_test.mean())

precision, recall, thresholds = precision_recall_curve(y_test, score)
enough = precision[:-1] >= 0.60                      # the inspectors ask for at least 60%
print("best recall:", recall[:-1][enough].max())
```

Le ultime righe rispondono alla domanda più comune in azienda: *con almeno il 60% di precision, quanti ne trovi?* È spesso la metrica migliore, perché un vincolo lo mette chi lavora e l'altro numero lo migliori tu.

### Scegliere la metrica: quattro domande

Rispondi per iscritto, prima di addestrare qualsiasi cosa:

1. **Quale decisione prende il modello?** Fermare il nastro, mandare una mail, mettere in coda una pratica.
2. **Quanto costano i due errori?** Anche solo "il secondo costa circa dieci volte il primo".
3. **Che risultato si ottiene oggi, senza modello?** Una regola semplice o una persona. È l'avversario da battere.
4. **Da quale valore in poi il modello è utile?** Se non lo decidi prima, qualunque numero ti sembrerà buono.

| Situazione | Metrica principale |
|---|---|
| Conosci i costi | Costo medio per caso |
| C'è un numero fisso di controlli al giorno | Precision at k |
| Un vincolo è chiaro | Recall a precision fissata, o viceversa |
| Devi confrontare modelli, classe rara | Average precision |
| Devi confrontare modelli, classi simili | ROC AUC |
| Più classi, tutte importanti | Recall o F1 macro |

### Aggiungi sempre l'incertezza

"Recall 84%" su 50 pezzi rotti può essere 72% o 93%. Si calcola con il **bootstrap** che hai visto nella lezione di statistica: ripeschi il test con ripetizione mille volte, ricalcoli la metrica e guardi in che intervallo cade il 95% dei risultati. L'esercizio nella repo ti fa scrivere proprio questo.

### Dopo il rilascio

In produzione la percentuale di pezzi rotti cambia: un lotto difettoso, una macchina nuova. La recall può restare uguale mentre la precision crolla. Ricalcola tutto su dati recenti, almeno una volta al mese, e scrivi accanto a ogni numero il periodo a cui si riferisce.

## Errori tipici

**Riporti solo l'accuracy.** Con una classe rara dice quasi solo quanto è rara. Accanto mettici sempre il punteggio di chi risponde sempre la classe più frequente.

**Confronti due modelli alla soglia 0,5.** Magari uno dà semplicemente punteggi più bassi. Confronta le curve, oppure fissa la recall e guarda la precision.

**Confondi la percentuale di falsi allarmi con la loro proporzione.** "Segnala per errore solo il 5% dei buoni" sembra poco. Se i buoni sono 98.000, sono 4.900 allarmi inutili.

**Non dici quale media stai usando.** F1 macro 0,60 e F1 micro 0,95 possono descrivere lo stesso modello. Scrivi sempre quale delle due.

**Pretendi più di quanto permettono le etichette.** Se due esperti sono d'accordo nel 92% dei casi, un modello al 97% sta imparando le abitudini di chi ha etichettato, non la verità. Misura l'accordo tra le persone: è il tuo tetto.

**Lasci che la metrica diventi lo scopo.** Un servizio clienti che ottimizza "conversazioni chiuse" le chiuderà in fretta. Tieni la metrica di controllo e leggi ogni settimana venti casi veri, uno per uno.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Positivo | Il caso che stai cercando, bello o brutto che sia |
| Confusion matrix | La tabella che conta ogni combinazione di verità e risposta |
| Precision | Tra i casi segnalati, quanti sono veri |
| Recall | Tra i casi veri, quanti ne hai trovati |
| F1 | Media armonica di precision e recall |
| Soglia | Il punteggio da cui in poi segnali |
| Curva ROC | Recall e falsi allarmi per tutte le soglie possibili |
| ROC AUC | Probabilità che un positivo abbia un punteggio più alto di un negativo |
| Average precision | Precision media scorrendo la lista dal più sospetto in giù |
| Precision at k | Precision sui k casi più sospetti |
| Metrica di controllo | Un numero che non deve peggiorare mentre migliori quello principale |
| Media macro | Media tra le classi, tutte con lo stesso peso |
| Media micro | Conto unico su tutti gli esempi |

## Esercizio: La recall che puoi permetterti, con il suo margine

- **`recall_at_precision`** risponde alla domanda più comune in azienda: *con almeno questa precision, quanti casi veri trovo?* Prova tutte le soglie possibili e restituisce la recall più alta insieme alla soglia. Attenzione ai pari merito: due righe con lo stesso punteggio si segnalano insieme oppure nessuna delle due. *Suggerimento: ordina dal punteggio più alto al più basso e usa `cumsum` per contare i casi trovati.*
- **`bootstrap_interval`** dice quanto può oscillare una metrica. Ripesca le righe con ripetizione, ricalcola la metrica, ripeti mille volte e prendi l'intervallo che contiene il 95% centrale dei risultati. *Suggerimento: `rng.integers(0, n, n)` per ripescare, `np.percentile` alla fine. Se in un'estrazione c'è una classe sola, saltala.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 22
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un filtro antispam segnala 50 mail: 45 sono spam. Lo spam in tutto era 60. Calcola precision, recall e F1. *Suggerimento: TP è 45, FP è 5, FN è 15.*
2. **Il costo decide.** Nel passo 2 un controllo costa 0,10 euro e un pezzo rotto spedito 20 euro. Calcola il costo totale per 30 soglie tra −1 e 4 e trova la migliore. *Suggerimento: controlli tutti i pezzi segnalati, veri e falsi.*
3. **Un secondo modello.** Crea un'altra telecamera con punteggi spostati di 2,3 invece che di 2 e confronta le due a recall fissa dell'80%. Di quanto sale la precision? *Suggerimento: la soglia che dà l'80% di recall è il quantile 0,2 dei punteggi dei pezzi rotti.*
4. **Quanti casi servono?** Nel passo 6 prendi solo 1.000 pezzi invece di 100.000 e ripeti dieci volte. Quanto oscilla la recall del fornitore nuovo? *Suggerimento: conta quanti pezzi rotti di quel fornitore ci sono in ogni prova.*

**Hai finito quando** per tre prodotti che conosci (antispam, diagnosi, raccomandazioni) hai scelto una metrica principale e una di controllo, e per ognuno sai descrivere un modello che migliora la prima ma peggiora il prodotto.

## Mettiti alla prova

**1. In una fabbrica si rompono 2 pezzi su 100. Un modello ha il 98% di accuracy. È bravo?**

- **A.** Sì, sbaglia pochissimo
- **B.** Non si può dire: anche chi risponde sempre "buono" fa 98%
- **C.** No, il 98% è sempre insufficiente

<details>
<summary>Risposta</summary>

**B.** Con una classe rara l'accuracy premia chi la ignora. Servono precision e recall.

</details>

**2. Su 100 pezzi segnalati, 30 sono davvero rotti. Che cosa sai?**

- **A.** La precision è 30%
- **B.** La recall è 30%
- **C.** L'accuracy è 30%

<details>
<summary>Risposta</summary>

**A.** La precision guarda i segnalati. Per la recall dovresti sapere quanti pezzi rotti esistevano in tutto.

</details>

**3. Abbassi la soglia. Che cosa succede di sicuro alla recall?**

- **A.** Scende
- **B.** Raddoppia
- **C.** Sale o resta uguale

<details>
<summary>Risposta</summary>

**C.** Segnalando di più non puoi perdere pezzi rotti che prima trovavi. Il prezzo di solito si paga in precision.

</details>

**4. La ROC AUC è 0,92 sia con il 50% di pezzi rotti sia con lo 0,1%. Perché può ingannare?**

- **A.** Perché non tiene conto di quanto è rara la classe: con lo 0,1% quasi tutte le segnalazioni sono false
- **B.** Perché è calcolata male
- **C.** Perché cresce con il numero di esempi

<details>
<summary>Risposta</summary>

**A.** La ROC AUC misura solo se i rotti hanno punteggi più alti dei buoni. Nel nostro esempio la precision passa dall'84% allo 0,5% mentre l'AUC non si muove.

</details>

**5. La recall totale è 77%, ma sui pezzi del fornitore nuovo è 26%. Che cosa fai?**

- **A.** Niente, conta la media
- **B.** Metti la recall per fornitore tra i numeri da controllare prima di ogni rilascio
- **C.** Togli il fornitore nuovo dal test

<details>
<summary>Risposta</summary>

**B.** Il gruppo è piccolo, quindi la media quasi non lo vede. Una metrica di controllo lo rende visibile.

</details>

## Per approfondire

- [scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [MLU-Explain: Precision and recall](https://mlu-explain.github.io/precision-recall/)
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432)

---

[← 21. Dividere i dati ed evitare il leakage](../21-data-splits-leakage/README.it.md) &nbsp;·&nbsp; [23. I dati per la computer vision: raccogliere, etichettare, controllare →](../../04-detection-segmentation-and-tracking/23-vision-data/README.it.md)
