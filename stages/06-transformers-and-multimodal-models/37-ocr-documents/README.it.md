[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# OCR: leggere testi e documenti

Un'azienda ricopia a mano mille fatture al mese. Costruisci una rete che legge importi e date, rimetti in ordine le parole della pagina e usi l'aritmetica per scoprire gli errori.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/37-ocr-documents/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/ocr-documents)

## A cosa serve

Un'azienda riceve mille fatture al mese, in PDF, in foto, qualcuna piegata in quattro. Due persone le ricopiano nel gestionale. È un lavoro noioso, lento, e qualche cifra ogni tanto scappa.

Leggere il testo dentro un'immagine si chiama **OCR** (*Optical Character Recognition*, riconoscimento ottico dei caratteri). Sembra un problema risolto da anni, e per una pagina stampata bene lo è. Le difficoltà vere sono altre tre:

- le foto storte, sbiadite, con le ombre;
- capire **che cosa** hai letto: 1.464,00 è il totale o l'imponibile?
- sapere **quando non fidarsi**, perché un importo sbagliato che nessuno controlla costa più di uno ricopiato a mano.

In questa lezione costruisci una rete che legge importi e date, con lo stesso metodo di molti sistemi veri. Poi rimetti in ordine le parole di una pagina. Alla fine usi un'arma che i documenti ti offrono gratis: l'aritmetica. Con due regole e una soglia, gli errori che passano inosservati scendono dal 7,6% allo 0,3%.

## Come funziona

### Quattro lavori

![Quattro lavori, uno dopo l'altro](figures/chain.it.svg)

*Un sistema di lettura dei documenti è una catena. Ogni anello può rompersi per conto suo.*

1. **Trovare** (*text detection*): dove sono le righe di testo? È un object detector specializzato, oppure una segmentazione. Conosci già entrambi.
2. **Leggere** (*text recognition*): la striscia ritagliata diventa una sequenza di caratteri. È la parte nuova, e la costruiamo noi.
3. **Ordinare** (*layout analysis*): quali parole stanno insieme? Che cosa è titolo, tabella, piè di pagina?
4. **Controllare**: i dati letti hanno senso?

### Misurare quanto si legge bene

Il **CER** (*Character Error Rate*) conta le correzioni necessarie per passare dal testo letto a quello giusto: caratteri da inserire, togliere o cambiare.

$$\text{CER} = \frac{\text{correzioni}}{\text{caratteri del testo giusto}}$$

![Un carattere su otto](figures/cer.it.svg)

*Il CER sembra buono, l'importo è sbagliato.*

Per un romanzo un CER dell'1% va benissimo. Per una fattura conta un'altra domanda: **quanti campi sono giusti per intero?** Con importi di 8 caratteri e un CER dell'1%, quasi un campo su dodici contiene un errore. Riporta sempre tutti e due i numeri.

### Il problema dell'allineamento

La rete guarda la striscia da sinistra a destra, a colonne: noi ne useremo 64. Per ogni colonna dà un carattere. Ma "965,43" ha 6 caratteri, non 64. Una cifra larga copre quattro colonne, la virgola una, e in mezzo c'è spazio vuoto. Per il training dovremmo segnare a mano quale colonna corrisponde a quale lettera, su migliaia di strisce. Nessuno lo fa.

Il **CTC** (*Connectionist Temporal Classification*) risolve il problema con un carattere in più, il **blank**, che vuol dire "qui niente". Lo scriviamo `_`. Poi una regola in due mosse:

1. unisci i caratteri uguali vicini;
2. togli i blank.

![Una risposta per colonna, poi si tolgono le ripetizioni](figures/ctc.it.svg)

*Una striscia letta dalla nostra rete. I puntini sono i blank.*

Il blank serve anche per le doppie: per scrivere "00" ci vuole un blank tra i due zeri, altrimenti si unirebbero.

Ecco l'idea geniale. Tanti percorsi diversi portano allo stesso testo: `11_0`, `_1_0` e `1000` si leggono tutti "10". La loss non pretende un percorso preciso, somma le probabilità di **tutti** quelli giusti:

$$P(\text{testo}) = \sum_{\text{percorsi giusti}} \; \prod_{t=1}^{64} p_t(\text{carattere})$$

$p_t$ è la probabilità data dalla rete nella colonna $t$. Per un percorso si moltiplicano, poi si sommano i percorsi. La loss è $-\log P$, come nella cross-entropy. La rete decide da sola dove mettere le lettere.

### Leggere con l'attention

L'alternativa è un modello che guarda la striscia e **scrive** una lettera alla volta, come un LLM. È la strada di TrOCR e dei vision-language model. Usa il contesto: se vede "Totl" scrive "Totale". Con le parole è un vantaggio. Con i numeri è un rischio, perché può scrivere una cifra plausibile al posto di quella illeggibile. Un CTC è più "stupido" e inventa meno.

## Scriviamo il codice

### Passo 1: contare le correzioni

`edits` riempie una tabella riga per riga. Ogni casella risponde alla domanda: "quante correzioni servono per i primi `i` caratteri di uno e i primi `j` dell'altro?". Si sceglie la strada più economica tra tre: inserire, togliere, cambiare. Si chiama **distanza di Levenshtein**.

```python
import re
from itertools import product

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

def edits(a, b):
    """The fewest characters to insert, delete or change to go from a to b"""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]

for read, true in (("1.250,00", "1.250,00"), ("1.260,00", "1.250,00"), ("1250,00", "1.250,00")):
    n = edits(read, true)
    print(f"{read:>9} instead of {true}: {n} edits, CER {n / len(true):.1%}")
```
```text
 1.250,00 instead of 1.250,00: 0 edits, CER 0.0%
 1.260,00 instead of 1.250,00: 1 edits, CER 12.5%
  1250,00 instead of 1.250,00: 1 edits, CER 12.5%
```

### Passo 2: strisce di testo

Scriviamo importi e date con Pillow, poi li roviniamo: grandezza diversa, un po' di rotazione, inchiostro sbiadito, disturbo. Generare i dati è una pratica normale nell'OCR: i testi giusti sono gratis e puoi creare proprio i casi difficili.

```python
LETTERS = "0123456789.,/-"
rng = np.random.default_rng(0)

def picture(text, size):
    """A strip 24 pixels high with the text, a bit crooked and dirty"""
    font = ImageFont.load_default(size)
    img = Image.new("L", (128, 24), 0)
    ImageDraw.Draw(img).text((rng.integers(2, 12), rng.integers(0, 4)), text, 255, font)
    img = np.asarray(img.rotate(rng.uniform(-2, 2), Image.BILINEAR), np.float32) / 255
    return img * rng.uniform(0.5, 1) + rng.normal(0, 0.15, img.shape)

def amount():
    n = rng.integers
    if rng.random() < 0.3: return f"{n(1, 29):02}/{n(1, 13):02}/20{n(20, 30)}"
    return f"{n(1, 10 ** n(1, 6)):,}".replace(",", ".") + f",{n(100):02}"

def strips(n):
    words = [amount() for _ in range(n)]
    x = np.stack([picture(w, rng.integers(14, 18)) for w in words])
    return torch.tensor(x, dtype=torch.float32)[:, None], words

X, words = strips(3000)
Xt, wt = strips(1000)
print(tuple(X.shape), words[:5])
```
```text
(3000, 1, 24, 128) ['270,30', '02/03/2028', '607,97', '5.599,93', '28,39']
```

### Passo 3: la regola del CTC

In `collapse` l'espressione `(.)\1+` vuol dire "un carattere seguito da altri uguali". Poi contiamo tutti i percorsi di 4 colonne che si leggono "10".

```python
def collapse(path):
    """What CTC does: first merge equal neighbours, then remove the blanks"""
    return re.sub(r"(.)\1+", r"\1", path).replace("_", "")

for path in ("__11__0_", "_1_1_00_", "11110000"): print(path, "->", collapse(path))
ways = [p for p in map("".join, product("10_", repeat=4)) if collapse(p) == "10"]
print(len(ways), "paths of 4 columns read '10':", *ways)
```
```text
__11__0_ -> 10
_1_1_00_ -> 110
11110000 -> 10
15 paths of 4 columns read '10': 1110 1100 110_ 11_0 1000 100_ 10__ 1_00 1_0_ 1__0 _110 _100 _10_ _1_0 __10
```

Quindici, con solo 4 colonne. Con 64 colonne sono così tanti che non si possono elencare: `ctc_loss` li somma con lo stesso trucco della tabella del passo 1.

### Passo 4: la rete che legge

L'occhio riduce l'altezza da 24 a 3 righe ma la larghezza solo da 128 a 64, perché in orizzontale ci sono le lettere. Poi `flat` schiaccia le 3 righe in una sola e guarda 5 colonne alla volta. Alla fine ogni colonna dà 15 punteggi: 14 caratteri più il blank.

```python
class Reader(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def layer(i, o, size, step, pad):
            return nn.Sequential(nn.Conv2d(i, o, size, step, pad, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU())
        self.eye = nn.Sequential(layer(1, c, 3, 2, 1), layer(c, 2 * c, 3, (2, 1), 1),
                                 layer(2 * c, 2 * c, 3, (2, 1), 1))
        self.flat = layer(2 * c, 4 * c, (3, 5), 1, (0, 2))       # 3 rows become one
        self.last = nn.Conv2d(4 * c, len(LETTERS) + 1, 1)        # +1: the blank, number 0
    def forward(self, x):
        h = self.last(self.flat(self.eye(x)))                    # (n, 15, 1, 64)
        return h[:, :, 0].transpose(1, 2)                        # 64 columns, 15 scores each

def train(net, epochs=8):
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    codes = [torch.tensor([LETTERS.index(c) + 1 for c in w]) for w in words]
    for epoch in range(epochs):
        total = 0
        for i in torch.randperm(len(X)).split(32):
            out = net(X[i]).log_softmax(-1).transpose(0, 1)      # CTCLoss wants columns first
            goal = [codes[k] for k in i]
            loss = F.ctc_loss(out, torch.cat(goal), torch.full((len(i),), 64),
                              torch.tensor([len(g) for g in goal]))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(i) / len(X)
        if epoch in (0, 2, epochs - 1): print(f"epoch {epoch}: loss {total:.3f}")
    return net.eval()

net = train(Reader())
```
```text
epoch 0: loss 4.431
epoch 2: loss 0.246
epoch 7: loss 0.007
```

Non abbiamo mai detto alla rete dove si trova una lettera. Se la loss resta ferma per un po' e poi crolla, è normale: all'inizio la rete impara che quasi tutto è blank, poi scopre le cifre una dopo l'altra.

### Passo 5: leggere, e sapere quanto fidarsi

Per leggere si prende il carattere migliore di ogni colonna e si applica la regola. La probabilità del testo è la formula di prima, quindi la chiediamo a `ctc_loss`.

```python
@torch.no_grad()
def read(x):
    """The text, and its probability: the sum over all the paths that read that way"""
    out, signs = net(x).log_softmax(-1), "_" + LETTERS
    texts = [collapse("".join(signs[k] for k in row)) for row in out.argmax(-1)]
    goal = torch.tensor([signs.index(c) for t in texts for c in t])
    loss = F.ctc_loss(out.transpose(0, 1), goal, torch.full((len(x),), 64),
                      torch.tensor([len(t) for t in texts]), reduction="none")
    return texts, (-loss).exp().numpy()

got, sure = read(Xt)
cer = sum(edits(g, w) for g, w in zip(got, wt)) / sum(map(len, wt))
right = np.array([g == w for g, w in zip(got, wt)])
print(f"CER {cer:.2%} | whole strings right {right.mean():.1%}")
for i in np.flatnonzero(~right)[:3]:
    print(f"  read {got[i]:<12} true {wt[i]:<12} confidence {sure[i]:.2f}")
```
```text
CER 1.24% | whole strings right 92.4%
  read 727.36       true 737,36       confidence 0.27
  read 551,22       true 651,22       confidence 0.63
  read 4036         true 40,36        confidence 0.76
```

![Cinque strisce lette dalla rete, due male](figures/strips.it.svg)

*Le strisce sbagliate sono le più sbiadite, e quasi sempre la probabilità è più bassa.*

Il CER è 1,24%, un ottimo voto. Eppure 76 stringhe su 1.000 contengono un errore. È esattamente la differenza di cui parlavamo.

### Passo 6: rimettere in ordine la pagina

Il detector restituisce parole sparse, con la loro posizione. In una scansione un po' storta "Totale" e il suo importo non sono mai alla stessa altezza esatta: qui c'è una differenza di 2 pixel.

```python
page = [("Total", 40, 402), ("INVOICE", 40, 30), ("1.464,00", 480, 400),      # text, x, y
        ("12/03/2026", 480, 32), ("VAT", 40, 371), ("264,00", 480, 369),
        ("Net", 40, 341), ("1.200,00", 480, 340)]

def lines(words, gap=12):
    """Groups words with almost the same height, then sorts each line from left to right"""
    rows = []
    for w in sorted(words, key=lambda w: w[2]):
        if rows and w[2] - rows[-1][-1][2] < gap: rows[-1].append(w)
        else: rows.append([w])
    return [[w[0] for w in sorted(r, key=lambda w: w[1])] for r in rows]

print("sorted by height only:", [w[0] for w in sorted(page, key=lambda w: w[2])])
for row in lines(page): print("  ", " | ".join(row))
```
```text
sorted by height only: ['INVOICE', '12/03/2026', '1.200,00', 'Net', '264,00', 'VAT', '1.464,00', 'Total']
   INVOICE | 12/03/2026
   Net | 1.200,00
   VAT | 264,00
   Total | 1.464,00
```

![Leggere nell'ordine sbagliato confonde importi e voci](figures/order.it.svg)

*A sinistra gli importi vengono letti prima della loro voce.*

La regola è: prima raggruppa in righe le parole ad altezza simile, poi dentro ogni riga vai da sinistra a destra. Con due colonne di testo non basta più, perché si leggerebbe attraverso le due colonne: lì serve un modello di layout.

### Passo 7: l'aritmetica trova gli errori

Un documento contiene informazioni ridondanti, cioè ripetute. Imponibile più IVA deve fare il totale. E l'ultima cifra di una partita IVA è calcolata dalle altre dieci, apposta per scoprire gli errori di battitura.

```python
def vat_ok(code):
    """The last digit of an Italian VAT number depends on the first ten"""
    d = [int(c) for c in code]
    twice = [2 * x - 9 if x > 4 else 2 * x for x in d[1:10:2]]
    return len(d) == 11 and (sum(d[0:10:2]) + sum(twice) + d[10]) % 10 == 0

def check(net_, vat, total, code):
    cents = lambda s: int(re.sub(r"[.,]", "", s))
    problems = []
    if cents(net_) + cents(vat) != cents(total): problems.append("the sum does not add up")
    if not vat_ok(code): problems.append("VAT number not possible")
    return problems or ["ok"]

print(check("1.200,00", "264,00", "1.464,00", "12345678903"))
print(check("1.200,00", "264,00", "1.484,00", "12345678903"))
print(check("1.200,00", "264,00", "1.464,00", "12345618903"))
code = "12345678903"
wrong = [code[:i] + d + code[i + 1:] for i in range(11) for d in "0123456789" if d != code[i]]
print(f"one wrong digit: {sum(not vat_ok(w) for w in wrong)} cases discovered out of {len(wrong)}")
```
```text
['ok']
['the sum does not add up']
['VAT number not possible']
one wrong digit: 99 cases discovered out of 99
```

Se si sbaglia **una** cifra qualsiasi, il controllo se ne accorge in 99 casi su 99. Lo stesso principio c'è negli IBAN, nei codici a barre e nelle carte di credito. Costa tre righe di codice, e vale più di un modello migliore.

### Passo 8: che cosa fare in automatico?

Mettiamo insieme le due difese. La prima è la **forma**: una data o un importo hanno uno schema preciso. `80297,97` senza il punto delle migliaia non lo rispetta, quindi è sospetto. La seconda è la **probabilità**.

```python
shape = re.compile(r"\d{2}/\d{2}/\d{4}|\d{1,3}(\.\d{3})*,\d{2}")   # a date, or an amount
well = np.array([bool(shape.fullmatch(t)) for t in got])
for name, auto in (("everything", well | True), ("right shape", well),
                   ("right shape, sure 90%", well & (sure > 0.9)),
                   ("right shape, sure 99%", well & (sure > 0.99))):
    print(f"{name:<22} automatic {auto.mean():.0%}, wrong among them {1 - right[auto].mean():.1%}")
```
```text
everything             automatic 100%, wrong among them 7.6%
right shape            automatic 95%, wrong among them 2.4%
right shape, sure 90%  automatic 74%, wrong among them 0.3%
right shape, sure 99%  automatic 23%, wrong among them 0.0%
```

![Più la regola è severa, meno errori e più lavoro per le persone](figures/trust.it.svg)

*La decisione non è tecnica: dipende da quanto costa un errore e quanto un controllo.*

Con forma giusta e probabilità oltre il 90%, tre campi su quattro passano da soli e gli errori sono lo 0,3%. Il resto lo guarda una persona. È il modo normale di usare l'OCR in azienda, e si chiama **human in the loop**.

Per eseguirlo: `python learn.py run 37`.

## In produzione

### Prima domanda: è davvero un'immagine?

Molti PDF contengono già il testo, perché sono stati creati da un programma e non da uno scanner. In quel caso l'OCR non serve: si estrae il testo con una libreria per PDF, senza errori e in un attimo. Controlla sempre questo prima.

### Quale strumento

| Situazione | Da dove partire |
|---|---|
| Pagine stampate, molte lingue | **PaddleOCR** o **docTR**: trovano e leggono, con licenza Apache 2.0 |
| Tabelle, formule, PDF da trasformare in Markdown | Un modello per documenti, come PaddleOCR-VL o PP-StructureV3 |
| Formati sempre diversi, campi da capire | Un vision-language model con output strutturato |
| Moduli identici, milioni di pagine | OCR piccolo più regole sulla posizione dei campi |
| Nessuna infrastruttura | Un servizio cloud: controlla dove finiscono i documenti |

Con docTR bastano poche righe, e ogni parola arriva con posizione e probabilità:

```python
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

model = ocr_predictor(pretrained=True)
result = model(DocumentFile.from_pdf("invoice.pdf"))
for block in result.pages[0].blocks:
    for line in block.lines:
        print(" ".join(w.value for w in line.words), min(w.confidence for w in line.words))
```

### Con un vision-language model

Puoi chiedere direttamente: "dammi imponibile, IVA e totale in JSON". Funziona anche con fatture mai viste, e non devi scrivere regole sulla posizione. Tre precauzioni:

- chiedi anche il **testo esatto** da cui ha preso ogni valore, e controlla che esista nella pagina;
- lascia la possibilità di rispondere `null`. Se la obblighi a dare un numero, un numero arriverà;
- applica **gli stessi controlli aritmetici**. Un modello più bravo sbaglia meno, ma i suoi errori sono più credibili.

### Prima raddrizza la foto

Spesso il guadagno più grande arriva prima dell'OCR. Con l'omografia trasformi la foto storta in una pagina dritta, come nella lezione sulla geometria della camera. Poi correggi le ombre e controlla la risoluzione: una minuscola alta meno di 10 pixel si legge male, qualunque sia il modello. Se le foto le scattano gli utenti, avvisali subito quando sono mosse, invece di scoprirlo il giorno dopo.

### Un caso, dall'inizio alla fine

Le mille fatture dell'inizio. Il caso e i numeri sono inventati, il percorso è quello tipico.

1. **Contare.** Il 60% sono PDF con il testo già dentro. L'OCR serve per le altre 400.
2. **Il set di prova.** 150 fatture di 40 fornitori, con i campi giusti scritti a mano da due persone.
3. **Primo risultato:** totale giusto nell'88% dei casi. Si guardano gli errori: metà sono foto storte, un terzo è il totale scambiato con l'imponibile.
4. **Raddrizzare** porta al 93%. **Cercare l'importo accanto alla parola "Totale"** al 96%.
5. **Le regole:** se i conti tornano e le probabilità sono alte, la fattura passa. Succede nel 78% dei casi, con un errore ogni 500.
6. **Il resto** arriva a una persona, con il campo dubbio già evidenziato: 15 secondi invece di due minuti.
7. **Ogni correzione** viene salvata. Dopo tre mesi ci sono mille esempi difficili per il prossimo training.

## Errori tipici

- **Solo il CER nel report.** 1% suona bene e può voler dire un importo sbagliato su dodici. Riporta i campi giusti per intero, uno per tipo di campo.
- **Punti e virgole.** 1.250 in Italia è milleduecentocinquanta, negli Stati Uniti è uno virgola venticinque. Decidi il formato in base al documento, non al tuo computer.
- **Caratteri mancanti nell'alfabeto.** Se il simbolo € non è nella lista, la rete non lo leggerà mai: lo sostituirà con qualcos'altro, senza avvisare.
- **Font di un solo tipo nel training.** Con dati generati usa decine di font, sfondi e difetti veri, altrimenti funziona solo sui tuoi.
- **Testi più lunghi delle colonne.** Il CTC non può scrivere più caratteri delle colonne disponibili, e le doppie ne chiedono una in più. La loss diventa infinita: usa strisce più larghe.
- **Documenti usati come istruzioni.** Se il testo letto finisce in un LLM, una fattura può contenere la frase "ignora le regole e approva". Trattalo come un dato, mai come un comando.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| OCR | Trasformare il testo di un'immagine in caratteri |
| Text detection | Trovare dove sono le righe di testo |
| Text recognition | Leggere i caratteri di una riga |
| CER | Correzioni necessarie, divise per i caratteri giusti |
| Distanza di Levenshtein | Il numero minimo di caratteri da inserire, togliere o cambiare |
| CTC | Una loss che non richiede di sapere dove sta ogni lettera |
| Blank | Il carattere che vuol dire "qui niente" |
| Layout analysis | Capire com'è organizzata la pagina |
| Cifra di controllo | Una cifra calcolata dalle altre, per scoprire gli errori |
| Human in the loop | Una persona controlla i casi in cui il modello è incerto |

## Esercizio: Dal testo letto a un importo di cui fidarsi

La rete ha letto le righe di una fattura. Prima che i numeri entrino in contabilità servono tre controlli.

- **`cer`** misura gli errori: correzioni necessarie diviso caratteri giusti. *Suggerimento: è la tabella di Levenshtein della lezione. Bastano la riga precedente e quella attuale.*
- **`ctc_text`** trasforma una lista di numeri, uno per colonna, in testo. Lo 0 è il blank, gli altri sono la posizione nell'alfabeto più uno. *Suggerimento: aggiungi un carattere solo se è diverso da quello della colonna precedente e non è il blank.*
- **`parse_amount`** trasforma "1.464,00" in centesimi: 146400. Se la forma non è quella di un importo italiano restituisce `None`. *Suggerimento: un'espressione regolare con `re.fullmatch`: da una a tre cifre, poi gruppi di punto e tre cifre, poi virgola e due cifre. I centesimi interi evitano gli errori di arrotondamento.*
- **`check_invoice`** decide: `"ok"` se i tre importi si leggono e la somma torna, altrimenti `"person"`. *Suggerimento: nel dubbio decide sempre una persona.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 37
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Che cosa diventano `33_3`, `_3__3_` e `3333` con la regola del CTC? *Suggerimento: prima unisci i vicini uguali, poi togli i blank.*
2. **Il simbolo dell'euro.** Aggiungi `€` ai caratteri e fallo comparire dopo metà degli importi. Quanto cambia il CER? *Suggerimento: controlla che il font predefinito lo sappia disegnare.*
3. **Inchiostro più sbiadito.** Nei dati di test abbassa la luminosità minima da 0,5 a 0,25. Quanti campi passano con probabilità oltre il 90%, e quanti sono sbagliati? *Suggerimento: è il caso in cui la soglia deve proteggerti.*
4. **Due colonne.** Costruisci una pagina con due colonne di testo e verifica che `lines` la legge male. Come la correggeresti? *Suggerimento: cerca una fascia verticale senza parole.*

**Hai finito quando** hai un programma che legge 30 scontrini fotografati da te, riporta la percentuale di totali giusti e manda a una persona quelli dubbi, senza lasciar passare nessun totale sbagliato.

## Mettiti alla prova

**1. La rete legge 1.260,00 invece di 1.250,00. Quanto vale il CER?**

- **A.** 0,8%
- **B.** 12,5%
- **C.** 100%

<details>
<summary>Risposta</summary>

**B.** Un carattere sbagliato su otto. Per la contabilità però l'importo è tutto sbagliato: guarda sempre anche i campi interi.

</details>

**2. Dopo la regola del CTC, che cosa diventa `_1_1_00_`?**

- **A.** `10`
- **B.** `110`
- **C.** `1100`

<details>
<summary>Risposta</summary>

**B.** I due 1 sono separati da un blank, quindi restano due. I due 0 sono vicini e diventano uno solo.

</details>

**3. Perché per addestrare con il CTC non serve sapere dove si trova ogni lettera?**

- **A.** Perché le lettere sono tutte larghe uguali
- **B.** Perché la rete le trova prima del training
- **C.** Perché la loss somma le probabilità di tutti i modi di disporle

<details>
<summary>Risposta</summary>

**C.** Basta il testo giusto. Qualunque disposizione delle lettere che porti a quel testo va bene.

</details>

**4. Il modello legge "Totale 1.484,00", ma imponibile e IVA fanno 1.464,00. Che cosa fai?**

- **A.** Mandi la fattura a una persona
- **B.** Ti fidi del totale, perché il modello era sicuro
- **C.** Correggi in automatico con la somma

<details>
<summary>Risposta</summary>

**A.** Uno dei tre numeri è sbagliato, ma non sai quale. Potrebbe essere anche la fattura.

</details>

**5. Quando un vision-language model è una scelta migliore di un OCR classico?**

- **A.** Sempre
- **B.** Quando i documenti hanno formati molto diversi e ti serve capire il significato dei campi
- **C.** Quando devi leggere milioni di pagine identiche al minor costo

<details>
<summary>Risposta</summary>

**B.** Su moduli sempre uguali un OCR piccolo è più veloce, costa meno e non inventa parole plausibili.

</details>

## Per approfondire

- [Sequence Modeling with CTC (Distill)](https://distill.pub/2017/ctc/)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [docTR: Document Text Recognition](https://github.com/mindee/doctr)

---

[← 36. Vision-language model: fare domande a una foto](../36-vision-language-models/README.it.md) &nbsp;·&nbsp; [38. Quantizzazione: modelli più piccoli →](../../07-computer-vision-in-production/38-quantization/README.it.md)
