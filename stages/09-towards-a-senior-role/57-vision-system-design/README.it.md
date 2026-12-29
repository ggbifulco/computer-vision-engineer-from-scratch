[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Progettare un sistema di computer vision, dalla lente al colloquio

Il modello è un quarto del lavoro. Progetti il controllo qualità di una linea che fa dieci vasetti al secondo: ottica, tempi, soglia in euro, prove, banda, luce che invecchia. Poi due casi da colloquio.

[English](README.md) · Italiano &nbsp;|&nbsp; 180 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/57-vision-system-design/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-system-design)

## A cosa serve

Una fabbrica di marmellate ti chiama. *"Ogni tanto parte un vasetto con il vetro crepato. Vogliamo una telecamera con l'AI che li fermi."*

La tentazione è chiedere delle foto e addestrare un modello. Tre mesi dopo il modello è ottimo, con il 99% sul test set. Lo montano, e non funziona. Le foto sono mosse. La risposta arriva quando il vasetto è già nello scatolone. L'otto per cento dei vasetti buoni finisce nel cestino, e chi dirige la linea stacca la spina.

Nessuno di questi problemi riguarda il modello. Si potevano scoprire tutti **prima**, con carta, penna e mezz'ora di conti.

Questa lezione è quella mezz'ora. È anche quello che viene chiesto nei colloqui per ruoli senior: non *"quale rete useresti?"*, ma *"progetta il sistema"*, e l'altra persona guarda in che ordine ragioni. I prezzi e i volumi della fabbrica sono inventati, ma plausibili; il metodo è quello vero.

## Come funziona

### Sette domande, in quest'ordine

1. **Quale decisione prende il sistema, e quanto costa sbagliarla?** Buttare un vasetto buono e vendere uno crepato non costano uguale.
2. **Il difetto si vede?** Se nella foto non c'è, nessuna rete lo troverà. Pixel, luce, tempo di esposizione.
3. **Quanto tempo c'è?** Lo decide la fisica, non tu.
4. **Dove gira?** Sul posto, in un server della fabbrica, nel cloud.
5. **Da dove arrivano i dati, e quanti ne servono per crederci?**
6. **Che cosa succede quando si rompe?** O quando il modello non è sicuro.
7. **Come fai ad accorgerti che sta peggiorando?**

Il modello non è nell'elenco. Arriva dopo, quando le risposte hanno già ristretto molto la scelta.

### Il tempo lo decide il nastro

![Telecamera ed espulsore](figures/line.it.svg)

Il vasetto passa sotto la telecamera e 30 centimetri dopo arriva davanti all'espulsore, un soffio d'aria che lo spinge via. A 1,5 metri al secondo ci mette 200 millisecondi. È il **latency budget**, il tempo totale da dividere tra foto, trasferimento, rete e comando.

### I pixel li decide il difetto

Se il difetto più piccolo è grande $d$ e vuoi almeno $k$ pixel sopra, ogni pixel copre $d / k$ millimetri. Su una scena larga $L$ servono

$$N = \frac{L \cdot k}{d}$$

pixel. A parole: quanti difetti ci stanno in fila, per quanti pixel vuoi su ognuno. E mentre l'otturatore è aperto il vasetto si muove: per non sfocare, in quel tempo deve percorrere meno di un pixel.

![Tempo di esposizione e movimento](figures/exposure.it.svg)

Con un'esposizione così breve entra pochissima luce. Ecco perché su una linea vera ci sono flash potenti, sincronizzati con la telecamera: **l'illuminazione è parte del modello**.

## Scriviamo il codice

### Passo 1: quale telecamera

Tre difetti possibili, su un vasetto largo 120 mm che corre a 1,5 metri al secondo.

```python
import numpy as np

def optics(width_mm, defect_mm, speed, pixels_on_defect=4, blur_pixels=1):
    """Which camera do we need? width of the scene, smallest defect, speed in mm per second"""
    mm = defect_mm / pixels_on_defect                            # one pixel, on the object
    return {"pixels across": width_mm / mm, "millimetres per pixel": mm,
            "longest exposure, millionths of a second": blur_pixels * mm / speed * 1e6}

for name, defect in (("a dent, 2 mm", 2), ("a scratch, 0.4 mm", 0.4), ("a crack, 0.1 mm", 0.1)):
    o = optics(width_mm=120, defect_mm=defect, speed=1500)
    print(f"{name:20} {o['pixels across']:5.0f} pixels across, "
          f"exposure under {o['longest exposure, millionths of a second']:.0f} microseconds")
```
```text
a dent, 2 mm           240 pixels across, exposure under 333 microseconds
a scratch, 0.4 mm     1200 pixels across, exposure under 67 microseconds
a crack, 0.1 mm       4800 pixels across, exposure under 17 microseconds
```

Per l'ammaccatura basta quasi una webcam. Per il graffio serve una telecamera industriale da un paio di megapixel. Per la crepa da 0,1 mm si passa a 4.800 pixel e 17 microsecondi: un'altra spesa. Quindi la prima domanda da fare al cliente è *"qual è il difetto più piccolo che **deve** essere fermato?"*, e la risposta va scritta. Noi ci accordiamo su 0,4 mm.

### Passo 2: sul posto o nel cloud?

Dieci vasetti al secondo, 16 ore al giorno: 576.000 vasetti. Confrontiamo un piccolo computer accanto al nastro con un server nel cloud, molto più potente.

```python
rng = np.random.default_rng(0)
# milliseconds: usual value and spread
PARTS = {"photo and transfer": (12, 0.05), "crop and resize": (4, 0.2), "network": (18, 0.1),
         "decision and signal": (3, 0.2)}
room = 300 / 1500 * 1000                                         # 300 mm between camera and ejector
def total(extra=None, n=200_000):
    t = sum(m * np.exp(rng.normal(0, s, n)) for m, s in PARTS.values())
    return t if extra is None else t + extra[0] * np.exp(rng.normal(0, extra[1], n))

DAY = 10 * 16 * 3600                                             # ten jars a second, two shifts
for name, extra in (("on the line", None), ("in the cloud", (45, 0.55))):
    t = total(extra); late = (t > room).mean() * DAY
    print(f"{name}: half within {np.median(t):.0f} ms, 99.9% within {np.quantile(t, 0.999):.0f}, "
          f"late jars a day: {late:,.0f}")
```
```text
on the line: half within 37 ms, 99.9% within 45, late jars a day: 0
in the cloud: half within 82 ms, 99.9% within 277, late jars a day: 5,645
```

![I tempi a confronto](figures/deadline.it.svg)

Il cloud ha una media di 82 millisecondi, ben sotto i 200. Eppure 5.645 vasetti al giorno passano prima della risposta: più di tutti i difettosi messi insieme. **Quando c'è una scadenza fisica, la media non conta: conta la coda.** E la rete, prima o poi, cade. La decisione è presa: si calcola sul posto.

### Passo 3: la soglia, in euro

Un vasetto buono buttato costa 60 centesimi. Uno crepato venduto, tra reclamo e reputazione, 90 euro. Ne è difettoso uno su 2.000. Il modello dà a ogni vasetto un punteggio; da che valore in su lo si butta?

```python
def day(caught, false_alarm, bad_share=1 / 2000, jar=0.60, complaint=90.0):
    """Euros lost in a day. caught: share of bad jars found; false_alarm: of good ones lost"""
    bad = DAY * bad_share
    return {"good jars thrown away": (DAY - bad) * false_alarm, "bad jars sold": bad * (1 - caught),
            "euros": (DAY - bad) * false_alarm * jar + bad * (1 - caught) * complaint}

good, bad = rng.normal(0, 1, 2_000_000), rng.normal(4.2, 1.2, 100_000)       # the scores of a model
cuts = np.linspace(1, 5, 81)
cost = [day((bad > c).mean(), (good > c).mean())["euros"] for c in cuts]
best = cuts[int(np.argmin(cost))]
for name, c in (("catching 99%", np.quantile(bad, 0.01)), ("the cheapest", best)):
    d = day((bad > c).mean(), (good > c).mean())
    print(f"{name}: caught {(bad > c).mean():.1%}, good thrown {d['good jars thrown away']:,.0f}, "
          f"bad sold {d['bad jars sold']:.0f}, {d['euros']:,.0f} euros a day")
```
```text
catching 99%: caught 99.0%, good thrown 46,506, bad sold 3, 28,163 euros a day
the cheapest: caught 89.4%, good thrown 2,004, bad sold 31, 3,952 euros a day
```

![Il costo al variare della soglia](figures/threshold.it.svg)

"Prende il 99% dei difettosi" suona benissimo, e costa 28.163 euro al giorno, perché butta 46.506 vasetti buoni. La soglia più economica ne prende l'89% e costa 3.952. Quando i difetti sono rari, quasi tutti gli allarmi sono falsi, anche con un ottimo modello.

Una cautela: se una crepa può **ferire** qualcuno, 90 euro sono il numero sbagliato, e la soglia non si sceglie solo in euro. Chiedilo.

### Passo 4: guardare due volte

Un'idea che vale più di un modello migliore: la prima soglia sceglie solo i **sospetti**, e una seconda foto, con una luce diversa, decide.

```python
def two_looks(first, second):
    """The first threshold picks the suspects; a second photo, with another light, decides"""
    g2, b2 = good * 0.3 + rng.normal(0, 0.95, len(good)), bad * 0.3 + rng.normal(3.0, 1.1, len(bad))
    d = day(((bad > first) & (b2 > second)).mean(), ((good > first) & (g2 > second)).mean())
    return d["euros"], (good > first).mean() * DAY, d

grid = [(two_looks(a, b), a, b) for a in np.arange(1.0, 3, 0.25) for b in np.arange(0.5, 3.5, 0.25)]
(euros, suspects, d), a, b = min(grid, key=lambda g: g[0][0])
print(f"one look: {min(cost):,.0f} euros a day; two looks: {euros:,.0f}")
print(f"second look at {suspects:,.0f} jars a day ({suspects / DAY:.0%}), "
      f"thrown away {d['good jars thrown away']:,.0f}, bad sold {d['bad jars sold']:.0f}")
```
```text
one look: 3,952 euros a day; two looks: 2,142
second look at 13,078 jars a day (2%), thrown away 1,141, bad sold 16
```

![I sospetti e la seconda foto](figures/funnel.it.svg)

Il costo quasi si dimezza, da 3.952 a 2.142 euro al giorno, e si vendono metà dei vasetti crepati. La seconda foto si fa al 2% dei vasetti, quindi può essere più lenta e più accurata. Funziona perché la seconda luce mostra cose **diverse**: rifare la stessa foto non servirebbe quasi a niente.

### Passo 5: quante prove per crederci

Prima di accendere, il cliente chiede: *"quanti difettosi vi scappano?"*

```python
def proof(misses, n, z=1.96):
    """The worst miss rate still compatible with what we saw (Wilson interval)"""
    p = misses / n; m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) + m) / (1 + z * z / n)

for n, misses in ((30, 0), (100, 1), (400, 4), (2000, 20)):
    print(f"{misses:2} missed out of {n:4} bad jars: the true rate could be {proof(misses, n):.1%}")
print(f"bad jars in a day: {DAY / 2000:.0f}; of the rarest kind, 1 in 100: {DAY / 2000 / 100:.1f}")
```
```text
 0 missed out of   30 bad jars: the true rate could be 11.4%
 1 missed out of  100 bad jars: the true rate could be 5.4%
 4 missed out of  400 bad jars: the true rate could be 2.5%
20 missed out of 2000 bad jars: the true rate could be 1.5%
bad jars in a day: 288; of the rarest kind, 1 in 100: 2.9
```

Trenta su trenta sembra perfetto, ma è compatibile con un sistema che ne perde uno su nove. Per promettere qualcosa sotto il 2% servono circa duemila difettosi.

Quanto ci vuole a raccoglierli? 288 al giorno: una settimana. Ma il difetto più raro, uno su cento, capita **tre volte al giorno**: per averne qualche centinaio servono mesi. È la voce che allunga i tempi di quasi tutti i progetti, e va detta alla prima riunione. Si accorcia rompendo vasetti apposta, con un modello che impara solo com'è fatto un vasetto buono, o con immagini sintetiche, purché il test finale resti **vero**.

### Passo 6: le immagini pesano

Quattro telecamere per linea, 5 megabyte a foto.

```python
def plant(lines, cameras=4, fps=10, megabytes=5.0, store=0.01, days=90):
    """Moving and keeping images. store: share of the images worth keeping"""
    flow = lines * cameras * fps * megabytes                     # megabytes per second
    day_tb = flow * 16 * 3600 / 1e6
    return flow * 8 / 1000, day_tb, day_tb * store * days

for n in (1, 8):
    gbit, tb, kept = plant(n)
    print(f"{n} lines: {gbit:.1f} gigabit a second, {tb:.0f} TB a day; 1% for 90 days: {kept:.0f}")
```
```text
1 lines: 1.6 gigabit a second, 12 TB a day; 1% for 90 days: 10
8 lines: 12.8 gigabit a second, 92 TB a day; 1% for 90 days: 83
```

Otto linee producono 92 terabyte al giorno. Mandarli fuori dalla fabbrica è impossibile, tenerli tutti è inutile. Se ne tiene l'1%, ma **scelto**: tutti gli scarti, i casi vicini alla soglia, e un campione a caso. Senza il campione a caso non scopriresti mai i difetti che il modello non sospetta nemmeno.

### Passo 7: la luce invecchia

Dal ventesimo giorno la lampada perde lo 0,4% di luce al giorno. A occhio non si nota. Un cartoncino bianco, fotografato ogni mattina, sì.

```python
def lamp(days=60, fall=0.004, start=20):
    """A lamp that fades from day 20: 0.4% of its light a day. Scores of good jars drift with it"""
    light = np.where(np.arange(days) < start, 1.0, 1 - fall * (np.arange(days) - start))
    alarms = np.array([(rng.normal(9 * (1 - l), 1, 40_000) > best).mean() for l in light])
    sample = light + rng.normal(0, 0.002, days)                  # a white card, photographed daily
    return light, alarms, sample

light, alarms, sample = lamp()
by_card = int(np.argmax(sample < 0.99)); by_waste = int(np.argmax(alarms > 2 * alarms[:20].mean()))
print(f"the white card notices on day {by_card}, the thrown away jars double on day {by_waste}")
print(f"on day 59: {alarms[-1] * DAY:,.0f} good jars thrown away a day, "
      f"instead of {alarms[:20].mean() * DAY:,.0f}")
```
```text
the white card notices on day 24, the thrown away jars double on day 27
on day 59: 56,995 good jars thrown away a day, instead of 1,965
```

![La lampada e i vasetti buttati](figures/lamp.it.svg)

Il cartoncino dà l'allarme il giorno 24, prima che i vasetti buttati raddoppino, e soprattutto dice **perché**. Se nessuno guarda, dopo 59 giorni si buttano 56.995 vasetti buoni al giorno. Nessuno ha toccato il modello: è cambiato il mondo davanti.

Per eseguirlo: `python learn.py run 57`.

## In produzione

### Il documento da consegnare

Due pagine, non trenta.

| Voce | Per la fabbrica |
|---|---|
| Decisione | Espellere il vasetto, oppure no |
| Difetto minimo | 0,4 mm, firmato dal cliente |
| Ottica | 1.200 pixel in larghezza, esposizione sotto i 67 µs, flash sincronizzato |
| Tempo | 200 ms disponibili, 45 usati nel 99,9% dei casi |
| Dove | Un computer per linea, un server in fabbrica per dati e training |
| Soglia | Due stadi, circa 2.100 euro al giorno stimati |
| Se si rompe | Il nastro rallenta e controlla una persona |
| Prova | 2.000 difettosi veri, poi un mese in ombra |
| Allarmi | Cartoncino bianco, percentuale di scarti, tempo di risposta |

"In ombra" (*shadow mode*) vuol dire che il sistema guarda e scrive che cosa farebbe, senza espellere niente. Si confronta con le persone, e solo dopo si collega l'espulsore.

### Se si rompe

Decidi per ogni guasto se il sistema si **apre** (lascia passare tutto) o si **chiude** (ferma tutto). Per una marmellata, forse si lascia passare e si avvisa. Per un farmaco, si ferma. Non è una scelta tecnica: falla scrivere a chi risponde del prodotto.

### Caso 1: le code in 300 negozi

*"Vogliamo sapere quando aprire un'altra cassa."* Otto telecamere per negozio, 2.400 in tutto.

- **Decisione**: aprire una cassa. Un errore costa poco, un ritardo di 20 secondi va bene.
- **Banda**: 2.400 video da 2 megabit sono 4,8 gigabit al secondo, giorno e notte. Meglio un piccolo computer in ogni negozio, che manda solo **numeri**.
- **Calcolo**: 5 immagini al secondo per 8 telecamere fanno 40 al secondo per negozio. Basta un dispositivo edge.
- **Privacy**: sono persone. Niente volti, niente riconoscimento, i video non escono e non restano. Va deciso prima, con chi se ne occupa.
- **Il vero problema**: 300 inquadrature diverse. Serve tarare ogni telecamera in dieci minuti, aggiornare 300 computer a distanza e sapere quali sono spenti.

### Caso 2: i tralicci visti dal drone

*"Fotografiamo 20.000 tralicci l'anno, 60 foto ciascuno. Trovate i pezzi rotti."*

- **Decisione**: mandare una squadra. Perdere un guasto è grave, un falso allarme costa un'occhiata a una foto.
- **Tempo**: giorni. Qui il cloud va benissimo, di notte e con macchine che costano meno.
- **Dimensioni**: 1,2 milioni di foto da 45 megapixel. Un isolatore rotto è di pochi pixel, quindi non si rimpicciolisce: si taglia ogni foto in circa 130 riquadri. Sono 156 milioni di riquadri; a 1.000 al secondo, circa 43 ore di una scheda.
- **Persone**: il modello **ordina** le foto, dalla più sospetta. Chi ispeziona parte dall'alto.
- **Dati**: pochissimi guasti veri. Si inizia dai pezzi sani e si cerca l'anomalia.

Stessa disciplina, scelte opposte. Se in un colloquio proponi la stessa architettura per tutti e due, l'altra persona ha già capito.

### Quanto dura un progetto così

Una stima onesta, per dare l'ordine di grandezza: due settimane di prove con luci e lenti, uno o due mesi di raccolta dati, poche settimane di modello, un mese in ombra. Il modello è la parte più corta. Dillo subito: quasi tutti si aspettano il contrario.

### Nel colloquio

1. I primi cinque minuti: domande. Che cosa succede dopo la decisione? Quanto è raro il difetto? Chi guarda oggi?
2. Fai i conti ad alta voce, arrotondando.
3. Disegna il percorso di un'immagine, dalla lente all'azione.
4. Scegli una cosa difficile e vai a fondo.
5. Chiudi con quello che **non** sai e come lo scopriresti.

## Errori tipici

- **Il campione portato in ufficio.** Fotografato con il telefono, con calma, è un altro mondo. Le prove si fanno sulla linea, in movimento.
- **Un difetto definito a voce.** Due persone esperte, stessi 200 vasetti: se sono d'accordo solo all'85%, il modello non potrà fare di meglio. Misuralo prima.
- **Train e test dallo stesso turno.** Foto consecutive sono quasi uguali. Dividi per giorno e per linea.
- **Il prodotto nuovo.** A marzo arriva l'etichetta rossa, e il modello butta tutto. Chiedi il calendario dei prodotti.
- **L'espulsore che colpisce quello accanto.** La decisione è giusta, il vasetto è sbagliato. Ogni foto deve avere il numero del suo vasetto, letto dall'encoder del nastro.
- **Nessun pulsante per spegnere.** Chi lavora sulla linea deve poter escludere il sistema in un secondo. Se non può, troverà un altro modo.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Latency budget | Il tempo totale, da dividere tra le parti |
| Esposizione | Per quanto tempo entra la luce |
| Motion blur | La sfocatura di ciò che si muove |
| Falso scarto | Un pezzo buono buttato |
| Due stadi | Un filtro veloce, poi un controllo accurato sui sospetti |
| Shadow mode | Il sistema guarda ma non agisce |
| Edge | Il calcolo fatto accanto alla telecamera |
| Fail-open, fail-closed | In caso di guasto: lasciare passare o fermare |
| Encoder | Il sensore che dice di quanto è avanzato il nastro |
| Tiling | Tagliare un'immagine grande in riquadri |
| Intervallo di Wilson | Quanto può essere diverso il valore vero da quello misurato |

## Esercizio: Mezz'ora di conti prima del modello

Scrivi i conti che decidono se un sistema di computer vision può funzionare.

- **`camera`** calcola i pixel e l'esposizione massima. *Suggerimento: un pixel copre `defect / pixels_on_defect` millimetri; nell'esposizione l'oggetto non deve fare più di un pixel.*
- **`late_share`** dice quanti pezzi passano prima della risposta. *Suggerimento: il tempo a disposizione è distanza diviso velocità.*
- **`cheapest`** sceglie la soglia in euro. *Suggerimento: prova come soglia ogni punteggio, più una che non butta niente.*
- **`evidence`** dice quanti difettosi servono, senza errori, per promettere una certa percentuale. *Suggerimento: cerca il più piccolo `n` con `(1 - rate) ** n <= 1 - confidence`.*
- **`tiles`** conta i riquadri in cui tagliare una foto grande, con un po' di sovrapposizione.
- **`keep`** sceglie quali immagini conservare: tutti gli scarti, i casi incerti e un campione a caso.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 57
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Cambia un numero.** Il cliente raddoppia la velocità del nastro. Quali righe del documento cambiano? *Suggerimento: rifai i passi 1, 2 e 6, e guarda quale limite si rompe per primo.*
2. **Difetti più rari.** Porta `bad_share` a 1 su 20.000. Dove finisce la soglia più economica? *Suggerimento: a un certo punto conviene non fare niente. Trova quel punto.*
3. **Un caso tuo.** Scegli tra un parcheggio che legge le targhe, un'app che riconosce i funghi, un macchinario che ordina i rifiuti. Scrivi le due pagine, con tutti i conti. *Suggerimento: per i funghi, parti dal costo di un errore. Forse il prodotto giusto è un altro.*
4. **Simula il colloquio.** Quarantacinque minuti, ad alta voce, con qualcuno che ti interrompe. *Suggerimento: registrati, e conta quanti minuti passano prima che tu nomini una rete. Meno di dieci sono pochi.*

**Hai finito quando** sai dire quanti pixel, quanti millisecondi, quanti euro e quante prove servono prima di parlare di modelli, e le due pagine reggono le domande di una persona che non è d'accordo.

## Mettiti alla prova

**1. Devi vedere un graffio di 0,4 mm su un vasetto largo 120 mm, con almeno 4 pixel sul difetto. Quanti pixel servono in larghezza?**

- **A.** Circa 300
- **B.** Circa 1.200
- **C.** Circa 12.000

<details>
<summary>Risposta</summary>

**B.** 0,4 mm diviso 4 fa 0,1 mm per pixel. 120 diviso 0,1 fa 1.200.

</details>

**2. Mandi le foto al cloud. In media la risposta arriva in 82 millisecondi, e ne hai 200. Va bene?**

- **A.** Sì, è meno della metà
- **B.** No: contano i casi lenti, e ogni giorno migliaia di vasetti passano prima della risposta
- **C.** Sì, se la rete è a pagamento

<details>
<summary>Risposta</summary>

**B.** Con 576.000 vasetti al giorno, anche l'1% di risposte lente sono 5.645 vasetti non controllati.

</details>

**3. Il modello prende il 99% dei difettosi, ma butta l'8% dei vasetti buoni. Un difettoso ogni 2.000. Che cosa proponi?**

- **A.** Va benissimo, il 99% è alto
- **B.** Calcolare quanto costa ogni tipo di errore e scegliere la soglia più economica
- **C.** Togliere il modello

<details>
<summary>Risposta</summary>

**B.** Quel 99% costa 28.163 euro al giorno. La soglia più economica ne costa 3.952.

</details>

**4. Hai provato il sistema su 30 vasetti difettosi e li ha presi tutti. Che cosa puoi dire?**

- **A.** Che non sbaglia mai
- **B.** Che ne perde al massimo l'1%
- **C.** Che potrebbe perderne ancora l'11%: servono più prove

<details>
<summary>Risposta</summary>

**C.** Trenta su trenta è compatibile con un sistema che ne perde uno su nove.

</details>

**5. I vasetti buoni buttati aumentano piano da due settimane, e nessuno ha toccato il modello. Dove guardi per primo?**

- **A.** La luce e la lente
- **B.** Il numero di epoche
- **C.** La versione di Python

<details>
<summary>Risposta</summary>

**A.** Una lampada che perde lo 0,4% al giorno porta i vasetti buttati da 1.965 a 56.995 al giorno in meno di sei settimane.

</details>

## Per approfondire

- [Rules of machine learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [GenICam: the standard for industrial cameras](https://www.emva.org/standards-technology/genicam/)
- [NVIDIA DeepStream developer guide](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)

---

[← 56. Affidabilità: promesse misurabili, carico e incidenti](../56-reliability-slo/README.it.md) &nbsp;·&nbsp; [58. Guidare un progetto tecnico: decidere, scrivere, far crescere →](../58-technical-leadership/README.it.md)
