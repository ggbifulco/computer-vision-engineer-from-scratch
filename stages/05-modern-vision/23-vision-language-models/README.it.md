[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Vision-language model nella pratica

Come un LLM impara a vedere, quando conviene usarlo e quando no.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models)

## A cosa serve

"L'estintore è accessibile o c'è qualcosa davanti?" Fino a poco tempo fa per rispondere servivano un dataset e settimane di lavoro. Oggi un vision-language model (VLM) lo fa subito. Il lavoro diventa sapere quando fidarsi, come verificarlo e quando sostituirlo con qualcosa che costa mille volte meno.

## Come funziona

Lo schema più comune ha tre componenti: un **vision encoder** (spesso un ViT come SigLIP), un **projector** che porta i suoi vettori nella dimensione dell'LLM e l'**LLM**, che li legge come se fossero parole. Prima si addestra il projector, poi tutto insieme su esempi di istruzioni con immagini.

Nella pratica questo comporta che:
- **la risoluzione si paga in token.** Un'immagine può valerne da poche centinaia a molte migliaia, e se la riduci troppo il testo piccolo diventa illeggibile;
- **alcune cose gli riescono male**: contare, misurare, distinguere destra e sinistra, trovare piccole differenze tra due immagini;
- **ci sono allucinazioni visive**: il modello descrive oggetti plausibili che non ci sono. Se il tavolo è apparecchiato, per lui la forchetta deve esserci.

## Scriviamo il codice

Costruiamo una valutazione pensata per misurare le allucinazioni: le domande sono a coppie, una su un oggetto presente e una su un oggetto plausibile ma assente. I due modelli sono simulati.

```python
import math, random
random.seed(0)

COMPANIONS = {"plate": "fork", "keyboard": "mouse", "bed": "pillow", "car": "traffic light"}
scenes = []
for _ in range(400):
    main = random.choice(list(COMPANIONS)); objs = {main}
    if random.random() < 0.5: objs.add(COMPANIONS[main])                   # half the time the usual companion is there
    scenes.append(objs)

def probes(objs):
    """Balanced yes/no questions: one present object, one absent but tempting or random."""
    main = next(o for o in objs if o in COMPANIONS)
    yield main, True, "present"
    c = COMPANIONS[main]
    yield c, c in objs, "companion present" if c in objs else "companion absent"
    other = random.choice([o for o in COMPANIONS if o not in objs]); yield other, False, "unrelated absent"

def language_prior_model(objs, q):                                         # answers what is plausible, barely looks
    main = next(o for o in objs if o in COMPANIONS); return q in objs or q == COMPANIONS[main]
def looking_model(objs, q): return (q in objs) if random.random() < 0.93 else (q not in objs)

for name, model in {"plausible": language_prior_model, "looking": looking_model}.items():
    by = {}
    for s in scenes:
        for q, truth, kind in probes(s): by.setdefault(kind, []).append(model(s, q) == truth)
    total = [x for v in by.values() for x in v]
    print(f"{name:10s} overall {sum(total) / len(total):.0%} | " + ", ".join(f"{k} {sum(v) / len(v):.0%}" for k, v in sorted(by.items())))

def visual_tokens(w, h, patch=14, merge=2, max_tokens=None):               # a common scheme, check your model's docs
    cells = math.ceil(w / (patch * merge)) * math.ceil(h / (patch * merge))
    return min(cells, max_tokens) if max_tokens else cells
for w, h in [(448, 448), (1280, 960), (2480, 3508)]: print(f"{w}x{h}: about {visual_tokens(w, h)} visual tokens")

def monthly(images, per_image): return images * per_image
print("1M images a month: VLM at 0.002 each = %d, own detector at 0.00002 = %d" % (monthly(1e6, .002), monthly(1e6, .00002)))
```

Se guardi il totale, il primo modello sembra accettabile. Solo la categoria degli oggetti plausibili ma assenti rivela che non sta guardando l'immagine.

Per eseguirlo: `python learn.py run 23`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
plausible  overall 84% | companion absent 0%, companion present 100%, present 100%, unrelated absent 100%
looking    overall 93% | companion absent 95%, companion present 93%, present 93%, unrelated absent 92%
448x448: about 256 visual tokens
1280x960: about 1610 visual tokens
2480x3508: about 11214 visual tokens
1M images a month: VLM at 0.002 each = 2000, own detector at 0.00002 = 20
```

## In produzione

Usa i VLM per documenti complessi, domande aperte, casi rari, prototipi e **pre-annotazione**. Chiedi risposte strutturate, con un campo "non visibile". Prima di inviare l'immagine ritaglia la zona che ti interessa: migliora la precisione e riduce i costi. Un prodotto maturo di solito segue questo percorso: si parte con un VLM, si raccolgono e si rivedono le risposte, si addestra un modello specializzato per i casi frequenti e si tiene il VLM per tutti gli altri.

## Errori tipici

- **Istruzioni dentro le immagini.** Un cartello o uno screenshot può contenere testo malevolo: vale tutto quello che abbiamo detto sulla prompt injection.
- **Coordinate approssimative.** Molti modelli restituiscono bounding box imprecisi. Se ti serve precisione, affianca un detector.
- **Domande che suggeriscono la risposta.** "Dov'è il cane?" dà per scontato che ci sia. Chiedi prima se c'è.

## Esercizio: Leggere i bounding box e scoprire le allucinazioni

Un VLM risponde a parole, quindi i suoi bounding box vanno estratti dal testo e verificati come qualsiasi input non fidato. Poi misura le allucinazioni con domande **a coppie**: solo un modello che risponde bene sia sull'oggetto presente sia su quello assente sta davvero guardando l'immagine.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scegli un controllo visivo reale (scaffali, un cantiere, documenti), scrivi 40 domande a coppie presente/assente e valuta un VLM. **Hai finito quando** conosci il tasso di allucinazione e hai deciso in quali casi serve una revisione umana.

## Mettiti alla prova

**1. Come entra un'immagine in un LLM?**

- **A.** Come file JPEG
- **B.** Come didascalia scritta da un altro modello
- **C.** Come sequenza di token visivi proiettati nel suo spazio

<details>
<summary>Risposta</summary>

**C.** Un vision encoder produce i vettori e un projector li adatta alla dimensione dell'LLM.

</details>

**2. Devi contare bulloni su un nastro a 60 fps. Usi un VLM?**

- **A.** No: un detector piccolo è più veloce, economico e preciso
- **B.** Sì, capisce tutto
- **C.** Sì, ma con la temperatura alta

<details>
<summary>Risposta</summary>

**A.** Il VLM può però pre-annotare i dati con cui addestri il detector.

</details>

## Per approfondire

- [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)
- [Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209)
- [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)

---

[← 22. Modelli di diffusione: generare togliendo rumore](../22-diffusion/README.it.md) &nbsp;·&nbsp; [24. Quantizzazione: gli stessi pesi in meno bit →](../../06-in-the-field/24-quantization/README.it.md)
