[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# Modelli visione-linguaggio in pratica

Come un LLM impara a vedere, quando usarlo e quando no.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-language-models)

## Perché ti serve

"L'estintore è accessibile o c'è qualcosa davanti?" Fino a poco tempo fa servivano un dataset e settimane di lavoro. Oggi un modello visione-linguaggio (VLM) risponde subito. Il mestiere diventa sapere quando fidarsi, come verificarlo e quando sostituirlo con qualcosa di mille volte più economico.

## Come funziona

La ricetta più comune ha tre pezzi: un **encoder visivo** (spesso un ViT tipo SigLIP), un **proiettore** che traduce i suoi vettori nella dimensione dell'LLM, e l'**LLM**, che li legge come se fossero parole. Si addestra prima il proiettore, poi l'insieme su esempi di istruzioni con immagini.

Conseguenze pratiche:
- **La risoluzione costa token.** Un'immagine può valerne da poche centinaia a molte migliaia, e se è troppo ridotta il testo piccolo svanisce.
- **Punti deboli**: conteggi, misure, destra e sinistra, differenze minime tra due immagini.
- **Allucinazioni visive**: descrive oggetti plausibili che non ci sono. Un tavolo apparecchiato "deve" avere una forchetta.

## Costruiscilo

Una valutazione che misura proprio le allucinazioni: domande in coppia, una su un oggetto presente e una su un oggetto plausibile ma assente. I due modelli sono simulati.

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

Il primo modello sembra passabile nel totale. Solo la categoria "compagno assente" rivela che non sta guardando.

Eseguilo: `python learn.py run 23`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
plausible  overall 84% | companion absent 0%, companion present 100%, present 100%, unrelated absent 100%
looking    overall 93% | companion absent 95%, companion present 93%, present 93%, unrelated absent 92%
448x448: about 256 visual tokens
1280x960: about 1610 visual tokens
2480x3508: about 11214 visual tokens
1M images a month: VLM at 0.002 each = 2000, own detector at 0.00002 = 20
```

## In produzione

Usa i VLM per documenti complessi, domande aperte, casi rari, prototipi e **pre-annotazione**. Chiedi risposte strutturate con un campo "non visibile". Ritaglia la zona interessante prima di inviarla: migliora la precisione e taglia i costi. Il percorso tipico di un prodotto maturo è VLM per partire, raccolta e revisione delle risposte, modello specializzato per i casi frequenti, VLM di riserva per gli altri.

## Dove si rompe

- **Istruzioni dentro le immagini.** Un cartello o uno screenshot può contenere testo ostile: vale tutto ciò che vale per la prompt injection.
- **Coordinate a occhio.** Molti modelli danno riquadri approssimativi. Affianca un rilevatore quando serve precisione.
- **Domande che suggeriscono la risposta.** "Dov'è il cane?" presume che ci sia. Chiedi prima se c'è.

## Esercizio: Leggere i riquadri, scoprire le allucinazioni

Un VLM risponde a parole, quindi i suoi riquadri vanno letti e verificati come ogni input non fidato. Poi misura le allucinazioni con domande **in coppia**: solo un modello che risponde bene sia sull'oggetto presente sia su quello assente sta davvero guardando.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 23
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scegli un controllo visivo reale (scaffali, cantiere, documenti), scrivi 40 domande in coppia presente/assente e valuta un VLM. **È fatto quando** conosci il tasso di allucinazione e decidi in quali casi serve una revisione umana.

## Controlla di aver capito

**1. Come entra un'immagine in un LLM?**

- **A.** Come file JPEG
- **B.** Come didascalia scritta da un altro modello
- **C.** Come sequenza di token visivi proiettati nel suo spazio

<details>
<summary>Risposta</summary>

**C.** Un encoder visivo produce vettori e un proiettore li adatta alla dimensione dell'LLM.

</details>

**2. Contare bulloni su un nastro a 60 fotogrammi al secondo. Usi un VLM?**

- **A.** No: un rilevatore piccolo è più veloce, economico e preciso
- **B.** Sì, capisce tutto
- **C.** Sì, ma con temperatura alta

<details>
<summary>Risposta</summary>

**A.** Il VLM può però pre-annotare i dati con cui addestri il rilevatore.

</details>

## Per approfondire

- [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)
- [Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209)
- [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)

---

[← 22. Diffusione: generare togliendo rumore](../22-diffusion/README.it.md) &nbsp;·&nbsp; [24. Quantizzazione: gli stessi pesi in meno bit →](../../06-in-the-field/24-quantization/README.it.md)
