[Computer Vision Engineer from scratch](../../../README.it.md) / [Transformer e modelli multimodali](../README.it.md)

# Modelli di diffusione: creare immagini dal rumore

I generatori di immagini partono da puro rumore e lo puliscono un passo alla volta. Costruisci il meccanismo completo su dati piccoli, compresa la guidance, e vedi quando i dati sintetici aiutano davvero.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-diffusion/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion)

## A cosa serve

Devi addestrare un sistema che riconosce i cinghiali sulla strada di notte, con la pioggia. Di foto così ne hai otto. Un generatore di immagini può crearne mille.

Aiuteranno? A volte sì, a volte peggiorano le cose. Per capirlo bisogna sapere come nascono quelle immagini, che cosa il modello sa fare e che cosa si inventa.

I **modelli di diffusione** sono dietro quasi tutti i generatori di oggi, da Stable Diffusion in poi. L'idea è semplice e un po' strana. Sporcare una foto è facile: basta aggiungere rumore finché non si vede più niente. Allora si insegna a una rete il percorso inverso, **togliere un po' di rumore**. Poi le si dà del rumore puro, e lei "ripulisce" una foto che non è mai esistita.

In questa lezione costruisci tutto il meccanismo e lo guardi trasformare una nuvola di punti a caso in due mezzelune precise. Con le foto è uguale, solo con molti più numeri.

## Come funziona

### La direzione facile

Prendiamo una foto e aggiungiamo a ogni passo un po' di rumore, cioè numeri casuali presi dalla curva a campana. Dopo 200 passi la foto è sparita.

![La direzione facile: il rumore copre la foto un po' alla volta](figures/forward.it.svg)

*Al passo 100 riconosci ancora il fiore. Al 199 resta l'8% della foto. Foto di vultilion, CC BY 2.0.*

Non serve fare i passi uno per uno. C'è una formula per saltare subito a quello che ci interessa:

$$x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

$x_0$ è la foto pulita, $\varepsilon$ (epsilon) è il rumore, $x_t$ la foto sporca al passo $t$. $\bar\alpha_t$ (alfa con la barra) è un numero che parte da quasi 1 e scende verso 0: dice **quanto resta della foto**. Quindi $x_t$ è un miscuglio: un po' di foto, un po' di rumore, in dosi che dipendono dal passo.

### L'esercizio per la rete

Diamo alla rete la foto sporca e il numero del passo, e le chiediamo: *quale rumore ho aggiunto?*

![L'esercizio: dire quale rumore è stato aggiunto](figures/training.it.svg)

*Il rumore lo abbiamo scelto noi, quindi la risposta giusta è gratis. Anche questo è self-supervised learning.*

$$\text{loss} = \text{media di } (\varepsilon - \hat\varepsilon)^2$$

$\hat\varepsilon$ (epsilon con il cappello) è l'ipotesi della rete. È una semplice regressione, come quelle delle prime lezioni.

Perché funziona? Per capire che cosa è rumore, la rete deve sapere **come sono fatte le foto vere**. Se in un prato c'è un puntino rosa, per dire "è rumore" devi sapere che i prati sono verdi.

### La direzione difficile

Ora partiamo da rumore puro e ripetiamo:

1. la rete indovina il rumore;
2. lo togliamo, e otteniamo un'ipotesi di foto pulita, all'inizio molto vaga;
3. rimettiamo un po' **meno** rumore di prima;
4. ricominciamo, con una foto leggermente più chiara.

Perché non fermarsi al punto 2? Perché dal rumore puro la foto potrebbe diventare qualunque cosa, e la rete risponde con la media di tutte: una macchia. A ogni giro le possibilità si restringono. Prima si decidono le forme grandi, poi i dettagli.

### Dire che cosa vuoi

Finora esce una foto qualsiasi. Per chiedere "un cinghiale", si dà alla rete anche la richiesta. Durante il training, ogni tanto, la si nasconde. Così la rete sa fare due cose: ripulire **sapendo** che cosa c'è e ripulire **senza saperlo**. La differenza tra le due è la direzione "verso il cinghiale", e la si può esagerare:

$$\hat\varepsilon = \varepsilon_{\text{libera}} + g \times (\varepsilon_{\text{richiesta}} - \varepsilon_{\text{libera}})$$

$g$ si chiama **guidance**. Con 0 la richiesta viene ignorata, con 1 seguita, con valori più alti esagerata.

## Scriviamo il codice

### Passo 1: aggiungere rumore

`cumprod` moltiplica via via i numeri di un elenco: se a ogni passo sopravvive il 99%, dopo due passi ne resta il 98%. È così che si calcola quanto resta della foto.

```python
import math
import torch
from sklearn.datasets import load_sample_image, make_moons
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); torch.set_num_threads(4)

T = 200
noise_added = torch.linspace(1e-4, 0.05, T)                      # a little at each step, then more
kept = (1 - noise_added).cumprod(0)                              # how much of the photo survives

def dirty(x, t, noise):
    """Jump straight to step t, without going through the ones before"""
    a = kept[t].view(-1, *[1] * (x.dim() - 1))
    return a.sqrt() * x + (1 - a).sqrt() * noise

flower = torch.tensor(load_sample_image("flower.jpg")[20:400, 130:510] / 127.5 - 1).float()
photo = F.interpolate(flower.permute(2, 0, 1)[None], size=(96, 96), mode="area")
print(" step   photo   noise")
for t in (0, 25, 50, 100, 199):
    print(f"{t:>5}{kept[t].sqrt():>8.0%}{(1 - kept[t]).sqrt():>8.0%}")
```
```text
 step   photo   noise
    0    100%      1%
   25     96%     28%
   50     85%     53%
  100     53%     85%
  199      8%    100%
```

Le due percentuali non sommano a 100, perché nella formula ci sono le radici quadrate. Servono a tenere costante l'ampiezza complessiva: a sommare a 1 sono i quadrati.

### Passo 2: i dati

Con le foto servirebbero ore di GPU. Usiamo punti nel piano: ogni "foto" è fatta di due soli numeri, e le foto "vere" formano due mezzelune. Il compito non cambia: generare punti nuovi che potrebbero stare nei dati.

`gap` misura quanto i punti generati distano da quelli veri.

```python
points, which = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(points).float()
X = (X - X.mean(0)) / X.std(0)                                   # centred, with spread 1
which = torch.tensor(which)                                      # 0 = upper moon, 1 = lower moon
gap = lambda s: torch.cdist(s, X).amin(1).mean().item()        # distance from the nearest real one
print(f"distance from the data: random points {gap(torch.randn(500, 2)):.3f},",
      f"real points {torch.cdist(X[:500], X[500:]).amin(1).mean():.3f}")
```
```text
distance from the data: random points 0.278, real points 0.015
```

### Passo 3: la rete e il training

La rete riceve tre cose: il punto sporco, il momento (quanto rumore c'è) e la richiesta, cioè quale mezzaluna. Il valore speciale `ANY` vuol dire "non te lo dico": lo usiamo nel 15% dei casi.

Il momento viene trasformato in seni e coseni, come le posizioni nella lezione sull'attention.

```python
ANY = 2                                                         # "I am not telling you which moon"

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.kind = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, when, kind):                            # when: from 0 to 1
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * when[:, None]
        return self.net(torch.cat([x, f.sin(), f.cos(), self.kind(kind)], 1))

def train(example, steps=4000):
    """example(x, noise) gives: the dirty point, the moment and the right answer"""
    torch.manual_seed(0)
    net = Denoiser()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (256,))
        x, when, answer = example(X[i], torch.randn(256, 2))
        kind = torch.where(torch.rand(256) < 0.15, ANY, which[i])        # sometimes hide the moon
        loss = ((net(x, when, kind) - answer) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return net.eval()

def guess_the_noise(x, noise):
    t = torch.randint(0, T, (len(x),))
    return dirty(x, t, noise), t / T, noise

net = train(guess_the_noise)
t = torch.full((500,), 60)
noise = torch.randn(500, 2)
with torch.no_grad(): found = net(dirty(X[:500], t, noise), t / T, which[:500])
print(f"error on the noise: {((found - noise) ** 2).mean():.2f} (always answering zero: 1.00)")
```
```text
error on the noise: 0.45 (always answering zero: 1.00)
```

L'errore è 0,45 e non può arrivare a zero: da una foto molto sporca non si può sapere con certezza com'era quella pulita. Però basta.

### Passo 4: dal rumore ai dati

Ecco il ciclo in quattro punti di prima. Facciamo 40 passi invece di 200, saltandone alcuni: questa variante si chiama **DDIM**.

```python
@torch.no_grad()
def generate(n, kind, steps=40, guidance=1.0):
    """From pure noise to data. Returns all the stages: the last one is the result"""
    x, path = torch.randn(n, 2), []
    moments = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(moments):
        when = (t / T).repeat(n)
        aimed = net(x, when, torch.full((n,), kind))
        free = net(x, when, torch.full((n,), ANY))
        noise = free + guidance * (aimed - free)
        clean = (x - (1 - kept[t]).sqrt() * noise) / kept[t].sqrt()     # my guess of the end point
        a = kept[moments[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * clean + (1 - a).sqrt() * noise                    # go back a little
        path.append(x)
    return path

torch.manual_seed(1)
path = generate(1000, 0)
for k in (0, 19, 29, 39):
    print(f"after {k + 1:>2} steps: distance from the data {gap(path[k]):.3f}")
```
```text
after  1 steps: distance from the data 0.268
after 20 steps: distance from the data 0.234
after 30 steps: distance from the data 0.166
after 40 steps: distance from the data 0.019
```

![Dal rumore ai dati in 40 step](figures/backward.it.svg)

*Per i primi 20 step sembra che non succeda niente. La forma si decide verso la fine.*

I punti generati distano dai dati 0,019, quasi quanto due punti veri tra loro (0,015). E sono nuovi: nessuno di loro era nel training.

### Passo 5: la guidance

```python
def report(points, kind):
    right = (which[torch.cdist(points, X).argmin(1)] == kind).float().mean()
    spread = points.std(0).mean()
    return f"distance {gap(points):.3f} | right moon {right:.0%} | spread {spread:.2f}"

torch.manual_seed(1)
for guidance in (0.0, 1.0, 4.0):
    print(f"guidance {guidance}: {report(generate(1000, 0, guidance=guidance)[-1], 0)}")
print(f"real points:  {report(X[which == 0], 0)}")
```
```text
guidance 0.0: distance 0.075 | right moon 51% | spread 0.99
guidance 1.0: distance 0.020 | right moon 99% | spread 0.69
guidance 4.0: distance 0.012 | right moon 100% | spread 0.47
real points:  distance 0.000 | right moon 100% | spread 0.72
```

![Quanto seguire la richiesta](figures/guidance.it.svg)

*Con guidance 4 metà della mezzaluna è sparita.*

Guarda l'ultima colonna, la varietà (`spread`). I punti veri hanno 0,72. Con guidance 1 si arriva a 0,69. Con 4 tutti i punti sono nella mezzaluna giusta e molto vicini ai dati, ma la varietà crolla a 0,47: il modello genera sempre i casi più tipici.

Nelle immagini succede lo stesso. Con guidance alta i colori diventano troppo accesi e tutti i cinghiali si somigliano. Se ti servono dati di training, è un problema serio.

### Passo 6: strade dritte

I modelli recenti, da Stable Diffusion 3 a FLUX, usano una variante più semplice: il **flow matching**. Si va dal rumore alla foto **in linea retta**, e la rete impara la direzione da seguire.

$$x_w = (1 - w) \times \text{rumore} + w \times \text{foto} \qquad \text{direzione} = \text{foto} - \text{rumore}$$

$w$ va da 0 a 1. Generare vuol dire partire dal rumore e fare qualche passo nella direzione indicata.

```python
def guess_the_way(x, noise):
    """Flow matching: walk straight from noise to data, and learn the direction"""
    when = torch.rand(len(x))
    w = when[:, None]
    return (1 - w) * noise + w * x, when, x - noise

flow = train(guess_the_way)

@torch.no_grad()
def walk(n, kind, steps):
    x = torch.randn(n, 2)
    for k in range(steps):
        x = x + flow(x, torch.full((n,), k / steps), torch.full((n,), kind)) / steps
    return x

torch.manual_seed(1)
print("steps   diffusion   flow matching")
for steps in (3, 6, 12, 40):
    a, b = gap(generate(1000, 0, steps)[-1]), gap(walk(1000, 0, steps))
    print(f"{steps:>5}{a:>12.3f}{b:>16.3f}")
```
```text
steps   diffusion   flow matching
    3       0.174           0.042
    6       0.038           0.021
   12       0.019           0.017
   40       0.020           0.017
```

![Le strade dritte richiedono meno step](figures/speed.it.svg)

*Più in basso è meglio. Con 3 step la differenza è di quattro volte.*

Ogni step è una chiamata alla rete, quindi meno step vuol dire meno tempo e meno spesa.

Per eseguirlo: `python learn.py run 35`.

## In produzione

### Com'è fatto un generatore vero

![Com'è fatto un sistema che disegna a partire da una frase](figures/latent.it.svg)

*Il denoiser è la rete del passo 3, solo molto più grande.*

Le differenze rispetto al nostro modello sono tre.

- **Lavora in piccolo.** Una foto 1024 × 1024 ha tre milioni di numeri. Un **autoencoder** la comprime in una griglia molto più piccola, lo spazio **latente**, e la diffusione avviene lì. Alla fine un decoder ricostruisce la foto.
- **La richiesta è una frase**, trasformata in vettori da un text encoder. È qui che entra CLIP.
- **Il denoiser** è una U-Net nei modelli meno recenti, un transformer in quelli nuovi.

```python
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo",
                                                 torch_dtype=torch.float16).to("cuda")
photo = pipe("a wild boar on a wet road at night, dashcam", num_inference_steps=2,
             guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(0)).images[0]
```

Questo modello è "distillato", cioè addestrato a imitare in 1-4 step quello che un altro fa in 50. Leggi sempre la licenza: molti modelli non si possono usare in un prodotto commerciale senza un accordo.

### Avere il controllo

Una frase non basta per dire dove mettere le cose.

- **ControlNet** aggiunge una guida visiva: contorni, profondità, posa di una persona o una mappa di segmentazione.
- **Inpainting** rigenera solo una zona. Prendi una foto vera di una strada e fai comparire il cinghiale nel rettangolo che scegli tu.
- **LoRA**, con qualche decina di foto, insegna al modello un oggetto o uno stile che non conosce.

### Dati sintetici per il training

È l'uso più interessante per chi fa computer vision. Con inpainting e ControlNet **conosci già l'annotazione**: il box è quello in cui hai chiesto di disegnare.

| Funziona | Non funziona |
|---|---|
| Casi rari ma facili da descrivere: neve, notte, nebbia | Difetti con un aspetto preciso che il modello non ha mai visto |
| Varietà di sfondi intorno a oggetti veri | Misure, proporzioni, scritte |
| Aggiungere una parte di dati sintetici a quelli veri | Sostituire del tutto quelli veri |

La procedura che consiglio:

1. metti da parte un test set di **sole foto vere**;
2. addestra con le foto vere e segna il risultato;
3. aggiungi dati sintetici in quantità crescente, per esempio il 25, 50 e 100% di quelli veri;
4. guarda qualche centinaio di immagini generate e butta quelle sbagliate: oggetti fusi, annotazioni che non coincidono;
5. tieni i dati sintetici solo se il risultato sulle foto vere migliora, su più seed.

Fai sempre anche un confronto con l'alternativa: a volte cento foto vere in più valgono quanto cinquemila generate, e costano meno.

### Come si dà un voto a un generatore

Non esiste una risposta giusta con cui confrontare un'immagine inventata, quindi si confrontano **gruppi** di immagini. Noi abbiamo usato due numeri, distanza e varietà. Con le foto il più comune è il **FID**: si calcolano i vettori di migliaia di foto vere e generate, e si misura quanto le due nuvole differiscono per centro e forma. Più è basso, meglio è.

Va preso con cautela: cambia con il numero di immagini, e non si accorge di una mano con sei dita. Affiancagli sempre due controlli semplici. Il primo è far scegliere ad alcune persone la foto vera tra due, senza dire qual è. Il secondo è il risultato del tuo compito finale: se il detector migliora, le immagini andavano bene.

### Regole e responsabilità

In Europa l'AI Act prevede obblighi di trasparenza sui contenuti generati o manipolati, per esempio segnalarli. Non generare persone reali senza consenso. E tieni traccia di quali immagini del dataset sono sintetiche: tra un anno qualcuno ti chiederà da dove vengono.

## Errori tipici

- **Addestrare solo su immagini generate.** La rete impara gli artefatti del generatore, che nelle foto vere non ci sono.
- **Dati non normalizzati.** Il rumore ha ampiezza 1. Se i tuoi dati vanno da 0 a 255, il rumore non li copre mai e il meccanismo si rompe.
- **Guidance troppo alta.** Immagini nitide e tutte uguali. Per creare dati di training parti da valori bassi.
- **Esempi copiati.** Con un fine-tuning su poche foto il modello può riprodurle identiche. Cerca le foto del training più simili a quelle generate, con i vettori della lezione precedente.
- **Pochi step per fretta.** Con 3 step la nostra diffusione è quasi dieci volte peggio che con 12. Per scendere serve un modello fatto apposta.
- **Giudicare a occhio dieci immagini scelte.** Guarda sempre un campione a caso, non le più belle.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Modello di diffusione | Un modello che genera togliendo rumore un passo alla volta |
| Rumore gaussiano | Numeri casuali presi dalla curva a campana |
| Denoiser | La rete che indovina il rumore |
| DDPM e DDIM | La procedura originale e una variante che usa meno step |
| Guidance | Quanto si esagera la direzione della richiesta |
| Flow matching | Imparare la direzione che porta in linea retta dal rumore ai dati |
| Spazio latente | La versione compressa della foto in cui avviene la diffusione |
| Inpainting | Rigenerare solo una parte di una foto |
| ControlNet | Una rete aggiunta che impone contorni, pose o profondità |
| Dati sintetici | Dati creati da un programma e non raccolti dal mondo |

## Esercizio: Flow matching: dal rumore ai dati in linea retta

È il meccanismo dei generatori di immagini più recenti, quello del passo 6 della lezione. Qui lo scrivi in modo che funzioni con dati di qualsiasi forma: punti, foto, video.

- **`training_pair`** prepara un esempio di training: un punto sulla strada tra il rumore `x0` e il dato `x1`, e la direzione da imparare. *Suggerimento: `t` ha un valore per esempio. Con `reshape` aggiungi dimensioni di lato 1, così si moltiplica con dati di qualsiasi forma.*
- **`guided`** prende la rete e restituisce una funzione nuova, che applica la guidance. Quando la guidance è 1 deve chiamare la rete una volta sola: la seconda chiamata sarebbe tempo buttato. *Suggerimento: definisci una funzione dentro la funzione.*
- **`sample`** genera, partendo dal rumore. Con `"euler"` fai un passo nella direzione indicata. Con `"midpoint"` guardi prima la direzione a metà strada, e usi quella: costa il doppio ma è più precisa. *Suggerimento: `dt = 1 / steps`; segui le due formule scritte nella funzione.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 35
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un pixel vale 0,6, il rumore vale −1 e $\bar\alpha_t = 0{,}64$. Quanto vale il pixel sporco? *Suggerimento: la radice di 0,64 è 0,8, quella di 0,36 è 0,6.*
2. **Il percorso inverso.** Con gli stessi numeri, parti dal pixel sporco e dal rumore e ritrova 0,6. È la riga `clean` del passo 4. *Suggerimento: prima togli la parte di rumore, poi dividi.*
3. **La guidance giusta.** Prova valori da 1 a 6 e disegna distanza e varietà. Dove inizia il crollo? *Suggerimento: usa `report` in un ciclo.*
4. **Dati fuori scala.** Moltiplica `X` per 20 prima del training. Che cosa genera? *Suggerimento: confronta l'ampiezza dei dati con quella del rumore.*

**Hai finito quando** hai generato 300 immagini di una classe rara del tuo dataset, le hai aggiunte al training e hai dimostrato, su un test set di sole foto vere, se aiutano e quanto rispetto ad aggiungere foto vere.

## Mettiti alla prova

**1. Che cosa impara a fare la rete di un modello di diffusione?**

- **A.** A disegnare la foto in un colpo solo
- **B.** A dire quale rumore è stato aggiunto a una foto
- **C.** A copiare le foto del training

<details>
<summary>Risposta</summary>

**B.** È un esercizio facile da preparare, perché il rumore lo aggiungiamo noi e quindi conosciamo la risposta.

</details>

**2. Perché si genera in tanti passi e non in uno solo?**

- **A.** Per risparmiare memoria
- **B.** Perché le GPU lo richiedono
- **C.** Dal rumore puro la rete vede solo una media di tutte le foto possibili; i dettagli si decidono un po' alla volta

<details>
<summary>Risposta</summary>

**C.** Ogni passo dà una foto un po' più pulita, e con quella la rete può fare un'ipotesi migliore.

</details>

**3. Alzi molto la guidance. Che cosa succede?**

- **A.** Le immagini seguono di più la richiesta, ma diventano meno varie e innaturali
- **B.** La generazione diventa più veloce
- **C.** Non cambia nulla

<details>
<summary>Risposta</summary>

**A.** Nel passo 5 la varietà scende da 0,69 a 0,47, mentre nei dati veri è 0,72.

</details>

**4. Perché Stable Diffusion lavora su una versione compressa della foto?**

- **A.** Perché non sa leggere i colori
- **B.** Perché la rete viene chiamata decine di volte, e su meno numeri costa molto meno
- **C.** Per nascondere la foto originale

<details>
<summary>Risposta</summary>

**B.** Un decoder riporta poi il risultato alla risoluzione normale, una volta sola.

</details>

**5. Aggiungi 5.000 difetti generati al training del tuo detector. Come verifichi se servono?**

- **A.** Guardando se sembrano realistici
- **B.** Misurando su altre immagini generate
- **C.** Confrontando i due detector su foto vere mai usate

<details>
<summary>Risposta</summary>

**C.** Conta solo il risultato sulle foto vere. Un'immagine può sembrare perfetta e insegnare un artefatto del generatore.

</details>

## Per approfondire

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Hugging Face: Diffusers](https://huggingface.co/docs/diffusers)

---

[← 34. Imparare dalle foto senza etichette](../34-self-supervised-vision/README.it.md) &nbsp;·&nbsp; [36. Vision-language model: fare domande a una foto →](../36-vision-language-models/README.it.md)
