[Computer Vision Engineer from scratch](../../../README.it.md) / [La visione moderna](../README.it.md)

# Diffusione: generare togliendo rumore

Un modello generativo completo in due dimensioni, poi il salto alle immagini.

[English](README.md) · Italiano &nbsp;|&nbsp; 85 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/22-diffusion/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/diffusion)

## Perché ti serve

Dietro i generatori di immagini c'è un'idea quasi banale: distruggere è facile, quindi impara a invertire la distruzione. Per chi fa visione la diffusione serve anche a creare dati sintetici, ripulire immagini, riempire zone mancanti e stimare profondità.

## Come funziona

**Andata**: si aggiunge rumore gaussiano a poco a poco, finché resta solo rumore. C'è una formula per saltare direttamente al passo *t*: `x_t = √ā_t · x_0 + √(1−ā_t) · ε`.

**Addestramento**: prendi un esempio, un passo a caso, aggiungi rumore e chiedi alla rete di indovinare `ε`. La loss è un semplice errore quadratico. Niente avversari, niente instabilità.

**Ritorno**: parti da rumore puro e togline un po' alla volta. DDIM salta dei passi: da mille a poche decine.

Per arrivare alle immagini servono tre aggiunte: lavorare in uno **spazio latente** compresso, **condizionare** sul testo, e la **guida** (*classifier-free guidance*) che amplifica la differenza tra previsione con e senza prompt. I modelli recenti usano spesso il **flow matching**, che impara percorsi più diritti dal rumore ai dati e richiede meno passi.

## Costruiscilo

In due dimensioni si vede tutto e si addestra in un minuto. I dati sono due mezzelune, una per classe, e generiamo con guida.

```python
import math, torch
from torch import nn
from sklearn.datasets import make_moons
torch.manual_seed(0)

X, y = make_moons(4000, noise=0.05, random_state=0)
X = torch.tensor(X, dtype=torch.float32); X = (X - X.mean(0)) / X.std(0); y = torch.tensor(y)

T = 200
beta = torch.linspace(1e-4, 0.05, T); abar = (1 - beta).cumprod(0)       # how much signal survives at step t
print(f"signal left at the last step: {abar[-1].sqrt():.3f}")

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.cls = nn.Embedding(3, 32)                                   # class 2 means "no condition"
        self.net = nn.Sequential(nn.Linear(2 + 32 + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t, c):
        f = torch.exp(torch.linspace(0, math.log(1000), 16)) * (t[:, None] / T)
        return self.net(torch.cat([x, f.sin(), f.cos(), self.cls(c)], 1))

model = Denoiser(); opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
for step in range(4000):
    i = torch.randint(0, len(X), (256,)); t = torch.randint(0, T, (256,)); eps = torch.randn(256, 2)
    a = abar[t][:, None]
    xt = a.sqrt() * X[i] + (1 - a).sqrt() * eps                          # jump to step t in one go
    c = torch.where(torch.rand(256) < 0.15, 2, y[i])                     # sometimes hide the class
    loss = ((model(xt, t, c) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

@torch.inference_mode()
def generate(n, cls, steps=40, guidance=1.0):                            # DDIM sampling
    x = torch.randn(n, 2); ts = torch.linspace(T - 1, 0, steps).long()
    for k, t in enumerate(ts):
        tt = t.repeat(n); cond = model(x, tt, torch.full((n,), cls)); free = model(x, tt, torch.full((n,), 2))
        eps = free + guidance * (cond - free)
        x0 = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()           # current guess of the clean point
        a = abar[ts[k + 1]] if k + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return x

noise = torch.cdist(torch.randn(500, 2), X).min(1).values.mean()
print(f"distance from the data: pure noise {noise:.3f}, real points {torch.cdist(X[:500], X[500:]).min(1).values.mean():.3f}")
for g in (1.0, 4.0):
    s = torch.cat([generate(500, 0, guidance=g), generate(500, 1, guidance=g)]); want = torch.arange(1000) // 500
    dist, near = torch.cdist(s, X).min(1)
    print(f"guidance {g}: distance {dist.mean():.3f}, right class {(y[near] == want).float().mean():.1%}, spread {s[:500].std(0).mean():.2f}")
```

Eseguilo: `python learn.py run 22`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
signal left at the last step: 0.078
distance from the data: pure noise 0.266, real points 0.015
guidance 1.0: distance 0.019, right class 99.2%, spread 0.72
guidance 4.0: distance 0.012, right class 100.0%, spread 0.42
```

## In produzione

Con `diffusers` generi in cinque righe e adatti lo stile con LoRA su poche decine di immagini. ControlNet aggiunge vincoli geometrici come bordi, pose e profondità, ed è ciò che rende utili i dati sintetici: conosci già l'annotazione. Per valutare, il FID confronta distribuzioni ma richiede migliaia di immagini: affiancalo con giudizi umani. Controlla licenza del modello, diritti sulle immagini di addestramento e obblighi di segnalare i contenuti generati.

## Dove si rompe

- **Addestrare un rilevatore solo su immagini sintetiche.** Impara gli artefatti del generatore. Mescola e valuta sul reale.
- **Scala dei dati sbagliata.** Il processo presume varianza circa uno: normalizza sempre.
- **Memorizzazione.** Su dataset piccoli il modello può riprodurre esempi di addestramento: cerca i vicini più prossimi prima di pubblicare.

## Esercizio: Flow matching in tre funzioni

Molti generatori di immagini recenti sostituiscono la sequenza di rumore con una linea retta dal rumore ai dati. Implementa la coppia di addestramento, il campionatore e la guida, e verificali su un caso in cui la risposta perfetta è nota.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 22
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Genera con un modello pre-addestrato 300 immagini di una classe rara del tuo dataset e usale in addestramento. **È fatto quando** mostri, su un test solo reale, se e quanto aiutano a confronto con 300 immagini vere in più.

## Controlla di aver capito

**1. Cosa predice la rete nella formulazione DDPM classica?**

- **A.** Il rumore aggiunto all'immagine
- **B.** La classe dell'immagine
- **C.** Il prossimo pixel

<details>
<summary>Risposta</summary>

**A.** Conoscendo il rumore si può stimare l'immagine pulita e fare un passo indietro.

</details>

**2. Aumentare molto la guidance scale…**

- **A.** aumenta la varietà
- **B.** non ha effetto
- **C.** segue di più il testo ma riduce varietà e naturalezza

<details>
<summary>Risposta</summary>

**C.** Spinge verso ciò che distingue il prompt, fino a colori saturi e immagini tutte simili.

</details>

## Per approfondire

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Hugging Face: Diffusers](https://huggingface.co/docs/diffusers)

---

[← 21. Imparare dalle immagini senza etichette](../21-self-supervised-vision/README.it.md) &nbsp;·&nbsp; [23. Modelli visione-linguaggio in pratica →](../23-vision-language-models/README.it.md)
