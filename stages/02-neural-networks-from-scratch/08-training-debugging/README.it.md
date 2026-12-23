[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Cosa fare quando la rete non impara

Un metodo di debug: dal singolo batch alle curve, un controllo alla volta.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging)

## A cosa serve

Le reti neurali falliscono in silenzio. Un bug normale solleva un'eccezione, un bug nel training produce un modello un po' peggiore, e tu darai la colpa ai pochi dati. Per perderci un'ora invece di una settimana devi sapere in che ordine cercare.

## Come funziona

Parti dal controllo più economico e fermati al primo che non passa.

1. **Guarda i dati** così come li vede il modello: dopo il preprocessing e con le etichette accanto.
2. **Loss iniziale**: deve essere circa `ln K` con *K* classi.
3. **Overfit su un batch**: otto esempi, niente regolarizzazione. La loss deve arrivare quasi a zero.
4. **Gradienti per layer**: nessuno a zero, nessuno enorme.
5. **Rapporto tra aggiornamento e peso**: circa un millesimo per step. Se è molto più alto il training è instabile, se è molto più basso è fermo.
6. **Curve complete**: solo a questo punto ha senso ragionare su dati, dimensioni del modello e regolarizzazione.

## Scriviamo il codice

Scriviamo un controllo automatico da lanciare prima del training. Lo proviamo su un modello sano e su uno con un bug realistico: un `detach()` di troppo.

```python
import math, copy, torch
from torch import nn
torch.manual_seed(0)

def preflight(model, x, y, classes, steps=300, lr=1e-2):
    model, loss_fn = copy.deepcopy(model), nn.CrossEntropyLoss()
    report = {}
    first = loss_fn(model(x), y)
    report["initial loss near ln K"] = abs(first.item() - math.log(classes)) < 0.7
    first.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    report["every layer gets gradient"] = not dead
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    report["can memorise one batch"] = loss.item() < 0.05
    for check, ok in report.items(): print("  ", "PASS" if ok else "FAIL", check)
    if dead: print("   no gradient:", dead)

class Net(nn.Module):
    def __init__(self, bug=False):
        super().__init__()
        self.a, self.b, self.bug = nn.Linear(20, 32), nn.Linear(32, 4), bug
    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.b(h.detach() if self.bug else h)   # the bug cuts the graph

x, y = torch.randn(8, 20), torch.randint(0, 4, (8,))
print("healthy"); preflight(Net(), x, y, 4)
print("buggy");   preflight(Net(bug=True), x, y, 4)
```

Guarda il caso con il bug: il modello **impara comunque a memoria** il batch, perché l'ultimo layer basta da solo. A smascherarlo è soltanto il controllo sui gradienti. Per questo un solo test non è sufficiente.

Per eseguirlo: `python learn.py run 8`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
healthy
   PASS initial loss near ln K
   PASS every layer gets gradient
   PASS can memorise one batch
buggy
   PASS initial loss near ln K
   FAIL every layer gets gradient
   PASS can memorise one batch
   no gradient: ['a.weight', 'a.bias']
```

## In produzione

Inserisci questo controllo nella CI e fallo girare su CPU a ogni modifica del modello: dura pochi secondi. Durante il training registra sempre loss, learning rate, norma dei gradienti e qualche predizione concreta. Le predizioni mostrano quello che le curve nascondono, per esempio un modello che risponde sempre con la classe più frequente.

## Errori tipici

- **Cambiare tre cose insieme.** Se migliora non sai perché, e se peggiora nemmeno.
- **Dati ed etichette mescolati separatamente.** La loss resta ferma a `ln K` e tutto il resto sembra perfetto.
- **Preprocessing diverso tra training e validation**, per esempio una normalizzazione applicata solo a uno dei due.

## Esercizio: Diagnosticare una rete che non impara

Quando la loss non scende, andare a tentativi fa perdere tempo. Scrivi tre strumenti che indicano dov'è il problema: neuroni sempre spenti, layer con aggiornamenti troppo grandi o troppo piccoli, parametri che non ricevono nessun gradiente.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 8
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi una tua rete che funziona, fanne tre copie e metti in ognuna un bug diverso. Fai trovare i bug a un collega, o a te stesso tra una settimana, usando solo questo metodo. **Hai finito quando** ogni bug viene trovato in meno di quindici minuti e hai aggiunto ai controlli automatici quello che mancava.

## Mettiti alla prova

**1. Il modello non riesce a imparare a memoria nemmeno 8 esempi. Che cosa ne deduci?**

- **A.** Servono più dati
- **B.** Serve più regolarizzazione
- **C.** C'è un bug nella pipeline o nel modello

<details>
<summary>Risposta</summary>

**C.** Imparare a memoria pochi esempi è facile per qualsiasi rete che funzioni. Se non ci riesce, il problema non sono i dati.

</details>

**2. La training loss è bassa, la validation loss risale. È…**

- **A.** underfitting
- **B.** overfitting
- **C.** un learning rate troppo basso

<details>
<summary>Risposta</summary>

**B.** Il modello continua a migliorare sui dati che ha visto e peggiora su tutti gli altri.

</details>

## Per approfondire

- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

---

[← 7. Il training loop in PyTorch, riga per riga](../07-pytorch-training-loop/README.it.md) &nbsp;·&nbsp; [9. Convoluzioni e receptive field →](../../03-recognising/09-convolutions/README.it.md)
