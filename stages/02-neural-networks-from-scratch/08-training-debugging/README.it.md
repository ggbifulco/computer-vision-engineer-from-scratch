[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Quando la rete non impara

Un protocollo di diagnosi: dal singolo batch alle curve, un sospetto alla volta.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/training-debugging)

## Perché ti serve

Le reti neurali falliscono in silenzio. Un bug normale solleva un'eccezione, uno nel training produce un modello un po' peggiore, che giustificherai con "servono più dati". La differenza tra un'ora e una settimana persa è avere un ordine in cui cercare.

## Come funziona

Procedi dal controllo più economico al più costoso e fermati al primo che fallisce.

1. **Guarda i dati**, come li vede il modello: dopo il preprocessing, con le etichette accanto.
2. **Loss iniziale**: deve valere circa `ln K` per *K* classi.
3. **Overfit di un batch**: otto esempi, niente regolarizzazione. La loss deve arrivare quasi a zero.
4. **Gradienti per layer**: nessuno a zero, nessuno enorme.
5. **Rapporto aggiornamento/peso**: circa un millesimo per passo. Molto più alto è instabile, molto più basso è fermo.
6. **Curve complete**: solo ora ha senso parlare di dati, capacità e regolarizzazione.

## Costruiscilo

Un controllo pre-volo automatico. Lo proviamo su un modello sano e su uno con un bug realistico: un `detach()` di troppo.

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

Nota il caso con il bug: il modello **memorizza comunque** il batch, perché l'ultimo layer basta. Solo il controllo sui gradienti lo smaschera. Per questo serve più di un test.

Eseguilo: `python learn.py run 8`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Metti il pre-volo nella CI e fallo girare su CPU a ogni modifica del modello: dura secondi. In addestramento registra sempre loss, learning rate, norma dei gradienti e qualche predizione concreta. Le predizioni raccontano ciò che le curve nascondono, per esempio un modello che risponde sempre la classe più frequente.

## Dove si rompe

- **Cambiare tre cose insieme.** Se migliora non sai perché, se peggiora nemmeno.
- **Etichette e dati mescolati separatamente.** La loss resta ferma a `ln K` e tutto il resto sembra perfetto.
- **Preprocessing diverso tra training e validazione**, per esempio una normalizzazione applicata solo a uno dei due.

## Esercizio: Una visita per reti malate

Quando una loss non scende, tirare a indovinare è lento. Scrivi tre strumenti che dicono dov'è il problema: unità sempre spente, layer con aggiornamenti troppo grandi o troppo piccoli, e parametri che non ricevono alcun gradiente.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 8
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi una tua rete funzionante e introduci tre bug diversi in tre copie. Falle diagnosticare a un collega, o a te stesso tra una settimana, usando solo il protocollo. **È fatto quando** ogni bug viene trovato in meno di quindici minuti e hai aggiunto al pre-volo il controllo che mancava.

## Controlla di aver capito

**1. Il modello non riesce a memorizzare nemmeno 8 esempi. Cosa concludi?**

- **A.** Servono più dati
- **B.** Serve più regolarizzazione
- **C.** C'è un bug nella pipeline o nel modello

<details>
<summary>Risposta</summary>

**C.** Memorizzare pochi esempi è facile per qualsiasi rete sana. Se fallisce, non è questione di dati.

</details>

**2. Training loss bassa, validation loss che risale. È…**

- **A.** underfitting
- **B.** overfitting
- **C.** learning rate troppo basso

<details>
<summary>Risposta</summary>

**B.** Il modello continua a migliorare su ciò che ha visto e peggiora sul resto.

</details>

## Per approfondire

- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [Google: Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)

---

[← 7. Il training loop in PyTorch, riga per riga](../07-pytorch-training-loop/README.it.md) &nbsp;·&nbsp; [9. Convoluzioni e campo recettivo →](../../03-recognising/09-convolutions/README.it.md)
