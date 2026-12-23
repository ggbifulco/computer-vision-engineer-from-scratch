[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Il training loop in PyTorch, riga per riga

Dataset, loop, validation e checkpoint: la struttura che riuserai in ogni progetto.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop)

## A cosa serve

La backpropagation l'hai già scritta a mano, quindi PyTorch non deve più insegnarti che cosa succede, ma solo farlo in fretta. Il training loop è sempre lo stesso in ogni progetto, dal classificatore giocattolo al fine-tuning di un LLM: vale la pena averne uno di cui ti fidi.

## Come funziona

Ogni step è fatto di cinque operazioni, sempre in quest'ordine: **azzera** i gradienti, **calcola** le predizioni, **misura** la loss, fai il **backward**, **aggiorna** i pesi. A queste si aggiungono tre abitudini che trasformano un tentativo in un esperimento:

- fissare il seed, così puoi riprodurre il risultato;
- fare la validation a ogni epoca, in modalità `eval` e senza gradienti;
- salvare un checkpoint solo quando la validation migliora.

## Scriviamo il codice

Scriviamo un training loop completo su dati sintetici. Per usarlo in un altro progetto ti basterà cambiare dataset e modello.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

X = torch.randn(2000, 10)
y = ((X[:, 0] * X[:, 1] + X[:, 2]) > 0).long()          # non-linear rule
train, val = random_split(TensorDataset(X, y), [1600, 400])
train_dl = DataLoader(train, batch_size=64, shuffle=True)
val_dl = DataLoader(val, batch_size=256)

model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

@torch.inference_mode()
def evaluate():
    model.eval()
    hits = sum((model(x.to(device)).argmax(1) == t.to(device)).sum().item() for x, t in val_dl)
    return hits / len(val)

print("initial loss", loss_fn(model(X[:256].to(device)), y[:256].to(device)).item(), "expected ~0.69")
best = 0.0
for epoch in range(20):
    model.train()
    for x, t in train_dl:
        x, t = x.to(device), t.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cheap insurance against spikes
        opt.step()
    acc = evaluate()
    if acc > best:
        best = acc
        torch.save({"model": model.state_dict(), "epoch": epoch, "acc": acc}, "best.pt")
print(f"best validation accuracy {best:.3f}")

state = torch.load("best.pt", weights_only=True)            # never unpickle untrusted files
model.load_state_dict(state["model"])
assert abs(evaluate() - best) < 1e-9
```

Per eseguirlo: `python learn.py run 7`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
initial loss 0.691490888595581 expected ~0.69
best validation accuracy 0.958
```

## In produzione

Se il training è lento controlla, nell'ordine: la GPU sta aspettando i dati? (`num_workers`, `pin_memory`) Stai usando la mixed precision? (`torch.autocast`) Hai provato `torch.compile`? Nel checkpoint salva anche lo stato dell'optimizer, altrimenti dopo un'interruzione non riparti davvero dal punto in cui eri.

## Errori tipici

- **Validation in modalità train.** Il dropout resta attivo e i numeri sembrano peggiori e instabili.
- **`losses.append(loss)`** tiene in memoria l'intero grafo di ogni step, finché la memoria finisce. Usa `loss.item()`.
- **Shuffle dimenticato.** Se i dati sono ordinati per classe, ogni batch insegna una cosa sola e cancella la precedente.

## Esercizio: Interrompere, riprendere, ottenere la stessa curva

I training lunghi prima o poi si interrompono. Scrivi lo scheduler, l'early stopping e un checkpoint che ripristini **tutto**: modello, optimizer, step e stato del generatore casuale. Se ne dimentichi anche solo uno, dopo la ripresa stai facendo un altro esperimento.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 7
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Trasforma questo codice in uno script con early stopping, learning rate con warm-up e decay, e ripresa da checkpoint. **Hai finito quando** interrompi il training a metà, lo fai ripartire e ottieni la stessa curva di un'esecuzione senza interruzioni.

## Mettiti alla prova

**1. A cosa serve `model.eval()`?**

- **A.** Disattiva il calcolo dei gradienti
- **B.** Cambia il comportamento di dropout e batch norm
- **C.** Congela i pesi

<details>
<summary>Risposta</summary>

**B.** Per i gradienti ci sono `torch.no_grad()` e `inference_mode()`: sono due cose diverse.

</details>

**2. Quale checkpoint conviene tenere?**

- **A.** Quello con la validation migliore
- **B.** L'ultimo
- **C.** Quello con la training loss più bassa

<details>
<summary>Risposta</summary>

**A.** Sia l'ultimo sia quello con la training loss minima potrebbero essere già in overfitting.

</details>

## Per approfondire

- [PyTorch: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

---

[← 6. Una rete neurale completa in NumPy](../06-neural-network/README.it.md) &nbsp;·&nbsp; [8. Cosa fare quando la rete non impara →](../08-training-debugging/README.it.md)
