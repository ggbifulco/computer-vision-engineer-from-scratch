[Computer Vision Engineer from scratch](../../../README.it.md) / [Reti neurali da zero](../README.it.md)

# Il training loop in PyTorch, riga per riga

Dataset, loop, validazione e checkpoint: lo scheletro che riuserai in ogni progetto.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/pytorch-training-loop)

## Perché ti serve

Hai già scritto backprop a mano, quindi PyTorch non deve più insegnarti cosa succede, solo farlo in fretta. Il loop di addestramento è sempre lo stesso in ogni progetto, dal classificatore giocattolo al fine-tuning di un LLM. Vale la pena averne uno di cui ti fidi.

## Come funziona

Ogni passo ha cinque mosse, sempre in quest'ordine: **azzera** i gradienti, **calcola** le predizioni, **misura** la loss, **propaga** all'indietro, **aggiorna** i pesi. Attorno al passo ci sono tre abitudini che distinguono un esperimento da un tentativo:

- un seme fissato, così puoi ripetere il risultato;
- una validazione a ogni epoca, in modalità `eval` e senza gradienti;
- un checkpoint salvato solo quando la validazione migliora.

## Costruiscilo

Uno scheletro completo su dati sintetici. Cambia dataset e modello, il resto rimane.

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

Eseguilo: `python learn.py run 7`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
initial loss 0.691490888595581 expected ~0.69
best validation accuracy 0.958
```

## In produzione

Quando il modello è lento, controlla nell'ordine: la GPU sta aspettando i dati? (`num_workers`, `pin_memory`); stai usando la precisione mista? (`torch.autocast`); hai provato `torch.compile`? Salva nel checkpoint anche lo stato dell'ottimizzatore, altrimenti una ripresa dopo un'interruzione non riprende davvero da dove eri.

## Dove si rompe

- **Validazione in modalità train.** Il dropout resta attivo e i numeri sembrano peggiori e ballerini.
- **`losses.append(loss)`** conserva l'intero grafo a ogni passo finché la memoria finisce. Usa `loss.item()`.
- **Shuffle dimenticato.** Se i dati sono ordinati per classe, ogni batch insegna una sola cosa e cancella la precedente.

## Esercizio: Fermarsi, riprendere, stessa curva

Le esecuzioni lunghe vengono interrotte. Scrivi lo schedule, l'arresto anticipato e un checkpoint che ripristini **tutto**: modello, ottimizzatore, passo e stato casuale. Se ne dimentichi uno, la curva dopo la ripresa è un altro esperimento.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 7
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Trasforma lo scheletro in uno script con early stopping, learning rate che sale all'inizio e poi decresce, e ripresa da checkpoint. **È fatto quando** interrompi l'addestramento a metà, riparti e ottieni la stessa curva di una corsa intera.

## Controlla di aver capito

**1. A cosa serve `model.eval()`?**

- **A.** Disattiva il calcolo dei gradienti
- **B.** Cambia il comportamento di dropout e batch norm
- **C.** Congela i pesi

<details>
<summary>Risposta</summary>

**B.** Per i gradienti serve `torch.no_grad()` o `inference_mode()`: sono due cose diverse.

</details>

**2. Quale checkpoint conviene tenere?**

- **A.** Quello con la validazione migliore
- **B.** L'ultimo
- **C.** Quello con la loss di training più bassa

<details>
<summary>Risposta</summary>

**A.** L'ultimo e quello con loss minima possono essere già in overfitting.

</details>

## Per approfondire

- [PyTorch: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

---

[← 6. Una rete neurale completa in NumPy](../06-neural-network/README.it.md) &nbsp;·&nbsp; [8. Quando la rete non impara →](../08-training-debugging/README.it.md)
