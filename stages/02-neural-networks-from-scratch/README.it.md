[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 2: Reti neurali da zero

Come impara una rete, prima di applicarla alle immagini.

[English](README.md) · Italiano

## Lezioni

- **5. [Gradienti e autodiff da zero](05-gradients-autodiff/README.it.md)** (100 min): Un motore di differenziazione automatica in 50 righe, basato sullo stesso principio di PyTorch.
- **6. [Una rete neurale completa in NumPy](06-neural-network/README.it.md)** (100 min): Forward, backpropagation e training su dati non lineari, senza usare framework.
- **7. [Il training loop in PyTorch, riga per riga](07-pytorch-training-loop/README.it.md)** (80 min): Dataset, loop, validation e checkpoint: la struttura che riuserai in ogni progetto.
- **8. [Cosa fare quando la rete non impara](08-training-debugging/README.it.md)** (60 min): Un metodo di debug: dal singolo batch alle curve, un controllo alla volta.

## Progetto: Il tuo template per il training

Un template PyTorch con controlli prima del training, ripresa da checkpoint e log degli esperimenti. Lo userai in tutti i moduli successivi.

Circa 8 ore. **Hai finito quando:**

- [ ] I controlli iniziali trovano tre bug introdotti apposta
- [ ] Un training interrotto riprende con la stessa curva
- [ ] La documentazione basta perché possa usarlo anche un'altra persona
