[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 2: Reti neurali da zero

*Livello: Fondamenta.* Come impara una rete, prima di applicarla alle immagini. Con tutta la matematica che serve, spiegata da zero.

[English](README.md) · Italiano

## Lezioni

- **7. [Funzioni, esponenziali e logaritmi](07-functions-exp-log/README.it.md)** (120 min): Che cos'è una funzione, perché le cose che raddoppiano ci ingannano, a che cosa servono i logaritmi e come fa un modello a trasformare punteggi in probabilità.
- **8. [Derivate, gradienti e chain rule](08-derivatives-chain-rule/README.it.md)** (150 min): Come si misura l'effetto di una piccola modifica, e come lo si segue attraverso tante funzioni in fila. È la matematica che permette a un modello di imparare.
- **9. [Probabilità: ragionare con l'incertezza](09-probability-for-ml/README.it.md)** (140 min): Distribuzioni, valore atteso, probabilità condizionata e teorema di Bayes, fino a scrivere un filtro antispam e a capire come un LLM sceglie la parola successiva.
- **10. [Statistica: capire se un risultato è vero o è un caso](10-statistics-for-ml/README.it.md)** (140 min): Media e mediana, variabilità, correlazione, intervalli di confidenza. E la domanda che ti farai sempre: il nuovo modello è davvero migliore, o ha avuto fortuna?
- **11. [Entropia e cross-entropy: misurare la sorpresa](11-entropy-cross-entropy/README.it.md)** (130 min): Quanto ci sorprende un evento, quanto è incerta una situazione e quanto costa fare previsioni sbagliate. Da qui nasce la loss usata per addestrare quasi tutti i modelli.
- **12. [Backpropagation e autograd da zero](12-gradients-autodiff/README.it.md)** (170 min): Costruisci in cento righe il motore che calcola i gradienti da solo, lo stesso che sta dentro PyTorch, e lo usi per addestrare la tua prima piccola rete.
- **13. [Ottimizzazione: dal gradient descent ad Adam](13-optimization/README.it.md)** (150 min): Sai calcolare il gradiente. Ora impari a usarlo bene: quanto deve essere lungo il passo, perché si usano pochi esempi alla volta e che cosa fa Adam, il metodo più usato per addestrare i modelli.
- **14. [La tua prima rete neurale completa](14-neural-network/README.it.md)** (180 min): Metti insieme tutto il modulo: matrici, softmax, cross-entropy, backpropagation e mini-batch. Con il solo NumPy costruisci una rete che separa tre spirali intrecciate.
- **15. [Il training loop in PyTorch](15-pytorch-training-loop/README.it.md)** (140 min): Cinque righe che si ripetono migliaia di volte: è così che impara quasi ogni rete neurale. Le scrivi una per una, aggiungi validation e checkpoint, e impari a riprendere un training interrotto.
- **16. [La rete non impara: come trovare il problema](16-training-debugging/README.it.md)** (135 min): Le reti neurali si rompono in silenzio: nessun errore, solo un modello mediocre. Impari sei controlli da fare sempre nello stesso ordine, e li metti alla prova su cinque reti difettose.

## Progetto: Il tuo template per il training

Un template PyTorch con controlli prima del training, ripresa da checkpoint e log degli esperimenti. Lo userai in tutti i moduli successivi.

Circa 8 ore. **Hai finito quando:**

- [ ] I controlli iniziali trovano tre bug introdotti apposta
- [ ] Un training interrotto riprende con la stessa curva
- [ ] La documentazione basta perché possa usarlo anche un'altra persona
