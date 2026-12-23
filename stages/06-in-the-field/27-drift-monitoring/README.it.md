[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Drift: quando i dati cambiano

Tenere sotto controllo input, output e prestazioni prima che se ne accorgano gli utenti.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring)

## A cosa serve

Il software normale resta com'è finché non lo modifichi. Un modello invece peggiora da solo, perché ha imparato da un mondo che nel frattempo cambia: i prezzi, le abitudini, una telecamera sporca, un fornitore che modifica il formato dei file. E le etichette vere arrivano dopo settimane, o non arrivano mai.

## Come funziona

Bisogna distinguere tre fenomeni:

- **Cambiano gli input** (*data drift*): clienti più giovani, foto più scure. Il modello può reggere lo stesso.
- **Cambia la percentuale di positivi**: ci sono più frodi del solito. Vanno riviste la soglia o la calibrazione.
- **Cambia la relazione tra input e target** (*concept drift*): lo stesso comportamento ora ha un significato diverso. Bisogna rifare il training.

Finché non hai le etichette, puoi monitorare gli input e la distribuzione delle predizioni. Una misura molto usata è il **PSI**, che divide i valori in fasce e confronta le proporzioni. Come regola pratica, sotto 0,1 è tutto stabile e sopra 0,25 c'è da indagare. Con immagini e testi si fa lo stesso sugli embedding, oppure si addestra un classificatore a distinguere i dati vecchi da quelli nuovi: se ci riesce, sono diversi.

## Scriviamo il codice

Calcoliamo il PSI e addestriamo un domain classifier su tre scenari. Il terzo è insidioso, perché ogni feature, presa da sola, sembra identica.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    p = np.bincount(np.digitize(ref, edges), minlength=bins) / len(ref)
    q = np.bincount(np.digitize(new, edges), minlength=bins) / len(new)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return ((q - p) * np.log(q / p)).sum()

def domain_auc(ref, new):
    """Can a model tell old from new? 0.5 = no. Catches changes in how features combine."""
    X = np.vstack([ref, new]); y = np.r_[np.zeros(len(ref)), np.ones(len(new))]
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, cv=3, method="predict_proba")
    return roc_auc_score(y, p[:, 1])

def correlated(n, rho):
    a = rng.normal(size=n)
    return np.c_[a, rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=n)]

ref = correlated(3000, 0.9)
scenarios = {"same world": correlated(3000, 0.9),
             "one feature moved": correlated(3000, 0.9) + [0.8, 0],
             "relation broken": correlated(3000, -0.9)}
for name, new in scenarios.items():
    vals = [psi(ref[:, j], new[:, j]) for j in range(2)]
    print(f"{name:18s} PSI {vals[0]:.2f} {vals[1]:.2f}   domain classifier AUC {domain_auc(ref, new):.2f}")
```

Per eseguirlo: `python learn.py run 27`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
same world         PSI 0.01 0.01   domain classifier AUC 0.49
one feature moved  PSI 0.68 0.00   domain classifier AUC 0.90
relation broken    PSI 0.00 0.00   domain classifier AUC 0.94
```

## In produzione

Ordina i controlli in base al costo. Prima la qualità dei dati (valori mancanti, unità di misura, volumi), che spiega la maggior parte dei falsi allarmi, poi le predizioni e infine gli input, partendo dalle feature più importanti. Ogni settimana etichetta un piccolo campione casuale: è l'unica misura vera. Il retraining automatico va bene solo se c'è una valutazione che può bocciarlo.

## Errori tipici

- **Un alert per ogni feature.** Con 200 colonne qualcosa si muove sempre. Raggruppa e dai più peso alle feature importanti.
- **Riferimento sbagliato.** Se confronti dicembre con luglio, scopri che è Natale. Confronta anche con lo stesso periodo dell'anno prima.
- **Retraining su dati condizionati** dalle decisioni del modello precedente.

## Esercizio: Alert che il team non ignora

Con 200 feature e un test al 5%, ogni giorno partono circa dieci alert per niente. Calcola la statistica, correggila in base al numero di feature e fai partire l'alert solo quando il drift è grande **e** dura nel tempo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 27
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un dataset con le date e simula sei mesi di produzione con un modello addestrato solo sul primo periodo. **Hai finito quando** il tuo sistema segnala il problema prima che la metrica reale scenda di oltre il 5% e sai quanti falsi allarmi ha generato.

## Mettiti alla prova

**1. La distribuzione degli input è cambiata. Il modello è peggiorato?**

- **A.** Sì, di sicuro
- **B.** No, mai
- **C.** Forse: va verificato con le etichette

<details>
<summary>Risposta</summary>

**C.** Il cambiamento può riguardare una feature poco usata o dei casi su cui il modello va bene.

</details>

**2. Con 10 milioni di righe quasi ogni test statistico segnala un drift. Che cosa usi?**

- **A.** Una misura di quanto è grande il cambiamento
- **B.** Un p-value più piccolo
- **C.** Meno feature

<details>
<summary>Risposta</summary>

**A.** Con tanti dati diventa significativa anche una differenza che non conta nulla.

</details>

## Per approfondire

- [Evidently: open source ML monitoring](https://docs.evidentlyai.com/)
- [Failing Loudly: Detecting Dataset Shift](https://arxiv.org/abs/1810.11953)

---

[← 26. Pipeline video in tempo reale](../26-video-pipelines/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
