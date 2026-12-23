[Computer Vision Engineer from scratch](../../../README.it.md) / [Sul campo](../README.it.md)

# Drift: accorgersi che il mondo è cambiato

Sorvegliare ingressi, uscite e prestazioni prima che se ne accorgano gli utenti.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/drift-monitoring)

## Perché ti serve

Il software normale resta com'è finché non lo modifichi. Un modello peggiora da solo, perché ha imparato un mondo che nel frattempo cambia: prezzi, abitudini, una telecamera pulita male, un fornitore che cambia formato. Il problema è che le etichette vere arrivano settimane dopo, o mai.

## Come funziona

Distingui tre fenomeni:

- **Cambiano gli ingressi** (*data drift*): clienti più giovani, foto più scure. Il modello può reggere.
- **Cambia la prevalenza**: più frodi del solito. Va rivista la soglia o la calibrazione.
- **Cambia la relazione** (*concept drift*): lo stesso comportamento ora significa altro. Bisogna riaddestrare.

Senza etichette si sorvegliano ingressi e distribuzione delle previsioni. Una misura comune è il **PSI**: divide i valori in fasce e confronta le proporzioni. Regola pratica: sotto 0,1 stabile, sopra 0,25 da indagare. Per immagini e testi si fa lo stesso sugli embedding, o si addestra un classificatore a distinguere vecchi e nuovi dati: se ci riesce, sono diversi.

## Costruiscilo

PSI e classificatore di dominio, su tre scenari. Il terzo è insidioso: ogni feature da sola sembra identica.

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

Eseguilo: `python learn.py run 27`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
same world         PSI 0.01 0.01   domain classifier AUC 0.49
one feature moved  PSI 0.68 0.00   domain classifier AUC 0.90
relation broken    PSI 0.00 0.00   domain classifier AUC 0.94
```

## In produzione

Ordina i controlli per costo: prima la qualità dei dati (mancanti, unità di misura, volumi), che spiega la maggior parte dei falsi allarmi; poi le previsioni; poi gli ingressi, dando priorità alle feature più importanti. Etichetta ogni settimana un piccolo campione casuale: è l'unica misura vera. Riaddestrare in automatico va bene solo se c'è una valutazione che può dire di no.

## Dove si rompe

- **Allarmi per ogni feature.** Con 200 colonne qualcosa si muove sempre. Raggruppa e pesa per importanza.
- **Riferimento sbagliato.** Confrontare dicembre con luglio segnala il Natale. Confronta anche con lo stesso periodo dell'anno prima.
- **Riaddestrare su dati contaminati** dalle decisioni del modello precedente.

## Esercizio: Allarmi che nessuno silenzia

Con 200 feature e un test al 5%, dieci allarmi suonano ogni giorno per niente. Scrivi la statistica, correggi per il numero di feature, e suona solo quando il drift è grande **e** dura.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 27
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un dataset con date e simula sei mesi di produzione con un modello addestrato solo sul primo periodo. **È fatto quando** il tuo sistema segnala il problema prima che la metrica reale scenda di oltre il 5% e conti quanti falsi allarmi ha prodotto.

## Controlla di aver capito

**1. La distribuzione degli ingressi è cambiata. Il modello è peggiorato?**

- **A.** Sì, sicuramente
- **B.** No, mai
- **C.** Forse: va verificato con etichette

<details>
<summary>Risposta</summary>

**C.** Il cambiamento può riguardare una feature poco usata o una zona in cui il modello è bravo.

</details>

**2. Con 10 milioni di righe quasi ogni test statistico segnala drift. Cosa usi?**

- **A.** Una misura di quanto è grande il cambiamento
- **B.** Un p-value più piccolo
- **C.** Meno feature

<details>
<summary>Risposta</summary>

**A.** Con molti dati è significativa anche una differenza irrilevante.

</details>

## Per approfondire

- [Evidently: open source ML monitoring](https://docs.evidentlyai.com/)
- [Failing Loudly: Detecting Dataset Shift](https://arxiv.org/abs/1810.11953)

---

[← 26. Pipeline video in tempo reale](../26-video-pipelines/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
