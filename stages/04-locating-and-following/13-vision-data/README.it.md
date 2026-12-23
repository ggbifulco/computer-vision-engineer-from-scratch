[Computer Vision Engineer from scratch](../../../README.it.md) / [Detection, segmentazione e tracking](../README.it.md)

# Costruire un dataset di immagini

Linee guida, accordo tra annotatori, active learning e copertura dei casi reali.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data)

## A cosa serve

In un progetto di computer vision l'architettura si sceglie in un pomeriggio, mentre il dataset richiede mesi e decide il risultato. Correggere 200 etichette sbagliate spesso rende più che passare al modello del momento.

## Come funziona

1. **Definisci** ogni classe con esempi positivi, negativi e dubbi. Che cos'è un "graffio"? Da quale lunghezza in poi?
2. **Fai una prova** su 50 immagini con due persone e misura l'accordo. Riscrivi le linee guida finché non è buono.
3. **Copri** le condizioni reali: elenca tutto quello che può variare (luce, telecamera, luogo, stagione) e conta gli esempi per ogni combinazione.
4. **Procedi per iterazioni** con l'*active learning*: fai il training, scegli gli esempi più utili, li etichetti e ripeti.
5. **Ripulisci**: gli esempi in cui il modello è sicuro ma non è d'accordo con l'etichetta sono i primi da ricontrollare.

## Scriviamo il codice

Facciamo due esperimenti: trovare le etichette sbagliate senza riguardarle tutte e scegliere quali immagini etichettare.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True); X = X / 16
p = rng.permutation(len(X)); X, y = X[p], y[p]

# 1. Label errors: corrupt 5%, then rank by how unlikely the given label looks out of fold
noisy = y.copy(); wrong = rng.choice(len(y), int(.05 * len(y)), replace=False)
noisy[wrong] = (y[wrong] + rng.integers(1, 10, len(wrong))) % 10
prob = cross_val_predict(LogisticRegression(max_iter=1000), X, noisy, cv=5, method="predict_proba")
suspects = prob[np.arange(len(y)), noisy].argsort()                 # lowest probability first
n = len(wrong)
print(f"{n} wrong labels among {len(y)}. Checking {2 * n} suspects finds {np.isin(suspects[:2 * n], wrong).sum()}; "
      f"checking {2 * n} at random finds about {2 * n * n // len(y)}")

# 2. Active learning: least-confident sampling versus random
pool, test = np.arange(1200), np.arange(1200, len(X))
def run(strategy, seed, start=20, batch=20, rounds=8):
    r = np.random.default_rng(seed); have = list(r.choice(pool, start, replace=False)); scores = []
    for _ in range(rounds):
        m = LogisticRegression(max_iter=1000).fit(X[have], y[have]); scores.append(m.score(X[test], y[test]))
        rest = np.setdiff1d(pool, have)
        if strategy == "uncertain":
            top2 = np.sort(m.predict_proba(X[rest]), 1)[:, -2:]
            near = (top2[:, 1] - top2[:, 0]).argsort()[:batch * 4]   # small margin = the model hesitates
            pick = rest[r.choice(near, batch, replace=False)]        # sample among them for diversity
        else: pick = r.choice(rest, batch, replace=False)
        have += list(pick)
    return scores
a, b = (np.mean([run(s, k) for k in range(8)], 0) for s in ("random", "uncertain"))
for i in (0, 3, 7): print(f"{20 + 20 * i:3d} labels: random {a[i]:.1%}  uncertain {b[i]:.1%}")

def kappa(u, v):                                                     # agreement beyond chance
    po = (u == v).mean(); pe = sum((u == c).mean() * (v == c).mean() for c in np.unique(np.r_[u, v]))
    return (po - pe) / (1 - pe)
first = rng.random(200) < .1; second = np.where(rng.random(200) < .08, ~first, first)
print(f"two annotators, rare defect: raw agreement {(first == second).mean():.0%}, kappa {kappa(first, second):.2f}")
```

Per eseguirlo: `python learn.py run 13`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
89 wrong labels among 1797. Checking 178 suspects finds 89; checking 178 at random finds about 8
 20 labels: random 59.9%  uncertain 59.9%
 80 labels: random 86.4%  uncertain 88.5%
160 labels: random 91.5%  uncertain 94.8%
two annotators, rare defect: raw agreement 92%, kappa 0.70
```

## In produzione

Versiona il dataset (con DVC, LakeFS o tabelle con snapshot) e accompagnalo con una scheda che riporti origine, consenso, licenza e limiti noti. Volti e targhe sono dati personali: sfocali, oppure assicurati di avere una base legale prima di iniziare. I dati sintetici aiutano nei casi rari o pericolosi, ma il test set deve contenere **solo** immagini reali.

## Errori tipici

- **Pre-annotazioni accettate senza guardarle.** Le persone tendono a confermare la proposta del modello, e così ne ereditano gli errori.
- **Mille frame dello stesso video.** Valgono quanto dieci immagini diverse.
- **Test set scelto con l'active learning.** Contiene solo casi difficili e non rappresenta il traffico reale.

## Esercizio: Trovare le immagini quasi duplicate

Due frame a un secondo di distanza, uno nel training e uno nel test set, sono un caso di leakage che nessuna metrica ti segnala. Calcola un hash percettivo, raggruppa le immagini simili, anche quando sono collegate solo attraverso altre, e fai lo split per gruppo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 13
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scrivi le linee guida per un caso ambiguo, per esempio "stanza in disordine", e fai annotare 50 immagini a due persone. **Hai finito quando** il kappa supera 0,7 dopo al massimo tre revisioni.

## Mettiti alla prova

**1. Due annotatori sono poco d'accordo tra loro. Qual è la prima cosa da fare?**

- **A.** Tenere il più veloce
- **B.** Riscrivere le linee guida discutendo i casi in cui non sono d'accordo
- **C.** Fare comunque il training

<details>
<summary>Risposta</summary>

**B.** Di solito il disaccordo indica una definizione ambigua, non poca attenzione.

</details>

**2. Puoi etichettare altre 500 immagini. Quali scegli?**

- **A.** Le prime 500
- **B.** 500 prese soltanto a caso
- **C.** Quelle incerte e diverse tra loro, più una parte casuale

<details>
<summary>Risposta</summary>

**C.** Quelle incerte insegnano di più, la parte casuale serve a mantenere onesta la misura.

</details>

## Per approfondire

- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [CVAT: open source annotation tool](https://docs.cvat.ai/)
- [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068)

---

[← 12. Transfer learning con pochi dati](../../03-recognising/12-transfer-learning/README.it.md) &nbsp;·&nbsp; [14. Object detection: cosa c'è e dove si trova →](../14-object-detection/README.it.md)
