[Computer Vision Engineer from scratch](../../../README.it.md) / [Localizzare e seguire](../README.it.md)

# Costruire un dataset di immagini

Linee guida, accordo tra annotatori, active learning e copertura.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/vision-data)

## Perché ti serve

In un progetto di visione l'architettura si sceglie in un pomeriggio, il dataset richiede mesi e decide il risultato. Correggere 200 etichette sbagliate spesso rende più di passare al modello di moda.

## Come funziona

1. **Definisci** ogni classe con esempi positivi, negativi e di confine. "Graffio" è una definizione? Da quale lunghezza?
2. **Prova** su 50 immagini con due persone e misura l'accordo. Riscrivi finché non è buono.
3. **Copri** le condizioni reali: elenca gli assi di variazione (luce, telecamera, luogo, stagione) e conta gli esempi in ogni incrocio.
4. **Itera** con l'*active learning*: addestri, scegli gli esempi più utili, li etichetti, ripeti.
5. **Ripulisci**: gli esempi su cui il modello è sicuro e in disaccordo con l'etichetta sono i primi da ricontrollare.

## Costruiscilo

Due esperimenti: trovare etichette sbagliate senza guardare tutto, e scegliere cosa etichettare.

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

Eseguilo: `python learn.py run 13`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
89 wrong labels among 1797. Checking 178 suspects finds 89; checking 178 at random finds about 8
 20 labels: random 59.9%  uncertain 59.9%
 80 labels: random 86.4%  uncertain 88.5%
160 labels: random 91.5%  uncertain 94.8%
two annotators, rare defect: raw agreement 92%, kappa 0.70
```

## In produzione

Tieni il dataset sotto versione (DVC, LakeFS o tabelle con istantanee) e accompagnalo con una scheda: origine, consenso, licenza, limiti noti. Volti e targhe sono dati personali: sfocali o raccogli una base legale prima di iniziare. I dati sintetici aiutano per casi rari o pericolosi, ma il test set deve contenere **solo** immagini reali.

## Dove si rompe

- **Pre-annotazione accettata senza guardare.** Le persone tendono a confermare la proposta del modello e ne ereditano gli errori.
- **Mille fotogrammi dello stesso video.** Valgono quanto dieci immagini diverse.
- **Test set scelto con l'active learning.** Contiene solo casi difficili e non rappresenta il traffico.

## Esercizio: A caccia di quasi doppioni

Due fotogrammi a un secondo di distanza, uno in training e uno nel test, sono una fuga di dati che nessuna metrica rivela. Calcola un hash percettivo, raggruppa le immagini simili anche attraverso catene, e dividi per gruppo.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 13
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scrivi le linee guida per un compito ambiguo, per esempio "stanza in disordine", e fai annotare 50 immagini a due persone. **È fatto quando** il kappa supera 0,7 dopo al massimo tre revisioni.

## Controlla di aver capito

**1. Due annotatori concordano poco. Cosa fai per primo?**

- **A.** Tieni il più veloce
- **B.** Riscrivi le linee guida discutendo i casi in disaccordo
- **C.** Addestri comunque

<details>
<summary>Risposta</summary>

**B.** Il disaccordo di solito segnala una definizione ambigua, non pigrizia.

</details>

**2. Puoi etichettare altre 500 immagini. Quali scegli?**

- **A.** Le prime 500
- **B.** 500 a caso soltanto
- **C.** Quelle incerte e diverse tra loro, più una quota casuale

<details>
<summary>Risposta</summary>

**C.** Le incerte insegnano di più; la quota casuale mantiene onesta la misura.

</details>

## Per approfondire

- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [CVAT: open source annotation tool](https://docs.cvat.ai/)
- [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068)

---

[← 12. Transfer learning con pochi dati](../../03-recognising/12-transfer-learning/README.it.md) &nbsp;·&nbsp; [14. Object detection: cosa e dove →](../14-object-detection/README.it.md)
