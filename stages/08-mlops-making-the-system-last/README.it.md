[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 8: MLOps: far durare il sistema

*Livello: Professionista.* Dati e modelli con una versione, controlli automatici, cloud, monitoraggio e la possibilità di tornare indietro.

[English](README.md) · Italiano

## Lezioni

- **47. [Pipeline di training: dal notebook a un processo affidabile](47-ml-pipelines/README.it.md)** (140 min): Un modello va riaddestrato ogni mese, da qualcuno che non sei tu. Trasformi il notebook in sette passi che controllano i dati, si fermano se qualcosa non torna e pubblicano solo modelli migliori.
- **48. [Esperimenti: tenerne traccia e confrontarli bene](48-experiment-tracking/README.it.md)** (135 min): Dopo trenta prove nessuno ricorda quale fosse la migliore, né perché. Costruisci un registro, impari a cercare le impostazioni con metodo e a distinguere un miglioramento vero da un colpo di fortuna.
- **49. [Docker e CI/CD: pubblicare senza rompere niente](49-docker-cicd/README.it.md)** (130 min): Un'app AI cambia ogni settimana: codice, prompt, modello. Impari a impacchettarla perché funzioni ovunque e a costruire una pipeline che ferma da sola le versioni peggiorate.
- **50. [CI/CD per il machine learning: rilasciare senza paura](50-ci-cd-ml/README.it.md)** (135 min): Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta.
- **51. [Le basi del cloud: permessi, reti, segreti e costi](51-cloud-basics/README.it.md)** (130 min): Prima di mettere online qualcosa devi sapere chi può toccarlo, chi può raggiungerlo e quanto costa quando non lo usa nessuno. Costruisci in miniatura il controllo dei permessi, un firewall, i link a tempo e una bolletta con i prezzi veri.
- **52. [Drift: accorgersi che il mondo è cambiato](52-drift-monitoring/README.it.md)** (140 min): Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente.
- **53. [MLOps: tenere in vita un modello per anni](53-mlops/README.it.md)** (150 min): Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati.

## Progetto: Una telecamera intelligente sempre attiva

Un sistema di computer vision su un dispositivo economico, che funziona da solo per una settimana e ti avvisa solo quando serve.

Circa 30 ore. **Hai finito quando:**

- [ ] Funziona per sette giorni e gestisce riavvii e disconnessioni
- [ ] Hai misurato e dichiarato quanti falsi allarmi genera al giorno
- [ ] Il modello si rifà con un solo comando e torna alla versione di prima in cinque minuti
- [ ] Non conserva volti o targhe senza una base legale
