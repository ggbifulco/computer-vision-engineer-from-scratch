[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 6: Computer vision in produzione

Modelli leggeri, dispositivi edge e video in tempo reale.

[English](README.md) · Italiano

## Lezioni

- **24. [Quantizzazione: gli stessi pesi in meno bit](24-quantization/README.it.md)** (70 min): Scale, zero point e calibrazione per avere modelli più piccoli e veloci.
- **25. [Dalla GPU ai dispositivi edge con ONNX](25-onnx-edge/README.it.md)** (65 min): Esportare il modello, verificare che dia gli stessi risultati e misurare la latenza che conta.
- **26. [Pipeline video in tempo reale](26-video-pipelines/README.it.md)** (70 min): Code, frame persi e regole temporali: come si passa da uno stream a un evento.
- **27. [Drift: quando i dati cambiano](27-drift-monitoring/README.it.md)** (60 min): Tenere sotto controllo input, output e prestazioni prima che se ne accorgano gli utenti.

## Progetto: Progetto finale: una telecamera intelligente sempre attiva

Un sistema di computer vision su un dispositivo economico, che funziona da solo per una settimana e ti avvisa solo quando serve.

Circa 30 ore. **Hai finito quando:**

- [ ] Funziona per sette giorni e gestisce riavvii e disconnessioni
- [ ] Hai misurato e dichiarato quanti falsi allarmi genera al giorno
- [ ] Non conserva volti o targhe senza una base legale
