[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 7: Computer vision in produzione

*Livello: Professionista.* Modelli leggeri, dispositivi edge, C++, video in tempo reale e modelli che rispondono come servizio.

[English](README.md) · Italiano

## Lezioni

- **42. [Quantizzazione: modelli più piccoli](42-quantization/README.it.md)** (95 min): Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia.
- **43. [Dal portatile al dispositivo: ONNX, TensorRT e int8](43-onnx-edge/README.it.md)** (150 min): Il modello funziona sul tuo computer, ma deve girare in una telecamera. Lo esporti, scopri perché un resize diverso rovina tutto, lo riduci a un quarto e trovi che cosa lo rallenta davvero.
- **44. [C++ per la computer vision: quello che serve davvero](44-cpp-for-vision/README.it.md)** (200 min): Robot, telecamere e droni parlano C++. Lo impari partendo da ciò che sai già: scrivi piccole funzioni, le chiami da Python, misuri la velocità e incontri uno per uno gli errori che fanno perdere le giornate.
- **45. [Video dal vivo: dalle telecamere agli avvisi](45-video-pipelines/README.it.md)** (150 min): Un sistema video vero deve reggere mesi di telecamere che si spengono e reti che cadono, e mandare un solo avviso utile. Costruisci i pezzi che una demo non ha: code, tempi, zone, regole, riconnessione.
- **46. [Model serving: mettere un modello a disposizione di un'app](46-model-serving/README.it.md)** (145 min): Un modello salvato in un file non serve a nessuno. Costruisci un servizio che riceve richieste, rifiuta quelle sbagliate, prova una versione nuova senza rischi e torna indietro in pochi secondi.

## Progetto: Lo stesso modello in due posti

Porta un tuo modello su un server, dietro un'API, e su un dispositivo o un portatile senza GPU, collegato a una telecamera. Poi confronta.

Circa 16 ore. **Hai finito quando:**

- [ ] Le due versioni danno la stessa risposta su almeno 98 foto su 100
- [ ] Hai misurato foto al secondo, p95 e memoria in entrambi i posti
- [ ] Una foto storta, enorme o rovinata riceve un messaggio chiaro, non un errore 500
