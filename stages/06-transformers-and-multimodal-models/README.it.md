[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 6: Transformer e modelli multimodali

*Livello: Professionista.* Vision Transformer, CLIP, self-supervised learning, diffusione, vision-language model e lettura dei documenti.

[English](README.md) · Italiano

## Lezioni

- **35. [Attention: come le parole si influenzano a vicenda](35-attention/README.it.md)** (170 min): Il meccanismo al centro di tutti gli LLM, costruito un passo alla volta: query, key, value, maschera causale, multi-head, posizione e KV cache.
- **36. [Vision Transformer: leggere una foto come una frase](36-vision-transformer/README.it.md)** (140 min): Tagli una foto in quadratini, li metti in fila e li dai al transformer del testo. Lo costruisci, scopri che senza posizioni non sa dove sono i pezzi e capisci quando una CNN resta la scelta migliore.
- **37. [CLIP: riconoscere quello che sai descrivere](37-clip-open-vocabulary/README.it.md)** (140 min): Un classificatore conosce solo le classi del training. Costruisci un modello che confronta foto e frasi, riconosce una combinazione mai vista e sa anche dire "nessuna di queste".
- **38. [Imparare dalle foto senza etichette](38-self-supervised-vision/README.it.md)** (150 min): Le foto abbondano, le etichette no. Addestri una rete senza dirle mai che cosa sta guardando, e con 5 etichette per classe arrivi al 94%. Poi vedi le idee dietro DINO e MAE.
- **39. [Modelli di diffusione: creare immagini dal rumore](39-diffusion/README.it.md)** (160 min): I generatori di immagini partono da puro rumore e lo puliscono un passo alla volta. Costruisci il meccanismo completo su dati piccoli, compresa la guidance, e vedi quando i dati sintetici aiutano davvero.
- **40. [Vision-language model: fare domande a una foto](40-vision-language-models/README.it.md)** (150 min): Costruisci un piccolo modello che guarda una foto e risponde a una domanda. Poi lo cogli sul fatto mentre risponde senza guardare, e impari quando usare un VLM e quando no.
- **41. [OCR: leggere testi e documenti](41-ocr-documents/README.it.md)** (150 min): Un'azienda ricopia a mano mille fatture al mese. Costruisci una rete che legge importi e date, rimetti in ordine le parole della pagina e usi l'aritmetica per scoprire gli errori.

## Progetto: Da un modello grande a uno piccolo

Usa dei modelli open per pre-annotare i dati di un problema nuovo, correggili a mano e addestra un modello veloce.

Circa 18 ore. **Hai finito quando:**

- [ ] Hai misurato su un campione quante ore di annotazione hai risparmiato
- [ ] Il modello piccolo è almeno 20 volte più veloce
- [ ] Hai confrontato la qualità su un test set annotato solo da persone
