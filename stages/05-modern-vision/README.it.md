[Computer Vision Engineer from scratch](../../README.it.md)

# Modulo 5: Transformer e modelli multimodali

Vision Transformer, CLIP, self-supervised learning, diffusione e vision-language model.

[English](README.md) · Italiano

## Lezioni

- **18. [L'attention, un tensore alla volta](18-attention/README.it.md)** (100 min): Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer.
- **19. [Vision Transformer](19-vision-transformer/README.it.md)** (75 min): Un'immagine trattata come una sequenza di patch: vantaggi e costi.
- **20. [CLIP e i modelli open-vocabulary](20-clip-open-vocabulary/README.it.md)** (70 min): Immagini e testo nello stesso spazio: come classificare senza esempi.
- **21. [Self-supervised learning per le immagini](21-self-supervised-vision/README.it.md)** (70 min): Imparare senza etichette con contrasto, distillazione e ricostruzione: SimCLR, DINO, MAE.
- **22. [Modelli di diffusione: generare togliendo rumore](22-diffusion/README.it.md)** (85 min): Un modello generativo completo in due dimensioni, poi il passaggio alle immagini.
- **23. [Vision-language model nella pratica](23-vision-language-models/README.it.md)** (60 min): Come un LLM impara a vedere, quando conviene usarlo e quando no.

## Progetto: Da un modello grande a uno piccolo

Usa dei modelli open per pre-annotare i dati di un problema nuovo, correggili a mano e addestra un modello veloce.

Circa 18 ore. **Hai finito quando:**

- [ ] Hai misurato su un campione quante ore di annotazione hai risparmiato
- [ ] Il modello piccolo è almeno 20 volte più veloce
- [ ] Hai confrontato la qualità su un test set annotato solo da persone
