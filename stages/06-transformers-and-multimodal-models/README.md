[Computer Vision Engineer from scratch](../../README.md)

# Stage 6: Transformers and multimodal models

*Level: Professional.* Vision Transformer, CLIP, self-supervised learning, diffusion, vision-language models and document reading.

English · [Italiano](README.it.md)

## Lessons

- **35. [Attention: how words influence each other](35-attention/README.md)** (170 min): The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache.
- **36. [Vision Transformer: reading a photo like a sentence](36-vision-transformer/README.md)** (140 min): You cut a photo into small squares, line them up and give them to the transformer used for text. You build it, discover that without positions it does not know where the pieces are and understand when a CNN is still the better choice.
- **37. [CLIP: recognising what you can describe](37-clip-open-vocabulary/README.md)** (140 min): A classifier knows only the classes of its training. You build a model that compares photos and sentences, recognises a combination it never saw and can also say "none of these".
- **38. [Learning from photos without labels](38-self-supervised-vision/README.md)** (150 min): Photos are plentiful, labels are not. You train a network without ever telling it what it is looking at, and with 5 labels per class you reach 94%. Then you see the ideas behind DINO and MAE.
- **39. [Diffusion models: creating images from noise](39-diffusion/README.md)** (160 min): Image generators start from pure noise and clean it one step at a time. You build the complete mechanism on small data, guidance included, and see when synthetic data really helps.
- **40. [Vision-language models: asking questions about a photo](40-vision-language-models/README.md)** (150 min): You build a small model that looks at a photo and answers a question. Then you catch it answering without looking, and learn when to use a VLM and when not to.
- **41. [OCR: reading text and documents](41-ocr-documents/README.md)** (150 min): A company types in a thousand invoices a month by hand. You build a network that reads amounts and dates, put the words of the page back in order and use arithmetic to discover mistakes.

## Project: From a large model to a small one

Use open models to pre-annotate the data of a new problem, correct them by hand and train a fast model.

About 18 hours. **Done when:**

- [ ] You measured on a sample how many hours of annotation you saved
- [ ] The small model is at least 20 times faster
- [ ] You compared quality on a test set annotated only by people
