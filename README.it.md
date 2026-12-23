<p align="center">
  <a href="https://futureintelligence.space/academy/paths/computer-vision-engineer"><img src="assets/banner.svg" alt="Computer Vision Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/computer-vision-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/computer-vision-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-f0b440?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licenza"><img src="https://img.shields.io/badge/licenza-MIT%20%2B%20CC%20BY%204.0-f0b440?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Italiano</b> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/computer-vision-engineer">Leggilo sul sito</a> &nbsp;|&nbsp; <a href="#programma">Programma</a>
</p>

Geometria, reti convoluzionali, object detection, segmentazione, modelli multimodali. E anche quello che nei corsi di solito manca: come si costruisce un buon dataset, come si lavora su dispositivi con poche risorse e come si gestisce un video in tempo reale.

- **Prima scrivi il codice, poi usi il framework.** Ogni tecnica parte da poche righe di Python leggibile. Solo dopo vedi come si fa in produzione.
- **Ogni esercizio ha i suoi test.** Tu scrivi le funzioni, i test ti dicono se sono corrette. Per tutti e 27 gli esercizi c'è anche la soluzione.
- **Non servono né GPU né API key.** Tutte le lezioni e tutti gli esercizi girano su un normale portatile.
- **Si parla anche di quello che va storto.** Ogni lezione spiega gli errori più comuni nei progetti reali.

<img src="assets/result.it.svg" alt="Il risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 22, ottenuto sulla CPU di un portatile. I dati sono due classi di punti 2D, ma il principio è lo stesso dei generatori di immagini.</sub>

## Per iniziare

Se vuoi provare senza installare niente, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb). Per lavorare sul tuo computer ti serve Python 3.11 o una versione successiva:

```bash
git clone https://github.com/ggbifulco/computer-vision-engineer-from-scratch.git
cd computer-vision-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Com'è fatta una lezione

```text
stages/01-seeing-like-a-machine/01-numpy-vectors/
├── README.it.md      a cosa serve, come funziona, errori tipici, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione in formato notebook
├── exercise.py       l'esercizio da completare
├── test_exercise.py  i test per verificare il tuo codice
└── solution.py       la soluzione, da guardare alla fine
```

| Comando | Che cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice qual è il prossimo passo |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Lancia i test sul tuo esercizio 5 e, se passano, lo segna come completato |
| `pytest --solution` | Lancia i test su tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="I sei moduli del corso" width="100%">

Il corso richiede circa 33 ore per le lezioni e 100 per i progetti. Prerequisiti: Python di base.

### 1. Le basi delle immagini

Immagini, filtri e geometria: quanto si può fare senza addestrare nessun modello.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 1 | [NumPy: ragionare per vettori](stages/01-seeing-like-a-machine/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: le basi per leggere e scrivere qualsiasi codice di machine learning. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) |
| 2 | [Come una macchina vede un'immagine](stages/01-seeing-like-a-machine/02-image-fundamentals/README.it.md) | Pixel, canali, spazi colore e resize: gli errori di cui nessuno si accorge. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) |
| 3 | [Filtri, bordi e computer vision classica](stages/01-seeing-like-a-machine/03-image-filtering/README.it.md) | Come risolvere un problema senza reti neurali, quando si può. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) |
| 4 | [La geometria della fotocamera](stages/01-seeing-like-a-machine/04-camera-geometry/README.it.md) | Dal mondo ai pixel e ritorno: proiezione, calibrazione, omografia. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) |

**Progetto: [Uno scanner di documenti](stages/01-seeing-like-a-machine/README.it.md).** Dalla foto storta di un foglio a una pagina dritta e leggibile, usando solo la computer vision classica.

### 2. Reti neurali da zero

Come impara una rete, prima di applicarla alle immagini.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 5 | [Gradienti e autodiff da zero](stages/02-neural-networks-from-scratch/05-gradients-autodiff/README.it.md) | Un motore di differenziazione automatica in 50 righe, basato sullo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) |
| 6 | [Una rete neurale completa in NumPy](stages/02-neural-networks-from-scratch/06-neural-network/README.it.md) | Forward, backpropagation e training su dati non lineari, senza usare framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) |
| 7 | [Il training loop in PyTorch, riga per riga](stages/02-neural-networks-from-scratch/07-pytorch-training-loop/README.it.md) | Dataset, loop, validation e checkpoint: la struttura che riuserai in ogni progetto. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) |
| 8 | [Cosa fare quando la rete non impara](stages/02-neural-networks-from-scratch/08-training-debugging/README.it.md) | Un metodo di debug: dal singolo batch alle curve, un controllo alla volta. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) |

**Progetto: [Il tuo template per il training](stages/02-neural-networks-from-scratch/README.it.md).** Un template PyTorch con controlli prima del training, ripresa da checkpoint e log degli esperimenti. Lo userai in tutti i moduli successivi.

### 3. Classificare immagini

Reti convoluzionali e come ottenere buoni risultati con pochi esempi.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 9 | [Convoluzioni e receptive field](stages/03-recognising/09-convolutions/README.it.md) | Usare gli stessi pesi su tutta l'immagine e calcolare quanto vede ogni neurone. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) |
| 10 | [ResNet: come addestrare reti profonde](stages/03-recognising/10-resnet/README.it.md) | Blocchi residui, batch norm e la struttura di una CNN moderna. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) |
| 11 | [Data augmentation realistica](stages/03-recognising/11-image-augmentation/README.it.md) | Trasformazioni geometriche e fotometriche, con le etichette che si aggiornano insieme all'immagine. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) |
| 12 | [Transfer learning con pochi dati](stages/03-recognising/12-transfer-learning/README.it.md) | Riutilizzare feature già imparate: cosa congelare, cosa sbloccare e con quali learning rate. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) |

**Progetto: [Un classificatore con le tue foto](stages/03-recognising/README.it.md).** Scatti tu le foto, scegli almeno cinque categorie difficili da distinguere e testi il modello in condizioni mai viste.

### 4. Detection, segmentazione e tracking

Trovare gli oggetti, ritagliarne i contorni e seguirli nel tempo, partendo da dati annotati bene.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 13 | [Costruire un dataset di immagini](stages/04-locating-and-following/13-vision-data/README.it.md) | Linee guida, accordo tra annotatori, active learning e copertura dei casi reali. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) |
| 14 | [Object detection: cosa c'è e dove si trova](stages/04-locating-and-following/14-object-detection/README.it.md) | IoU, target assignment, NMS e un detector che impara davvero. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) |
| 15 | [Capire la mAP](stages/04-locating-and-following/15-detection-metrics/README.it.md) | Come si valuta un detector, e perché due mAP uguali possono avere un valore diverso. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) |
| 16 | [Segmentazione con U-Net](stages/04-locating-and-following/16-segmentation/README.it.md) | Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) |
| 17 | [Tracking: seguire gli oggetti nel video](stages/04-locating-and-following/17-tracking/README.it.md) | Predire, abbinare, aggiornare: un multi-object tracker scritto da zero. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/17-tracking/lesson.ipynb) |

**Progetto: [Contare oggetti in un video reale](stages/04-locating-and-following/README.it.md).** Il sistema rileva, segue e conta gli oggetti che attraversano una linea, in un posto che non compare nei dati di training.

### 5. Transformer e modelli multimodali

Vision Transformer, CLIP, self-supervised learning, diffusione e vision-language model.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 18 | [L'attention, un tensore alla volta](stages/05-modern-vision/18-attention/README.it.md) | Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) |
| 19 | [Vision Transformer](stages/05-modern-vision/19-vision-transformer/README.it.md) | Un'immagine trattata come una sequenza di patch: vantaggi e costi. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) |
| 20 | [CLIP e i modelli open-vocabulary](stages/05-modern-vision/20-clip-open-vocabulary/README.it.md) | Immagini e testo nello stesso spazio: come classificare senza esempi. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) |
| 21 | [Self-supervised learning per le immagini](stages/05-modern-vision/21-self-supervised-vision/README.it.md) | Imparare senza etichette con contrasto, distillazione e ricostruzione: SimCLR, DINO, MAE. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/21-self-supervised-vision/lesson.ipynb) |
| 22 | [Modelli di diffusione: generare togliendo rumore](stages/05-modern-vision/22-diffusion/README.it.md) | Un modello generativo completo in due dimensioni, poi il passaggio alle immagini. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/22-diffusion/lesson.ipynb) |
| 23 | [Vision-language model nella pratica](stages/05-modern-vision/23-vision-language-models/README.it.md) | Come un LLM impara a vedere, quando conviene usarlo e quando no. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) |

**Progetto: [Da un modello grande a uno piccolo](stages/05-modern-vision/README.it.md).** Usa dei modelli open per pre-annotare i dati di un problema nuovo, correggili a mano e addestra un modello veloce.

### 6. Computer vision in produzione

Modelli leggeri, dispositivi edge e video in tempo reale.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 24 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-in-the-field/24-quantization/README.it.md) | Scale, zero point e calibrazione per avere modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) |
| 25 | [Dalla GPU ai dispositivi edge con ONNX](stages/06-in-the-field/25-onnx-edge/README.it.md) | Esportare il modello, verificare che dia gli stessi risultati e misurare la latenza che conta. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) |
| 26 | [Pipeline video in tempo reale](stages/06-in-the-field/26-video-pipelines/README.it.md) | Code, frame persi e regole temporali: come si passa da uno stream a un evento. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) |
| 27 | [Drift: quando i dati cambiano](stages/06-in-the-field/27-drift-monitoring/README.it.md) | Tenere sotto controllo input, output e prestazioni prima che se ne accorgano gli utenti. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) |

**Progetto: [Progetto finale: una telecamera intelligente sempre attiva](stages/06-in-the-field/README.it.md).** Un sistema di computer vision su un dispositivo economico, che funziona da solo per una settimana e ti avvisa solo quando serve.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dai primi tensori agli agenti in produzione
- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Modelli che funzionano anche fuori dal notebook

Alcune lezioni fanno parte di più percorsi: se ne hai già completata una, puoi saltarla.

## Come contribuire

Hai trovato un errore o una frase poco chiara? [Apri una issue](https://github.com/ggbifulco/computer-vision-engineer-from-scratch/issues/new/choose) oppure leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, lascia una stella alla repo: aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'idea di scrivere tutto da zero prima di usare i framework è ispirata ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Le lezioni, il codice e gli esercizi di questo corso sono originali.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
