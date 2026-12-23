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

Geometria, reti convoluzionali, detection, segmentazione, modelli multimodali. E la parte che di solito manca: dataset fatti bene, dispositivi limitati, video che non si ferma mai.

- **Prima costruisci, poi usi lo strumento.** Ogni tecnica nasce come Python breve e leggibile. Poi vedi come si fa in produzione.
- **Ogni esercizio ha i test.** Scrivi le funzioni, i test ti dicono se reggono. Tutti e 27 hanno una soluzione.
- **Niente GPU, niente API key.** Lezioni ed esercizi girano tutti su un portatile.
- **Errori compresi.** Ogni lezione dice dove la tecnica si rompe nella realtà.

<img src="assets/result.it.svg" alt="Risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 22, addestrata sulla CPU di un portatile. Due classi di punti 2D, lo stesso principio dei generatori di immagini.</sub>

## Inizia

Per provare senza installare nulla, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb). Sul tuo computer, con Python 3.11 o successivo:

```bash
git clone https://github.com/ggbifulco/computer-vision-engineer-from-scratch.git
cd computer-vision-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Come funziona una lezione

```text
stages/01-seeing-like-a-machine/01-numpy-vectors/
├── README.it.md      perché serve, come funziona, dove si rompe, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione come notebook
├── exercise.py       tocca a te: firme e istruzioni
├── test_exercise.py  ti dice se funziona
└── solution.py       per dopo
```

| Comando | Cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice cosa fare adesso |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Verifica il tuo esercizio 5 e lo spunta quando passa |
| `pytest --solution` | Verifica tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="Le sei tappe del corso" width="100%">

Circa 33 ore di lezioni e 100 di progetti. Cosa devi già sapere: Python di base.

### 1. Vedere come una macchina

Immagini, filtri e geometria: quanto si può fare senza addestrare nulla.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 1 | [Pensare in vettori con NumPy](stages/01-seeing-like-a-machine/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: la grammatica in cui è scritto tutto il resto. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/01-numpy-vectors/lesson.ipynb) |
| 2 | [Cos'è un'immagine per una macchina](stages/01-seeing-like-a-machine/02-image-fundamentals/README.it.md) | Pixel, canali, spazi colore e ridimensionamento: gli errori che nessuno vede. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/02-image-fundamentals/lesson.ipynb) |
| 3 | [Filtri, bordi e visione classica](stages/01-seeing-like-a-machine/03-image-filtering/README.it.md) | Risolvere un problema senza reti neurali, quando si può. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/03-image-filtering/lesson.ipynb) |
| 4 | [Geometria della fotocamera](stages/01-seeing-like-a-machine/04-camera-geometry/README.it.md) | Dal mondo al pixel e ritorno: proiezione, calibrazione, omografie. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-seeing-like-a-machine/04-camera-geometry/lesson.ipynb) |

**Progetto: [Scanner di documenti](stages/01-seeing-like-a-machine/README.it.md).** Dalla foto storta di un foglio a una pagina dritta e leggibile, con sola visione classica.

### 2. Reti neurali da zero

Il motore dell'apprendimento, prima di applicarlo alle immagini.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 5 | [Gradienti e autodiff da zero](stages/02-neural-networks-from-scratch/05-gradients-autodiff/README.it.md) | Un motore di derivazione automatica in 50 righe: lo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/05-gradients-autodiff/lesson.ipynb) |
| 6 | [Una rete neurale completa in NumPy](stages/02-neural-networks-from-scratch/06-neural-network/README.it.md) | Forward, backprop e addestramento su dati non lineari, senza framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/06-neural-network/lesson.ipynb) |
| 7 | [Il training loop in PyTorch, riga per riga](stages/02-neural-networks-from-scratch/07-pytorch-training-loop/README.it.md) | Dataset, loop, validazione e checkpoint: lo scheletro che riuserai in ogni progetto. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-pytorch-training-loop/lesson.ipynb) |
| 8 | [Quando la rete non impara](stages/02-neural-networks-from-scratch/08-training-debugging/README.it.md) | Un protocollo di diagnosi: dal singolo batch alle curve, un sospetto alla volta. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-training-debugging/lesson.ipynb) |

**Progetto: [Kit di addestramento personale](stages/02-neural-networks-from-scratch/README.it.md).** Uno scheletro PyTorch con pre-volo, ripresa da checkpoint e registrazione delle prove. Lo userai in ogni tappa successiva.

### 3. Riconoscere

Reti convoluzionali e buoni risultati con pochi esempi.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 9 | [Convoluzioni e campo recettivo](stages/03-recognising/09-convolutions/README.it.md) | Condividere i pesi nello spazio, e calcolare quanto vede ogni neurone. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/09-convolutions/lesson.ipynb) |
| 10 | [ResNet: come andare in profondità](stages/03-recognising/10-resnet/README.it.md) | Blocchi residui, batch norm e lo scheletro di una CNN moderna. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/10-resnet/lesson.ipynb) |
| 11 | [Data augmentation che riflette la realtà](stages/03-recognising/11-image-augmentation/README.it.md) | Trasformazioni geometriche e fotometriche, con etichette che le seguono. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/11-image-augmentation/lesson.ipynb) |
| 12 | [Transfer learning con pochi dati](stages/03-recognising/12-transfer-learning/README.it.md) | Riusare feature già imparate: congelare, scongelare, scegliere i learning rate. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-recognising/12-transfer-learning/lesson.ipynb) |

**Progetto: [Classificatore del tuo mondo](stages/03-recognising/README.it.md).** Foto scattate da te, almeno cinque categorie difficili da distinguere, e un test in condizioni mai viste.

### 4. Localizzare e seguire

Riquadri, maschere e identità nel tempo, con dati annotati bene.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 13 | [Costruire un dataset di immagini](stages/04-locating-and-following/13-vision-data/README.it.md) | Linee guida, accordo tra annotatori, active learning e copertura. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/13-vision-data/lesson.ipynb) |
| 14 | [Object detection: cosa e dove](stages/04-locating-and-following/14-object-detection/README.it.md) | IoU, assegnazione dei bersagli, NMS e un rilevatore che impara davvero. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/14-object-detection/lesson.ipynb) |
| 15 | [mAP senza misteri](stages/04-locating-and-following/15-detection-metrics/README.it.md) | Come si valuta un rilevatore e perché due mAP uguali possono valere diversamente. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/15-detection-metrics/lesson.ipynb) |
| 16 | [Segmentazione con U-Net](stages/04-locating-and-following/16-segmentation/README.it.md) | Un'etichetta per ogni pixel: encoder, decoder, skip connection e Dice. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/16-segmentation/lesson.ipynb) |
| 17 | [Tracking: la stessa auto, fotogramma dopo fotogramma](stages/04-locating-and-following/17-tracking/README.it.md) | Predire, abbinare, aggiornare: un tracker multi-oggetto da zero. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-locating-and-following/17-tracking/lesson.ipynb) |

**Progetto: [Contatore su video reale](stages/04-locating-and-following/README.it.md).** Rileva, segue e conta oggetti che attraversano una linea, in un luogo assente dai dati di addestramento.

### 5. La visione moderna

Transformer, spazi condivisi con il testo, modelli generativi e multimodali.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 18 | [L'attenzione, un tensore alla volta](stages/05-modern-vision/18-attention/README.it.md) | Query, key, value, maschera causale e più teste: il cuore di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/18-attention/lesson.ipynb) |
| 19 | [Vision Transformer](stages/05-modern-vision/19-vision-transformer/README.it.md) | Un'immagine come sequenza di tasselli: cosa si guadagna e cosa si paga. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/19-vision-transformer/lesson.ipynb) |
| 20 | [CLIP e la visione a vocabolario aperto](stages/05-modern-vision/20-clip-open-vocabulary/README.it.md) | Immagini e testo nello stesso spazio: classificare senza esempi. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/20-clip-open-vocabulary/lesson.ipynb) |
| 21 | [Imparare dalle immagini senza etichette](stages/05-modern-vision/21-self-supervised-vision/README.it.md) | Contrasto, distillazione e ricostruzione: SimCLR, DINO, MAE. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/21-self-supervised-vision/lesson.ipynb) |
| 22 | [Diffusione: generare togliendo rumore](stages/05-modern-vision/22-diffusion/README.it.md) | Un modello generativo completo in due dimensioni, poi il salto alle immagini. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/22-diffusion/lesson.ipynb) |
| 23 | [Modelli visione-linguaggio in pratica](stages/05-modern-vision/23-vision-language-models/README.it.md) | Come un LLM impara a vedere, quando usarlo e quando no. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-modern-vision/23-vision-language-models/lesson.ipynb) |

**Progetto: [Dal modello grande a quello piccolo](stages/05-modern-vision/README.it.md).** Usa modelli aperti per pre-annotare un problema nuovo, correggi a mano e addestra un modello veloce.

### 6. Sul campo

Modelli leggeri, dispositivi veri, flussi video continui.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 24 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-in-the-field/24-quantization/README.it.md) | Scale, zero point e calibrazione per modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/24-quantization/lesson.ipynb) |
| 25 | [Dalla GPU al dispositivo: ONNX ed edge](stages/06-in-the-field/25-onnx-edge/README.it.md) | Esportare, verificare l'equivalenza e misurare la latenza che conta. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) |
| 26 | [Pipeline video in tempo reale](stages/06-in-the-field/26-video-pipelines/README.it.md) | Code, fotogrammi persi e regole temporali: dal flusso all'evento. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/26-video-pipelines/lesson.ipynb) |
| 27 | [Drift: accorgersi che il mondo è cambiato](stages/06-in-the-field/27-drift-monitoring/README.it.md) | Sorvegliare ingressi, uscite e prestazioni prima che se ne accorgano gli utenti. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/27-drift-monitoring/lesson.ipynb) |

**Progetto: [Progetto finale: un occhio sempre acceso](stages/06-in-the-field/README.it.md).** Un sistema di visione su un dispositivo economico che lavora da solo per una settimana e avvisa solo quando serve.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dal primo tensore agli agenti in produzione
- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Modelli che reggono fuori dal notebook

Alcune lezioni sono comuni a più percorsi: se ne hai già fatta una, saltala.

## Contribuire

Hai trovato un errore o una frase poco chiara? [Apri una segnalazione](https://github.com/ggbifulco/computer-vision-engineer-from-scratch/issues/new/choose) o leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, una stella aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'approccio "prima costruisci" è ispirato ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Lezioni, codice ed esercizi qui sono stati scritti da capo.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
