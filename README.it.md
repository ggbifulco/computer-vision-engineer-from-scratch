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

Geometria, reti convoluzionali, object detection, segmentazione, posa, 3D, video, modelli multimodali. E anche quello che nei corsi di solito manca: come si costruisce un buon dataset, come si lavora su dispositivi con poche risorse e come si tiene in funzione un sistema con le pratiche MLOps.

- **Prima scrivi il codice, poi usi il framework.** Ogni tecnica parte da poche righe di Python leggibile. Solo dopo vedi come si fa in produzione.
- **Ogni esercizio ha i suoi test.** Tu scrivi le funzioni, i test ti dicono se sono corrette. Per tutti e 58 gli esercizi c'è anche la soluzione.
- **Non servono né GPU né API key.** Tutte le lezioni e tutti gli esercizi girano su un normale portatile.
- **Si parla anche di quello che va storto.** Ogni lezione spiega gli errori più comuni nei progetti reali.

<img src="assets/result.it.svg" alt="Il risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 39, ottenuto sulla CPU di un portatile. I dati sono due classi di punti 2D, ma il principio è lo stesso dei generatori di immagini.</sub>

## Per iniziare

Se vuoi provare senza installare niente, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb). Per lavorare sul tuo computer ti serve Python 3.11 o una versione successiva:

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
stages/01-the-basics-of-images/01-numpy-vectors/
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

<img src="assets/roadmap.it.svg" alt="I 9 moduli del corso" width="100%">

Il corso richiede circa 144 ore per le lezioni e 158 per i progetti. Prerequisiti: Python di base.

| Livello | Moduli | Parti da qui se |
|---|---|---|
| **Fondamenta** | 1-3 | parti da zero |
| **Professionista** | 4-8 | conosci le basi e vuoi costruire sistemi veri |
| **Senior** | 9 | lavori già nel settore e ti prepari a un ruolo senior |

Qualcosa lo sai già? Prova l'esercizio di una lezione con `python learn.py check N`: se lo superi, vai avanti.

### 1. Le basi delle immagini

*Livello: Fondamenta.* Immagini, filtri e geometria: quanto si può fare senza addestrare nessun modello. Poi Git e i test, che ti serviranno in ogni progetto.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 1 | [Vettori, matrici e NumPy](stages/01-the-basics-of-images/01-numpy-vectors/README.it.md) | Come si trasformano le cose in numeri, come si misura quanto si somigliano e come si fanno milioni di calcoli in pochi millesimi di secondo. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/01-numpy-vectors/lesson.ipynb) |
| 2 | [Algebra lineare: che cosa fa una matrice](stages/01-the-basics-of-images/02-linear-algebra/README.it.md) | Una matrice trasforma i vettori: li allunga, li ruota, li schiaccia. Capire come lo fa ti serve per leggere qualsiasi modello, e anche per comprimere una foto. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/02-linear-algebra/lesson.ipynb) |
| 3 | [Come una macchina vede un'immagine](stages/01-the-basics-of-images/03-image-fundamentals/README.it.md) | Una foto è una tabella di numeri, e basta leggerla in modo un po' diverso perché un modello non la riconosca più. Pixel, colori, resize e coordinate, con gli errori che non danno nessun avviso. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/03-image-fundamentals/lesson.ipynb) |
| 4 | [Filtri, bordi e computer vision classica](stages/01-the-basics-of-images/04-image-filtering/README.it.md) | Contare le pastiglie su un nastro e trovare quella rotta, senza addestrare niente. Blur, soglie, morfologia, componenti connesse e bordi: strumenti che si usano ancora ogni giorno, anche accanto alle reti neurali. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/04-image-filtering/lesson.ipynb) |
| 5 | [La geometria della fotocamera: dai pixel ai metri](stages/01-the-basics-of-images/05-camera-geometry/README.it.md) | Una telecamera sopra una strada vede un'auto spostarsi di 51 pixel. A quanti chilometri all'ora andava? Impari come il mondo finisce in un'immagine, e come tornare indietro con quattro punti misurati. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/05-camera-geometry/lesson.ipynb) |
| 6 | [Git, ambienti e test: lavorare senza paura di rompere tutto](stages/01-the-basics-of-images/06-git-testing/README.it.md) | Gli attrezzi che ogni progetto dà per scontati. Scopri come Git riconosce i file, risolvi un conflitto, scrivi i primi test e trovi in 6 controlli il commit che ha rotto tutto, su 60. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/01-the-basics-of-images/06-git-testing/lesson.ipynb) |

**Progetto: [Uno scanner di documenti](stages/01-the-basics-of-images/README.it.md).** Dalla foto storta di un foglio a una pagina dritta e leggibile, usando solo la computer vision classica.

### 2. Reti neurali da zero

*Livello: Fondamenta.* Come impara una rete, prima di applicarla alle immagini. Con tutta la matematica che serve, spiegata da zero.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 7 | [Funzioni, esponenziali e logaritmi](stages/02-neural-networks-from-scratch/07-functions-exp-log/README.it.md) | Che cos'è una funzione, perché le cose che raddoppiano ci ingannano, a che cosa servono i logaritmi e come fa un modello a trasformare punteggi in probabilità. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/07-functions-exp-log/lesson.ipynb) |
| 8 | [Derivate, gradienti e chain rule](stages/02-neural-networks-from-scratch/08-derivatives-chain-rule/README.it.md) | Come si misura l'effetto di una piccola modifica, e come lo si segue attraverso tante funzioni in fila. È la matematica che permette a un modello di imparare. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/08-derivatives-chain-rule/lesson.ipynb) |
| 9 | [Probabilità: ragionare con l'incertezza](stages/02-neural-networks-from-scratch/09-probability-for-ml/README.it.md) | Distribuzioni, valore atteso, probabilità condizionata e teorema di Bayes, fino a scrivere un filtro antispam e a capire come un LLM sceglie la parola successiva. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/09-probability-for-ml/lesson.ipynb) |
| 10 | [Statistica: capire se un risultato è vero o è un caso](stages/02-neural-networks-from-scratch/10-statistics-for-ml/README.it.md) | Media e mediana, variabilità, correlazione, intervalli di confidenza. E la domanda che ti farai sempre: il nuovo modello è davvero migliore, o ha avuto fortuna? | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/10-statistics-for-ml/lesson.ipynb) |
| 11 | [Entropia e cross-entropy: misurare la sorpresa](stages/02-neural-networks-from-scratch/11-entropy-cross-entropy/README.it.md) | Quanto ci sorprende un evento, quanto è incerta una situazione e quanto costa fare previsioni sbagliate. Da qui nasce la loss usata per addestrare quasi tutti i modelli. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/11-entropy-cross-entropy/lesson.ipynb) |
| 12 | [Backpropagation e autograd da zero](stages/02-neural-networks-from-scratch/12-gradients-autodiff/README.it.md) | Costruisci in cento righe il motore che calcola i gradienti da solo, lo stesso che sta dentro PyTorch, e lo usi per addestrare la tua prima piccola rete. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/12-gradients-autodiff/lesson.ipynb) |
| 13 | [Ottimizzazione: dal gradient descent ad Adam](stages/02-neural-networks-from-scratch/13-optimization/README.it.md) | Sai calcolare il gradiente. Ora impari a usarlo bene: quanto deve essere lungo il passo, perché si usano pochi esempi alla volta e che cosa fa Adam, il metodo più usato per addestrare i modelli. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/13-optimization/lesson.ipynb) |
| 14 | [La tua prima rete neurale completa](stages/02-neural-networks-from-scratch/14-neural-network/README.it.md) | Metti insieme tutto il modulo: matrici, softmax, cross-entropy, backpropagation e mini-batch. Con il solo NumPy costruisci una rete che separa tre spirali intrecciate. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/14-neural-network/lesson.ipynb) |
| 15 | [Il training loop in PyTorch](stages/02-neural-networks-from-scratch/15-pytorch-training-loop/README.it.md) | Cinque righe che si ripetono migliaia di volte: è così che impara quasi ogni rete neurale. Le scrivi una per una, aggiungi validation e checkpoint, e impari a riprendere un training interrotto. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/15-pytorch-training-loop/lesson.ipynb) |
| 16 | [La rete non impara: come trovare il problema](stages/02-neural-networks-from-scratch/16-training-debugging/README.it.md) | Le reti neurali si rompono in silenzio: nessun errore, solo un modello mediocre. Impari sei controlli da fare sempre nello stesso ordine, e li metti alla prova su cinque reti difettose. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/02-neural-networks-from-scratch/16-training-debugging/lesson.ipynb) |

**Progetto: [Il tuo template per il training](stages/02-neural-networks-from-scratch/README.it.md).** Un template PyTorch con controlli prima del training, ripresa da checkpoint e log degli esperimenti. Lo userai in tutti i moduli successivi.

### 3. Classificare immagini

*Livello: Fondamenta.* Reti convoluzionali, buoni risultati con pochi esempi e un esame che non inganna.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 17 | [Reti convoluzionali: riconoscere una cosa ovunque si trovi](stages/03-classifying-images/17-convolutions/README.it.md) | Una rete normale impara una cifra in un angolo e non la riconosce più se si sposta di due pixel. Costruisci da zero la convoluzione, che risolve il problema con meno numeri da imparare. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/17-convolutions/lesson.ipynb) |
| 18 | [ResNet: come addestrare reti molto profonde](stages/03-classifying-images/18-resnet/README.it.md) | Aggiungi layer a una rete e invece di migliorare peggiora, perfino sulle foto che ha studiato. Scopri perché, e la riga di codice che ha risolto il problema: x + f(x). | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/18-resnet/lesson.ipynb) |
| 19 | [Data augmentation: insegnare che cosa non conta](stages/03-classifying-images/19-image-augmentation/README.it.md) | Hai foto scattate a mezzogiorno e in produzione arrivano di sera, storte e tagliate. Modifica le foto che hai per preparare il modello, senza cambiare per sbaglio la risposta giusta. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/19-image-augmentation/lesson.ipynb) |
| 20 | [Transfer learning: partire da una rete che sa già guardare](stages/03-classifying-images/20-transfer-learning/README.it.md) | Hai dieci foto per ogni pezzo da riconoscere e una rete da zero sbaglia una volta su quattro. Riusi una rete addestrata su altre immagini e arrivi al 98%, senza raccogliere niente. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/20-transfer-learning/lesson.ipynb) |
| 21 | [Dividere i dati ed evitare il leakage](stages/03-classifying-images/21-data-splits-leakage/README.it.md) | Un modello può prendere 100% nei tuoi test e fallire il primo giorno di lavoro. Impari a dividere i dati in modo onesto e a scovare le informazioni che non dovevano esserci. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/21-data-splits-leakage/lesson.ipynb) |
| 22 | [Precision, recall e le altre metriche](stages/03-classifying-images/22-classification-metrics/README.it.md) | Un modello con il 98% di accuracy può essere inutile. Impari a leggere i quattro esiti possibili, a scegliere la metrica giusta per il problema e a scoprire i gruppi che la media nasconde. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/03-classifying-images/22-classification-metrics/lesson.ipynb) |

**Progetto: [Un classificatore con le tue foto](stages/03-classifying-images/README.it.md).** Scatti tu le foto, scegli almeno cinque categorie difficili da distinguere e testi il modello in condizioni mai viste.

### 4. Detection, segmentazione e tracking

*Livello: Professionista.* Trovare gli oggetti, ritagliarne i contorni e seguirli nel tempo, partendo da dati annotati bene. E scoprire i difetti che nessuno ha annotato.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 23 | [I dati per la computer vision: raccogliere, etichettare, controllare](stages/04-detection-segmentation-and-tracking/23-vision-data/README.it.md) | Due persone guardano lo stesso graffio e danno risposte diverse. Impari a scrivere regole chiare, trovare le etichette sbagliate, scegliere quali foto etichettare e preparare un test di cui fidarti. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/23-vision-data/lesson.ipynb) |
| 24 | [Object detection: trovare gli oggetti e dire dove sono](stages/04-detection-segmentation-and-tracking/24-object-detection/README.it.md) | Sapere che nella foto c'è un'auto non basta: quante sono, e dove? Costruisci da zero un detector che divide la foto in celle, propone dei box e toglie i doppioni. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/24-object-detection/lesson.ipynb) |
| 25 | [Misurare un detector: AP, mAP e quello che nascondono](stages/04-detection-segmentation-and-tracking/25-detection-metrics/README.it.md) | Un detector può sbagliare in cinque modi diversi. Calcoli l'AP con carta e penna, scopri perché lo stesso modello può valere 0,93 o 0,34 e impari a scegliere con i numeri che servono al cliente. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/25-detection-metrics/lesson.ipynb) |
| 26 | [Segmentazione: una risposta per ogni pixel](stages/04-detection-segmentation-and-tracking/26-segmentation/README.it.md) | Un box intorno a una crepa non dice quanto è lunga. Costruisci una U-Net che la segue pixel per pixel, la misuri con il Dice e trasformi la maschera in lunghezze, aree e conteggi. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/26-segmentation/lesson.ipynb) |
| 27 | [Tracking: seguire gli oggetti in un video](stages/04-detection-segmentation-and-tracking/27-tracking/README.it.md) | Un detector vede ogni frame come se fosse il primo. Costruisci un tracker che prevede dove sarà ogni persona, la riconosce dopo un'occlusione e conta davvero chi passa. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/27-tracking/lesson.ipynb) |
| 28 | [Trovare difetti con poche foto difettose](stages/04-detection-segmentation-and-tracking/28-visual-anomaly/README.it.md) | In fabbrica hai migliaia di pezzi buoni e quasi nessun difetto da mostrare alla rete. Costruisci un controllo qualità che impara solo dai pezzi buoni e indica dove guardare. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/04-detection-segmentation-and-tracking/28-visual-anomaly/lesson.ipynb) |

**Progetto: [Contare oggetti in un video reale](stages/04-detection-segmentation-and-tracking/README.it.md).** Il sistema rileva, segue e conta gli oggetti che attraversano una linea, in un posto che non compare nei dati di training.

### 5. Azioni, 3D e robot

*Livello: Professionista.* Andare oltre il box: come si muove una persona, quanto è lontano un oggetto. Poi più telecamere e più sensori insieme, fino a una macchina che sa dove si trova.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 29 | [Stimare la posa: dalle articolazioni agli angoli](stages/05-actions-3d-and-robots/29-pose-estimation/README.it.md) | Un box dice dov'è una persona, non che cosa sta facendo. Costruisci una rete che trova sette articolazioni, misuri l'angolo del ginocchio, conti gli squat e ricavi come è girata una scatola. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/29-pose-estimation/lesson.ipynb) |
| 30 | [Capire i video: riconoscere le azioni nel tempo](stages/05-actions-3d-and-robots/30-video-understanding/README.it.md) | Da una sola foto non sai se una persona si sta sedendo o alzando. Costruisci reti che guardano 16 frame insieme, scopri quando l'ordine conta e trovi le azioni dentro un video lungo. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/30-video-understanding/lesson.ipynb) |
| 31 | [Profondità e nuvole di punti: vedere in tre dimensioni](stages/05-actions-3d-and-robots/31-depth-3d/README.it.md) | Una foto non dice quanto è lontano un oggetto. Ricavi la distanza da due foto, trasformi i pixel in punti nello spazio e misuri in litri le scatole di un magazzino. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/31-depth-3d/lesson.ipynb) |
| 32 | [Tante telecamere, una sola scena](stages/05-actions-3d-and-robots/32-multi-camera/README.it.md) | Quattro telecamere guardano la stessa sala e contano 29 persone. Sono 8. Impari a mettere in batch gli stream, ad allineare gli orologi, a riportare tutto su un'unica mappa e a riconoscere chi passa da una sala all'altra. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/32-multi-camera/lesson.ipynb) |
| 33 | [Sensor fusion: telecamera, LiDAR, radar e IMU insieme](stages/05-actions-3d-and-robots/33-sensor-fusion/README.it.md) | La telecamera sa in che direzione è un pedone, il radar sa a che distanza. Impari a combinarli in base a quanto sono affidabili, a calibrarli, a scartare le misure false e a usare quelle che arrivano in ritardo. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/33-sensor-fusion/lesson.ipynb) |
| 34 | [Visual odometry e SLAM: sapere dove sei senza GPS](stages/05-actions-3d-and-robots/34-visual-odometry-slam/README.it.md) | Due foto bastano per capire come ti sei mosso. Impari a ricavare il movimento dalle immagini, a scartare le coppie sbagliate, a costruire una mappa e a correggerla quando riconosci un posto già visto. | 200&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/05-actions-3d-and-robots/34-visual-odometry-slam/lesson.ipynb) |

**Progetto: [Un allenatore che conta e corregge](stages/05-actions-3d-and-robots/README.it.md).** Dalla webcam riconosci due esercizi, conti le ripetizioni e segnali l'errore più comune di ognuno, mentre la persona si allena.

### 6. Transformer e modelli multimodali

*Livello: Professionista.* Vision Transformer, CLIP, self-supervised learning, diffusione, vision-language model e lettura dei documenti.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 35 | [Attention: come le parole si influenzano a vicenda](stages/06-transformers-and-multimodal-models/35-attention/README.it.md) | Il meccanismo al centro di tutti gli LLM, costruito un passo alla volta: query, key, value, maschera causale, multi-head, posizione e KV cache. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-attention/lesson.ipynb) |
| 36 | [Vision Transformer: leggere una foto come una frase](stages/06-transformers-and-multimodal-models/36-vision-transformer/README.it.md) | Tagli una foto in quadratini, li metti in fila e li dai al transformer del testo. Lo costruisci, scopri che senza posizioni non sa dove sono i pezzi e capisci quando una CNN resta la scelta migliore. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/36-vision-transformer/lesson.ipynb) |
| 37 | [CLIP: riconoscere quello che sai descrivere](stages/06-transformers-and-multimodal-models/37-clip-open-vocabulary/README.it.md) | Un classificatore conosce solo le classi del training. Costruisci un modello che confronta foto e frasi, riconosce una combinazione mai vista e sa anche dire "nessuna di queste". | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/37-clip-open-vocabulary/lesson.ipynb) |
| 38 | [Imparare dalle foto senza etichette](stages/06-transformers-and-multimodal-models/38-self-supervised-vision/README.it.md) | Le foto abbondano, le etichette no. Addestri una rete senza dirle mai che cosa sta guardando, e con 5 etichette per classe arrivi al 94%. Poi vedi le idee dietro DINO e MAE. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/38-self-supervised-vision/lesson.ipynb) |
| 39 | [Modelli di diffusione: creare immagini dal rumore](stages/06-transformers-and-multimodal-models/39-diffusion/README.it.md) | I generatori di immagini partono da puro rumore e lo puliscono un passo alla volta. Costruisci il meccanismo completo su dati piccoli, compresa la guidance, e vedi quando i dati sintetici aiutano davvero. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/39-diffusion/lesson.ipynb) |
| 40 | [Vision-language model: fare domande a una foto](stages/06-transformers-and-multimodal-models/40-vision-language-models/README.it.md) | Costruisci un piccolo modello che guarda una foto e risponde a una domanda. Poi lo cogli sul fatto mentre risponde senza guardare, e impari quando usare un VLM e quando no. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/40-vision-language-models/lesson.ipynb) |
| 41 | [OCR: leggere testi e documenti](stages/06-transformers-and-multimodal-models/41-ocr-documents/README.it.md) | Un'azienda ricopia a mano mille fatture al mese. Costruisci una rete che legge importi e date, rimetti in ordine le parole della pagina e usi l'aritmetica per scoprire gli errori. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/41-ocr-documents/lesson.ipynb) |

**Progetto: [Da un modello grande a uno piccolo](stages/06-transformers-and-multimodal-models/README.it.md).** Usa dei modelli open per pre-annotare i dati di un problema nuovo, correggili a mano e addestra un modello veloce.

### 7. Computer vision in produzione

*Livello: Professionista.* Modelli leggeri, dispositivi edge, C++, video in tempo reale e modelli che rispondono come servizio.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 42 | [Quantizzazione: modelli più piccoli](stages/07-computer-vision-in-production/42-quantization/README.it.md) | Un modello che occupa 16 GB può stare in 4, quasi senza perdere qualità. Vedi come si arrotondano milioni di pesi, perché un solo numero può rovinare tutto e come si rimedia. | 95&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/42-quantization/lesson.ipynb) |
| 43 | [Dal portatile al dispositivo: ONNX, TensorRT e int8](stages/07-computer-vision-in-production/43-onnx-edge/README.it.md) | Il modello funziona sul tuo computer, ma deve girare in una telecamera. Lo esporti, scopri perché un resize diverso rovina tutto, lo riduci a un quarto e trovi che cosa lo rallenta davvero. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/43-onnx-edge/lesson.ipynb) |
| 44 | [C++ per la computer vision: quello che serve davvero](stages/07-computer-vision-in-production/44-cpp-for-vision/README.it.md) | Robot, telecamere e droni parlano C++. Lo impari partendo da ciò che sai già: scrivi piccole funzioni, le chiami da Python, misuri la velocità e incontri uno per uno gli errori che fanno perdere le giornate. | 200&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/44-cpp-for-vision/lesson.ipynb) |
| 45 | [Video dal vivo: dalle telecamere agli avvisi](stages/07-computer-vision-in-production/45-video-pipelines/README.it.md) | Un sistema video vero deve reggere mesi di telecamere che si spengono e reti che cadono, e mandare un solo avviso utile. Costruisci i pezzi che una demo non ha: code, tempi, zone, regole, riconnessione. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/45-video-pipelines/lesson.ipynb) |
| 46 | [Model serving: mettere un modello a disposizione di un'app](stages/07-computer-vision-in-production/46-model-serving/README.it.md) | Un modello salvato in un file non serve a nessuno. Costruisci un servizio che riceve richieste, rifiuta quelle sbagliate, prova una versione nuova senza rischi e torna indietro in pochi secondi. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/46-model-serving/lesson.ipynb) |

**Progetto: [Lo stesso modello in due posti](stages/07-computer-vision-in-production/README.it.md).** Porta un tuo modello su un server, dietro un'API, e su un dispositivo o un portatile senza GPU, collegato a una telecamera. Poi confronta.

### 8. MLOps: far durare il sistema

*Livello: Professionista.* Dati e modelli con una versione, controlli automatici, cloud, monitoraggio e la possibilità di tornare indietro.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 47 | [Pipeline di training: dal notebook a un processo affidabile](stages/08-mlops-making-the-system-last/47-ml-pipelines/README.it.md) | Un modello va riaddestrato ogni mese, da qualcuno che non sei tu. Trasformi il notebook in sette passi che controllano i dati, si fermano se qualcosa non torna e pubblicano solo modelli migliori. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/47-ml-pipelines/lesson.ipynb) |
| 48 | [Esperimenti: tenerne traccia e confrontarli bene](stages/08-mlops-making-the-system-last/48-experiment-tracking/README.it.md) | Dopo trenta prove nessuno ricorda quale fosse la migliore, né perché. Costruisci un registro, impari a cercare le impostazioni con metodo e a distinguere un miglioramento vero da un colpo di fortuna. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/48-experiment-tracking/lesson.ipynb) |
| 49 | [Docker e CI/CD: pubblicare senza rompere niente](stages/08-mlops-making-the-system-last/49-docker-cicd/README.it.md) | Un'app AI cambia ogni settimana: codice, prompt, modello. Impari a impacchettarla perché funzioni ovunque e a costruire una pipeline che ferma da sola le versioni peggiorate. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/49-docker-cicd/lesson.ipynb) |
| 50 | [CI/CD per il machine learning: rilasciare senza paura](stages/08-mlops-making-the-system-last/50-ci-cd-ml/README.it.md) | Un modello può avere una metrica migliore e comportarsi peggio. Costruisci i controlli automatici che lo scoprono prima dei clienti: test sul codice, sul comportamento, sui gruppi e sulla versione esatta. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/50-ci-cd-ml/lesson.ipynb) |
| 51 | [Le basi del cloud: permessi, reti, segreti e costi](stages/08-mlops-making-the-system-last/51-cloud-basics/README.it.md) | Prima di mettere online qualcosa devi sapere chi può toccarlo, chi può raggiungerlo e quanto costa quando non lo usa nessuno. Costruisci in miniatura il controllo dei permessi, un firewall, i link a tempo e una bolletta con i prezzi veri. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/51-cloud-basics/lesson.ipynb) |
| 52 | [Drift: accorgersi che il mondo è cambiato](stages/08-mlops-making-the-system-last/52-drift-monitoring/README.it.md) | Un modello non si rompe: invecchia. I clienti cambiano, i prezzi salgono, i truffatori imparano. Costruisci un sistema che se ne accorge in tempo, senza svegliarti ogni notte per niente. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/52-drift-monitoring/lesson.ipynb) |
| 53 | [MLOps: tenere in vita un modello per anni](stages/08-mlops-making-the-system-last/53-mlops/README.it.md) | Mettere online un modello è l'inizio. Costruisci in piccolo il ciclo completo: versioni di dati e modelli, regole per riaddestrare, promozione, rollback e il percorso all'indietro da una risposta ai dati. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/53-mlops/lesson.ipynb) |

**Progetto: [Una telecamera intelligente sempre attiva](stages/08-mlops-making-the-system-last/README.it.md).** Un sistema di computer vision su un dispositivo economico, che funziona da solo per una settimana e ti avvisa solo quando serve.

### 9. Verso un ruolo senior

*Livello: Senior.* Preparazione a ruoli senior: leggere un paper con occhio critico, trovare che cosa rallenta, mantenere una promessa di servizio, progettare un sistema dalla lente all'azione e far accettare una decisione.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 54 | [Leggere un paper e rifarne l'esperimento](stages/09-towards-a-senior-role/54-reading-papers/README.it.md) | Ogni settimana esce un metodo che batte tutti. Impari a capire in cinque minuti se ti serve, a rifarne l'esperimento con dieci semi, a smontarlo pezzo per pezzo e a scoprire quanto resta con un confronto leale. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/54-reading-papers/lesson.ipynb) |
| 55 | [Profiling: dove finiscono tempo e memoria, su CPU e GPU](stages/09-towards-a-senior-role/55-profiling-performance/README.it.md) | Prima di ottimizzare si misura. Costruisci un profiler, scopri perché la stessa somma può essere dieci volte più lenta, che cosa frena davvero una GPU e come si misura senza farsi ingannare. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/55-profiling-performance/lesson.ipynb) |
| 56 | [Affidabilità: promesse misurabili, carico e incidenti](stages/09-towards-a-senior-role/56-reliability-slo/README.it.md) | Un servizio che funziona non basta: deve continuare a funzionare. Fissi un obiettivo, costruisci allarmi che suonano solo quando serve, trovi il punto in cui il sistema crolla e impari da un guasto. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/56-reliability-slo/lesson.ipynb) |
| 57 | [Progettare un sistema di computer vision, dalla lente al colloquio](stages/09-towards-a-senior-role/57-vision-system-design/README.it.md) | Il modello è un quarto del lavoro. Progetti il controllo qualità di una linea che fa dieci vasetti al secondo: ottica, tempi, soglia in euro, prove, banda, luce che invecchia. Poi due casi da colloquio. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/57-vision-system-design/lesson.ipynb) |
| 58 | [Guidare un progetto tecnico: decidere, scrivere, far crescere](stages/09-towards-a-senior-role/58-technical-leadership/README.it.md) | La parte del lavoro senior che non è codice. Stimi con onestà, scegli tra costruire e comprare con i numeri, scrivi un design doc, fai code review utili e trovi i punti in cui la squadra dipende da una persona sola. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/09-towards-a-senior-role/58-technical-leadership/lesson.ipynb) |

**Progetto: [Progetto finale: una linea da salvare](stages/09-towards-a-senior-role/project/README.it.md).** Erediti il controllo qualità di una fabbrica, 25 vasetti al secondo. In laboratorio funzionava, sulla linea butta i vasetti buoni e colpisce quelli sbagliati. Ci sono nove guasti: trovali con le misure, riparali in tempo reale e difendi le tue scelte.

## Gli altri percorsi

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: Dal primo vettore a un prodotto AI online
- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Modelli che funzionano anche fuori dal notebook

Alcune lezioni fanno parte di più percorsi: se ne hai già completata una, puoi saltarla.

## Come contribuire

Hai trovato un errore o una frase poco chiara? [Apri una issue](https://github.com/ggbifulco/computer-vision-engineer-from-scratch/issues/new/choose) oppure leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, lascia una stella alla repo: aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'idea di scrivere tutto da zero prima di usare i framework è ispirata ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Le lezioni, il codice e gli esercizi di questo corso sono originali.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
