[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# Dalla GPU ai dispositivi edge con ONNX

Esportare il modello, verificare che dia gli stessi risultati e misurare la latenza che conta.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge)

## A cosa serve

Gran parte della computer vision non gira in cloud: sta in una telecamera, su un drone, in un telefono senza rete. Lì PyTorch non c'è, la memoria è poca e i millisecondi sono contati. Portarci un modello è un lavoro a parte, con problemi tutti suoi.

## Come funziona

**ONNX** è un formato comune che descrive il modello come un grafo di operazioni, indipendente dal framework. Da lì si passa al runtime adatto all'hardware: ONNX Runtime per le CPU, TensorRT per NVIDIA, OpenVINO per Intel, Core ML per Apple, LiteRT per Android e microcontrollori.

Le fasi sono queste: **esporti** → **confronti** gli output → **ottimizzi** (fusione delle operazioni, half precision, int8) → **confronti di nuovo** sulla metrica del task → **misuri** sul dispositivo vero.

Quando misuri fai attenzione a tre cose: esegui un warm-up prima di cronometrare, guarda i percentili e non la media, includi **tutto** il percorso dal sensore al risultato.

## Scriviamo il codice

Esportiamo il modello con batch variabile, verifichiamo che i risultati coincidano, lo quantizziamo in int8 con la calibrazione e misuriamo i percentili.

```python
import os, time
import numpy as np, torch, onnxruntime as ort
from torch import nn
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
torch.manual_seed(0)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
        self.body = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 128))
        self.head = nn.Linear(128, 10)
    def forward(self, images): return self.head(self.body(images).mean((2, 3)))

model = Net().eval(); x = torch.randn(2, 3, 128, 128)
torch.onnx.export(model, (x,), "model.onnx", input_names=["images"], output_names=["logits"],
                  dynamic_shapes={"images": {0: torch.export.Dim("batch")}}, dynamo=True, external_data=False, verbose=False)

def session(path):
    o = ort.SessionOptions(); o.intra_op_num_threads = 2; o.log_severity_level = 3
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
run = lambda s, a: s.run(None, {"images": a})[0]

fp32 = session("model.onnx")
for batch in (1, 5):                                              # try a batch size NOT used at export
    a = torch.randn(batch, 3, 128, 128)
    with torch.inference_mode(): gap = np.abs(model(a).numpy() - run(fp32, a.numpy())).max()
    print(f"batch {batch}: largest difference from PyTorch {gap:.1e}")
    assert gap < 1e-4

class Calibration(CalibrationDataReader):                         # use REAL images in a real project
    def __init__(self, n=50): self.it = iter([{"images": np.random.randn(1, 3, 128, 128).astype(np.float32)} for _ in range(n)])
    def get_next(self): return next(self.it, None)
quantize_static("model.onnx", "int8.onnx", Calibration(), weight_type=QuantType.QInt8, per_channel=True)
int8 = session("int8.onnx")

def latency(s, n=200):
    a = np.random.randn(1, 3, 128, 128).astype(np.float32)
    for _ in range(20): run(s, a)                                 # warm-up: the first runs are not representative
    t = []
    for _ in range(n): t0 = time.perf_counter(); run(s, a); t.append((time.perf_counter() - t0) * 1000)
    return np.percentile(t, [50, 95])

test = np.random.randn(200, 3, 128, 128).astype(np.float32)
agree = (run(fp32, test).argmax(1) == run(int8, test).argmax(1)).mean()
for name, s in {"model.onnx": fp32, "int8.onnx": int8}.items():
    p50, p95 = latency(s); print(f"{name:11s} {os.path.getsize(name) / 1024:5.0f} KB   p50 {p50:.2f} ms   p95 {p95:.2f} ms")
print(f"same top class on {agree:.0%} of random inputs")
```

Qui la rete non è addestrata e gli input sono rumore, quindi l'accordo sulla classe è solo indicativo. Con un modello vero confronta la metrica del task su immagini reali.

Per eseguirlo: `python learn.py run 25`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
batch 1: largest difference from PyTorch 3.7e-09
batch 5: largest difference from PyTorch 7.5e-09
model.onnx    962 KB   p50 0.60 ms   p95 1.37 ms
int8.onnx     259 KB   p50 0.34 ms   p95 0.51 ms
same top class on 100% of random inputs
```

## In produzione

Scegli l'hardware **prima** dell'architettura: su certi chip alcune operazioni non sono accelerate e tornano sulla CPU, e il vantaggio svanisce. Prova sul dispositivo per almeno mezz'ora, perché quando si scalda rallenta. Prevedi aggiornamenti da remoto firmati, con possibilità di rollback, e un modo per raccogliere, con il consenso, le immagini difficili.

## Errori tipici

- **`if` nel codice del modello.** Se una condizione dipende dai dati, l'export può congelarla sul valore visto in quel momento.
- **Preprocessing riscritto in C++** con un resize diverso. È la causa più frequente di "sul dispositivo va peggio".
- **Misurare sul portatile.** Sul chip di destinazione la classifica tra due modelli può ribaltarsi.

## Esercizio: Un export con le verifiche incluse

Il fatto che l'export vada a buon fine non garantisce che il modello funzioni. Scrivi la funzione da lanciare prima di ogni release: esporta, ricarica e confronta i risultati anche con dimensioni del batch mai viste durante l'export. Poi trova la fase più lenta di tutta la pipeline.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 25
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Porta un detector su un dispositivo reale: Raspberry Pi, telefono o browser. **Hai finito quando** hai una tabella con i tempi di ogni fase, dal frame al risultato, e hai dimezzato la più lenta.

## Mettiti alla prova

**1. Dopo l'export, che cosa verifichi per prima cosa?**

- **A.** La dimensione del file
- **B.** Che gli output coincidano con quelli dell'originale su immagini reali
- **C.** Il nome dei layer

<details>
<summary>Risposta</summary>

**B.** Un export può andare a buon fine e calcolare qualcosa di leggermente diverso.

</details>

**2. Il modello gira in 8 ms, ma l'app va a 12 fps. Dove guardi?**

- **A.** Decodifica, preprocessing, NMS e copie di memoria
- **B.** Aggiungi una GPU
- **C.** Rifai il training

<details>
<summary>Risposta</summary>

**A.** A 12 fps ogni frame richiede 83 ms: il modello è solo un decimo.

</details>

## Per approfondire

- [PyTorch: torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [Netron: model viewer](https://netron.app/)

---

[← 24. Quantizzazione: gli stessi pesi in meno bit](../24-quantization/README.it.md) &nbsp;·&nbsp; [26. Pipeline video in tempo reale →](../26-video-pipelines/README.it.md)
