[Computer Vision Engineer from scratch](../../../README.it.md) / [Sul campo](../README.it.md)

# Dalla GPU al dispositivo: ONNX ed edge

Esportare, verificare l'equivalenza e misurare la latenza che conta.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-in-the-field/25-onnx-edge/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/onnx-edge)

## Perché ti serve

Molta visione non vive nel cloud: sta in una telecamera, su un drone, in un telefono senza rete. Lì non c'è PyTorch, la memoria è poca e i millisecondi sono contati. Portarci un modello è un lavoro a sé, con i suoi modi di fallire.

## Come funziona

**ONNX** è un formato comune: descrive il modello come grafo di operazioni, indipendente dal framework. Da lì si passa al motore adatto all'hardware: ONNX Runtime per le CPU, TensorRT per NVIDIA, OpenVINO per Intel, Core ML per Apple, LiteRT per Android e microcontrollori.

Le tappe: **esporta** → **confronta** le uscite → **ottimizza** (fusione di operazioni, mezza precisione, int8) → **confronta di nuovo** sulla metrica del compito → **misura** sul dispositivo vero.

Nella misura contano tre dettagli: scaldare il modello prima di cronometrare, guardare i percentili e non la media, includere **tutto** il percorso dal sensore al risultato.

## Costruiscilo

Esportazione con batch variabile, prova di equivalenza, quantizzazione int8 con calibrazione e misura dei percentili.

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

Qui la rete non è addestrata e gli ingressi sono rumore, quindi l'accordo sulla classe è solo indicativo. Su un modello vero confronta la metrica del compito su immagini reali.

Eseguilo: `python learn.py run 25`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
batch 1: largest difference from PyTorch 3.7e-09
batch 5: largest difference from PyTorch 7.5e-09
model.onnx    962 KB   p50 0.60 ms   p95 1.37 ms
int8.onnx     259 KB   p50 0.34 ms   p95 0.51 ms
same top class on 100% of random inputs
```

## In produzione

Decidi l'hardware **prima** di scegliere l'architettura: alcune operazioni non sono accelerate su certi chip e tornano sulla CPU, vanificando tutto. Prova sul dispositivo per almeno mezz'ora: quando si scalda rallenta. Prevedi aggiornamenti remoti firmati, con ritorno alla versione precedente, e un modo per raccogliere (con consenso) le immagini difficili.

## Dove si rompe

- **Rami Python nel modello.** Un `if` che dipende dai dati può essere congelato sul valore visto durante l'esportazione.
- **Preprocessing riscritto in C++** con un ridimensionamento diverso. È la causa più comune di "sul dispositivo va peggio".
- **Misurare sul portatile.** La classifica tra due modelli può invertirsi sul chip di destinazione.

## Esercizio: Esportare con una rete di sicurezza

Un'esportazione riuscita non è un'esportazione che funziona. Scrivi la funzione da eseguire prima di ogni rilascio: esporta, ricarica, confronta su dimensioni di batch mai viste durante l'esportazione. Poi trova la fase più lenta dell'intera pipeline.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 25
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Porta un rilevatore su un dispositivo reale: Raspberry Pi, telefono o browser. **È fatto quando** hai una tabella dei tempi per ogni fase, dal fotogramma al risultato, e hai dimezzato la fase più lenta.

## Controlla di aver capito

**1. Dopo l'esportazione, cosa verifichi per primo?**

- **A.** La dimensione del file
- **B.** Che le uscite coincidano con l'originale su immagini reali
- **C.** Il nome dei layer

<details>
<summary>Risposta</summary>

**B.** Un'esportazione può riuscire e calcolare qualcosa di leggermente diverso.

</details>

**2. Il modello gira in 8 ms ma l'app fa 12 fotogrammi al secondo. Dove guardi?**

- **A.** Decodifica, preprocessing, NMS e copie di memoria
- **B.** Aggiungi una GPU
- **C.** Riaddestri

<details>
<summary>Risposta</summary>

**A.** A 12 fps ogni fotogramma costa 83 ms: il modello è solo un decimo.

</details>

## Per approfondire

- [PyTorch: torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [Netron: model viewer](https://netron.app/)

---

[← 24. Quantizzazione: gli stessi pesi in meno bit](../24-quantization/README.it.md) &nbsp;·&nbsp; [26. Pipeline video in tempo reale →](../26-video-pipelines/README.it.md)
