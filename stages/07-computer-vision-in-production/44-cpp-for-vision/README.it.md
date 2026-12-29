[Computer Vision Engineer from scratch](../../../README.it.md) / [Computer vision in produzione](../README.it.md)

# C++ per la computer vision: quello che serve davvero

Robot, telecamere e droni parlano C++. Lo impari partendo da ciò che sai già: scrivi piccole funzioni, le chiami da Python, misuri la velocità e incontri uno per uno gli errori che fanno perdere le giornate.

[English](README.md) · Italiano &nbsp;|&nbsp; 200 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/44-cpp-for-vision/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/cpp-for-vision)

## A cosa serve

Il tuo modello trova i difetti sui pezzi di una linea di produzione. In Python, sul portatile, funziona. Poi arriva la richiesta vera: deve girare su un computer grande come un mazzo di carte, leggere una telecamera industriale, decidere in 10 millisecondi e comandare un braccio meccanico. Il produttore della telecamera fornisce una libreria. In C++.

Succede quasi sempre così. OpenCV, PyTorch, ONNX Runtime, i driver, i robot: sotto l'interfaccia Python c'è C++. Per questo molte offerte da Computer Vision Engineer, soprattutto da un certo livello in su, lo chiedono.

La buona notizia è che non ti serve *tutto* il C++, che è enorme. Ti serve saper:

- leggere il codice degli altri e correggerlo;
- riscrivere quella singola funzione che rallenta tutto;
- non commettere i quattro o cinque errori che in Python non esistono.

In questa lezione scrivi funzioni vere, le compili e le chiami da Python. Così ogni volta puoi confrontare il risultato con NumPy e misurare il tempo.

## Come funziona

### Compilare: tradurre prima, eseguire poi

Python legge il tuo programma mentre lo esegue. Il C++ viene prima tradotto da un **compilatore** in istruzioni per il processore, e solo dopo eseguito. Per questo è veloce, e per questo ogni variabile deve dichiarare il suo **tipo**: `int`, `float`, `uint8_t` (un byte, da 0 a 255: un pixel).

```cpp
long long count_bright(const uint8_t* pixels, long long n, int limit) {
    long long found = 0;                       // a large whole number
    for (long long i = 0; i < n; i++)          // from 0 to n-1
        if (pixels[i] > limit) found++;
    return found;
}
```

L'unica cosa strana è `const uint8_t* pixels`. L'asterisco vuol dire **puntatore**: non i pixel, ma l'*indirizzo* di memoria dove comincia il primo. `const` promette di non modificarli. `pixels[i]` significa "vai all'indirizzo, spostati di i, leggi".

### Leggere il C++ venendo da Python

| Quando vedi | Pensa a |
|---|---|
| `#include <vector>` | `import`: rende disponibile una libreria |
| `std::vector<float> v(100);` | Una lista di 100 numeri, tutti dello stesso tipo |
| `auto x = f();` | "Il tipo mettilo tu", come in Python |
| `for (auto& b : boxes)` | `for b in boxes`, senza copiare gli elementi |
| `struct Box { float x, y; };` | Una `dataclass` |
| `a->size` | `a.size`, quando `a` è un puntatore |
| `[&](int i) { return i * 2; }` | Una `lambda` che vede le variabili intorno |
| `template <typename T>` | Una funzione valida per più tipi, scritta una volta sola |

Le parentesi graffe fanno quello che in Python fa l'indentazione. Il punto e virgola chiude ogni istruzione. Quando il compilatore ti scarica addosso cento righe di errori, **leggi solo la prima**: le altre di solito sono conseguenze.

### Un'immagine è una fila di byte

![Dalla griglia alla memoria](figures/layout.it.svg)

La memoria non ha righe e colonne. Il pixel alla riga $y$ e colonna $x$ di un'immagine larga $w$ sta in posizione

$$i = y \cdot w + x$$

Per scendere di una riga si salta di $w$. Attenzione: molte librerie aggiungono qualche byte vuoto in fondo a ogni riga, quindi il salto vero, chiamato **stride** o *step*, può essere più grande di $w$.

### Chi possiede la memoria?

In Python non te lo chiedi mai: quando un oggetto non serve più, qualcuno lo elimina. In C++ ci sono due posti dove mettere le cose.

- **Stack**: variabili locali. Spariscono da sole alla fine della funzione. Poco spazio.
- **Heap**: memoria chiesta esplicitamente. Le immagini stanno qui. Va restituita.

Il C++ moderno risolve con un'idea sola, che ha un brutto nome, **RAII**: la memoria appartiene a un oggetto, e quando l'oggetto muore la memoria torna indietro. `std::vector` e `std::unique_ptr` funzionano così. Se in un codice nuovo vedi `new` e `delete`, chiedi perché.

### Valore o riferimento

![Per valore o per riferimento](figures/passing.it.svg)

In Python passare un array a una funzione non lo copia. In C++, se scrivi `f(Image img)`, **lo copia tutto**. Il simbolo `&` cambia le cose: `f(const Image& img)` riceve l'originale.

## Scriviamo il codice

### Passo 1: compilare e chiamare da Python

`build` scrive il codice in un file, chiama il compilatore e apre il risultato. Funziona con `g++` (Linux, Colab), `clang++` (Mac) o Visual Studio Build Tools (Windows). Il file che produce non dipende da Python: è una normale libreria.

```python
import ctypes, os, pathlib, shutil, subprocess, sys, tempfile, time
import numpy as np

HEAD = """#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
"""

def build(source):
    """Compiles C++ into a library and opens it. Uses g++ or clang++, or Visual Studio on Windows"""
    box = pathlib.Path(tempfile.mkdtemp()); (box / "code.cpp").write_text(HEAD + source)
    tool = shutil.which("g++") or shutil.which("clang++")
    if tool:
        out = box / "code.so"
        cmd = [tool, *"-O3 -std=c++17 -shared -fPIC -pthread code.cpp -o code.so".split()]
    else:
        root = pathlib.Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        ask = ("-latest -products * -property installationPath "
               "-requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64").split()
        where = subprocess.run([root / "Installer/vswhere.exe", *ask], capture_output=True,
                               text=True, errors="replace").stdout.strip()
        out = box / "code.dll"; bat = box / "go.bat"; cmd = [str(bat)]
        bat.write_text(f'@call "{where}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
                       '@cl /nologo /O2 /EHsc /std:c++17 /LD code.cpp /Fe:code.dll\n')
    done = subprocess.run(cmd, cwd=box, capture_output=True, text=True, errors="replace")
    if done.returncode: raise RuntimeError(done.stdout + done.stderr)
    return ctypes.CDLL(str(out))

def p(array): return array.ctypes.data_as(ctypes.c_void_p)       # the address of the first number

def clock(f, times=5):
    best = 1e9
    for _ in range(times): t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best * 1000

first = build("""
API long long count_bright(const uint8_t* pixels, long long n, int limit) {
    long long found = 0;
    for (long long i = 0; i < n; i++)
        if (pixels[i] > limit) found++;
    return found;
}""")
first.count_bright.restype = ctypes.c_longlong

photo = np.random.default_rng(0).integers(0, 256, (3000, 4000), np.uint8)
cpp = lambda: first.count_bright(p(photo), ctypes.c_longlong(photo.size), 200)
small = photo[:100].ravel().tolist()
loop = clock(lambda: sum(1 for v in small if v > 200)) * photo.size / len(small)
print("same answer:", cpp() == (photo > 200).sum())
print(f"milliseconds: Python loop {loop:.0f}, NumPy {clock(lambda: (photo > 200).sum()):.1f}, "
      f"C++ {clock(cpp):.1f}")
```
```text
same answer: True
milliseconds: Python loop 643, NumPy 14.3, C++ 9.3
```

Il ciclo in Python è decine di volte più lento. NumPy e C++ invece si somigliano, e non è un caso: **NumPy è scritto in C**. Quindi la regola è: se esiste già una funzione di NumPy o OpenCV, usala. Il C++ conviene quando il tuo calcolo non si può esprimere così, o quando ne servono cinque di fila.

I tempi di questa lezione vengono da un portatile e cambiano a ogni esecuzione: guarda i rapporti, non i decimali.

### Passo 2: l'ordine dei cicli

Le due funzioni fanno le stesse somme. Cambia solo quale ciclo sta fuori.

```python
order = build("""
API long long by_rows(const uint8_t* a, int h, int w) {
    long long s = 0;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) s += a[y * w + x];
    return s;
}
API long long by_columns(const uint8_t* a, int h, int w) {
    long long s = 0;
    for (int x = 0; x < w; x++) for (int y = 0; y < h; y++) s += a[y * w + x];
    return s;
}""")
big = np.random.default_rng(0).integers(0, 256, (6000, 8000), np.uint8)
rows, cols = (clock(lambda: f(p(big), *big.shape)) for f in (order.by_rows, order.by_columns))
print(f"by rows {rows:.0f} ms, by columns {cols:.0f} ms: {cols / rows:.0f} times slower")
```
```text
by rows 13 ms, by columns 299 ms: 24 times slower
```

![Per righe e per colonne](figures/walk.it.svg)

Il processore non legge un byte alla volta: prende 64 byte vicini e li tiene nella **cache**, una memoria piccola e velocissima. Per righe, un viaggio serve 64 pixel. Per colonne, ogni pixel è un viaggio nuovo. È l'errore di velocità più comune in chi inizia, e si corregge scambiando due righe. Succede anche in NumPy: un array salvato per colonne e letto per righe paga lo stesso prezzo.

### Passo 3: la copia nascosta

Un'immagine 4K in bianco e nero pesa 8 MB. Una funzione ne legge un solo pixel, prima ricevendo una copia e poi un riferimento.

```python
copies = build("""
struct Image { int h, w; std::vector<uint8_t> data; };

int corner_copy(Image img)             { return img.data[0]; }      // receives a photocopy
int corner_reference(const Image& img) { return img.data[0]; }      // looks at the original

Image* shared = nullptr;
API void prepare(int h, int w) { shared = new Image{h, w, std::vector<uint8_t>(size_t(h) * w, 7)}; }
API void cleanup()             { delete shared; shared = nullptr; }
API int many_copies(int n) {
    int s = 0; for (int i = 0; i < n; i++) s += corner_copy(*shared); return s;
}
API int many_references(int n) {
    int s = 0; for (int i = 0; i < n; i++) s += corner_reference(*shared); return s;
}
""")
copies.prepare(2160, 3840)
slow = clock(lambda: copies.many_copies(50), 3) / 50
fast = clock(lambda: copies.many_references(50), 3)
copies.cleanup()
print(f"one call with a copy: {slow:.2f} ms. Fifty calls with a reference: {fast:.4f} ms")
print(f"five steps at 30 frames a second: {slow * 5 * 30 / 10:.0f}% of a processor, only copying")
```
```text
one call with a copy: 1.65 ms. Fifty calls with a reference: 0.0004 ms
five steps at 30 frames a second: 25% of a processor, only copying
```

La differenza nel codice è **un carattere**. In una pipeline con cinque funzioni, fino a un terzo di un processore se ne va in fotocopie che nessuno ha chiesto.

### Passo 4: la memoria che non torna

Ogni dieci fotogrammi ne arriva uno rovinato, e la funzione esce prima. Contiamo quanti buffer restano in memoria.

```python
life = build("""
int alive = 0;                                         // how many buffers exist right now
struct Buffer {
    std::vector<uint8_t> data;
    Buffer(size_t n) : data(n) { alive++; }
    ~Buffer() { alive--; }                             // runs by itself when the object dies
};

bool by_hand(bool bad_frame) {
    Buffer* b = new Buffer(1000);
    if (bad_frame) return false;                       // forgot to delete: lost forever
    delete b; return true;
}
bool automatic(bool bad_frame) {
    auto b = std::make_unique<Buffer>(1000);
    if (bad_frame) return false;                       // b is destroyed here too
    return true;
}
API int run(int frames, int which) {
    alive = 0;
    for (int i = 0; i < frames; i++) which ? automatic(i % 10 == 0) : by_hand(i % 10 == 0);
    return alive;
}""")
print("buffers never given back, over 1,000 frames:")
print("by hand", life.run(1000, 0), "| automatic", life.run(1000, 1))
```
```text
buffers never given back, over 1,000 frames:
by hand 100 | automatic 0
```

Cento buffer persi. Se fossero immagini 4K sarebbero 800 MB in mezzo minuto. Il programma va benissimo in prova e si blocca dopo due ore dal cliente. Nella versione automatica nessuno deve ricordarsi niente: `~Buffer()`, il **distruttore**, viene chiamato in ogni caso.

### Passo 5: uscire dall'immagine

Chiediamo la colonna 130 di un'immagine larga 100. Ogni riga contiene il proprio numero, così si vede da dove arriva il pixel.

```python
edge = build("""
API int trusting(const uint8_t* a, int h, int w, int y, int x) { return a[size_t(y) * w + x]; }

int checked(const uint8_t* a, int h, int w, int y, int x) {
    if (y < 0 || y >= h || x < 0 || x >= w) throw std::out_of_range("pixel outside the image");
    return a[size_t(y) * w + x];
}
API int careful(const uint8_t* a, int h, int w, int y, int x) {
    try { return checked(a, h, w, y, x); }
    catch (const std::exception&) { return -1; }       // an exception must not cross the border
}""")
ramp = np.repeat(np.arange(100, dtype=np.uint8)[:, None], 100, 1).copy()       # row 40 is worth 40
print("row 40, column 20: ", edge.trusting(p(ramp), 100, 100, 40, 20))
print("row 40, column 130:", edge.trusting(p(ramp), 100, 100, 40, 130), "<- no error, wrong pixel")
print("with a check:      ", edge.careful(p(ramp), 100, 100, 40, 130))
```
```text
row 40, column 20:  40
row 40, column 130: 41 <- no error, wrong pixel
with a check:       -1
```

La risposta è 41: il pixel della riga sotto. Nessun errore, nessun avviso. Più in là avresti trovato la memoria di un altro oggetto, o un crash. In C++ questo si chiama **undefined behavior**: può succedere qualunque cosa, anche che sembri funzionare.

Un controllo per ogni pixel però costa. L'uso comune è controllare **una volta** all'inizio della funzione, e lasciare libero il ciclo interno.

### Passo 6: una funzione che vale la pena

Prima di entrare nella rete, un'immagine va trasformata. I pixel arrivano come byte, con i colori insieme. La rete vuole numeri con la virgola, normalizzati, un colore dopo l'altro.

```python
prep = build("""
// from bytes, rows, colours together, to floats, one colour after another
static void band(const uint8_t* in, float* out, int h, int w, int y0, int y1,
                 const float* mean, const float* scale) {
    for (int c = 0; c < 3; c++)
        for (int y = y0; y < y1; y++) {
            const uint8_t* src = in + size_t(y) * w * 3 + c;
            float* dst = out + (size_t(c) * h + y) * w;
            for (int x = 0; x < w; x++) dst[x] = (src[3 * x] - mean[c]) * scale[c];
        }
}
API void prepare(const uint8_t* in, float* out, int h, int w,
                 const float* mean, const float* scale, int workers) {
    std::vector<std::thread> team;
    for (int i = 0; i < workers; i++)
        team.emplace_back(band, in, out, h, w, h * i / workers, h * (i + 1) / workers, mean, scale);
    for (auto& t : team) t.join();
}""")
frame = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), np.uint8)
mean = np.array([123.7, 116.3, 103.5], np.float32)
scale = 1 / np.array([58.4, 57.1, 57.4], np.float32)
out = np.empty((3, 1080, 1920), np.float32)

def with_numpy(): return ((frame.astype(np.float32) - mean) * scale).transpose(2, 0, 1).copy()
def with_cpp(n=1): prep.prepare(p(frame), p(out), 1080, 1920, p(mean), p(scale), n)

with_cpp(4); print("same numbers:", np.allclose(out, with_numpy(), atol=1e-4))
times = {"NumPy": clock(with_numpy)} | {f"C++ x{n}": clock(lambda: with_cpp(n)) for n in (1, 2, 4)}
print({k: f"{v:.1f} ms" for k, v in times.items()})
```
```text
same numbers: True
{'NumPy': '45.5 ms', 'C++ x1': '3.3 ms', 'C++ x2': '2.4 ms', 'C++ x4': '3.1 ms'}
```

![Riordinare i colori](figures/planes.it.svg)

![Quanto ci vuole](figures/speed.it.svg)

*Tempi misurati una volta su un portatile, arrotondati.*

Qui il guadagno è di oltre dieci volte. NumPy fa quattro passaggi sull'immagine e crea quattro array temporanei. Il C++ fa un passaggio solo e scrive nel posto giusto.

I thread invece aiutano poco. Con due si guadagna qualcosa, con quattro niente. Il lavoro è ormai limitato dalla velocità della memoria, non dal processore, e creare un thread ha un costo. **Prima si toglie il lavoro inutile, poi si parallelizza.**

### Passo 7: quattro thread, un contatore

Un istogramma conta quanti pixel hanno ogni valore. Lo facciamo con quattro thread: prima condividendo i contatori, poi dandone una serie a ciascuno.

```python
race = build("""
API void shared_counter(const uint8_t* a, long long n, long long* hist, int workers) {
    std::vector<std::thread> team;                     // WRONG: everybody writes in the same boxes
    for (int k = 0; k < workers; k++) team.emplace_back([=] {
        volatile long long* h = hist;
        for (long long i = n * k / workers; i < n * (k + 1) / workers; i++) h[a[i]] = h[a[i]] + 1;
    });
    for (auto& t : team) t.join();
}
API void own_counters(const uint8_t* a, long long n, long long* hist, int workers) {
    std::vector<std::vector<long long>> mine(workers, std::vector<long long>(256));
    std::vector<std::thread> team;
    for (int k = 0; k < workers; k++) team.emplace_back([&, k] {
        auto& h = mine[k];
        for (long long i = n * k / workers; i < n * (k + 1) / workers; i++) h[a[i]]++;
    });
    for (auto& t : team) t.join();
    for (auto& h : mine) for (int v = 0; v < 256; v++) hist[v] += h[v];      // one at a time
}""")
dark = (photo // 32).astype(np.uint8); n = ctypes.c_longlong(dark.size)
for f in (race.shared_counter, race.own_counters):
    hist = np.zeros(256, np.int64); f(p(dark), n, p(hist), 4)
    print(f"{f.__name__:15} pixels counted: {hist.sum() / dark.size:.0%}")
```
```text
shared_counter  pixels counted: 32%
own_counters    pixels counted: 100%
```

![Due incrementi persi in uno](figures/race.it.svg)

Più di metà dei pixel è sparita, e il numero cambia a ogni esecuzione. È una **race condition**: in Python non la vedi quasi mai, qui sì. Si evita non condividendo. Quando proprio serve, ci sono `std::atomic` per un numero e `std::mutex` per un gruppo di operazioni, ma ogni attesa costa.

Per eseguirlo: `python learn.py run 44`.

## In produzione

### Un programma completo

Legge una telecamera, prepara l'immagine, chiama la rete. È lo scheletro di moltissimi prodotti.

```cpp
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <iostream>
#include <vector>

int main() {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "defects");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    Ort::Session session(env, "model.onnx", options);

    cv::VideoCapture camera(0);
    if (!camera.isOpened()) { std::cerr << "no camera\n"; return 1; }

    cv::Mat frame, small;                                     // created once, reused at every turn
    std::vector<float> input(3 * 224 * 224);
    const std::array<int64_t, 4> shape{1, 3, 224, 224};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* in_names[] = {"image"};
    const char* out_names[] = {"score"};

    while (camera.read(frame)) {
        cv::resize(frame, small, {224, 224});
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < 224; y++) {
                const uint8_t* row = small.ptr<uint8_t>(y);   // respects the stride
                for (int x = 0; x < 224; x++)
                    input[(c * 224 + y) * 224 + x] = row[3 * x + 2 - c] / 255.0f;   // BGR to RGB
            }
        auto tensor = Ort::Value::CreateTensor<float>(
            memory, input.data(), input.size(), shape.data(), shape.size());
        auto out = session.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
        if (out[0].GetTensorData<float>()[0] > 0.5f) std::cout << "defect" << std::endl;
    }
}
```

Tre dettagli da notare. I buffer nascono **fuori** dal ciclo. `small.ptr(y)` dà l'inizio vero della riga y, stride compreso. E `cv::Mat` è un'eccezione alla regola del passo 3: copiarlo copia solo l'intestazione, e i pixel restano condivisi. Per una copia vera serve `clone()`.

### Il file che dice come compilare

```cmake
cmake_minimum_required(VERSION 3.20)
project(defects CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(onnxruntime REQUIRED)

add_executable(defects main.cpp)
target_link_libraries(defects PRIVATE ${OpenCV_LIBS} onnxruntime::onnxruntime)
target_compile_options(defects PRIVATE -Wall -Wextra)
```

`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`. Senza `Release` il compilatore non ottimizza, e il programma può essere dieci volte più lento: è la prima cosa da controllare quando "il C++ è lento".

### Una funzione C++ per Python

`ctypes` va bene per imparare. In un progetto vero si usano **pybind11** o **nanobind**, che controllano tipi e forme e traducono le eccezioni.

```cpp
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
namespace nb = nanobind;

using Gray = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

long long count_bright(Gray image, int limit) {
    auto v = image.view();
    long long found = 0;
    for (size_t y = 0; y < v.shape(0); y++)
        for (size_t x = 0; x < v.shape(1); x++) found += v(y, x) > limit;
    return found;
}

NB_MODULE(fastvision, m) {
    m.def("count_bright", &count_bright, nb::arg("image"), nb::arg("limit"),
          nb::call_guard<nb::gil_scoped_release>());          // other Python threads can run
}
```

### Gli strumenti che trovano gli errori

| Strumento | Che cosa trova | Come |
|---|---|---|
| Avvisi del compilatore | Variabili non inizializzate, tipi sospetti | `-Wall -Wextra`, trattati come errori |
| AddressSanitizer | Letture fuori dai limiti, memoria persa o già liberata | `-fsanitize=address -g` |
| ThreadSanitizer | Race condition | `-fsanitize=thread -g` |
| clang-tidy | Abitudini pericolose | nella CI |
| perf, Tracy | Dove va il tempo | su una build `Release` |

I *sanitizer* rallentano il programma di qualche volta, quindi si usano nei test. Con AddressSanitizer una lettura fuori dal buffer diventa un messaggio con il numero di riga. È il primo strumento da accendere.

### Quando **non** riscrivere

Misura prima. Se la rete impiega 30 ms e la preparazione 2, riscrivere la preparazione non cambia nulla. Se il collo di bottiglia è un ciclo Python sui pixel, prova prima OpenCV, poi Numba, che compila Python, e solo dopo il C++. Ogni file C++ aggiunge compilazione, piattaforme e persone che devono saperlo leggere.

## Errori tipici

- **Restituire un riferimento a una variabile locale.** La funzione finisce, la variabile muore, l'indirizzo resta. Spesso funziona in prova.
- **`uint8_t` che fa il giro.** 200 + 100 in un byte fa 44. Converti in `int` prima di sommare, e usa `cv::saturate_cast`.
- **Divisione tra interi.** `1 / 2` fa 0. Scrivi `1.0f / 2`.
- **Righe con lo stride.** Copi un'immagine larga 1918 come se fosse un blocco unico e la vedi inclinata: ogni riga aveva due byte in più.
- **Un array NumPy ritagliato.** `image[:, 100:200]` non è contiguo: passa `np.ascontiguousarray(...)`, altrimenti il C++ legge i pixel sbagliati.
- **L'array sparisce.** Se il C++ tiene l'indirizzo di un array di Python e Python lo elimina, l'indirizzo punta al nulla.
- **Misurare in Debug**, o misurare un calcolo il cui risultato non viene usato: il compilatore lo cancella e sembra istantaneo.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Compilatore | Il programma che traduce il C++ in istruzioni per il processore |
| Puntatore (`*`) | Un indirizzo di memoria |
| Riferimento (`&`) | Un altro nome per un oggetto che esiste già |
| Stack, heap | La memoria delle variabili locali e quella richiesta a mano |
| RAII | La memoria appartiene a un oggetto e torna indietro quando lui muore |
| Stride | La distanza vera, in byte, tra l'inizio di due righe |
| Cache | Una memoria piccola e veloce accanto al processore |
| Undefined behavior | Un errore dopo il quale può succedere qualunque cosa |
| Race condition | Due thread che scrivono nello stesso posto senza accordarsi |
| Sanitizer | Una versione del programma che si controlla da sola |
| Binding | Il ponte che fa chiamare una funzione C++ da Python |

## Esercizio: Quattro funzioni in C++

Ogni funzione Python qui sotto deve restituire il **codice C++** di una funzione. I test lo compilano, lo chiamano e confrontano il risultato con NumPy. Serve un compilatore: `g++`, `clang++` o Visual Studio Build Tools. `HEAD` contiene già gli `#include` e la parola `API`, che rende la funzione visibile da Python.

- **`count_bright`** conta i pixel sopra una soglia, rispettando lo stride. *Suggerimento: la riga y comincia a `a + y * stride`, non a `a + y * w`.*
- **`blur`** sfoca un'immagine con la media 3×3 e lascia uguali i bordi. *Suggerimento: somma in un `int`, perché nove byte non ci stanno in un byte.*
- **`brighten`** aggiunge un valore senza far girare il contatore. *Suggerimento: `std::clamp` tra 0 e 255.*
- **`nms`** elimina i riquadri che coprono troppo uno migliore. *Suggerimento: ordina gli indici per punteggio con `std::sort`, poi tieni un riquadro solo se nessuno di quelli già tenuti lo copre oltre il limite.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 44
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Lo stride.** Aggiungi a `count_bright` un parametro `stride` e contaci i pixel di un ritaglio `photo[:, 100:900]` senza copiarlo. *Suggerimento: in NumPy lo stride è `array.strides[0]`; il puntatore del ritaglio parte già dal posto giusto.*
2. **Un filtro.** Scrivi una sfocatura 3×3 per immagini in bianco e nero. *Suggerimento: parti dalla riga 1 e fermati alla penultima, somma in un `int`, dividi per 9 alla fine.*
3. **Non-maximum suppression.** Riscrivi in C++ quella della lezione sull'object detection. *Suggerimento: ordina gli indici con `std::sort` e una funzione che confronta i punteggi, poi confronta il risultato con la versione Python su 1.000 casi a caso.*
4. **Il sanitizer.** Su Linux o Colab, scrivi un piccolo `main` con una lettura fuori dai limiti e compilalo con `-fsanitize=address -g`. *Suggerimento: alloca con `new uint8_t[100]` e leggi l'elemento 100.*

**Hai finito quando** hai una funzione C++ usata in un tuo progetto Python, con un test che la confronta con NumPy, il tempo prima e dopo, zero segnalazioni dei sanitizer, e sai spiegare chi possiede ogni buffer.

## Mettiti alla prova

**1. Sommi tutti i pixel per colonne invece che per righe. Perché ci vuole circa trenta volte tanto?**

- **A.** Si fanno più somme
- **B.** In memoria i pixel di una colonna sono lontani, e il processore deve andare a prenderli ogni volta
- **C.** Il compilatore non conosce le colonne

<details>
<summary>Risposta</summary>

**B.** Le somme sono le stesse. Cambia quante volte il dato è già nella cache.

</details>

**2. Che cosa fa `const Image& img` come parametro?**

- **A.** Copia l'immagine e la blocca
- **B.** Passa l'indirizzo dell'originale e promette di non modificarlo
- **C.** Crea un puntatore da cancellare

<details>
<summary>Risposta</summary>

**B.** È il modo normale di ricevere un oggetto grande: nessuna copia, nessuna sorpresa.

</details>

**3. Leggi il pixel 130 di una riga larga 100. Che cosa succede in C++?**

- **A.** Un errore chiaro, come in Python
- **B.** Può darti un altro pixel, un valore a caso o chiudere il programma
- **C.** Restituisce sempre zero

<details>
<summary>Risposta</summary>

**B.** Il linguaggio non controlla. Nel nostro esempio arriva in silenzio il pixel della riga sotto.

</details>

**4. Perché usare `std::unique_ptr` invece di `new` e `delete`?**

- **A.** È più veloce
- **B.** Restituisce la memoria da solo, qualunque strada prenda la funzione
- **C.** Permette a più thread di scrivere insieme

<details>
<summary>Risposta</summary>

**B.** Il `delete` che dimentichi è sempre quello del ramo raro, per esempio il fotogramma rovinato.

</details>

**5. Quattro thread incrementano lo stesso contatore e il totale è troppo basso. Come si risolve?**

- **A.** Si aggiungono altri thread
- **B.** Ogni thread ha i suoi contatori, che alla fine si sommano
- **C.** Si ripete il conteggio finché torna

<details>
<summary>Risposta</summary>

**B.** Due thread leggono 7 e scrivono entrambi 8. Se nessuno condivide, nessuno sovrascrive.

</details>

## Per approfondire

- [Learn C++ (free course)](https://www.learncpp.com/)
- [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)
- [nanobind: calling C++ from Python](https://nanobind.readthedocs.io/en/latest/)
- [ONNX Runtime: a small C++ program](https://onnxruntime.ai/docs/tutorials/mnist_cpp.html)

---

[← 43. Dal portatile al dispositivo: ONNX, TensorRT e int8](../43-onnx-edge/README.it.md) &nbsp;·&nbsp; [45. Video dal vivo: dalle telecamere agli avvisi →](../45-video-pipelines/README.it.md)
