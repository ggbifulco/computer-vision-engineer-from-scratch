[Computer Vision Engineer from scratch](../../../README.md) / [Computer vision in production](../README.md)

# C++ for computer vision: what you really need

Robots, cameras and drones speak C++. You learn it starting from what you already know: you write small functions, call them from Python, measure their speed and meet one by one the mistakes that waste whole days.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 200 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/07-computer-vision-in-production/44-cpp-for-vision/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/cpp-for-vision)

## Why you need it

Your model finds the defects on the parts of a production line. In Python, on your laptop, it works. Then the real request arrives: it must run on a computer the size of a pack of cards, read an industrial camera, decide in 10 milliseconds and drive a mechanical arm. The camera's manufacturer supplies a library. In C++.

It almost always goes like this. OpenCV, PyTorch, ONNX Runtime, drivers, robots: under the Python interface there is C++. This is why many job offers for Computer Vision Engineers, especially above a certain level, ask for it.

The good news is that you do not need *all* of C++, which is enormous. You need to be able to:

- read other people's code and fix it;
- rewrite that single function that slows everything down;
- avoid the four or five mistakes that do not exist in Python.

In this lesson you write real functions, compile them and call them from Python. This way you can compare the result with NumPy each time and measure the time.

## How it works

### Compiling: translate first, run later

Python reads your program while running it. C++ is first translated by a **compiler** into instructions for the processor, and only then run. This is why it is fast, and why every variable must declare its **type**: `int`, `float`, `uint8_t` (one byte, from 0 to 255: a pixel).

```cpp
long long count_bright(const uint8_t* pixels, long long n, int limit) {
    long long found = 0;                       // a large whole number
    for (long long i = 0; i < n; i++)          // from 0 to n-1
        if (pixels[i] > limit) found++;
    return found;
}
```

The only strange thing is `const uint8_t* pixels`. The asterisk means **pointer**: not the pixels, but the memory *address* where the first one begins. `const` promises not to modify them. `pixels[i]` means "go to the address, move by i, read".

### Reading C++ when you come from Python

| When you see | Think of |
|---|---|
| `#include <vector>` | `import`: it makes a library available |
| `std::vector<float> v(100);` | A list of 100 numbers, all of the same type |
| `auto x = f();` | "You work out the type", as in Python |
| `for (auto& b : boxes)` | `for b in boxes`, without copying the elements |
| `struct Box { float x, y; };` | A `dataclass` |
| `a->size` | `a.size`, when `a` is a pointer |
| `[&](int i) { return i * 2; }` | A `lambda` that sees the variables around it |
| `template <typename T>` | A function valid for several types, written only once |

Curly brackets do what indentation does in Python. The semicolon closes each instruction. When the compiler dumps a hundred lines of errors on you, **read only the first**: the others are usually consequences.

### An image is a row of bytes

![From the grid to memory](figures/layout.en.svg)

Memory has no rows and columns. The pixel at row $y$ and column $x$ of an image of width $w$ is in position

$$i = y \cdot w + x$$

To go down one row you jump by $w$. Careful: many libraries add a few empty bytes at the end of each row, so the real jump, called the **stride** or *step*, can be larger than $w$.

### Who owns the memory?

In Python you never ask yourself: when an object is no longer needed, someone removes it. In C++ there are two places to put things.

- **Stack**: local variables. They disappear by themselves at the end of the function. Little space.
- **Heap**: memory requested explicitly. Images live here. It must be given back.

Modern C++ solves it with a single idea, which has an ugly name, **RAII**: memory belongs to an object, and when the object dies the memory goes back. `std::vector` and `std::unique_ptr` work like this. If you see `new` and `delete` in new code, ask why.

### Value or reference

![By value or by reference](figures/passing.en.svg)

In Python passing an array to a function does not copy it. In C++, if you write `f(Image img)`, **it copies it all**. The symbol `&` changes things: `f(const Image& img)` receives the original.

## Build it

### Step 1: compiling and calling from Python

`build` writes the code to a file, calls the compiler and opens the result. It works with `g++` (Linux, Colab), `clang++` (Mac) or Visual Studio Build Tools (Windows). The file it produces does not depend on Python: it is a normal library.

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

The loop in Python is dozens of times slower. NumPy and C++, on the other hand, are similar, and it is no accident: **NumPy is written in C**. So the rule is: if a NumPy or OpenCV function already exists, use it. C++ pays off when your calculation cannot be expressed like that, or when you need five in a row.

The times in this lesson come from a laptop and change at every run: look at the ratios, not the decimals.

### Step 2: the order of the loops

The two functions do the same additions. Only which loop is on the outside changes.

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

![By rows and by columns](figures/walk.en.svg)

The processor does not read one byte at a time: it takes 64 neighbouring bytes and keeps them in the **cache**, a small and very fast memory. By rows, one trip serves 64 pixels. By columns, every pixel is a new trip. It is the most common speed mistake for beginners, and it is fixed by swapping two lines. It happens in NumPy too: an array stored by columns and read by rows pays the same price.

### Step 3: the hidden copy

A 4K black and white image weighs 8 MB. A function reads a single pixel of it, first receiving a copy and then a reference.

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

The difference in the code is **one character**. In a pipeline with five functions, up to a third of a processor goes into photocopies nobody asked for.

### Step 4: the memory that does not come back

Every ten frames a corrupted one arrives, and the function leaves early. We count how many buffers are left in memory.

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

A hundred lost buffers. If they were 4K images they would be 800 MB in half a minute. The program is perfectly fine in testing and freezes after two hours at the customer's. In the automatic version nobody has to remember anything: `~Buffer()`, the **destructor**, is called in any case.

### Step 5: leaving the image

We ask for column 130 of an image 100 wide. Each row contains its own number, so you can see where the pixel comes from.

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

The answer is 41: the pixel of the row below. No error, no warning. Further on you would have found another object's memory, or a crash. In C++ this is called **undefined behavior**: anything can happen, even that it seems to work.

A check for every pixel has a cost, though. The common practice is to check **once** at the beginning of the function, and leave the inner loop free.

### Step 6: a function that is worth it

Before entering the network, an image must be transformed. The pixels arrive as bytes, with the colours together. The network wants decimal numbers, normalised, one colour after another.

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

![Reordering the colours](figures/planes.en.svg)

![How long it takes](figures/speed.en.svg)

*Times measured once on a laptop, rounded.*

Here the gain is more than tenfold. NumPy makes four passes over the image and creates four temporary arrays. C++ makes a single pass and writes in the right place.

Threads, on the other hand, help little. With two you gain something, with four nothing. The work is by now limited by the speed of memory, not by the processor, and creating a thread has a cost. **First remove useless work, then parallelise.**

### Step 7: four threads, one counter

A histogram counts how many pixels have each value. We do it with four threads: first sharing the counters, then giving each one its own set.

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

![Two increments lost in one](figures/race.en.svg)

More than half of the pixels have disappeared, and the number changes at every run. It is a **race condition**: in Python you hardly ever see it, here you do. You avoid it by not sharing. When you really must, there are `std::atomic` for one number and `std::mutex` for a group of operations, but every wait has a cost.

Run it: `python learn.py run 44`.

## In production

### A complete program

It reads a camera, prepares the image, calls the network. It is the skeleton of a great many products.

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

Three details to notice. The buffers are born **outside** the loop. `small.ptr(y)` gives the true start of row y, stride included. And `cv::Mat` is an exception to the rule of step 3: copying it copies only the header, and the pixels stay shared. For a real copy you need `clone()`.

### The file that says how to compile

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

`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`. Without `Release` the compiler does not optimise, and the program can be ten times slower: it is the first thing to check when "C++ is slow".

### A C++ function for Python

`ctypes` is fine for learning. In a real project you use **pybind11** or **nanobind**, which check types and shapes and translate exceptions.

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

### The tools that find mistakes

| Tool | What it finds | How |
|---|---|---|
| Compiler warnings | Uninitialised variables, suspicious types | `-Wall -Wextra`, treated as errors |
| AddressSanitizer | Reads out of bounds, memory lost or already freed | `-fsanitize=address -g` |
| ThreadSanitizer | Race conditions | `-fsanitize=thread -g` |
| clang-tidy | Dangerous habits | in the CI |
| perf, Tracy | Where the time goes | on a `Release` build |

*Sanitizers* slow the program down a few times over, so they are used in tests. With AddressSanitizer a read outside the buffer becomes a message with the line number. It is the first tool to switch on.

### When **not** to rewrite

Measure first. If the network takes 30 ms and the preparation 2, rewriting the preparation changes nothing. If the bottleneck is a Python loop over pixels, try OpenCV first, then Numba, which compiles Python, and only then C++. Every C++ file adds compiling, platforms and people who must be able to read it.

## Where it breaks

- **Returning a reference to a local variable.** The function ends, the variable dies, the address stays. It often works in testing.
- **`uint8_t` that wraps around.** 200 + 100 in a byte makes 44. Convert to `int` before adding, and use `cv::saturate_cast`.
- **Division between integers.** `1 / 2` makes 0. Write `1.0f / 2`.
- **Rows with a stride.** You copy an image 1918 wide as if it were a single block and you see it slanted: each row had two extra bytes.
- **A cropped NumPy array.** `image[:, 100:200]` is not contiguous: pass `np.ascontiguousarray(...)`, otherwise C++ reads the wrong pixels.
- **The array disappears.** If C++ keeps the address of a Python array and Python deletes it, the address points to nothing.
- **Measuring in Debug**, or measuring a calculation whose result is not used: the compiler deletes it and it looks instantaneous.

## Key terms

| Term | What it means |
|---|---|
| Compiler | The program that translates C++ into instructions for the processor |
| Pointer (`*`) | A memory address |
| Reference (`&`) | Another name for an object that already exists |
| Stack, heap | The memory of local variables and the one requested by hand |
| RAII | Memory belongs to an object and goes back when the object dies |
| Stride | The true distance, in bytes, between the start of two rows |
| Cache | A small, fast memory next to the processor |
| Undefined behavior | A mistake after which anything can happen |
| Race condition | Two threads writing in the same place without agreeing |
| Sanitizer | A version of the program that checks itself |
| Binding | The bridge that lets Python call a C++ function |

## Exercise: Four functions in C++

Each Python function below must return the **C++ code** of a function. The tests compile it, call it and compare the result with NumPy. You need a compiler: `g++`, `clang++` or Visual Studio Build Tools. `HEAD` already contains the `#include` lines and the word `API`, which makes the function visible from Python.

- **`count_bright`** counts the pixels above a threshold, respecting the stride. *Hint: row y begins at `a + y * stride`, not at `a + y * w`.*
- **`blur`** blurs an image with the 3×3 average and leaves the borders as they are. *Hint: add up in an `int`, because nine bytes do not fit in one byte.*
- **`brighten`** adds a value without letting the counter wrap around. *Hint: `std::clamp` between 0 and 255.*
- **`nms`** removes the boxes that cover a better one too much. *Hint: sort the indices by score with `std::sort`, then keep a box only if none of those already kept covers it beyond the limit.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 44
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **The stride.** Add a `stride` parameter to `count_bright` and use it to count the pixels of a crop `photo[:, 100:900]` without copying it. *Hint: in NumPy the stride is `array.strides[0]`; the crop's pointer already starts in the right place.*
2. **A filter.** Write a 3×3 blur for black and white images. *Hint: start from row 1 and stop at the last but one, add up in an `int`, divide by 9 at the end.*
3. **Non-maximum suppression.** Rewrite in C++ the one from the lesson on object detection. *Hint: sort the indices with `std::sort` and a function that compares scores, then compare the result with the Python version on 1,000 random cases.*
4. **The sanitizer.** On Linux or Colab, write a small `main` with a read out of bounds and compile it with `-fsanitize=address -g`. *Hint: allocate with `new uint8_t[100]` and read element 100.*

**Done when** you have a C++ function used in one of your Python projects, with a test that compares it with NumPy, the time before and after, zero reports from the sanitizers, and you can explain who owns each buffer.

## Check your understanding

**1. You add up all the pixels by columns instead of by rows. Why does it take about thirty times as long?**

- **A.** There are more additions
- **B.** In memory the pixels of a column are far apart, and the processor has to fetch them every time
- **C.** The compiler does not know about columns

<details>
<summary>Answer</summary>

**B.** The additions are the same. What changes is how often the data is already in the cache.

</details>

**2. What does `const Image& img` do as a parameter?**

- **A.** It copies the image and locks it
- **B.** It passes the address of the original and promises not to modify it
- **C.** It creates a pointer to delete

<details>
<summary>Answer</summary>

**B.** It is the normal way of receiving a large object: no copy, no surprises.

</details>

**3. You read pixel 130 of a row 100 wide. What happens in C++?**

- **A.** A clear error, as in Python
- **B.** It may give you another pixel, a random value or close the program
- **C.** It always returns zero

<details>
<summary>Answer</summary>

**B.** The language does not check. In our example the pixel of the row below arrives in silence.

</details>

**4. Why use `std::unique_ptr` instead of `new` and `delete`?**

- **A.** It is faster
- **B.** It gives the memory back by itself, whichever way the function goes
- **C.** It lets several threads write together

<details>
<summary>Answer</summary>

**B.** The `delete` you forget is always the one in the rare branch, for example the corrupted frame.

</details>

**5. Four threads increment the same counter and the total is too low. How do you fix it?**

- **A.** You add more threads
- **B.** Each thread has its own counters, which are added up at the end
- **C.** You repeat the count until it matches

<details>
<summary>Answer</summary>

**B.** Two threads read 7 and both write 8. If nobody shares, nobody overwrites.

</details>

## Go deeper

- [Learn C++ (free course)](https://www.learncpp.com/)
- [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)
- [nanobind: calling C++ from Python](https://nanobind.readthedocs.io/en/latest/)
- [ONNX Runtime: a small C++ program](https://onnxruntime.ai/docs/tutorials/mnist_cpp.html)

---

[← 43. From laptop to device: ONNX, TensorRT and int8](../43-onnx-edge/README.md) &nbsp;·&nbsp; [45. Live video: from cameras to alerts →](../45-video-pipelines/README.md)
