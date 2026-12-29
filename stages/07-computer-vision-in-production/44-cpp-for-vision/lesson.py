"""C++ for computer vision: what you really need

Robots, cameras and drones speak C++. You learn it starting from what you already know: you write small functions, call them from Python, measure their speed and meet one by one the mistakes that waste whole days.
https://futureintelligence.space/academy/paths/computer-vision-engineer/cpp-for-vision
"""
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
