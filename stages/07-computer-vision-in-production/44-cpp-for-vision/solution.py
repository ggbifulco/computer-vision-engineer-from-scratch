"""Four functions in C++: reference solution"""
import ctypes
import os
import pathlib
import shutil
import subprocess
import tempfile

HEAD = """#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
"""


def build(source):
    """Given: compiles C++ into a library and opens it."""
    box = pathlib.Path(tempfile.mkdtemp())
    (box / "code.cpp").write_text(HEAD + source)
    tool = shutil.which("g++") or shutil.which("clang++")
    if tool:
        out, cmd = box / "code.so", [tool, *"-O2 -std=c++17 -shared -fPIC code.cpp -o code.so".split()]
    else:
        root = pathlib.Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        ask = "-latest -products * -property installationPath -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        where = subprocess.run([root / "Installer/vswhere.exe", *ask.split()], capture_output=True, text=True, errors="replace")
        bat, out = box / "go.bat", box / "code.dll"
        bat.write_text(
            f'@call "{where.stdout.strip()}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
            "@cl /nologo /O2 /EHsc /std:c++17 /LD code.cpp /Fe:code.dll\n"
        )
        cmd = [str(bat)]
    done = subprocess.run(cmd, cwd=box, capture_output=True, text=True, errors="replace")
    if done.returncode:
        raise RuntimeError(done.stdout + done.stderr)
    return ctypes.CDLL(str(out))


def count_bright():
    """API int count_bright(const uint8_t* a, int h, int w, int stride, int limit)

    Pixels strictly above limit. `stride` is the number of bytes from one row to the next.
    """
    return """
API int count_bright(const uint8_t* a, int h, int w, int stride, int limit) {
    int found = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t* row = a + size_t(y) * stride;
        for (int x = 0; x < w; x++) found += row[x] > limit;
    }
    return found;
}"""


def blur():
    """API void blur(const uint8_t* in, uint8_t* out, int h, int w)

    Each inner pixel becomes the sum of its 3x3 square divided by 9 (whole number, rounded down). Borders are copied.
    """
    return """
API void blur(const uint8_t* in, uint8_t* out, int h, int w) {
    std::copy(in, in + size_t(h) * w, out);
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int sum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) sum += in[size_t(y + dy) * w + x + dx];
            out[size_t(y) * w + x] = uint8_t(sum / 9);
        }
}"""


def brighten():
    """API void brighten(uint8_t* a, int n, int amount)

    Changes the pixels in place. The result stays between 0 and 255; amount may be negative.
    """
    return """
API void brighten(uint8_t* a, int n, int amount) {
    for (int i = 0; i < n; i++) a[i] = uint8_t(std::clamp(a[i] + amount, 0, 255));
}"""


def nms():
    """API int nms(const float* boxes, const float* scores, int n, float limit, int* keep)

    boxes: x1, y1, x2, y2 for each box. Writes in keep the indices of the surviving boxes, best score first,
    and returns how many they are. A box goes away if its IoU with one already kept is above limit.
    """
    return """
static float iou(const float* a, const float* b) {
    float w = std::min(a[2], b[2]) - std::max(a[0], b[0]);
    float h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    float both = w * h;
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both);
}
API int nms(const float* boxes, const float* scores, int n, float limit, int* keep) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return scores[i] > scores[j]; });
    int kept = 0;
    for (int i : order) {
        bool good = true;
        for (int k = 0; k < kept && good; k++) good = iou(boxes + 4 * i, boxes + 4 * keep[k]) <= limit;
        if (good) keep[kept++] = i;
    }
    return kept;
}"""
