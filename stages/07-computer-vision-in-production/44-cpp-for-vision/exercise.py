"""Four functions in C++

Instructions in README.md. Check your work with: python learn.py check 44
"""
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
    raise NotImplementedError("your turn")


def blur():
    """API void blur(const uint8_t* in, uint8_t* out, int h, int w)

    Each inner pixel becomes the sum of its 3x3 square divided by 9 (whole number, rounded down). Borders are copied.
    """
    raise NotImplementedError("your turn")


def brighten():
    """API void brighten(uint8_t* a, int n, int amount)

    Changes the pixels in place. The result stays between 0 and 255; amount may be negative.
    """
    raise NotImplementedError("your turn")


def nms():
    """API int nms(const float* boxes, const float* scores, int n, float limit, int* keep)

    boxes: x1, y1, x2, y2 for each box. Writes in keep the indices of the surviving boxes, best score first,
    and returns how many they are. A box goes away if its IoU with one already kept is above limit.
    """
    raise NotImplementedError("your turn")
