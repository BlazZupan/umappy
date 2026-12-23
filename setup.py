import os
import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

if sys.platform == "win32":
    extra_compile_args = ["/O2"]
    extra_link_args = []
else:
    extra_compile_args = ["-O3", "-fno-math-errno", "-pthread"]
    extra_link_args = ["-pthread"]
    # Opt-in CPU-specific tuning for local builds (not for distributed wheels).
    if os.environ.get("UMAPPY_NATIVE"):
        extra_compile_args.append("-march=native" if sys.platform != "darwin" else "-mcpu=native")

extensions = [
    Extension(
        "umappy._core",
        sources=["umappy/_core.pyx", "umappy/src/umap_core.c"],
        include_dirs=[np.get_include(), "umappy"],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
]

setup(ext_modules=cythonize(extensions, language_level=3))
