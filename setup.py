import sys
import warnings
from setuptools import find_packages, setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


class OptionalBuildExt(build_ext):
    """Build C++ extension when a compatible compiler is available, otherwise warn."""

    def run(self):
        try:
            super().run()
        except Exception as exc:
            warnings.warn(
                f"Failed to compile optional C++ extension ({exc}). "
                "Falling back to pure-Python NumPy bitwise_count backend.",
                RuntimeWarning,
            )
            self.extensions = []


if sys.platform == "win32":
    extra_compile_args = ["/O2", "/std:c++20", "/openmp"]
    extra_link_args = []
elif sys.platform == "darwin":
    extra_compile_args = ["-O3", "-std=c++20"]
    extra_link_args = []
else:
    extra_compile_args = ["-O3", "-std=c++20", "-fopenmp"]
    extra_link_args = ["-fopenmp"]

ext_modules = [
    Pybind11Extension(
        "hyper_cpp",
        ["csrc/hyper_pybind.cpp"],
        include_dirs=["csrc"],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
]

setup(
    name="hyperrag",
    version="0.1.0",
    description="HyperRAG 10,000-D Binary Vector Retrieval Engine",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    extras_require={
        "benchmark": ["faiss-cpu", "matplotlib", "datasets"],
    },
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
    python_requires=">=3.9",
)
