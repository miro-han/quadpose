import os

from setuptools import setup


extensions = []
if os.environ.get("QUADPOSE_BUILD_NATIVE") == "1":
    from pybind11.setup_helpers import Pybind11Extension

    extensions.append(Pybind11Extension(
        "rig.native._edge_kernels",
        ["rig/native/edge_kernels.cpp", "rig/native/fit_edges.cpp"],
        depends=["rig/native/edge_kernels.h"],
        cxx_std=17,
        extra_compile_args=["/fp:strict"] if os.name == "nt" else ["-ffp-contract=off"],
    ))

setup(ext_modules=extensions)
