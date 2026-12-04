"""Select the edge observation backend once per process."""
import os
from importlib import import_module


_mode = os.environ.get("QUADPOSE_NATIVE", "auto")
if _mode not in {"0", "1", "auto"}:
    raise ValueError("QUADPOSE_NATIVE must be 0, 1, or auto")

edge_scan = None
if _mode != "0":
    try:
        _extension = import_module("rig.native._edge_kernels")
    except ModuleNotFoundError as exc:
        if exc.name != "rig.native._edge_kernels":
            raise
        if _mode == "1":
            raise ImportError("QUADPOSE_NATIVE=1 requires the QuadPose native extension") from exc
    else:
        edge_scan = _extension.edge_scan

backend = "native" if edge_scan is not None else "python"
