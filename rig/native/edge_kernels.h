#pragma once

#include <pybind11/numpy.h>

inline constexpr int samples_per_edge = 11;

pybind11::tuple edge_scan(const pybind11::array& uv, const pybind11::array& normals,
                          const pybind11::array& gx, const pybind11::array& gy,
                          const pybind11::array& canny, double scale, bool subpixel);
void bind_fit_edges(pybind11::module_& module);
