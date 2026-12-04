#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <pybind11/numpy.h>

namespace py = pybind11;

namespace {
constexpr int samples_per_edge = 11;
constexpr int scan_radius = 9;
constexpr int minimum_support = 6;

// Accept read-only and strided views without conversion, including reversed ROIs.
template <typename T, int Rank>
auto view(const py::array& array, const char* name) {
    if (!array.dtype().is(py::dtype::of<T>()) || array.ndim() != Rank) {
        throw py::value_error(std::string(name) + " has the wrong dtype or rank");
    }
    if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) != 0) {
        throw py::value_error(std::string(name) + " is unaligned");
    }
    for (int axis = 0; axis < Rank; ++axis) {
        if (array.strides(axis) % alignof(T) != 0) {
            throw py::value_error(std::string(name) + " has unaligned strides");
        }
    }
    return array.unchecked<T, Rank>();
}

struct Pixel {
    double x, y;
};

double round_to_even(double value) {
    const double lower = std::floor(value);
    const double fraction = value - lower;
    const double rounded = lower + (fraction > 0.5 || (fraction == 0.5 && std::fmod(lower, 2.0) != 0.0));
    // NumPy's conversion to intp yields the smallest integer for invalid
    // coordinates. The scan rejects it, but subpixel neighbors clip it to zero.
    const double limit = std::ldexp(1.0, std::numeric_limits<py::ssize_t>::digits);
    return rounded >= -limit && rounded < limit ? rounded : -limit;
}

Pixel scan_pixel(Pixel origin, Pixel normal, int offset) {
    return {round_to_even(origin.x + normal.x * offset),
            round_to_even(origin.y + normal.y * offset)};
}

py::tuple edge_scan(const py::array& uv_array, const py::array& normal_array,
                    const py::array& gx_array, const py::array& gy_array,
                    const py::array& canny_array, double scale, bool subpixel) {
    const auto uv = view<double, 3>(uv_array, "uv");
    const auto normals = view<double, 2>(normal_array, "normals");
    const auto gx = view<float, 2>(gx_array, "gx");
    const auto gy = view<float, 2>(gy_array, "gy");
    const auto canny = view<std::uint8_t, 2>(canny_array, "canny");
    const auto edges = uv.shape(0);
    const auto height = canny.shape(0);
    const auto width = canny.shape(1);
    if (uv.shape(1) != samples_per_edge || uv.shape(2) != 2 ||
        normals.shape(0) != edges || normals.shape(1) != 2) {
        throw py::value_error("Expected uv (edges, 11, 2) and normals (edges, 2)");
    }
    if (height == 0 || width == 0 || gx.shape(0) != height || gx.shape(1) != width ||
        gy.shape(0) != height || gy.shape(1) != width) {
        throw py::value_error("Expected non-empty gx, gy and canny of the same shape");
    }
    if (!std::isfinite(scale) || scale <= 0.0) {
        throw py::value_error("scale must be positive and finite");
    }

    const std::array<py::ssize_t, 2> shape{edges, samples_per_edge};
    py::array_t<double> residual_array(shape);
    py::array_t<bool> matched_array(shape);
    py::array_t<bool> supported_array(edges);
    auto residual = residual_array.mutable_unchecked<2>();
    auto matched = matched_array.mutable_unchecked<2>();
    auto supported = supported_array.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        for (py::ssize_t edge = 0; edge < edges; ++edge) {
            const Pixel normal{normals(edge, 0), normals(edge, 1)};
            std::array<double, samples_per_edge> ordered{};
            int count = 0;
            for (int sample = 0; sample < samples_per_edge; ++sample) {
                const Pixel origin{uv(edge, sample, 0), uv(edge, sample, 1)};
                matched(edge, sample) = false;
                residual(edge, sample) = 0.0;
                // Scan by distance. Equal distances prefer the negative offset,
                // which appears first in the NumPy argmin over [-9, ..., 9].
                for (int order = 0; order <= 2 * scan_radius; ++order) {
                    const int offset = (order % 2 ? -(order + 1) : order) / 2;
                    const Pixel hit = scan_pixel(origin, normal, offset);
                    if (!(hit.x >= 0 && hit.x < width && hit.y >= 0 && hit.y < height)) {
                        continue;
                    }
                    const auto x = static_cast<py::ssize_t>(hit.x);
                    const auto y = static_cast<py::ssize_t>(hit.y);
                    if (!canny(y, x)) {
                        continue;
                    }
                    const float dx = gx(y, x);
                    const float dy = gy(y, x);
                    const float magnitude_sq = dx * dx + dy * dy;
                    const double gradient = dx * normal.x + dy * normal.y;
                    const float threshold = 0.70f * magnitude_sq;
                    if (!(gradient * gradient > threshold)) {
                        continue;
                    }

                    double displacement = offset;
                    if (subpixel) {
                        displacement = (hit.x - origin.x) * normal.x + (hit.y - origin.y) * normal.y;
                        if (offset > -scan_radius && offset < scan_radius) {
                            const auto absolute_gradient = [&](int neighbor) {
                                const Pixel pixel = scan_pixel(origin, normal, neighbor);
                                const auto column = static_cast<py::ssize_t>(
                                    std::clamp(pixel.x, 0.0, static_cast<double>(width - 1)));
                                const auto row = static_cast<py::ssize_t>(
                                    std::clamp(pixel.y, 0.0, static_cast<double>(height - 1)));
                                return std::abs(gx(row, column) * normal.x + gy(row, column) * normal.y);
                            };
                            const double peak = std::abs(gradient);
                            const double before = absolute_gradient(offset - 1);
                            const double after = absolute_gradient(offset + 1);
                            const double denominator = 2.0 * (before - 2.0 * peak + after);
                            if (peak >= before && peak >= after && denominator < -1e-5) {
                                displacement += std::clamp((before - after) / denominator, -0.5, 0.5);
                            }
                        }
                    }
                    matched(edge, sample) = true;
                    residual(edge, sample) = displacement / scale;
                    ordered[count++] = residual(edge, sample);
                    break;
                }
            }
            if (count) {
                std::sort(ordered.begin(), ordered.begin() + count);
                const double median = 0.5 * (ordered[(count - 1) / 2] + ordered[count / 2]);
                count = 0;
                for (int sample = 0; sample < samples_per_edge; ++sample) {
                    matched(edge, sample) = matched(edge, sample) &&
                        std::abs(residual(edge, sample) - median) < 4.0;
                    count += matched(edge, sample);
                }
            }
            supported(edge) = count >= minimum_support;
            if (!supported(edge)) {
                for (int sample = 0; sample < samples_per_edge; ++sample) {
                    matched(edge, sample) = false;
                }
            }
        }
    }
    return py::make_tuple(residual_array, matched_array, supported_array);
}
}  // namespace

PYBIND11_MODULE(_edge_kernels, module) {
    module.def("edge_scan", &edge_scan, py::arg("uv").noconvert(), py::arg("normals").noconvert(),
               py::arg("gx").noconvert(), py::arg("gy").noconvert(), py::arg("canny").noconvert(),
               py::arg("scale"), py::arg("subpixel"));
}
