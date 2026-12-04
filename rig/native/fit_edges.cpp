#include "edge_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>;
struct Pose {
    Mat3 r;
    Vec3 t;
};
struct CameraData {
    Mat3 r;
    Vec3 c;
    Mat3 k;
    py::array intrinsic, dist;
    std::array<int, 2> size;
};
struct Observation {
    std::vector<double> errors, jac;
    py::tuple overlay;
    bool verified;
};

Vec3 add(Vec3 a, Vec3 b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
Vec3 sub(Vec3 a, Vec3 b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
Vec3 mul(Vec3 a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
double dot(Vec3 a, Vec3 b) { return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2]; }
Vec3 apply(Mat3 m, Vec3 x) { return {dot(m[0],x),dot(m[1],x),dot(m[2],x)}; }
Vec3 right(Vec3 x, Mat3 m) {
    return {(x[0]*m[0][0]+x[1]*m[1][0])+x[2]*m[2][0],
            (x[0]*m[0][1]+x[1]*m[1][1])+x[2]*m[2][1],
            (x[0]*m[0][2]+x[1]*m[1][2])+x[2]*m[2][2]};
}
Mat3 compose(Mat3 a, Mat3 b) { return {right(a[0],b),right(a[1],b),right(a[2],b)}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
Mat3 identity() { return {{{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}}}; }

using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
Vec3 v_from(const D& array) {
    if (array.size() != 3) {
        throw py::value_error("Expected a three-element vector");
    }
    const auto p = array.data();
    return {p[0], p[1], p[2]};
}
Mat3 m_from(const D& a) {
    if (a.ndim() != 2 || a.shape(0) != 3 || a.shape(1) != 3) {
        throw py::value_error("Expected a 3x3 matrix");
    }
    const auto p = a.data();
    return {{{p[0],p[1],p[2]},{p[3],p[4],p[5]},{p[6],p[7],p[8]}}};
}
py::array_t<double> as_v(Vec3 a) {
    py::array_t<double> out(3);
    std::copy(a.begin(), a.end(), out.mutable_data());
    return out;
}
py::array_t<double> as_m(Mat3 a) {
    py::array_t<double> out({3, 3});
    for (int i = 0; i < 3; ++i) {
        std::copy(a[i].begin(), a[i].end(), out.mutable_data(i));
    }
    return out;
}

template <std::size_t Rank>
py::array_t<double> owned_array(std::array<py::ssize_t, Rank> shape, std::vector<double> values) {
    auto storage = std::make_unique<std::vector<double>>(std::move(values));
    auto* data = storage->data();
    py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<std::vector<double>*>(ptr); });
    storage.release();
    return py::array_t<double>(shape, data, owner);
}
double median(std::vector<double> a) {
    std::sort(a.begin(),a.end());
    return .5*(a[(a.size()-1)/2]+a[a.size()/2]);
}

Observation observe(const CameraData& camera, Pose pose, const std::vector<Vec3>& vertices,
                    const std::vector<std::array<int, 3>>& edges, const std::vector<double>& fractions,
                    py::array vertices_array, py::tuple gradient, const py::function& project,
                    const py::function& rodrigues, const py::array& zeros, double scale,
                    bool subpixel, const Mat3& angular_shift, bool async_jacobian) {
    const Vec3 half = vertices.back();
    const Vec3 eye = right(sub(camera.c, pose.t), pose.r);
    // The visibility gate uses the calibrated pinhole projection. The
    // actual measurement and overlay use OpenCV's distorted projection.
    std::array<Vec3, 8> projected{};
    std::array<bool, 8> inside{};
    for (int v=0; v<8; ++v) {
        const Vec3 xyz=apply(camera.r, sub(add(apply(pose.r, vertices[v]),pose.t),camera.c));
        const Vec3 image=apply(camera.k, xyz);
        projected[v]={image[0]/std::max(image[2],1e-8),image[1]/std::max(image[2],1e-8),0.};
        inside[v]=xyz[2]>0 && (camera.size[0]<=0 ||
                    (projected[v][0]>=0 && projected[v][0]<camera.size[0] &&
                     projected[v][1]>=0 && projected[v][1]<camera.size[1]));
    }
    std::vector<std::array<int, 3>> ids;
    for (const auto& e:edges) {
        if (!inside[e[0]] || !inside[e[1]]) continue;
        const auto dir=sub(projected[e[1]],projected[e[0]]);
        if (!(std::sqrt(dot(dir, dir)) >= 8.)) continue;
        for (int axis=0; axis<3; ++axis) {
            if (axis!=e[2] && (vertices[e[0]][axis]>0 ? eye[axis] : -eye[axis])>half[axis]) {
                ids.push_back(e);
                break;
            }
        }
    }
    const auto n=static_cast<py::ssize_t>(ids.size());
    py::array_t<double> segments(std::array<py::ssize_t, 3>{n, 2, 2});
    if (!n) return {{},{},py::make_tuple(segments, py::array_t<bool>(0)),false};
    auto segment=segments.mutable_unchecked<3>();
    const py::object rvec = rodrigues(as_m(compose(camera.r, pose.r))).cast<py::tuple>()[0];
    const auto pixels=project(vertices_array, rvec, as_v(apply(camera.r, sub(pose.t, camera.c))),
                              camera.intrinsic, camera.dist).cast<py::tuple>()[0].cast<D>();
    if (pixels.size() != 16) {
        throw py::value_error("Expected eight projected cuboid vertices");
    }
    const double* corner = pixels.data();

    py::array_t<double> normals(std::array<py::ssize_t, 2>{n, 2});
    auto normal=normals.mutable_unchecked<2>();
    py::array_t<double> coordinates(std::array<py::ssize_t, 2>{n*samples_per_edge, 3});
    auto xyz=coordinates.mutable_unchecked<2>();
    std::vector<Vec3> offsets;
    offsets.reserve(n*samples_per_edge);
    for (py::ssize_t e=0; e<n; ++e) {
        const int left=ids[e][0], right_idx=ids[e][1];
        for (int k=0; k<2; ++k) {
            segment(e, 0, k)=corner[2*left+k];
            segment(e, 1, k)=corner[2*right_idx+k];
        }
        const double nx=segment(e, 0, 1)-segment(e, 1, 1), ny=segment(e, 1, 0)-segment(e, 0, 0);
        const double length=std::max(1.,std::sqrt(nx*nx+ny*ny));
        normal(e, 0)=nx/length; normal(e, 1)=ny/length;
        for (int k=0; k<samples_per_edge; ++k) {
            const double f=fractions[k];
            const Vec3 offset=apply(pose.r, add(mul(vertices[left],1.-f),mul(vertices[right_idx],f)));
            offsets.push_back(offset);
            const Vec3 q=apply(camera.r, sub(add(offset, pose.t),camera.c));
            for (int j=0; j<3; ++j) xyz(e*samples_per_edge+k, j)=q[j];
        }
    }
    const auto projection=project(coordinates, zeros, zeros, camera.intrinsic, camera.dist).cast<py::tuple>();
    const auto values = projection[0].cast<D>();
    const auto jac = projection[1].cast<D>();
    const auto coordinate_count = 2 * n * samples_per_edge;
    if (values.size() != coordinate_count || jac.ndim() != 2 ||
        jac.shape(0) != coordinate_count || jac.shape(1) < 6) {
        throw py::value_error("Unexpected OpenCV projection or Jacobian shape");
    }
    const double* coords = values.data();
    py::array_t<double> scaled(std::array<py::ssize_t, 3>{n, samples_per_edge, 2});
    for (py::ssize_t i=0; i<2*n*samples_per_edge; ++i) scaled.mutable_data()[i]=(coords[i]+.5)*scale-.5;
    const auto result=edge_scan(scaled, normals, gradient[0].cast<py::array>(),gradient[1].cast<py::array>(),
                               gradient[2].cast<py::array>(),scale, subpixel);
    const auto err=result[0].cast<py::array_t<double>>(); const auto errors=err.unchecked<2>();
    const auto sel=result[1].cast<py::array_t<bool>>(); const auto matched=sel.unchecked<2>();
    const auto sup=result[2].cast<py::array_t<bool>>(); const auto supported=sup.unchecked<1>();
    const auto j = jac.unchecked<2>();
    Observation out{{},{},py::make_tuple(segments, sup),false};
    std::array<bool, 3> axes{};
    int support_count=0;
    for (py::ssize_t e=0; e<n; ++e) {
        support_count+=supported(e);
        if (supported(e)) axes[ids[e][2]]=true;
        for (int sample=0; sample<samples_per_edge; ++sample) {
            if (!matched(e, sample)) continue;
            const auto index=e*samples_per_edge+sample;
            const Vec3 dx=right({j(2*index, 3),j(2*index, 4),j(2*index, 5)},camera.r);
            const Vec3 dy=right({j(2*index+1, 3),j(2*index+1, 4),j(2*index+1, 5)},camera.r);
            const Vec3 derivative=add(mul(dx, normal(e, 0)),mul(dy, normal(e, 1)));
            Vec3 rotation=cross(offsets[index],derivative);
            if (async_jacobian) rotation=right(rotation, angular_shift);
            out.errors.push_back(errors(e, sample));
            out.jac.insert(out.jac.end(),rotation.begin(),rotation.end());
            out.jac.insert(out.jac.end(),derivative.begin(),derivative.end());
        }
    }
    if (support_count>=std::max(4.,n/2.) && (axes[0]+axes[1]+axes[2])>=2 && !out.errors.empty()) {
        auto abs=out.errors;
        for (double& e:abs) e=std::abs(e);
        out.verified=median(std::move(abs))<=3.5;
    }
    return out;
}

py::object fit(const D& initial_r, const D& initial_t, py::array vertices_array, const D& edge_data,
               const D& fraction_data, const py::tuple& configuration,
               const py::tuple& gradients, double scale, py::object first_views, const std::vector<double>& view_dt,
               py::object lin, py::object ang, bool subpixel, py::function project, py::function rodrigues,
               py::function solve) {
    Pose pose{m_from(initial_r), v_from(initial_t)};
    std::vector<Vec3> vertices;
    const auto vertex_points = vertices_array.cast<D>();
    const auto points = vertex_points.unchecked<2>();
    if (points.shape(0) != 8 || points.shape(1) != 3 ||
        fraction_data.size() != samples_per_edge) {
        throw py::value_error("Invalid cuboid sample layout");
    }
    for (int i=0; i<8; ++i) vertices.push_back({points(i, 0),points(i, 1),points(i, 2)});
    const auto ej = edge_data.unchecked<2>();
    if (ej.shape(0) != 12 || ej.shape(1) != 3) {
        throw py::value_error("Expected twelve cuboid edges with their axes");
    }
    std::vector<std::array<int, 3>> edges;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int limit = j == 2 ? 3 : 8;
            if (!(ej(i, j) >= 0 && ej(i, j) < limit)) {
                throw py::value_error("Invalid cuboid edge index");
            }
        }
        edges.push_back({int(ej(i, 0)), int(ej(i, 1)), int(ej(i, 2))});
    }
    const std::vector<double> fractions(fraction_data.data(),fraction_data.data()+samples_per_edge);
    std::vector<CameraData> cameras;
    for (auto c:configuration) {
        const auto a=c.cast<py::tuple>();
        const auto size=a[4].cast<std::array<int, 2>>();
        cameras.push_back({m_from(a[0].cast<D>()),v_from(a[1].cast<D>()),m_from(a[2].cast<D>()),
                           a[2].cast<py::array>(),a[3].cast<py::array>(),size});
    }

    const bool use_async = !view_dt.empty() && (!lin.is_none() || !ang.is_none());
    if (cameras.empty() || gradients.size() != cameras.size() ||
        (use_async && view_dt.size() < cameras.size())) {
        throw py::value_error("Expected one gradient and time offset per participating camera");
    }
    if (!use_async && !first_views.is_none() && py::len(first_views) != cameras.size()) {
        throw py::value_error("Expected initial observations for all participating cameras");
    }
    // A subset's camera shifts are fixed throughout fitting. Reuse them for
    // projection and the angular Jacobian's reference-frame transform.
    std::vector<Mat3> rotation(cameras.size(),identity());
    std::vector<Vec3> translation(cameras.size(),Vec3{});
    if (use_async) {
        for (std::size_t i=0; i<cameras.size(); ++i) if (view_dt[i]) {
            if (!lin.is_none()) translation[i]=mul(v_from(lin.cast<D>()),view_dt[i]);
            if (!ang.is_none()) {
                const auto r=rodrigues(as_v(mul(v_from(ang.cast<D>()),view_dt[i]))).cast<py::tuple>()[0].cast<D>();
                rotation[i]=m_from(r);
            }
        }
    }
    const auto zeros=as_v(Vec3{});
    for (int iteration=0; iteration<6; ++iteration) {
        std::vector<double> errors, jacobian;
        py::list overlays;
        bool verified=true;
        for (std::size_t i=0; i<cameras.size(); ++i) {
            if (!iteration && !use_async && !first_views.is_none()) {
                auto v=first_views.cast<py::sequence>()[i].cast<py::tuple>();
                const auto r = v[0].cast<D>(), j = v[1].cast<D>();
                if (r.ndim() != 1 || j.ndim() != 2 || j.shape(0) != r.size() || j.shape(1) != 6) {
                    throw py::value_error("Invalid initial residual or Jacobian shape");
                }
                if (r.size()) {
                    errors.insert(errors.end(), r.data(), r.data() + r.size());
                    jacobian.insert(jacobian.end(), j.data(), j.data() + j.size());
                }
                overlays.append(v[2]);
                verified = verified && v[3].cast<bool>();
                continue;
            }
            const bool shift=use_async && view_dt[i];
            const Pose p=shift ? Pose{ang.is_none()?pose.r:compose(rotation[i],pose.r),add(pose.t, translation[i])}:pose;
            auto out=observe(cameras[i],p, vertices, edges, fractions, vertices_array, gradients[i].cast<py::tuple>(),
                             project, rodrigues, zeros, scale, subpixel, rotation[i],shift && !ang.is_none());
            errors.insert(errors.end(),out.errors.begin(),out.errors.end());
            jacobian.insert(jacobian.end(),out.jac.begin(),out.jac.end());
            overlays.append(out.overlay);
            verified = verified && out.verified;
        }
        const auto n=static_cast<py::ssize_t>(errors.size());
        if (n<18) return py::none();
        // NumPy retains ownership if a solver keeps a reference to either input.
        auto e = owned_array(std::array<py::ssize_t, 1>{n}, std::move(errors));
        auto j = owned_array(std::array<py::ssize_t, 2>{n, 6}, std::move(jacobian));
        const auto step=solve(j, e, cameras.size()==1);
        if (step.is_none()) return py::none();
        const auto fit_step=step.cast<D>();
        if (fit_step.size() != 6) {
            throw py::value_error("Expected a six-element fit step");
        }
        const double* s = fit_step.data();
        const Vec3 dr{s[0],s[1],s[2]},dt{s[3],s[4],s[5]};
        const double r=std::sqrt(dot(dr, dr)), t=std::sqrt(dot(dt, dt));
        if (iteration==5 || (r<.001 && t<.0001)) {
            if (!verified) return py::none();
            return py::make_tuple(as_m(pose.r),as_v(pose.t),overlays);
        }
        if (r>.14 || t>.015) return py::none();
        pose={compose(m_from(rodrigues(as_v(dr)).cast<py::tuple>()[0].cast<D>()),pose.r),add(pose.t, dt)};
    }
    return py::none();
}
}
void bind_fit_edges(py::module_& module) {
    module.def("fit_edge_pose", &fit);
}
