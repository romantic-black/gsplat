#include <torch/extension.h>

#include "Ops.h"
#include "Cameras.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

    py::enum_<gsplat::CameraModelType>(m, "CameraModelType")
        .value("PINHOLE", gsplat::CameraModelType::PINHOLE)
        .value("ORTHO", gsplat::CameraModelType::ORTHO)
        .value("FISHEYE", gsplat::CameraModelType::FISHEYE)
        .value("FTHETA", gsplat::CameraModelType::FTHETA)
        .export_values();

    m.def("null", &gsplat::null);

    m.def(
        "quat_scale_to_covar_preci_fwd", &gsplat::quat_scale_to_covar_preci_fwd
    );
    m.def(
        "quat_scale_to_covar_preci_bwd", &gsplat::quat_scale_to_covar_preci_bwd
    );

    m.def("spherical_harmonics_fwd", &gsplat::spherical_harmonics_fwd);
    m.def("spherical_harmonics_bwd", &gsplat::spherical_harmonics_bwd);

    m.def("adam", &gsplat::adam);
    m.def("relocation", &gsplat::relocation);

    m.def("intersect_tile", &gsplat::intersect_tile);
    m.def("intersect_offset", &gsplat::intersect_offset);

    m.def("projection_ewa_simple_fwd", &gsplat::projection_ewa_simple_fwd);
    m.def("projection_ewa_simple_bwd", &gsplat::projection_ewa_simple_bwd);
    m.def(
        "projection_ewa_3dgs_fused_fwd", &gsplat::projection_ewa_3dgs_fused_fwd
    );
    m.def(
        "projection_ewa_3dgs_fused_bwd", &gsplat::projection_ewa_3dgs_fused_bwd
    );
    m.def(
        "projection_ewa_3dgs_packed_fwd",
        &gsplat::projection_ewa_3dgs_packed_fwd
    );
    m.def(
        "projection_ewa_3dgs_packed_bwd",
        &gsplat::projection_ewa_3dgs_packed_bwd
    );

    m.def(
        "rasterize_to_pixels_3dgs_fwd", &gsplat::rasterize_to_pixels_3dgs_fwd
    );
    m.def(
        "rasterize_to_pixels_3dgs_bwd", &gsplat::rasterize_to_pixels_3dgs_bwd
    );
    m.def(
        "rasterize_to_indices_3dgs",
        [](uint32_t range_start,
           uint32_t range_end,
           const at::Tensor &transmittances,
           const at::Tensor &means2d,
           const at::Tensor &conics,
           const at::Tensor &opacities,
           uint32_t image_width,
           uint32_t image_height,
           uint32_t tile_size,
           const at::Tensor &tile_offsets,
           const at::Tensor &flatten_ids,
           bool return_weights) {
            auto result = gsplat::rasterize_to_indices_3dgs(
                range_start,
                range_end,
                transmittances,
                means2d,
                conics,
                opacities,
                image_width,
                image_height,
                tile_size,
                tile_offsets,
                flatten_ids,
                return_weights
            );
            if (return_weights) {
                return py::make_tuple(
                    std::get<0>(result),
                    std::get<1>(result),
                    std::get<2>(result)
                );
            }
            return py::make_tuple(std::get<0>(result), std::get<1>(result));
        },
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("transmittances"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("return_weights") = false
    );
    m.def(
        "rasterize_and_backproject_3dgs",
        &gsplat::rasterize_and_backproject_3dgs,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("transmittances"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_to_global_gaussian_ids"),
        py::arg("feat2d"),
        py::arg("num_gaussians"),
        py::arg("weight_threshold") = 0.0f,
        py::arg("return_support") = true
    );
    m.def(
        "backproject_feature_grad_3dgs",
        &gsplat::backproject_feature_grad_3dgs,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("transmittances"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_to_global_gaussian_ids"),
        py::arg("grad_feat_sum"),
        py::arg("feat_h"),
        py::arg("feat_w"),
        py::arg("channels"),
        py::arg("weight_threshold") = 0.0f
    );
    m.def(
        "rasterize_and_backproject_3dgs_multi_camera",
        &gsplat::rasterize_and_backproject_3dgs_multi_camera,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_global_gaussian_ids"),
        py::arg("feat2d"),
        py::arg("num_gaussians"),
        py::arg("weight_threshold") = 0.0f,
        py::arg("return_support") = true
    );
    m.def(
        "backproject_feature_grad_3dgs_multi_camera",
        &gsplat::backproject_feature_grad_3dgs_multi_camera,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_global_gaussian_ids"),
        py::arg("grad_feat_sum"),
        py::arg("feat_h"),
        py::arg("feat_w"),
        py::arg("channels"),
        py::arg("weight_threshold") = 0.0f
    );
    m.def(
        "backproject_feature_grad_3dgs_multi_camera_sharded",
        &gsplat::backproject_feature_grad_3dgs_multi_camera_sharded,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_global_gaussian_ids"),
        py::arg("grad_feat_sum"),
        py::arg("feat_h"),
        py::arg("feat_w"),
        py::arg("channels"),
        py::arg("weight_threshold") = 0.0f
    );
    m.def(
        "rasterize_and_backproject_3dgs_multi_camera_gated",
        &gsplat::rasterize_and_backproject_3dgs_multi_camera_gated,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_global_gaussian_ids"),
        py::arg("feat2d"),
        py::arg("gate_image"),
        py::arg("num_gaussians"),
        py::arg("weight_threshold") = 0.0f,
        py::arg("return_support") = true
    );
    m.def(
        "backproject_feature_grad_3dgs_multi_camera_gated_sharded",
        &gsplat::backproject_feature_grad_3dgs_multi_camera_gated_sharded,
        py::arg("range_start"),
        py::arg("range_end"),
        py::arg("means2d"),
        py::arg("conics"),
        py::arg("opacities"),
        py::arg("image_width"),
        py::arg("image_height"),
        py::arg("tile_size"),
        py::arg("tile_offsets"),
        py::arg("flatten_ids"),
        py::arg("packed_global_gaussian_ids"),
        py::arg("gate_image"),
        py::arg("grad_feat_sum"),
        py::arg("feat_h"),
        py::arg("feat_w"),
        py::arg("channels"),
        py::arg("weight_threshold") = 0.0f
    );

    m.def("projection_2dgs_fused_fwd", &gsplat::projection_2dgs_fused_fwd);
    m.def("projection_2dgs_fused_bwd", &gsplat::projection_2dgs_fused_bwd);
    m.def("projection_2dgs_packed_fwd", &gsplat::projection_2dgs_packed_fwd);
    m.def("projection_2dgs_packed_bwd", &gsplat::projection_2dgs_packed_bwd);

    m.def(
        "rasterize_to_pixels_2dgs_fwd", &gsplat::rasterize_to_pixels_2dgs_fwd
    );
    m.def(
        "rasterize_to_pixels_2dgs_bwd", &gsplat::rasterize_to_pixels_2dgs_bwd
    );
    m.def("rasterize_to_indices_2dgs", &gsplat::rasterize_to_indices_2dgs);

    m.def("projection_ut_3dgs_fused", &gsplat::projection_ut_3dgs_fused);
    m.def("rasterize_to_pixels_from_world_3dgs_fwd", &gsplat::rasterize_to_pixels_from_world_3dgs_fwd);
    m.def("rasterize_to_pixels_from_world_3dgs_bwd", &gsplat::rasterize_to_pixels_from_world_3dgs_bwd);

    // Cameras from 3DGUT
    py::enum_<ShutterType>(m, "ShutterType")
        .value("ROLLING_TOP_TO_BOTTOM", ShutterType::ROLLING_TOP_TO_BOTTOM)
        .value("ROLLING_LEFT_TO_RIGHT", ShutterType::ROLLING_LEFT_TO_RIGHT)
        .value("ROLLING_BOTTOM_TO_TOP", ShutterType::ROLLING_BOTTOM_TO_TOP)
        .value("ROLLING_RIGHT_TO_LEFT", ShutterType::ROLLING_RIGHT_TO_LEFT)
        .value("GLOBAL", ShutterType::GLOBAL)
        .export_values();

    py::class_<UnscentedTransformParameters>(m, "UnscentedTransformParameters")
        .def(py::init<>())
        .def_readwrite("alpha", &UnscentedTransformParameters::alpha)
        .def_readwrite("beta", &UnscentedTransformParameters::beta)
        .def_readwrite("kappa", &UnscentedTransformParameters::kappa)
        .def_readwrite("in_image_margin_factor", &UnscentedTransformParameters::in_image_margin_factor)
        .def_readwrite("require_all_sigma_points_valid", &UnscentedTransformParameters::require_all_sigma_points_valid);

    // FTheta Camera support
    py::enum_<FThetaCameraDistortionParameters::PolynomialType>(m, "FThetaPolynomialType")
        .value("PIXELDIST_TO_ANGLE", FThetaCameraDistortionParameters::PolynomialType::PIXELDIST_TO_ANGLE)
        .value("ANGLE_TO_PIXELDIST", FThetaCameraDistortionParameters::PolynomialType::ANGLE_TO_PIXELDIST)
        .export_values();
    py::class_<FThetaCameraDistortionParameters>(m, "FThetaCameraDistortionParameters")
        .def(py::init<>())
        .def_readwrite("reference_poly", &FThetaCameraDistortionParameters::reference_poly)
        .def_readwrite("pixeldist_to_angle_poly", &FThetaCameraDistortionParameters::pixeldist_to_angle_poly)
        .def_readwrite("angle_to_pixeldist_poly", &FThetaCameraDistortionParameters::angle_to_pixeldist_poly)
        .def_readwrite("max_angle", &FThetaCameraDistortionParameters::max_angle)
        .def_readwrite("linear_cde", &FThetaCameraDistortionParameters::linear_cde);
}
