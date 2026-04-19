#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ins_fusion/app/realtime_fusion.h"
#include "ins_fusion/app/replay_runner.h"
#include "ins_fusion/app/short_outage_evaluator.h"

namespace py = pybind11;

PYBIND11_MODULE(ins_fusion_cpp, module) {
    using ins_fusion::app::RealtimeFusion;
    using ins_fusion::app::RealtimeFusionConfig;
    using ins_fusion::app::ReplayRunner;
    using ins_fusion::app::ReplayRunnerConfig;
    using ins_fusion::app::ShortOutageEvaluatorConfig;
    using ins_fusion::app::ShortOutageWindowResult;
    using ins_fusion::core::FilterDebugRecord;
    using ins_fusion::core::FusionInputKind;
    using ins_fusion::core::FusionHistory;
    using ins_fusion::core::FusionModeStatus;
    using ins_fusion::core::FusionOutput;
    using ins_fusion::core::GnssFix;
    using ins_fusion::core::GnssQualityLevel;
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::ForwardAccelPropagationDebug;
    using ins_fusion::core::MotionContextDebug;
    using ins_fusion::core::NavSolution;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::PolicyDecisionDebug;
    using ins_fusion::core::Quaternion;
    using ins_fusion::core::ReplayDataset;
    using ins_fusion::core::ReplayEventKind;
    using ins_fusion::core::ReplayHistory;
    using ins_fusion::core::ReplayStepResult;
    using ins_fusion::core::ScalarMeasurementDebug;
    using ins_fusion::core::StaticDetectionDebug;
    using ins_fusion::core::TiltLevelingDebug;
    using ins_fusion::core::UpdateUsageFlags;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::VectorMeasurementDebug;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    module.doc() = "Python bindings for the ins_fusion_lab C++ scaffold";

    py::enum_<GnssQualityLevel>(module, "GnssQualityLevel")
        .value("INVALID", GnssQualityLevel::kInvalid)
        .value("AUTONOMOUS", GnssQualityLevel::kAutonomous)
        .value("DIFFERENTIAL", GnssQualityLevel::kDifferential)
        .value("FLOAT_RTK", GnssQualityLevel::kFloatRtk)
        .value("FIXED_RTK", GnssQualityLevel::kFixedRtk)
        .value("UNKNOWN", GnssQualityLevel::kUnknown);

    py::enum_<ReplayEventKind>(module, "ReplayEventKind")
        .value("IMU", ReplayEventKind::kImu)
        .value("WHEEL_SPEED", ReplayEventKind::kWheelSpeed)
        .value("GNSS_POSITION", ReplayEventKind::kGnssPosition);

    py::enum_<FusionInputKind>(module, "FusionInputKind")
        .value("IMU", FusionInputKind::kImu)
        .value("WHEEL_SPEED", FusionInputKind::kWheelSpeed)
        .value("GNSS_POSITION", FusionInputKind::kGnssPosition);

    py::class_<Vector3>(module, "Vector3")
        .def(py::init<>())
        .def_readwrite("x", &Vector3::x)
        .def_readwrite("y", &Vector3::y)
        .def_readwrite("z", &Vector3::z);

    py::class_<Quaternion>(module, "Quaternion")
        .def(py::init<>())
        .def_readwrite("w", &Quaternion::w)
        .def_readwrite("x", &Quaternion::x)
        .def_readwrite("y", &Quaternion::y)
        .def_readwrite("z", &Quaternion::z);

    py::class_<ImuSample>(module, "ImuSample")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &ImuSample::timestamp_ms)
        .def_readwrite("gyro_radps", &ImuSample::gyro_radps)
        .def_readwrite("accel_mps2", &ImuSample::accel_mps2)
        .def_readwrite("valid", &ImuSample::valid);

    py::class_<WheelSpeedSample>(module, "WheelSpeedSample")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &WheelSpeedSample::timestamp_ms)
        .def_readwrite("speed_mps", &WheelSpeedSample::speed_mps)
        .def_readwrite("valid", &WheelSpeedSample::valid);

    py::class_<GnssFix>(module, "GnssFix")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &GnssFix::timestamp_ms)
        .def_readwrite("latitude_deg", &GnssFix::latitude_deg)
        .def_readwrite("longitude_deg", &GnssFix::longitude_deg)
        .def_readwrite("altitude_m", &GnssFix::altitude_m)
        .def_readwrite("speed_mps", &GnssFix::speed_mps)
        .def_readwrite("course_deg", &GnssFix::course_deg)
        .def_readwrite("hdop", &GnssFix::hdop)
        .def_readwrite("vdop", &GnssFix::vdop)
        .def_readwrite("pdop", &GnssFix::pdop)
        .def_readwrite("satellites_used", &GnssFix::satellites_used)
        .def_readwrite("snr_mean", &GnssFix::snr_mean)
        .def_readwrite("useful", &GnssFix::useful)
        .def_readwrite("quality", &GnssFix::quality);

    py::class_<LocalGnssMeasurement>(module, "LocalGnssMeasurement")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &LocalGnssMeasurement::timestamp_ms)
        .def_readwrite("position_ned_m", &LocalGnssMeasurement::position_ned_m)
        .def_readwrite("velocity_ned_mps", &LocalGnssMeasurement::velocity_ned_mps)
        .def_readwrite("has_position", &LocalGnssMeasurement::has_position)
        .def_readwrite("has_velocity", &LocalGnssMeasurement::has_velocity)
        .def_readwrite("useful", &LocalGnssMeasurement::useful)
        .def_readwrite("hdop", &LocalGnssMeasurement::hdop)
        .def_readwrite("satellites_used", &LocalGnssMeasurement::satellites_used)
        .def_readwrite("quality", &LocalGnssMeasurement::quality);

    py::class_<NominalState3D>(module, "NominalState3D")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &NominalState3D::timestamp_ms)
        .def_readwrite("position_ned_m", &NominalState3D::position_ned_m)
        .def_readwrite("velocity_ned_mps", &NominalState3D::velocity_ned_mps)
        .def_readwrite("q_nb", &NominalState3D::q_nb)
        .def_readwrite("gyro_bias_radps", &NominalState3D::gyro_bias_radps)
        .def_readwrite("accel_bias_mps2", &NominalState3D::accel_bias_mps2)
        .def_property(
            "gyro_bias_z_radps",
            [](const NominalState3D& state) {
                return state.gyro_bias_radps.z;
            },
            [](NominalState3D& state, double value) {
                state.gyro_bias_radps.z = value;
            }
        )
        .def_readwrite("odo_scale", &NominalState3D::odo_scale)
        .def_readwrite("yaw_mount_residual_rad", &NominalState3D::yaw_mount_residual_rad)
        .def_readwrite("lever_arm_x_m", &NominalState3D::lever_arm_x_m)
        .def_readwrite("lever_arm_y_m", &NominalState3D::lever_arm_y_m)
        .def_readwrite(
            "device_to_gnss_antenna_x_m",
            &NominalState3D::device_to_gnss_antenna_x_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_y_m",
            &NominalState3D::device_to_gnss_antenna_y_m
        )
        .def_readwrite("initialized", &NominalState3D::initialized);

    py::class_<UpdateUsageFlags>(module, "UpdateUsageFlags")
        .def(py::init<>())
        .def_readwrite("imu_propagated", &UpdateUsageFlags::imu_propagated)
        .def_readwrite("wheel_applied", &UpdateUsageFlags::wheel_applied)
        .def_readwrite("gnss_position_applied", &UpdateUsageFlags::gnss_position_applied)
        .def_readwrite("gnss_velocity_applied", &UpdateUsageFlags::gnss_velocity_applied)
        .def_readwrite("gnss_course_applied", &UpdateUsageFlags::gnss_course_applied)
        .def_readwrite("nhc_applied", &UpdateUsageFlags::nhc_applied)
        .def_readwrite("static_zero_applied", &UpdateUsageFlags::static_zero_applied)
        .def_readwrite("measurement_rejected", &UpdateUsageFlags::measurement_rejected);

    py::class_<ScalarMeasurementDebug>(module, "ScalarMeasurementDebug")
        .def(py::init<>())
        .def_readwrite("attempted", &ScalarMeasurementDebug::attempted)
        .def_readwrite("accepted", &ScalarMeasurementDebug::accepted)
        .def_readwrite("measured", &ScalarMeasurementDebug::measured)
        .def_readwrite("predicted", &ScalarMeasurementDebug::predicted)
        .def_readwrite("innovation", &ScalarMeasurementDebug::innovation)
        .def_readwrite("nis", &ScalarMeasurementDebug::nis)
        .def_readwrite("gate", &ScalarMeasurementDebug::gate);

    py::class_<VectorMeasurementDebug>(module, "VectorMeasurementDebug")
        .def(py::init<>())
        .def_readwrite("attempted", &VectorMeasurementDebug::attempted)
        .def_readwrite("accepted", &VectorMeasurementDebug::accepted)
        .def_readwrite("measured", &VectorMeasurementDebug::measured)
        .def_readwrite("predicted", &VectorMeasurementDebug::predicted)
        .def_readwrite("innovation", &VectorMeasurementDebug::innovation)
        .def_readwrite("correction_dx", &VectorMeasurementDebug::correction_dx)
        .def_readwrite("nis", &VectorMeasurementDebug::nis)
        .def_readwrite("gate", &VectorMeasurementDebug::gate);

    py::class_<StaticDetectionDebug>(module, "StaticDetectionDebug")
        .def(py::init<>())
        .def_readwrite("detected", &StaticDetectionDebug::detected)
        .def_readwrite("wheel_speed_mps", &StaticDetectionDebug::wheel_speed_mps)
        .def_readwrite("accel_abs_error_mps2", &StaticDetectionDebug::accel_abs_error_mps2)
        .def_readwrite("gyro_abs_radps", &StaticDetectionDebug::gyro_abs_radps);

    py::class_<TiltLevelingDebug>(module, "TiltLevelingDebug")
        .def(py::init<>())
        .def_readwrite("candidate", &TiltLevelingDebug::candidate)
        .def_readwrite("applied", &TiltLevelingDebug::applied)
        .def_readwrite("accel_abs_error_mps2", &TiltLevelingDebug::accel_abs_error_mps2)
        .def_readwrite("gyro_abs_radps", &TiltLevelingDebug::gyro_abs_radps)
        .def_readwrite("nis", &TiltLevelingDebug::nis)
        .def_readwrite("gate", &TiltLevelingDebug::gate);

    py::class_<ForwardAccelPropagationDebug>(module, "ForwardAccelPropagationDebug")
        .def(py::init<>())
        .def_readwrite("candidate", &ForwardAccelPropagationDebug::candidate)
        .def_readwrite("applied", &ForwardAccelPropagationDebug::applied)
        .def_readwrite("wheel_age_s", &ForwardAccelPropagationDebug::wheel_age_s)
        .def_readwrite(
            "forward_linear_accel_mps2",
            &ForwardAccelPropagationDebug::forward_linear_accel_mps2
        );

    py::class_<MotionContextDebug>(module, "MotionContextDebug")
        .def(py::init<>())
        .def_readwrite("gnss_outage_active", &MotionContextDebug::gnss_outage_active)
        .def_readwrite("static_candidate", &MotionContextDebug::static_candidate)
        .def_readwrite(
            "low_dynamic_tilt_candidate",
            &MotionContextDebug::low_dynamic_tilt_candidate
        )
        .def_readwrite("high_dynamic_turn", &MotionContextDebug::high_dynamic_turn)
        .def_readwrite(
            "nhc_outage_initial_hold_active",
            &MotionContextDebug::nhc_outage_initial_hold_active
        )
        .def_readwrite("gnss_outage_duration_s", &MotionContextDebug::gnss_outage_duration_s)
        .def_readwrite("wheel_speed_mps", &MotionContextDebug::wheel_speed_mps)
        .def_readwrite("effective_speed_mps", &MotionContextDebug::effective_speed_mps)
        .def_readwrite("accel_abs_error_mps2", &MotionContextDebug::accel_abs_error_mps2)
        .def_readwrite(
            "longitudinal_accel_mps2",
            &MotionContextDebug::longitudinal_accel_mps2
        )
        .def_readwrite("lateral_accel_mps2", &MotionContextDebug::lateral_accel_mps2)
        .def_readwrite("vertical_accel_mps2", &MotionContextDebug::vertical_accel_mps2)
        .def_readwrite("gyro_abs_radps", &MotionContextDebug::gyro_abs_radps)
        .def_readwrite("yaw_rate_radps", &MotionContextDebug::yaw_rate_radps);

    py::class_<PolicyDecisionDebug>(module, "PolicyDecisionDebug")
        .def(py::init<>())
        .def_readwrite("allow_nhc", &PolicyDecisionDebug::allow_nhc)
        .def_readwrite("allow_tilt_leveling", &PolicyDecisionDebug::allow_tilt_leveling)
        .def_readwrite("nhc_lateral_noise_scale", &PolicyDecisionDebug::nhc_lateral_noise_scale)
        .def_readwrite("nhc_vertical_noise_scale", &PolicyDecisionDebug::nhc_vertical_noise_scale);

    py::class_<FilterDebugRecord>(module, "FilterDebugRecord")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &FilterDebugRecord::timestamp_ms)
        .def_readwrite("event_kind", &FilterDebugRecord::event_kind)
        .def_readwrite("covariance_diag", &FilterDebugRecord::covariance_diag)
        .def_readwrite("current_forward_speed_mps", &FilterDebugRecord::current_forward_speed_mps)
        .def_readwrite("current_lateral_speed_mps", &FilterDebugRecord::current_lateral_speed_mps)
        .def_readwrite("current_vertical_speed_mps", &FilterDebugRecord::current_vertical_speed_mps)
        .def_readwrite(
            "current_vehicle_reference_position_ned_m",
            &FilterDebugRecord::current_vehicle_reference_position_ned_m
        )
        .def_readwrite(
            "current_vehicle_reference_velocity_ned_mps",
            &FilterDebugRecord::current_vehicle_reference_velocity_ned_mps
        )
        .def_readwrite("imu_body_gyro_radps", &FilterDebugRecord::imu_body_gyro_radps)
        .def_readwrite("imu_body_accel_mps2", &FilterDebugRecord::imu_body_accel_mps2)
        .def_readwrite("static_detection", &FilterDebugRecord::static_detection)
        .def_readwrite("tilt_leveling", &FilterDebugRecord::tilt_leveling)
        .def_readwrite(
            "forward_accel_propagation",
            &FilterDebugRecord::forward_accel_propagation
        )
        .def_readwrite("motion_context", &FilterDebugRecord::motion_context)
        .def_readwrite("policy_decision", &FilterDebugRecord::policy_decision)
        .def_readwrite("gnss_position", &FilterDebugRecord::gnss_position)
        .def_readwrite("gnss_velocity", &FilterDebugRecord::gnss_velocity)
        .def_readwrite("nhc_velocity", &FilterDebugRecord::nhc_velocity)
        .def_readwrite("gnss_course", &FilterDebugRecord::gnss_course)
        .def_readwrite("wheel_speed", &FilterDebugRecord::wheel_speed)
        .def_readwrite("static_zero_velocity", &FilterDebugRecord::static_zero_velocity)
        .def_readwrite("static_gyro_bias", &FilterDebugRecord::static_gyro_bias)
        .def_readwrite("static_tilt", &FilterDebugRecord::static_tilt);

    py::class_<ReplayStepResult>(module, "ReplayStepResult")
        .def(py::init<>())
        .def_readwrite("event_timestamp_ms", &ReplayStepResult::event_timestamp_ms)
        .def_readwrite("event_kind", &ReplayStepResult::event_kind)
        .def_readwrite("state", &ReplayStepResult::state)
        .def_readwrite("flags", &ReplayStepResult::flags)
        .def_readwrite("debug", &ReplayStepResult::debug)
        .def_readwrite("note", &ReplayStepResult::note);

    py::class_<ReplayHistory>(module, "ReplayHistory")
        .def(py::init<>())
        .def_readwrite("steps", &ReplayHistory::steps);

    py::class_<NavSolution>(module, "NavSolution")
        .def(py::init<>())
        .def_readwrite("timestamp_ms", &NavSolution::timestamp_ms)
        .def_readwrite("position_ned_m", &NavSolution::position_ned_m)
        .def_readwrite("velocity_ned_mps", &NavSolution::velocity_ned_mps)
        .def_readwrite(
            "vehicle_reference_position_ned_m",
            &NavSolution::vehicle_reference_position_ned_m
        )
        .def_readwrite(
            "vehicle_reference_velocity_ned_mps",
            &NavSolution::vehicle_reference_velocity_ned_mps
        )
        .def_readwrite("q_nb", &NavSolution::q_nb)
        .def_readwrite("roll_rad", &NavSolution::roll_rad)
        .def_readwrite("pitch_rad", &NavSolution::pitch_rad)
        .def_readwrite("yaw_rad", &NavSolution::yaw_rad)
        .def_readwrite("forward_speed_mps", &NavSolution::forward_speed_mps)
        .def_readwrite("lateral_speed_mps", &NavSolution::lateral_speed_mps)
        .def_readwrite("vertical_speed_mps", &NavSolution::vertical_speed_mps)
        .def_readwrite("initialized", &NavSolution::initialized);

    py::class_<FusionModeStatus>(module, "FusionModeStatus")
        .def(py::init<>())
        .def_readwrite("gnss_outage_active", &FusionModeStatus::gnss_outage_active)
        .def_readwrite("static_candidate", &FusionModeStatus::static_candidate)
        .def_readwrite(
            "low_dynamic_tilt_candidate",
            &FusionModeStatus::low_dynamic_tilt_candidate
        )
        .def_readwrite("high_dynamic_turn", &FusionModeStatus::high_dynamic_turn)
        .def_readwrite(
            "nhc_outage_initial_hold_active",
            &FusionModeStatus::nhc_outage_initial_hold_active
        )
        .def_readwrite("allow_nhc", &FusionModeStatus::allow_nhc)
        .def_readwrite("allow_tilt_leveling", &FusionModeStatus::allow_tilt_leveling)
        .def_readwrite(
            "yaw_mount_residual_candidate",
            &FusionModeStatus::yaw_mount_residual_candidate
        )
        .def_readwrite(
            "yaw_mount_residual_valid",
            &FusionModeStatus::yaw_mount_residual_valid
        )
        .def_readwrite(
            "yaw_mount_residual_consecutive_hits",
            &FusionModeStatus::yaw_mount_residual_consecutive_hits
        )
        .def_readwrite(
            "yaw_mount_residual_estimate_rad",
            &FusionModeStatus::yaw_mount_residual_estimate_rad
        )
        .def_readwrite(
            "yaw_mount_feedback_active",
            &FusionModeStatus::yaw_mount_feedback_active
        )
        .def_readwrite(
            "yaw_mount_feedback_rad",
            &FusionModeStatus::yaw_mount_feedback_rad
        )
        .def_readwrite(
            "yaw_mount_feedback_age_s",
            &FusionModeStatus::yaw_mount_feedback_age_s
        )
        .def_readwrite(
            "yaw_mount_state_rad",
            &FusionModeStatus::yaw_mount_state_rad
        )
        .def_readwrite(
            "yaw_mount_state_std_rad",
            &FusionModeStatus::yaw_mount_state_std_rad
        )
        .def_readwrite(
            "lever_arm_x_state_m",
            &FusionModeStatus::lever_arm_x_state_m
        )
        .def_readwrite(
            "lever_arm_y_state_m",
            &FusionModeStatus::lever_arm_y_state_m
        )
        .def_readwrite(
            "lever_arm_x_state_std_m",
            &FusionModeStatus::lever_arm_x_state_std_m
        )
        .def_readwrite(
            "lever_arm_y_state_std_m",
            &FusionModeStatus::lever_arm_y_state_std_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_x_state_m",
            &FusionModeStatus::device_to_gnss_antenna_x_state_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_y_state_m",
            &FusionModeStatus::device_to_gnss_antenna_y_state_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_x_state_std_m",
            &FusionModeStatus::device_to_gnss_antenna_x_state_std_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_y_state_std_m",
            &FusionModeStatus::device_to_gnss_antenna_y_state_std_m
        );

    py::class_<FusionOutput>(module, "FusionOutput")
        .def(py::init<>())
        .def_readwrite("input_kind", &FusionOutput::input_kind)
        .def_readwrite("solution", &FusionOutput::solution)
        .def_readwrite("mode", &FusionOutput::mode)
        .def_readwrite("flags", &FusionOutput::flags)
        .def_readwrite("debug", &FusionOutput::debug)
        .def_readwrite("note", &FusionOutput::note);

    py::class_<FusionHistory>(module, "FusionHistory")
        .def(py::init<>())
        .def_readwrite("outputs", &FusionHistory::outputs);

    py::class_<ReplayDataset>(module, "ReplayDataset")
        .def(py::init<>())
        .def_readwrite("imu_samples", &ReplayDataset::imu_samples)
        .def_readwrite("wheel_speed_samples", &ReplayDataset::wheel_speed_samples)
        .def_readwrite("gnss_fixes", &ReplayDataset::gnss_fixes)
        .def_readwrite("local_gnss_measurements", &ReplayDataset::local_gnss_measurements);

    py::class_<RealtimeFusionConfig>(module, "RealtimeFusionConfig")
        .def(py::init<>())
        .def_readwrite("filter", &RealtimeFusionConfig::filter)
        .def_readwrite("enable_gnss_position_update", &RealtimeFusionConfig::enable_gnss_position_update)
        .def_readwrite("enable_wheel_speed_update", &RealtimeFusionConfig::enable_wheel_speed_update)
        .def_readwrite("enable_nhc", &RealtimeFusionConfig::enable_nhc)
        .def_readwrite("enable_static_constraint", &RealtimeFusionConfig::enable_static_constraint)
        .def_readwrite(
            "enable_yaw_mount_residual_estimator",
            &RealtimeFusionConfig::enable_yaw_mount_residual_estimator
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_min_speed_mps",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_min_speed_mps
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_max_abs_yaw_rate_radps",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_max_abs_yaw_rate_radps
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_max_abs_lateral_accel_mps2",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_max_abs_lateral_accel_mps2
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_max_abs_course_innovation_rad",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_max_abs_course_innovation_rad
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_max_speed_diff_mps",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_max_speed_diff_mps
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_alpha",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_alpha
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_min_consecutive_hits",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_min_consecutive_hits
        )
        .def_readwrite(
            "yaw_mount_residual_estimator_max_abs_estimate_rad",
            &RealtimeFusionConfig::yaw_mount_residual_estimator_max_abs_estimate_rad
        )
        .def_readwrite(
            "enable_yaw_mount_residual_feedback",
            &RealtimeFusionConfig::enable_yaw_mount_residual_feedback
        )
        .def_readwrite(
            "yaw_mount_residual_feedback_scale",
            &RealtimeFusionConfig::yaw_mount_residual_feedback_scale
        )
        .def_readwrite(
            "yaw_mount_residual_feedback_alpha",
            &RealtimeFusionConfig::yaw_mount_residual_feedback_alpha
        )
        .def_readwrite(
            "yaw_mount_residual_feedback_max_abs_rad",
            &RealtimeFusionConfig::yaw_mount_residual_feedback_max_abs_rad
        )
        .def_readwrite(
            "yaw_mount_residual_feedback_max_age_s",
            &RealtimeFusionConfig::yaw_mount_residual_feedback_max_age_s
        );

    py::class_<VehicleEskf3DConfig>(module, "VehicleEskf3DConfig")
        .def(py::init<>())
        .def_readwrite("initial_gyro_bias_z_radps", &VehicleEskf3DConfig::initial_gyro_bias_z_radps)
        .def_readwrite("initial_odo_scale", &VehicleEskf3DConfig::initial_odo_scale)
        .def_readwrite("max_prediction_dt_s", &VehicleEskf3DConfig::max_prediction_dt_s)
        .def_readwrite("wheel_reject_speed_mps", &VehicleEskf3DConfig::wheel_reject_speed_mps)
        .def_readwrite("gnss_position_blend", &VehicleEskf3DConfig::gnss_position_blend)
        .def_readwrite("static_speed_threshold_mps", &VehicleEskf3DConfig::static_speed_threshold_mps)
        .def_readwrite("static_accel_abs_error_mps2", &VehicleEskf3DConfig::static_accel_abs_error_mps2)
        .def_readwrite("static_gyro_threshold_radps", &VehicleEskf3DConfig::static_gyro_threshold_radps)
        .def_readwrite("gravity_mps2", &VehicleEskf3DConfig::gravity_mps2)
        .def_readwrite("imu_to_vehicle_roll_rad", &VehicleEskf3DConfig::imu_to_vehicle_roll_rad)
        .def_readwrite("imu_to_vehicle_pitch_rad", &VehicleEskf3DConfig::imu_to_vehicle_pitch_rad)
        .def_readwrite("imu_to_vehicle_yaw_rad", &VehicleEskf3DConfig::imu_to_vehicle_yaw_rad)
        .def_readwrite(
            "enable_yaw_mount_residual_state",
            &VehicleEskf3DConfig::enable_yaw_mount_residual_state
        )
        .def_readwrite(
            "max_abs_yaw_mount_residual_rad",
            &VehicleEskf3DConfig::max_abs_yaw_mount_residual_rad
        )
        .def_readwrite(
            "preserve_yaw_mount_residual_on_gnss_reacquire_reset",
            &VehicleEskf3DConfig::preserve_yaw_mount_residual_on_gnss_reacquire_reset
        )
        .def_readwrite(
            "enable_vehicle_reference_lever_arm_compensation",
            &VehicleEskf3DConfig::enable_vehicle_reference_lever_arm_compensation
        )
        .def_readwrite(
            "enable_gnss_position_vehicle_reference_measurement",
            &VehicleEskf3DConfig::enable_gnss_position_vehicle_reference_measurement
        )
        .def_readwrite(
            "enable_gnss_position_external_antenna_measurement",
            &VehicleEskf3DConfig::enable_gnss_position_external_antenna_measurement
        )
        .def_readwrite(
            "enable_gnss_velocity_vehicle_reference_measurement",
            &VehicleEskf3DConfig::enable_gnss_velocity_vehicle_reference_measurement
        )
        .def_readwrite(
            "enable_gnss_velocity_external_antenna_measurement",
            &VehicleEskf3DConfig::enable_gnss_velocity_external_antenna_measurement
        )
        .def_readwrite(
            "enable_vehicle_reference_lever_arm_xy_state",
            &VehicleEskf3DConfig::enable_vehicle_reference_lever_arm_xy_state
        )
        .def_readwrite("vehicle_ref_to_imu_x_m", &VehicleEskf3DConfig::vehicle_ref_to_imu_x_m)
        .def_readwrite("vehicle_ref_to_imu_y_m", &VehicleEskf3DConfig::vehicle_ref_to_imu_y_m)
        .def_readwrite("vehicle_ref_to_imu_z_m", &VehicleEskf3DConfig::vehicle_ref_to_imu_z_m)
        .def_readwrite(
            "device_to_gnss_antenna_x_m",
            &VehicleEskf3DConfig::device_to_gnss_antenna_x_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_y_m",
            &VehicleEskf3DConfig::device_to_gnss_antenna_y_m
        )
        .def_readwrite(
            "device_to_gnss_antenna_z_m",
            &VehicleEskf3DConfig::device_to_gnss_antenna_z_m
        )
        .def_readwrite(
            "enable_device_to_gnss_antenna_xy_state",
            &VehicleEskf3DConfig::enable_device_to_gnss_antenna_xy_state
        )
        .def_readwrite(
            "enable_gnss_position_external_antenna_xy_state_update",
            &VehicleEskf3DConfig::enable_gnss_position_external_antenna_xy_state_update
        )
        .def_readwrite(
            "device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps",
            &VehicleEskf3DConfig::device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps
        )
        .def_readwrite(
            "preserve_device_to_gnss_antenna_xy_state_on_gnss_reacquire_reset",
            &VehicleEskf3DConfig::preserve_device_to_gnss_antenna_xy_state_on_gnss_reacquire_reset
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_min_consecutive_fixes",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_min_consecutive_fixes
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_max_hdop",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_max_hdop
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_min_satellites",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_min_satellites
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_min_speed_mps",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_min_speed_mps
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_max_velocity_nis_preview",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_max_velocity_nis_preview
        )
        .def_readwrite(
            "gnss_position_external_antenna_xy_state_max_course_nis_preview",
            &VehicleEskf3DConfig::gnss_position_external_antenna_xy_state_max_course_nis_preview
        )
        .def_readwrite(
            "vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps",
            &VehicleEskf3DConfig::vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps
        )
        .def_readwrite(
            "preserve_vehicle_reference_lever_arm_xy_state_on_gnss_reacquire_reset",
            &VehicleEskf3DConfig::preserve_vehicle_reference_lever_arm_xy_state_on_gnss_reacquire_reset
        )
        .def_readwrite(
            "enable_vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_gate",
            &VehicleEskf3DConfig::enable_vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_gate
        )
        .def_readwrite(
            "vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_nis",
            &VehicleEskf3DConfig::vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_nis
        )
        .def_readwrite(
            "vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_age_s",
            &VehicleEskf3DConfig::vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_age_s
        )
        .def_readwrite(
            "enable_full_3d_nominal_attitude",
            &VehicleEskf3DConfig::enable_full_3d_nominal_attitude
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_propagation",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_propagation
        )
        .def_readwrite("enable_tilt_leveling", &VehicleEskf3DConfig::enable_tilt_leveling)
        .def_readwrite(
            "tilt_leveling_accel_abs_error_mps2",
            &VehicleEskf3DConfig::tilt_leveling_accel_abs_error_mps2
        )
        .def_readwrite(
            "tilt_leveling_longitudinal_accel_threshold_mps2",
            &VehicleEskf3DConfig::tilt_leveling_longitudinal_accel_threshold_mps2
        )
        .def_readwrite(
            "tilt_leveling_lateral_accel_threshold_mps2",
            &VehicleEskf3DConfig::tilt_leveling_lateral_accel_threshold_mps2
        )
        .def_readwrite(
            "tilt_leveling_gyro_abs_threshold_radps",
            &VehicleEskf3DConfig::tilt_leveling_gyro_abs_threshold_radps
        )
        .def_readwrite(
            "tilt_leveling_time_constant_s",
            &VehicleEskf3DConfig::tilt_leveling_time_constant_s
        )
        .def_readwrite("tilt_leveling_std_rad", &VehicleEskf3DConfig::tilt_leveling_std_rad)
        .def_readwrite("tilt_leveling_nis_gate", &VehicleEskf3DConfig::tilt_leveling_nis_gate)
        .def_readwrite(
            "enable_tilt_leveling_only_when_gnss_available",
            &VehicleEskf3DConfig::enable_tilt_leveling_only_when_gnss_available
        )
        .def_readwrite(
            "lateral_velocity_decay_time_constant_s",
            &VehicleEskf3DConfig::lateral_velocity_decay_time_constant_s
        )
        .def_readwrite(
            "vertical_velocity_decay_time_constant_s",
            &VehicleEskf3DConfig::vertical_velocity_decay_time_constant_s
        )
        .def_readwrite(
            "enable_forward_accel_propagation",
            &VehicleEskf3DConfig::enable_forward_accel_propagation
        )
        .def_readwrite(
            "forward_accel_propagation_max_wheel_age_s",
            &VehicleEskf3DConfig::forward_accel_propagation_max_wheel_age_s
        )
        .def_readwrite(
            "forward_accel_propagation_min_speed_mps",
            &VehicleEskf3DConfig::forward_accel_propagation_min_speed_mps
        )
        .def_readwrite(
            "forward_accel_propagation_max_abs_accel_mps2",
            &VehicleEskf3DConfig::forward_accel_propagation_max_abs_accel_mps2
        )
        .def_readwrite("initial_position_std_m", &VehicleEskf3DConfig::initial_position_std_m)
        .def_readwrite("initial_velocity_std_mps", &VehicleEskf3DConfig::initial_velocity_std_mps)
        .def_readwrite("initial_attitude_std_rad", &VehicleEskf3DConfig::initial_attitude_std_rad)
        .def_readwrite("initial_bgz_std_radps", &VehicleEskf3DConfig::initial_bgz_std_radps)
        .def_readwrite("initial_ba_std_mps2", &VehicleEskf3DConfig::initial_ba_std_mps2)
        .def_readwrite("initial_odo_scale_std", &VehicleEskf3DConfig::initial_odo_scale_std)
        .def_readwrite(
            "initial_yaw_mount_residual_std_rad",
            &VehicleEskf3DConfig::initial_yaw_mount_residual_std_rad
        )
        .def_readwrite(
            "initial_lever_arm_xy_std_m",
            &VehicleEskf3DConfig::initial_lever_arm_xy_std_m
        )
        .def_readwrite(
            "initial_device_to_gnss_antenna_xy_std_m",
            &VehicleEskf3DConfig::initial_device_to_gnss_antenna_xy_std_m
        )
        .def_readwrite("process_position_std_m", &VehicleEskf3DConfig::process_position_std_m)
        .def_readwrite("process_velocity_std_mps", &VehicleEskf3DConfig::process_velocity_std_mps)
        .def_readwrite("process_attitude_std_rad", &VehicleEskf3DConfig::process_attitude_std_rad)
        .def_readwrite("process_bgz_std_radps", &VehicleEskf3DConfig::process_bgz_std_radps)
        .def_readwrite("process_ba_std_mps2", &VehicleEskf3DConfig::process_ba_std_mps2)
        .def_readwrite("process_odo_scale_std", &VehicleEskf3DConfig::process_odo_scale_std)
        .def_readwrite(
            "process_yaw_mount_residual_std_rad",
            &VehicleEskf3DConfig::process_yaw_mount_residual_std_rad
        )
        .def_readwrite(
            "process_lever_arm_xy_std_m",
            &VehicleEskf3DConfig::process_lever_arm_xy_std_m
        )
        .def_readwrite(
            "process_device_to_gnss_antenna_xy_std_m",
            &VehicleEskf3DConfig::process_device_to_gnss_antenna_xy_std_m
        )
        .def_readwrite("gnss_position_std_m", &VehicleEskf3DConfig::gnss_position_std_m)
        .def_readwrite("gnss_velocity_std_mps", &VehicleEskf3DConfig::gnss_velocity_std_mps)
        .def_readwrite("gnss_course_std_rad", &VehicleEskf3DConfig::gnss_course_std_rad)
        .def_readwrite(
            "enable_gnss_position_alignment_assist",
            &VehicleEskf3DConfig::enable_gnss_position_alignment_assist
        )
        .def_readwrite(
            "gnss_position_alignment_innovation_threshold_m",
            &VehicleEskf3DConfig::gnss_position_alignment_innovation_threshold_m
        )
        .def_readwrite(
            "gnss_position_alignment_velocity_nis_threshold",
            &VehicleEskf3DConfig::gnss_position_alignment_velocity_nis_threshold
        )
        .def_readwrite(
            "gnss_position_alignment_course_nis_threshold",
            &VehicleEskf3DConfig::gnss_position_alignment_course_nis_threshold
        )
        .def_readwrite(
            "gnss_position_alignment_min_consecutive_fixes",
            &VehicleEskf3DConfig::gnss_position_alignment_min_consecutive_fixes
        )
        .def_readwrite(
            "gnss_position_alignment_position_std_scale",
            &VehicleEskf3DConfig::gnss_position_alignment_position_std_scale
        )
        .def_readwrite(
            "gnss_position_alignment_max_hdop",
            &VehicleEskf3DConfig::gnss_position_alignment_max_hdop
        )
        .def_readwrite(
            "gnss_position_alignment_min_satellites",
            &VehicleEskf3DConfig::gnss_position_alignment_min_satellites
        )
        .def_readwrite(
            "enable_gnss_position_alignment_assist_without_course",
            &VehicleEskf3DConfig::enable_gnss_position_alignment_assist_without_course
        )
        .def_readwrite(
            "gnss_position_alignment_without_course_min_speed_mps",
            &VehicleEskf3DConfig::gnss_position_alignment_without_course_min_speed_mps
        )
        .def_readwrite(
            "gnss_position_alignment_without_course_max_speed_mps",
            &VehicleEskf3DConfig::gnss_position_alignment_without_course_max_speed_mps
        )
        .def_readwrite(
            "gnss_position_alignment_without_course_min_consecutive_fixes",
            &VehicleEskf3DConfig::gnss_position_alignment_without_course_min_consecutive_fixes
        )
        .def_readwrite(
            "gnss_position_alignment_without_course_position_std_scale",
            &VehicleEskf3DConfig::gnss_position_alignment_without_course_position_std_scale
        )
        .def_readwrite(
            "enable_gnss_position_alignment_assist_near_static",
            &VehicleEskf3DConfig::enable_gnss_position_alignment_assist_near_static
        )
        .def_readwrite(
            "gnss_position_alignment_near_static_max_speed_mps",
            &VehicleEskf3DConfig::gnss_position_alignment_near_static_max_speed_mps
        )
        .def_readwrite(
            "gnss_position_alignment_near_static_min_consecutive_fixes",
            &VehicleEskf3DConfig::gnss_position_alignment_near_static_min_consecutive_fixes
        )
        .def_readwrite(
            "gnss_position_alignment_near_static_position_std_scale",
            &VehicleEskf3DConfig::gnss_position_alignment_near_static_position_std_scale
        )
        .def_readwrite(
            "enable_gnss_odo_scale_protection",
            &VehicleEskf3DConfig::enable_gnss_odo_scale_protection
        )
        .def_readwrite(
            "enable_gnss_course_yaw_only_update",
            &VehicleEskf3DConfig::enable_gnss_course_yaw_only_update
        )
        .def_readwrite("wheel_speed_std_mps", &VehicleEskf3DConfig::wheel_speed_std_mps)
        .def_readwrite("static_velocity_std_mps", &VehicleEskf3DConfig::static_velocity_std_mps)
        .def_readwrite("static_gyro_bias_std_radps", &VehicleEskf3DConfig::static_gyro_bias_std_radps)
        .def_readwrite("enable_static_tilt_update", &VehicleEskf3DConfig::enable_static_tilt_update)
        .def_readwrite("static_tilt_std_rad", &VehicleEskf3DConfig::static_tilt_std_rad)
        .def_readwrite(
            "static_tilt_min_update_interval_s",
            &VehicleEskf3DConfig::static_tilt_min_update_interval_s
        )
        .def_readwrite(
            "static_tilt_min_static_duration_s",
            &VehicleEskf3DConfig::static_tilt_min_static_duration_s
        )
        .def_readwrite(
            "enable_static_tilt_hard_reset",
            &VehicleEskf3DConfig::enable_static_tilt_hard_reset
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_measurement_correction",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_measurement_correction
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_wheel_measurement_correction",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_wheel_measurement_correction
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_wheel_theta_measurement_correction",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_wheel_theta_measurement_correction
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction
        )
        .def_readwrite(
            "enable_xy_gyro_tilt_nhc_measurement_correction",
            &VehicleEskf3DConfig::enable_xy_gyro_tilt_nhc_measurement_correction
        )
        .def_readwrite("enable_static_gyro_bias_blend", &VehicleEskf3DConfig::enable_static_gyro_bias_blend)
        .def_readwrite("static_gyro_bias_blend_alpha", &VehicleEskf3DConfig::static_gyro_bias_blend_alpha)
        .def_readwrite("nhc_lateral_velocity_std_mps", &VehicleEskf3DConfig::nhc_lateral_velocity_std_mps)
        .def_readwrite("nhc_vertical_velocity_std_mps", &VehicleEskf3DConfig::nhc_vertical_velocity_std_mps)
        .def_readwrite("enable_nhc_adaptive_noise", &VehicleEskf3DConfig::enable_nhc_adaptive_noise)
        .def_readwrite("nhc_adaptive_gyro_z_ref_radps", &VehicleEskf3DConfig::nhc_adaptive_gyro_z_ref_radps)
        .def_readwrite(
            "nhc_adaptive_lateral_accel_ref_mps2",
            &VehicleEskf3DConfig::nhc_adaptive_lateral_accel_ref_mps2
        )
        .def_readwrite("nhc_adaptive_noise_scale_max", &VehicleEskf3DConfig::nhc_adaptive_noise_scale_max)
        .def_readwrite("enable_nhc_motion_gate", &VehicleEskf3DConfig::enable_nhc_motion_gate)
        .def_readwrite(
            "nhc_motion_gate_max_gyro_z_radps",
            &VehicleEskf3DConfig::nhc_motion_gate_max_gyro_z_radps
        )
        .def_readwrite(
            "nhc_motion_gate_max_lateral_accel_mps2",
            &VehicleEskf3DConfig::nhc_motion_gate_max_lateral_accel_mps2
        )
        .def_readwrite(
            "enable_nhc_relax_lateral_when_gnss_available",
            &VehicleEskf3DConfig::enable_nhc_relax_lateral_when_gnss_available
        )
        .def_readwrite(
            "nhc_lateral_noise_scale_when_gnss_available",
            &VehicleEskf3DConfig::nhc_lateral_noise_scale_when_gnss_available
        )
        .def_readwrite(
            "enable_nhc_outage_aware_gate",
            &VehicleEskf3DConfig::enable_nhc_outage_aware_gate
        )
        .def_readwrite(
            "nhc_outage_initial_hold_s",
            &VehicleEskf3DConfig::nhc_outage_initial_hold_s
        )
        .def_readwrite(
            "nhc_outage_noise_ramp_s",
            &VehicleEskf3DConfig::nhc_outage_noise_ramp_s
        )
        .def_readwrite(
            "nhc_outage_initial_noise_scale",
            &VehicleEskf3DConfig::nhc_outage_initial_noise_scale
        )
        .def_readwrite("gnss_position_nis_gate", &VehicleEskf3DConfig::gnss_position_nis_gate)
        .def_readwrite("gnss_velocity_nis_gate", &VehicleEskf3DConfig::gnss_velocity_nis_gate)
        .def_readwrite("gnss_course_nis_gate", &VehicleEskf3DConfig::gnss_course_nis_gate)
        .def_readwrite("wheel_speed_nis_gate", &VehicleEskf3DConfig::wheel_speed_nis_gate)
        .def_readwrite("static_velocity_nis_gate", &VehicleEskf3DConfig::static_velocity_nis_gate)
        .def_readwrite("static_gyro_nis_gate", &VehicleEskf3DConfig::static_gyro_nis_gate)
        .def_readwrite("static_tilt_nis_gate", &VehicleEskf3DConfig::static_tilt_nis_gate)
        .def_readwrite("nhc_nis_gate", &VehicleEskf3DConfig::nhc_nis_gate)
        .def_readwrite("gnss_course_init_speed_mps", &VehicleEskf3DConfig::gnss_course_init_speed_mps)
        .def_readwrite("gnss_course_update_speed_mps", &VehicleEskf3DConfig::gnss_course_update_speed_mps)
        .def_readwrite("gnss_course_max_hdop", &VehicleEskf3DConfig::gnss_course_max_hdop)
        .def_readwrite(
            "enable_gnss_outage_entry_yaw_prelock",
            &VehicleEskf3DConfig::enable_gnss_outage_entry_yaw_prelock
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_min_consecutive_fixes",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_min_consecutive_fixes
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_max_age_s",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_max_age_s
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_std_rad",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_std_rad
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_max_yaw_rate_radps",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_max_yaw_rate_radps
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_max_course_delta_rad",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_max_course_delta_rad
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_max_course_innovation_rad",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_max_course_innovation_rad
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad
        )
        .def_readwrite(
            "gnss_outage_entry_yaw_prelock_blend_alpha",
            &VehicleEskf3DConfig::gnss_outage_entry_yaw_prelock_blend_alpha
        )
        .def_readwrite(
            "enable_gnss_recovery_warmup",
            &VehicleEskf3DConfig::enable_gnss_recovery_warmup
        )
        .def_readwrite(
            "gnss_recovery_good_fix_count_threshold",
            &VehicleEskf3DConfig::gnss_recovery_good_fix_count_threshold
        )
        .def_readwrite(
            "gnss_recovery_max_hdop",
            &VehicleEskf3DConfig::gnss_recovery_max_hdop
        )
        .def_readwrite(
            "gnss_recovery_min_satellites",
            &VehicleEskf3DConfig::gnss_recovery_min_satellites
        )
        .def_readwrite(
            "enable_gnss_recovery_soft_start",
            &VehicleEskf3DConfig::enable_gnss_recovery_soft_start
        )
        .def_readwrite(
            "gnss_recovery_first_fix_position_std_scale",
            &VehicleEskf3DConfig::gnss_recovery_first_fix_position_std_scale
        )
        .def_readwrite(
            "gnss_recovery_velocity_hold_fix_count",
            &VehicleEskf3DConfig::gnss_recovery_velocity_hold_fix_count
        )
        .def_readwrite(
            "gnss_recovery_course_hold_fix_count",
            &VehicleEskf3DConfig::gnss_recovery_course_hold_fix_count
        )
        .def_readwrite(
            "gnss_recovery_release_velocity_course_position_nis_threshold",
            &VehicleEskf3DConfig::gnss_recovery_release_velocity_course_position_nis_threshold
        )
        .def_readwrite(
            "enable_gnss_recovery_confidence_release",
            &VehicleEskf3DConfig::enable_gnss_recovery_confidence_release
        )
        .def_readwrite(
            "gnss_recovery_confidence_position_nis_threshold",
            &VehicleEskf3DConfig::gnss_recovery_confidence_position_nis_threshold
        )
        .def_readwrite(
            "gnss_recovery_confidence_velocity_nis_threshold",
            &VehicleEskf3DConfig::gnss_recovery_confidence_velocity_nis_threshold
        )
        .def_readwrite(
            "gnss_recovery_confidence_course_nis_threshold",
            &VehicleEskf3DConfig::gnss_recovery_confidence_course_nis_threshold
        )
        .def_readwrite(
            "gnss_recovery_confidence_max_hdop",
            &VehicleEskf3DConfig::gnss_recovery_confidence_max_hdop
        )
        .def_readwrite(
            "gnss_recovery_confidence_min_satellites",
            &VehicleEskf3DConfig::gnss_recovery_confidence_min_satellites
        )
        .def_readwrite(
            "gnss_recovery_confidence_release_velocity_min_score",
            &VehicleEskf3DConfig::gnss_recovery_confidence_release_velocity_min_score
        )
        .def_readwrite(
            "gnss_recovery_confidence_release_course_min_score",
            &VehicleEskf3DConfig::gnss_recovery_confidence_release_course_min_score
        )
        .def_readwrite("nhc_min_speed_mps", &VehicleEskf3DConfig::nhc_min_speed_mps)
        .def_readwrite("nhc_min_update_interval_s", &VehicleEskf3DConfig::nhc_min_update_interval_s)
        .def_readwrite("enable_gnss_reacquisition", &VehicleEskf3DConfig::enable_gnss_reacquisition)
        .def_readwrite(
            "gnss_reacquire_reject_count_threshold",
            &VehicleEskf3DConfig::gnss_reacquire_reject_count_threshold
        )
        .def_readwrite(
            "gnss_reacquire_candidate_count_threshold",
            &VehicleEskf3DConfig::gnss_reacquire_candidate_count_threshold
        )
        .def_readwrite(
            "gnss_reacquire_min_speed_mps",
            &VehicleEskf3DConfig::gnss_reacquire_min_speed_mps
        )
        .def_readwrite(
            "gnss_reacquire_max_hdop",
            &VehicleEskf3DConfig::gnss_reacquire_max_hdop
        )
        .def_readwrite(
            "gnss_reacquire_min_satellites",
            &VehicleEskf3DConfig::gnss_reacquire_min_satellites
        )
        .def_readwrite(
            "gnss_reacquire_reset_covariance",
            &VehicleEskf3DConfig::gnss_reacquire_reset_covariance
        )
        .def_readwrite(
            "enable_gnss_course_reject_yaw_inflation",
            &VehicleEskf3DConfig::enable_gnss_course_reject_yaw_inflation
        )
        .def_readwrite(
            "gnss_course_reject_inflate_min_yaw_std_rad",
            &VehicleEskf3DConfig::gnss_course_reject_inflate_min_yaw_std_rad
        )
        .def_readwrite("min_odo_scale", &VehicleEskf3DConfig::min_odo_scale)
        .def_readwrite("max_odo_scale", &VehicleEskf3DConfig::max_odo_scale)
        .def_readwrite("max_abs_lever_arm_xy_m", &VehicleEskf3DConfig::max_abs_lever_arm_xy_m)
        .def_readwrite(
            "max_abs_device_to_gnss_antenna_xy_m",
            &VehicleEskf3DConfig::max_abs_device_to_gnss_antenna_xy_m
        );

    py::class_<VehicleEskf3D>(module, "VehicleEskf3D")
        .def(py::init<VehicleEskf3DConfig>(), py::arg("config") = VehicleEskf3DConfig{})
        .def("reset", &VehicleEskf3D::Reset)
        .def("initialize", &VehicleEskf3D::Initialize)
        .def("set_gnss_availability", &VehicleEskf3D::SetGnssAvailability)
        .def("predict", &VehicleEskf3D::Predict)
        .def("update_wheel_speed", &VehicleEskf3D::UpdateWheelSpeed)
        .def("update_gnss_position", &VehicleEskf3D::UpdateGnssPosition)
        .def("update_nhc_constraint", &VehicleEskf3D::UpdateNhcConstraint)
        .def("update_static_constraint", &VehicleEskf3D::UpdateStaticConstraint)
        .def_property_readonly(
            "state",
            &VehicleEskf3D::state,
            py::return_value_policy::reference_internal
        )
        .def_property_readonly("initialized", &VehicleEskf3D::initialized)
        .def_property_readonly("current_forward_speed_mps", &VehicleEskf3D::current_forward_speed_mps)
        .def_property_readonly(
            "current_vehicle_reference_position_ned_m",
            &VehicleEskf3D::current_vehicle_reference_position_ned_m
        )
        .def_property_readonly(
            "current_vehicle_reference_velocity_ned_mps",
            &VehicleEskf3D::current_vehicle_reference_velocity_ned_mps
        )
        .def(
            "covariance_diag",
            [](const VehicleEskf3D& self) {
                std::vector<double> diag;
                diag.reserve(VehicleEskf3D::kErrorStateDim);
                for (int index = 0; index < VehicleEskf3D::kErrorStateDim; ++index) {
                    diag.push_back(self.covariance()(index, index));
                }
                return diag;
            }
        )
        .def(
            "covariance_flat",
            [](const VehicleEskf3D& self) {
                std::vector<double> values;
                values.reserve(
                    static_cast<std::size_t>(VehicleEskf3D::kErrorStateDim) *
                    static_cast<std::size_t>(VehicleEskf3D::kErrorStateDim)
                );
                for (int row = 0; row < VehicleEskf3D::kErrorStateDim; ++row) {
                    for (int col = 0; col < VehicleEskf3D::kErrorStateDim; ++col) {
                        values.push_back(self.covariance()(row, col));
                    }
                }
                return values;
            }
        )
        .def(
            "set_covariance_flat",
            [](VehicleEskf3D& self, const std::vector<double>& values) {
                const std::size_t expected_size =
                    static_cast<std::size_t>(VehicleEskf3D::kErrorStateDim) *
                    static_cast<std::size_t>(VehicleEskf3D::kErrorStateDim);
                if (values.size() != expected_size) {
                    throw std::runtime_error(
                        "set_covariance_flat expects " + std::to_string(expected_size) +
                        " values"
                    );
                }

                VehicleEskf3D::ErrorMatrix covariance =
                    VehicleEskf3D::ErrorMatrix::Zero();
                std::size_t flat_index = 0;
                for (int row = 0; row < VehicleEskf3D::kErrorStateDim; ++row) {
                    for (int col = 0; col < VehicleEskf3D::kErrorStateDim; ++col) {
                        covariance(row, col) = values[flat_index++];
                    }
                }
                self.SetCovariance(covariance);
            }
        );

    py::class_<RealtimeFusion>(module, "RealtimeFusion")
        .def(py::init<RealtimeFusionConfig>(), py::arg("config") = RealtimeFusionConfig{})
        .def("reset", &RealtimeFusion::Reset)
        .def("process_imu", &RealtimeFusion::ProcessImu)
        .def("process_wheel_speed", &RealtimeFusion::ProcessWheelSpeed)
        .def("process_gnss", &RealtimeFusion::ProcessGnss)
        .def("set_gnss_availability", &RealtimeFusion::SetGnssAvailability)
        .def_property_readonly("current_solution", &RealtimeFusion::current_solution)
        .def_property_readonly("current_mode", &RealtimeFusion::current_mode);

    py::class_<ReplayRunnerConfig>(module, "ReplayRunnerConfig")
        .def(py::init<>())
        .def_readwrite("filter", &ReplayRunnerConfig::filter)
        .def_readwrite("enable_gnss_position_update", &ReplayRunnerConfig::enable_gnss_position_update)
        .def_readwrite("enable_wheel_speed_update", &ReplayRunnerConfig::enable_wheel_speed_update)
        .def_readwrite("enable_nhc", &ReplayRunnerConfig::enable_nhc)
        .def_readwrite("enable_static_constraint", &ReplayRunnerConfig::enable_static_constraint)
        .def_readwrite("enable_progress_log", &ReplayRunnerConfig::enable_progress_log)
        .def_readwrite("progress_every_events", &ReplayRunnerConfig::progress_every_events);

    py::class_<ShortOutageEvaluatorConfig>(module, "ShortOutageEvaluatorConfig")
        .def(py::init<>())
        .def_readwrite("horizons_s", &ShortOutageEvaluatorConfig::horizons_s)
        .def_readwrite("start_stride_s", &ShortOutageEvaluatorConfig::start_stride_s)
        .def_readwrite("reference_max_hdop", &ShortOutageEvaluatorConfig::reference_max_hdop)
        .def_readwrite(
            "reference_min_satellites",
            &ShortOutageEvaluatorConfig::reference_min_satellites
        )
        .def_readwrite("reference_min_speed_mps", &ShortOutageEvaluatorConfig::reference_min_speed_mps)
        .def_readwrite("reference_max_delay_s", &ShortOutageEvaluatorConfig::reference_max_delay_s)
        .def_readwrite(
            "reference_average_window_s",
            &ShortOutageEvaluatorConfig::reference_average_window_s
        )
        .def_readwrite(
            "reference_average_max_fix_count",
            &ShortOutageEvaluatorConfig::reference_average_max_fix_count
        );

    py::class_<ShortOutageWindowResult>(module, "ShortOutageWindowResult")
        .def(py::init<>())
        .def_readwrite("start_gnss_index", &ShortOutageWindowResult::start_gnss_index)
        .def_readwrite("start_timestamp_ms", &ShortOutageWindowResult::start_timestamp_ms)
        .def_readwrite("horizon_s", &ShortOutageWindowResult::horizon_s)
        .def_readwrite("reference_timestamp_ms", &ShortOutageWindowResult::reference_timestamp_ms)
        .def_readwrite(
            "reference_window_end_timestamp_ms",
            &ShortOutageWindowResult::reference_window_end_timestamp_ms
        )
        .def_readwrite("start_n_m", &ShortOutageWindowResult::start_n_m)
        .def_readwrite("start_e_m", &ShortOutageWindowResult::start_e_m)
        .def_readwrite("pred_n_m", &ShortOutageWindowResult::pred_n_m)
        .def_readwrite("pred_e_m", &ShortOutageWindowResult::pred_e_m)
        .def_readwrite("ref_n_m", &ShortOutageWindowResult::ref_n_m)
        .def_readwrite("ref_e_m", &ShortOutageWindowResult::ref_e_m)
        .def_readwrite("drift_m", &ShortOutageWindowResult::drift_m)
        .def_readwrite("pred_speed_mps", &ShortOutageWindowResult::pred_speed_mps)
        .def_readwrite("ref_speed_mps", &ShortOutageWindowResult::ref_speed_mps)
        .def_readwrite("ref_hdop", &ShortOutageWindowResult::ref_hdop)
        .def_readwrite("ref_satellites", &ShortOutageWindowResult::ref_satellites)
        .def_readwrite("reference_fix_count", &ShortOutageWindowResult::reference_fix_count)
        .def_readwrite("course_error_deg", &ShortOutageWindowResult::course_error_deg);

    py::class_<ReplayRunner>(module, "ReplayRunner")
        .def(py::init<ReplayRunnerConfig>(), py::arg("config") = ReplayRunnerConfig{})
        .def("step_imu", &ReplayRunner::StepImu)
        .def("step_wheel_speed", &ReplayRunner::StepWheelSpeed)
        .def("step_gnss_position", &ReplayRunner::StepGnssPosition)
        .def("step_static_check", &ReplayRunner::StepStaticCheck)
        .def(
            "run_log_files",
            [](ReplayRunner& self,
               const std::string& wheel_speed_log,
               const std::string& imu_log,
               const std::string& gnss_json_log) {
                return self.RunLogFiles(ins_fusion::app::ReplayLogPaths{
                    wheel_speed_log,
                    imu_log,
                    gnss_json_log,
                });
            },
            py::arg("wheel_speed_log"),
            py::arg("imu_log"),
            py::arg("gnss_json_log")
        )
        .def("describe_pipeline", &ReplayRunner::DescribePipeline)
        .def_property_readonly(
            "filter",
            &ReplayRunner::filter,
            py::return_value_policy::reference_internal
        );

    module.def(
        "load_replay_dataset",
        [](const std::string& wheel_speed_log,
           const std::string& imu_log,
           const std::string& gnss_json_log,
           bool enable_progress_log) {
            return ins_fusion::app::ReplayDatasetLoader::Load(
                ins_fusion::app::ReplayLogPaths{
                    wheel_speed_log,
                    imu_log,
                    gnss_json_log,
                },
                enable_progress_log
            );
        },
        py::arg("wheel_speed_log"),
        py::arg("imu_log"),
        py::arg("gnss_json_log"),
        py::arg("enable_progress_log") = false
    );

    module.def(
        "select_history_steps",
        [](const ReplayHistory& history, const std::vector<std::size_t>& indices) {
            std::vector<ReplayStepResult> selected_steps;
            selected_steps.reserve(indices.size());

            for (const std::size_t index : indices) {
                if (index >= history.steps.size()) {
                    throw std::runtime_error(
                        "select_history_steps index out of range: " + std::to_string(index)
                    );
                }
                selected_steps.push_back(history.steps[index]);
            }

            return selected_steps;
        },
        py::arg("history"),
        py::arg("indices")
    );

    module.def(
        "evaluate_short_outages_from_logs",
        [](const std::string& wheel_speed_log,
           const std::string& imu_log,
           const std::string& gnss_json_log,
           const ReplayRunnerConfig& replay_config,
           const ShortOutageEvaluatorConfig& evaluator_config,
           bool enable_progress_log) {
            return ins_fusion::app::EvaluateShortOutagesFromLogs(
                ins_fusion::app::ReplayLogPaths{
                    wheel_speed_log,
                    imu_log,
                    gnss_json_log,
                },
                replay_config,
                evaluator_config,
                enable_progress_log
            );
        },
        py::arg("wheel_speed_log"),
        py::arg("imu_log"),
        py::arg("gnss_json_log"),
        py::arg("replay_config") = ReplayRunnerConfig{},
        py::arg("evaluator_config") = ShortOutageEvaluatorConfig{},
        py::arg("enable_progress_log") = false
    );

    module.def(
        "run_realtime_fusion_log_files",
        [](const std::string& wheel_speed_log,
           const std::string& imu_log,
           const std::string& gnss_json_log,
           const RealtimeFusionConfig& realtime_config,
           bool enable_progress_log,
           std::size_t progress_every_events) {
            const auto dataset = ins_fusion::app::ReplayDatasetLoader::Load(
                ins_fusion::app::ReplayLogPaths{
                    wheel_speed_log,
                    imu_log,
                    gnss_json_log,
                },
                enable_progress_log
            );

            RealtimeFusion fusion(realtime_config);
            FusionHistory history{};
            history.outputs.reserve(dataset.events.size());

            std::size_t processed_events = 0;
            for (const auto& event : dataset.events) {
                switch (event.kind) {
                case ReplayEventKind::kImu:
                    history.outputs.push_back(
                        fusion.ProcessImu(std::get<ImuSample>(event.payload))
                    );
                    break;
                case ReplayEventKind::kWheelSpeed:
                    history.outputs.push_back(
                        fusion.ProcessWheelSpeed(std::get<WheelSpeedSample>(event.payload))
                    );
                    break;
                case ReplayEventKind::kGnssPosition:
                    history.outputs.push_back(
                        fusion.ProcessGnss(std::get<LocalGnssMeasurement>(event.payload))
                    );
                    break;
                }
                ++processed_events;
                if (enable_progress_log &&
                    progress_every_events > 0 &&
                    processed_events % progress_every_events == 0) {
                    py::print(
                        "[run_realtime_fusion_log_files] processed",
                        processed_events,
                        "/",
                        dataset.events.size()
                    );
                }
            }
            return history;
        },
        py::arg("wheel_speed_log"),
        py::arg("imu_log"),
        py::arg("gnss_json_log"),
        py::arg("realtime_config") = RealtimeFusionConfig{},
        py::arg("enable_progress_log") = false,
        py::arg("progress_every_events") = 50000
    );
}
