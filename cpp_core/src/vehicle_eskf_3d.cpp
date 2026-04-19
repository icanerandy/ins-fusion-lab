#include "ins_fusion/nav/vehicle_eskf_3d.h"
#include "ins_fusion/nav/gnss_recovery_policy.h"

#include <algorithm>
#include <Eigen/Cholesky>

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ins_fusion::nav {
namespace {

constexpr double kPi = 3.14159265358979323846;

using Vector3d = Eigen::Vector3d;
using Matrix3d = Eigen::Matrix3d;
using RowVectorState = Eigen::Matrix<double, 1, VehicleEskf3D::kErrorStateDim>;
using Matrix3xState = Eigen::Matrix<double, 3, VehicleEskf3D::kErrorStateDim>;

core::Quaternion QuaternionFromRollPitchYaw(
    double roll_rad,
    double pitch_rad,
    double yaw_rad
);

double NormalizeAngle(double angle_rad) {
    while (angle_rad > kPi) {
        angle_rad -= 2.0 * kPi;
    }
    while (angle_rad < -kPi) {
        angle_rad += 2.0 * kPi;
    }
    return angle_rad;
}

double YawFromQuaternion(const core::Quaternion& q) {
    const double norm =
        std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    const core::Quaternion q_normalized = norm > 1e-12
        ? core::Quaternion{q.w / norm, q.x / norm, q.y / norm, q.z / norm}
        : core::Quaternion{};
    const double siny_cosp =
        2.0 * (q_normalized.w * q_normalized.z + q_normalized.x * q_normalized.y);
    const double cosy_cosp =
        1.0 - 2.0 * (q_normalized.y * q_normalized.y + q_normalized.z * q_normalized.z);
    return std::atan2(siny_cosp, cosy_cosp);
}

core::Quaternion QuaternionFromYaw(double yaw_rad) {
    const double half = 0.5 * yaw_rad;
    return core::Quaternion{
        std::cos(half),
        0.0,
        0.0,
        std::sin(half),
    };
}

core::Quaternion NormalizeQuaternion(const core::Quaternion& q) {
    const double norm =
        std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (norm <= 1e-12) {
        return {};
    }

    return core::Quaternion{
        q.w / norm,
        q.x / norm,
        q.y / norm,
        q.z / norm,
    };
}

core::Quaternion QuaternionMultiply(
    const core::Quaternion& lhs,
    const core::Quaternion& rhs
) {
    return core::Quaternion{
        lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z,
        lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
        lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x,
        lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w,
    };
}

Matrix3d RotationMatrixFromQuaternion(const core::Quaternion& q_raw) {
    const core::Quaternion q = NormalizeQuaternion(q_raw);

    const double ww = q.w * q.w;
    const double xx = q.x * q.x;
    const double yy = q.y * q.y;
    const double zz = q.z * q.z;
    const double wx = q.w * q.x;
    const double wy = q.w * q.y;
    const double wz = q.w * q.z;
    const double xy = q.x * q.y;
    const double xz = q.x * q.z;
    const double yz = q.y * q.z;

    Matrix3d rotation = Matrix3d::Zero();
    rotation(0, 0) = ww + xx - yy - zz;
    rotation(0, 1) = 2.0 * (xy - wz);
    rotation(0, 2) = 2.0 * (xz + wy);
    rotation(1, 0) = 2.0 * (xy + wz);
    rotation(1, 1) = ww - xx + yy - zz;
    rotation(1, 2) = 2.0 * (yz - wx);
    rotation(2, 0) = 2.0 * (xz - wy);
    rotation(2, 1) = 2.0 * (yz + wx);
    rotation(2, 2) = ww - xx - yy + zz;
    return rotation;
}

Matrix3d RotationMatrixFromRollPitchYaw(
    double roll_rad,
    double pitch_rad,
    double yaw_rad
) {
    // 固定安装角和姿态传播都共用同一套 roll/pitch/yaw 约定。
    // 为了避免“一个地方用欧拉角公式，另一个地方用四元数公式”导致的口径不一致，
    // 这里直接复用同一套 quaternion 构造，再转成旋转矩阵。
    return RotationMatrixFromQuaternion(
        QuaternionFromRollPitchYaw(roll_rad, pitch_rad, yaw_rad)
    );
}

Matrix3d SkewSymmetricMatrix(const Vector3d& vector) {
    Matrix3d skew = Matrix3d::Zero();
    skew(0, 1) = -vector.z();
    skew(0, 2) = vector.y();
    skew(1, 0) = vector.z();
    skew(1, 2) = -vector.x();
    skew(2, 0) = -vector.y();
    skew(2, 1) = vector.x();
    return skew;
}

core::Quaternion QuaternionFromRollPitchYaw(
    double roll_rad,
    double pitch_rad,
    double yaw_rad
) {
    const double half_roll = 0.5 * roll_rad;
    const double half_pitch = 0.5 * pitch_rad;
    const double half_yaw = 0.5 * yaw_rad;

    const double cr = std::cos(half_roll);
    const double sr = std::sin(half_roll);
    const double cp = std::cos(half_pitch);
    const double sp = std::sin(half_pitch);
    const double cy = std::cos(half_yaw);
    const double sy = std::sin(half_yaw);

    return NormalizeQuaternion(core::Quaternion{
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    });
}

Matrix3d ImuToVehicleRotationMatrix(const VehicleEskf3DConfig& config) {
    // 这个固定矩阵把“IMU 原始坐标系”里的向量旋转到“车体系”。
    //
    // 也就是说：
    //   v_vehicle = C_vi * v_imu
    //
    // 这里先只支持一个常量安装外参，而不直接扩成安装角状态，
    // 原因很务实：
    // 1. 当前最急需确认的是 3D nominal 退化是不是因为安装没配对
    // 2. 固定外参更容易做 A/B 回放和离线扫参
    // 3. 只有当固定外参基本成立后，再把残余安装误差扩成状态才有意义
    return RotationMatrixFromRollPitchYaw(
        config.imu_to_vehicle_roll_rad,
        config.imu_to_vehicle_pitch_rad,
        config.imu_to_vehicle_yaw_rad
    );
}

void RollPitchFromQuaternion(
    const core::Quaternion& q_raw,
    double* roll_rad,
    double* pitch_rad
) {
    const core::Quaternion q = NormalizeQuaternion(q_raw);

    const double sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
    const double cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
    *roll_rad = std::atan2(sinr_cosp, cosr_cosp);

    const double sinp = 2.0 * (q.w * q.y - q.z * q.x);
    if (std::abs(sinp) >= 1.0) {
        *pitch_rad = std::copysign(kPi / 2.0, sinp);
    } else {
        *pitch_rad = std::asin(sinp);
    }
}

core::Quaternion QuaternionFromAccelAndYaw(
    const core::Vector3& accel_mps2,
    double yaw_rad
) {
    const Vector3d accel{accel_mps2.x, accel_mps2.y, accel_mps2.z};
    const double accel_norm = accel.norm();
    if (accel_norm <= 1e-6) {
        return QuaternionFromYaw(yaw_rad);
    }

    // 静止或低动态时，加速度计测到的是“比力”，方向大致等于 -gravity。
    // 因此这里先取反，把它还原成“重力在车体系里的方向”，再做 roll/pitch 对准。
    const Vector3d gravity_body = -accel / accel_norm;
    const double roll_rad = std::atan2(gravity_body.y(), gravity_body.z());
    const double pitch_rad = std::atan2(
        -gravity_body.x(),
        std::sqrt(gravity_body.y() * gravity_body.y() + gravity_body.z() * gravity_body.z())
    );
    return QuaternionFromRollPitchYaw(roll_rad, pitch_rad, yaw_rad);
}

void RollPitchFromAccel(
    const core::Vector3& accel_mps2,
    double* roll_rad,
    double* pitch_rad
) {
    // 这里复用“重力对准 + 任意 yaw”的同一套口径。
    // 原因是 accel 本身只能观测 tilt，观测不到 yaw；
    // 因此只要用同一套重力几何关系提取 roll/pitch 即可。
    const core::Quaternion tilt_q = QuaternionFromAccelAndYaw(accel_mps2, 0.0);
    RollPitchFromQuaternion(tilt_q, roll_rad, pitch_rad);
}

core::Quaternion ReplaceYawPreserveTilt(
    const core::Quaternion& q_nb,
    double yaw_rad
) {
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
    RollPitchFromQuaternion(q_nb, &roll_rad, &pitch_rad);
    return QuaternionFromRollPitchYaw(roll_rad, pitch_rad, yaw_rad);
}

core::Quaternion IntegrateQuaternion(
    const core::Quaternion& q_nb,
    const Vector3d& gyro_body_radps,
    double dt_s
) {
    const Vector3d rotation_vector = gyro_body_radps * dt_s;
    const double angle_rad = rotation_vector.norm();

    core::Quaternion delta_q{};
    if (angle_rad < 1e-12) {
        delta_q = core::Quaternion{
            1.0,
            0.5 * rotation_vector.x(),
            0.5 * rotation_vector.y(),
            0.5 * rotation_vector.z(),
        };
    } else {
        const double half_angle = 0.5 * angle_rad;
        const Vector3d axis = rotation_vector / angle_rad;
        const double sin_half = std::sin(half_angle);
        delta_q = core::Quaternion{
            std::cos(half_angle),
            axis.x() * sin_half,
            axis.y() * sin_half,
            axis.z() * sin_half,
        };
    }

    return NormalizeQuaternion(QuaternionMultiply(q_nb, delta_q));
}

double Norm(const core::Vector3& value) {
    return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);
}

Vector3d ToEigen(const core::Vector3& value) {
    return Vector3d{value.x, value.y, value.z};
}

core::Vector3 ToCore(const Vector3d& value) {
    return core::Vector3{value.x(), value.y(), value.z()};
}

std::array<double, core::kVehicleEskfErrorStateDim> ToCoreArray(
    const VehicleEskf3D::ErrorVector& value
) {
    std::array<double, core::kVehicleEskfErrorStateDim> output{};
    for (int index = 0; index < VehicleEskf3D::kErrorStateDim; ++index) {
        output[static_cast<std::size_t>(index)] = value(index);
    }
    return output;
}

Vector3d GravityNed(double gravity_mps2) {
    return Vector3d{0.0, 0.0, gravity_mps2};
}

Vector3d PredictedStaticSpecificForceBody(
    const core::Quaternion& q_nb,
    const core::Vector3& accel_bias_mps2,
    double gravity_mps2
) {
    const Matrix3d c_bn = RotationMatrixFromQuaternion(q_nb).transpose();
    return -c_bn * GravityNed(gravity_mps2) + ToEigen(accel_bias_mps2);
}

Vector3d ForwardAxisInNav(const core::Quaternion& q_nb) {
    return RotationMatrixFromQuaternion(q_nb).col(0);
}

Eigen::Matrix<double, 3, VehicleEskf3D::kErrorStateDim> GravitySpecificForceJacobian(
    const core::Quaternion& q_nb,
    const core::Vector3& accel_bias_mps2,
    double gravity_mps2
) {
    Eigen::Matrix<double, 3, VehicleEskf3D::kErrorStateDim> H =
        Eigen::Matrix<double, 3, VehicleEskf3D::kErrorStateDim>::Zero();

    // 姿态 Jacobian 故意走数值差分。
    //
    // 当前误差姿态采用的是“左乘小角度四元数回灌”：
    //   q_new = dq(dtheta) * q_old
    //
    // 只要 dtheta 的坐标系口径或正负号有一点没对齐，
    // gravity 量测就会把 roll/pitch 往相反方向推。
    // 与其在这里手推一大坨更容易出符号问题的解析式，
    // 不如直接复用同一套 quaternion 回灌规则做数值差分。
    constexpr double kTiltJacobianEpsRad = 1e-5;
    for (int axis = 0; axis < 3; ++axis) {
        Vector3d dtheta = Vector3d::Zero();
        dtheta(axis) = kTiltJacobianEpsRad;

        core::Quaternion delta_q_plus{
            1.0,
            0.5 * dtheta.x(),
            0.5 * dtheta.y(),
            0.5 * dtheta.z(),
        };
        core::Quaternion delta_q_minus{
            1.0,
            -0.5 * dtheta.x(),
            -0.5 * dtheta.y(),
            -0.5 * dtheta.z(),
        };

        const core::Quaternion q_plus = NormalizeQuaternion(
            QuaternionMultiply(delta_q_plus, q_nb)
        );
        const core::Quaternion q_minus = NormalizeQuaternion(
            QuaternionMultiply(delta_q_minus, q_nb)
        );

        const Vector3d h_plus =
            PredictedStaticSpecificForceBody(q_plus, accel_bias_mps2, gravity_mps2);
        const Vector3d h_minus =
            PredictedStaticSpecificForceBody(q_minus, accel_bias_mps2, gravity_mps2);
        H.col(VehicleEskf3D::kThetaX + axis) =
            (h_plus - h_minus) / (2.0 * kTiltJacobianEpsRad);
    }

    // accel bias 对 gravity specific force 量测的 Jacobian 是 3x3 单位阵：
    // bias 多大，预测量测就整体平移多大。
    H.block<3, 3>(0, VehicleEskf3D::kBiasAx) = Matrix3d::Identity();
    return H;
}

Vector3d BodyVelocityFromNominal(const core::NominalState3D& state) {
    const Matrix3d c_nb = RotationMatrixFromQuaternion(state.q_nb);
    const Matrix3d c_bn = c_nb.transpose();
    return c_bn * ToEigen(state.velocity_ned_mps);
}

Vector3d NominalVelocityFromBody(
    const core::Quaternion& q_nb,
    const Vector3d& body_velocity_mps
) {
    return RotationMatrixFromQuaternion(q_nb) * body_velocity_mps;
}

Vector3d BodyVelocityFromNav(
    const core::Quaternion& q_nb,
    const Vector3d& velocity_ned_mps
) {
    return RotationMatrixFromQuaternion(q_nb).transpose() * velocity_ned_mps;
}

std::string FormatNis(double nis_value) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(3) << nis_value;
    return stream.str();
}

std::string FormatFixed(double value, int precision) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}

template <int MeasurementDim>
bool RunKalmanUpdate(
    const Eigen::Matrix<double, MeasurementDim, 1>& innovation,
    const Eigen::Matrix<double, MeasurementDim, VehicleEskf3D::kErrorStateDim>& H,
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim>& R,
    double nis_gate,
    VehicleEskf3D::ErrorMatrix* covariance,
    VehicleEskf3D::ErrorVector* dx_out,
    double* nis_out
) {
    const auto& P = *covariance;

    // 创新协方差：
    //   S = H * P * H' + R
    //
    // 其中：
    //   H：把 16 维误差状态映射到量测空间的 Jacobian
    //   P：当前 16x16 误差协方差
    //   R：当前量测空间下的量测噪声协方差
    //
    // 直观理解：
    //   如果 P 很大，说明我们本来就不确定，创新大一些也正常；
    //   如果 R 很大，说明量测本身就嘈杂，也不应过分相信创新。
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim> innovation_covariance =
        H * P * H.transpose() + R;

    const Eigen::LDLT<Eigen::Matrix<double, MeasurementDim, MeasurementDim>> solver(
        innovation_covariance
    );
    if (solver.info() != Eigen::Success) {
        return false;
    }

    // NIS = innovation' * S^-1 * innovation
    //
    // 这里把 NIS 当成最基础的鲁棒门控。
    // 如果 NIS 很大，说明“当前创新”相对于“当前协方差和量测噪声”来说过于离谱，
    // 通常意味着量测异常、模型不匹配，或者当前状态已经明显跑偏。
    const Eigen::Matrix<double, MeasurementDim, 1> weighted_innovation =
        solver.solve(innovation);
    const double nis = innovation.dot(weighted_innovation);
    if (nis > nis_gate) {
        if (nis_out != nullptr) {
            *nis_out = nis;
        }
        return false;
    }

    // Kalman 增益：
    //   K = P * H' * S^-1
    //
    // K 的作用是把“量测空间里的创新”转换成“16 维误差状态修正量”。
    // 哪些状态更不确定、哪些量测更可靠，就会体现在 K 的数值里。
    const Eigen::Matrix<double, VehicleEskf3D::kErrorStateDim, MeasurementDim> kalman_gain =
        P * H.transpose() * solver.solve(
            Eigen::Matrix<double, MeasurementDim, MeasurementDim>::Identity()
        );

    *dx_out = kalman_gain * innovation;

    // Joseph 形式协方差更新：
    //   P = (I - K H) P (I - K H)' + K R K'
    //
    // 这里故意不用更短的：
    //   P = (I - K H) P
    //
    // 因为 Joseph 形式数值稳定性更好，更适合当前这种还在迭代期的工程实现。
    const VehicleEskf3D::ErrorMatrix identity =
        VehicleEskf3D::ErrorMatrix::Identity();
    const VehicleEskf3D::ErrorMatrix correction = identity - kalman_gain * H;
    *covariance =
        correction * P * correction.transpose() +
        kalman_gain * R * kalman_gain.transpose();

    if (nis_out != nullptr) {
        *nis_out = nis;
    }
    return true;
}

VehicleEskf3D::ErrorMatrix CovarianceWithProtectedIndicesForCurrentUpdate(
    const VehicleEskf3D::ErrorMatrix& covariance,
    const std::vector<int>& protected_indices
) {
    VehicleEskf3D::ErrorMatrix protected_covariance = covariance;

    for (const int index : protected_indices) {
        protected_covariance.row(index).setZero();
        protected_covariance.col(index).setZero();
        protected_covariance(index, index) = covariance(index, index);
    }
    return protected_covariance;
}

VehicleEskf3D::ErrorMatrix CovarianceWithProtectedLeverArmXyForCurrentUpdate(
    const VehicleEskf3D::ErrorMatrix& covariance
) {
    // 当前这些“安装几何慢状态”都不该被无关量测顺着协方差侧门偷改。
    //
    // 大白话：
    // - 如果当前这次量测本来不是拿来修安装位置的
    // - 那就别让协方差侧门把“车辆参考点装哪儿 / 天线装哪儿”也顺带改了
    return CovarianceWithProtectedIndicesForCurrentUpdate(
        covariance,
        {
            VehicleEskf3D::kLeverArmX,
            VehicleEskf3D::kLeverArmY,
            VehicleEskf3D::kDeviceToGnssAntennaX,
            VehicleEskf3D::kDeviceToGnssAntennaY,
        }
    );
}

VehicleEskf3D::ErrorMatrix CovarianceWithProtectedXyGyroTiltMeasurementStatesForCurrentUpdate(
    const VehicleEskf3D::ErrorMatrix& covariance
) {
    // 这层保护专门服务于 xy_gyro_tilt 的 ablation：
    //
    // 大白话：
    // - 我们想单独验证“xy gyro 连续传播”本身到底稳不稳
    // - 那就得暂时切掉 wheel / NHC 顺着协方差去改 roll/pitch 和 x/y gyro bias 的侧门
    return CovarianceWithProtectedIndicesForCurrentUpdate(
        covariance,
        {
            VehicleEskf3D::kThetaX,
            VehicleEskf3D::kThetaY,
            VehicleEskf3D::kBiasGx,
            VehicleEskf3D::kBiasGy,
        }
    );
}

VehicleEskf3D::ErrorMatrix CovarianceWithProtectedSlowStatesForCurrentUpdate(
    const VehicleEskf3D::ErrorMatrix& covariance,
    bool protect_odo_scale,
    bool protect_lever_arm_xy,
    bool protect_device_to_gnss_antenna_xy
) {
    std::vector<int> protected_indices;
    if (protect_odo_scale) {
        protected_indices.push_back(VehicleEskf3D::kOdoScale);
    }
    if (protect_lever_arm_xy) {
        protected_indices.push_back(VehicleEskf3D::kLeverArmX);
        protected_indices.push_back(VehicleEskf3D::kLeverArmY);
    }
    if (protect_device_to_gnss_antenna_xy) {
        protected_indices.push_back(VehicleEskf3D::kDeviceToGnssAntennaX);
        protected_indices.push_back(VehicleEskf3D::kDeviceToGnssAntennaY);
    }
    if (protected_indices.empty()) {
        return covariance;
    }
    return CovarianceWithProtectedIndicesForCurrentUpdate(
        covariance,
        protected_indices
    );
}

bool RunRestrictedCourseYawMountUpdate(
    double innovation_rad,
    double measurement_variance_rad2,
    double nis_gate,
    VehicleEskf3D::ErrorMatrix* covariance,
    Eigen::Vector2d* correction_out,
    double* nis_out
) {
    using PairMatrix = Eigen::Matrix2d;
    using PairVector = Eigen::Vector2d;
    using PairRowVector = Eigen::RowVector2d;

    const auto& P = *covariance;
    const int first_index = VehicleEskf3D::kThetaZ;
    const int second_index = VehicleEskf3D::kYawMountResidual;

    PairMatrix P_pair = PairMatrix::Zero();
    P_pair(0, 0) = P(first_index, first_index);
    P_pair(0, 1) = P(first_index, second_index);
    P_pair(1, 0) = P(second_index, first_index);
    P_pair(1, 1) = P(second_index, second_index);

    // 这一版的 GNSS course 量测模型被故意限制在 2 个状态里：
    //   z = yaw + yaw_mount_residual + noise
    //
    // 所以子空间 Jacobian 只有：
    //   H_pair = [1, 1]
    //
    // 大白话：
    // - 这条量测只负责说“当前方向参考整体偏了多少”
    // - 但不让它顺着交叉协方差去直接拽位置、速度、bias
    const PairRowVector H_pair = (PairRowVector() << 1.0, 1.0).finished();
    const double innovation_variance =
        std::max((H_pair * P_pair * H_pair.transpose())(0, 0) + measurement_variance_rad2, 1e-9);
    const double nis = innovation_rad * innovation_rad / innovation_variance;
    if (nis_out != nullptr) {
        *nis_out = nis;
    }
    if (nis > nis_gate) {
        return false;
    }

    // 标量量测对应的 2x1 Kalman 增益：
    //   K = P_pair * H' / S
    //
    // 它表达的是：
    // - 当前更不确定的是 yaw，就多修 yaw
    // - 当前更不确定的是 yaw_mount_state，就多修 yaw_mount_state
    const PairVector kalman_gain =
        P_pair * H_pair.transpose() / innovation_variance;
    *correction_out = kalman_gain * innovation_rad;

    // 子空间 Joseph 更新：
    //   P_aa' = (I - K H) P_aa (I - K H)' + K R K'
    //
    // 这里只更新 a = [yaw, yaw_mount] 这个 2 维子空间，
    // 其它状态自己的方差块 P_bb 保持不变。
    const PairMatrix identity = PairMatrix::Identity();
    const PairMatrix correction = identity - kalman_gain * H_pair;
    const PairMatrix P_pair_new =
        correction * P_pair * correction.transpose() +
        kalman_gain * measurement_variance_rad2 * kalman_gain.transpose();

    // 交叉协方差也只更新和这 2 个状态有关的列/行：
    //   P_ba' = P_ba (I - K H)'
    //
    // 这一步的意义是：
    // - 承认“course 让 yaw / yaw_mount 更确定了”
    // - 但不让这条单维方向量测直接重写其它状态的均值和方差
    const VehicleEskf3D::ErrorMatrix P_old = *covariance;
    (*covariance)(first_index, first_index) = P_pair_new(0, 0);
    (*covariance)(first_index, second_index) = P_pair_new(0, 1);
    (*covariance)(second_index, first_index) = P_pair_new(1, 0);
    (*covariance)(second_index, second_index) = P_pair_new(1, 1);

    for (int state_index = 0; state_index < VehicleEskf3D::kErrorStateDim; ++state_index) {
        if (state_index == first_index || state_index == second_index) {
            continue;
        }

        const Eigen::RowVector2d cross_covariance =
            (Eigen::RowVector2d()
                << P_old(state_index, first_index), P_old(state_index, second_index))
                   .finished();
        const Eigen::RowVector2d cross_covariance_new =
            cross_covariance * correction.transpose();

        (*covariance)(state_index, first_index) = cross_covariance_new(0);
        (*covariance)(first_index, state_index) = cross_covariance_new(0);
        (*covariance)(state_index, second_index) = cross_covariance_new(1);
        (*covariance)(second_index, state_index) = cross_covariance_new(1);
    }

    return true;
}

template <int MeasurementDim>
bool RunKalmanUpdateWithSeparateGateNoise(
    const Eigen::Matrix<double, MeasurementDim, 1>& innovation,
    const Eigen::Matrix<double, MeasurementDim, VehicleEskf3D::kErrorStateDim>& H,
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim>& R_gate,
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim>& R_update,
    double nis_gate,
    VehicleEskf3D::ErrorMatrix* covariance,
    VehicleEskf3D::ErrorVector* dx_out,
    double* nis_out
) {
    const auto& P = *covariance;

    // 单独门控协方差：
    //   S_gate = HPH' + R_gate
    //
    // 这条路径专门用于“恢复软启动”这种场景：
    // - 门控时仍按正常体检标准判断这帧是不是离谱
    // - 一旦通过，再用更保守的 R_update 去减小更新力度
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim> gate_innovation_covariance =
        H * P * H.transpose() + R_gate;

    const Eigen::LDLT<Eigen::Matrix<double, MeasurementDim, MeasurementDim>> gate_solver(
        gate_innovation_covariance
    );
    if (gate_solver.info() != Eigen::Success) {
        return false;
    }

    const Eigen::Matrix<double, MeasurementDim, 1> weighted_innovation =
        gate_solver.solve(innovation);
    const double nis = innovation.dot(weighted_innovation);
    if (nis > nis_gate) {
        if (nis_out != nullptr) {
            *nis_out = nis;
        }
        return false;
    }

    // 真正更新时再用放大的 R_update：
    //   S_update = HPH' + R_update
    //
    // 大白话：
    // - 先照常做“能不能进门”的判断
    // - 过门之后，再决定“进门后给它多大话语权”
    const Eigen::Matrix<double, MeasurementDim, MeasurementDim> update_innovation_covariance =
        H * P * H.transpose() + R_update;
    const Eigen::LDLT<Eigen::Matrix<double, MeasurementDim, MeasurementDim>> update_solver(
        update_innovation_covariance
    );
    if (update_solver.info() != Eigen::Success) {
        return false;
    }

    const Eigen::Matrix<double, VehicleEskf3D::kErrorStateDim, MeasurementDim> kalman_gain =
        P * H.transpose() * update_solver.solve(
            Eigen::Matrix<double, MeasurementDim, MeasurementDim>::Identity()
        );

    *dx_out = kalman_gain * innovation;

    const VehicleEskf3D::ErrorMatrix identity =
        VehicleEskf3D::ErrorMatrix::Identity();
    const VehicleEskf3D::ErrorMatrix correction = identity - kalman_gain * H;
    *covariance =
        correction * P * correction.transpose() +
        kalman_gain * R_update * kalman_gain.transpose();

    if (nis_out != nullptr) {
        *nis_out = nis;
    }
    return true;
}

}  // namespace

VehicleEskf3D::VehicleEskf3D(VehicleEskf3DConfig config)
    : config_(config)
    , imu_to_vehicle_rotation_(ImuToVehicleRotationMatrix(config_))
    , vehicle_ref_to_imu_lever_arm_m_(
          config_.vehicle_ref_to_imu_x_m,
          config_.vehicle_ref_to_imu_y_m,
          config_.vehicle_ref_to_imu_z_m
      )
    , device_to_gnss_antenna_lever_arm_m_(
          config_.device_to_gnss_antenna_x_m,
          config_.device_to_gnss_antenna_y_m,
          config_.device_to_gnss_antenna_z_m
      ) {
    Reset();
}

void VehicleEskf3D::Reset() {
    state_ = {};
    state_.odo_scale = config_.initial_odo_scale;
    state_.gyro_bias_radps.z = config_.initial_gyro_bias_z_radps;
    state_.yaw_mount_residual_rad = 0.0;
    state_.lever_arm_x_m = config_.vehicle_ref_to_imu_x_m;
    state_.lever_arm_y_m = config_.vehicle_ref_to_imu_y_m;
    state_.device_to_gnss_antenna_x_m = config_.device_to_gnss_antenna_x_m;
    state_.device_to_gnss_antenna_y_m = config_.device_to_gnss_antenna_y_m;
    body_forward_speed_mps_ = 0.0;
    body_lateral_speed_mps_ = 0.0;
    body_vertical_speed_mps_ = 0.0;
    last_body_angular_rate_radps_.setZero();
    last_body_motion_timestamp_ms_ = 0;
    last_body_lateral_accel_mps2_ = 0.0;
    gnss_outage_active_ = false;
    last_gnss_velocity_consistency_ok_for_lever_arm_xy_state_ = false;
    last_gnss_velocity_consistency_timestamp_ms_ = 0;
    last_gnss_velocity_consistency_nis_ = 0.0;
    gnss_outage_start_timestamp_ms_ = 0;
    last_effective_gnss_timestamp_ms_ = 0;
    last_wheel_update_timestamp_ms_ = 0;
    last_nhc_attempt_timestamp_ms_ = 0;
    last_static_tilt_update_timestamp_ms_ = 0;
    static_detected_start_timestamp_ms_ = 0;
    gnss_course_yaw_reference_feedback_active_ = false;
    gnss_course_yaw_reference_feedback_rad_ = 0.0;
    ResetGnssHealthyCourseReferenceState();
    ResetGnssReacquisitionCounters();
    ResetGnssPositionAlignmentAssistState();
    ResetGnssRecoveryWarmupState();
    ResetCovariance();
}

void VehicleEskf3D::Initialize(const core::NominalState3D& initial_state) {
    state_ = initial_state;
    state_.q_nb = NormalizeQuaternion(state_.q_nb);
    state_.initialized = true;
    if (state_.odo_scale == 0.0) {
        state_.odo_scale = config_.initial_odo_scale;
    }
    if (!config_.enable_yaw_mount_residual_state) {
        state_.yaw_mount_residual_rad = 0.0;
    } else {
        state_.yaw_mount_residual_rad = std::clamp(
            state_.yaw_mount_residual_rad,
            -config_.max_abs_yaw_mount_residual_rad,
            config_.max_abs_yaw_mount_residual_rad
        );
    }
    if (!config_.enable_vehicle_reference_lever_arm_xy_state) {
        state_.lever_arm_x_m = config_.vehicle_ref_to_imu_x_m;
        state_.lever_arm_y_m = config_.vehicle_ref_to_imu_y_m;
    } else {
        if (std::abs(state_.lever_arm_x_m) <= 1e-12) {
            state_.lever_arm_x_m = config_.vehicle_ref_to_imu_x_m;
        }
        if (std::abs(state_.lever_arm_y_m) <= 1e-12) {
            state_.lever_arm_y_m = config_.vehicle_ref_to_imu_y_m;
        }
        state_.lever_arm_x_m = std::clamp(
            state_.lever_arm_x_m,
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
        state_.lever_arm_y_m = std::clamp(
            state_.lever_arm_y_m,
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
    }
    if (!config_.enable_device_to_gnss_antenna_xy_state) {
        state_.device_to_gnss_antenna_x_m = config_.device_to_gnss_antenna_x_m;
        state_.device_to_gnss_antenna_y_m = config_.device_to_gnss_antenna_y_m;
    } else {
        if (std::abs(state_.device_to_gnss_antenna_x_m) <= 1e-12) {
            state_.device_to_gnss_antenna_x_m = config_.device_to_gnss_antenna_x_m;
        }
        if (std::abs(state_.device_to_gnss_antenna_y_m) <= 1e-12) {
            state_.device_to_gnss_antenna_y_m = config_.device_to_gnss_antenna_y_m;
        }
        state_.device_to_gnss_antenna_x_m = std::clamp(
            state_.device_to_gnss_antenna_x_m,
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
        state_.device_to_gnss_antenna_y_m = std::clamp(
            state_.device_to_gnss_antenna_y_m,
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
    }
    SyncBodyVelocityFromNominal();
    last_body_angular_rate_radps_.setZero();
    last_body_motion_timestamp_ms_ = state_.timestamp_ms;
    last_body_lateral_accel_mps2_ = 0.0;
    gnss_outage_active_ = false;
    last_gnss_velocity_consistency_ok_for_lever_arm_xy_state_ = false;
    last_gnss_velocity_consistency_timestamp_ms_ = 0;
    last_gnss_velocity_consistency_nis_ = 0.0;
    gnss_outage_start_timestamp_ms_ = 0;
    last_effective_gnss_timestamp_ms_ = state_.timestamp_ms;
    last_wheel_update_timestamp_ms_ = 0;
    last_nhc_attempt_timestamp_ms_ = 0;
    last_static_tilt_update_timestamp_ms_ = 0;
    static_detected_start_timestamp_ms_ = 0;
    gnss_course_yaw_reference_feedback_active_ = false;
    gnss_course_yaw_reference_feedback_rad_ = 0.0;
    ResetGnssHealthyCourseReferenceState();
    ResetGnssReacquisitionCounters();
    ResetGnssPositionAlignmentAssistState();
    ResetGnssRecoveryWarmupState();
    ResetCovariance();
}

void VehicleEskf3D::SetCovariance(const ErrorMatrix& covariance) {
    covariance_ = covariance;
}

void VehicleEskf3D::SetGnssAvailability(bool available, std::int64_t timestamp_ms) {
    if (available) {
        ClearGnssOutage(timestamp_ms);
        return;
    }

    if (!gnss_outage_active_) {
        gnss_outage_active_ = true;
        gnss_outage_start_timestamp_ms_ = timestamp_ms;
    }
}

void VehicleEskf3D::SetGnssCourseYawReferenceFeedback(double feedback_rad, bool active) {
    // 约定：
    // 1. feedback 的符号与 course 创新同向
    //    feedback > 0 表示 raw course 相对当前 yaw 偏大
    // 2. 真正把 raw course 当参考值时，再做：
    //      course_ref = raw_course - feedback
    //
    // 大白话：
    // - 先把“长期稳定的小偏差”记下来
    // - 以后要拿 course 当参考时，先把这点偏差扣掉
    gnss_course_yaw_reference_feedback_active_ = active;
    gnss_course_yaw_reference_feedback_rad_ = active ? feedback_rad : 0.0;
}

core::ReplayStepResult VehicleEskf3D::Predict(const core::ImuSample& imu_sample) {
    core::ReplayStepResult result{};
    result.event_kind = core::ReplayEventKind::kImu;
    result.event_timestamp_ms = imu_sample.timestamp_ms;
    result.state = state_;

    if (!imu_sample.valid) {
        result.note = "skip imu prediction: invalid sample";
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    // 从这里开始，滤波器内部一律只使用“已经补偿固定安装关系后的车体系 IMU”。
    // 这样可以保证：
    // 1. 首帧 tilt 初始化
    // 2. 正常姿态传播
    // 3. 静止检测与 ZARU
    // 都建立在同一套车体系口径上。
    const core::ImuSample imu_body_sample = TransformImuSampleToVehicleFrame(imu_sample);
    result.debug.imu_body_gyro_radps = imu_body_sample.gyro_radps;
    result.debug.imu_body_accel_mps2 = imu_body_sample.accel_mps2;
    last_body_angular_rate_radps_ = CorrectedBodyAngularRateRadps(imu_body_sample);
    last_body_motion_timestamp_ms_ = imu_sample.timestamp_ms;
    last_body_lateral_accel_mps2_ = imu_body_sample.accel_mps2.y;
    const MotionContext motion_context = BuildMotionContext(
        imu_sample.timestamp_ms,
        imu_body_sample,
        nullptr,
        std::abs(body_forward_speed_mps_)
    );
    const MeasurementPolicyDecision policy_decision =
        BuildMeasurementPolicy(motion_context);
    FillMotionContextDebug(motion_context, &result.debug.motion_context);
    FillMeasurementPolicyDebug(policy_decision, &result.debug.policy_decision);

    if (!state_.initialized) {
        state_.timestamp_ms = imu_sample.timestamp_ms;
        if (config_.enable_full_3d_nominal_attitude) {
            state_.q_nb = QuaternionFromAccelAndYaw(imu_body_sample.accel_mps2, 0.0);
        } else {
            state_.q_nb = QuaternionFromYaw(0.0);
        }
        state_.initialized = true;
        ResetCovariance();
        result.state = state_;
        result.note = config_.enable_full_3d_nominal_attitude
            ? "bootstrap state from first imu sample with tilt alignment"
            : "bootstrap state from first imu sample";
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    const std::int64_t dt_ms = imu_sample.timestamp_ms - state_.timestamp_ms;
    if (dt_ms <= 0) {
        result.note = "skip imu prediction: non-positive dt";
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    const double dt_s = std::min(
        static_cast<double>(dt_ms) * 1e-3,
        config_.max_prediction_dt_s
    );

    const double lateral_decay =
        config_.lateral_velocity_decay_time_constant_s > 0.0
            ? std::exp(-dt_s / config_.lateral_velocity_decay_time_constant_s)
            : 1.0;
    const double vertical_decay =
        config_.vertical_velocity_decay_time_constant_s > 0.0
            ? std::exp(-dt_s / config_.vertical_velocity_decay_time_constant_s)
            : 1.0;

    if (config_.enable_full_3d_nominal_attitude) {
        if (config_.enable_xy_gyro_tilt_propagation) {
            const Vector3d gyro_body_radps =
                ToEigen(imu_body_sample.gyro_radps) - ToEigen(state_.gyro_bias_radps);
            state_.q_nb = IntegrateQuaternion(state_.q_nb, gyro_body_radps, dt_s);
        } else {
            // 只传播 yaw，保留当前 tilt。
            //
            // 这相当于一个更保守的 3D nominal：
            // 1. q_nb 仍然完整保留 roll/pitch/yaw
            // 2. wheel / GNSS / 车体系速度映射仍然可以使用 3D 旋转
            // 3. 但 roll/pitch 不再被低成本 gyro x/y 自由积分拖着跑
            //
            // 对当前 land-vehicle + low-cost MEMS 场景，
            // 这是比“完整 3D gyro 积分”更稳定的工程折中。
            const double yaw_rad = NormalizeAngle(
                YawFromQuaternion(state_.q_nb) +
                (imu_body_sample.gyro_radps.z - state_.gyro_bias_radps.z) * dt_s
            );
            state_.q_nb = ReplaceYawPreserveTilt(state_.q_nb, yaw_rad);
        }

        if (config_.enable_tilt_leveling &&
            config_.tilt_leveling_time_constant_s > 0.0) {
            result.debug.tilt_leveling.accel_abs_error_mps2 =
                motion_context.accel_abs_error_mps2;
            result.debug.tilt_leveling.gyro_abs_radps = motion_context.gyro_abs_radps;
            result.debug.tilt_leveling.gate = config_.tilt_leveling_nis_gate;
            if (policy_decision.allow_tilt_leveling) {
                result.debug.tilt_leveling.candidate = true;

                // 低动态 gravity update：
                //   z = accel_measured_body
                //   h(x) = -C_bn(q) * g_n + b_a
                //
                // 和 static gravity update 用同一套物理模型，
                // 但这里通过更大的量测噪声和更慢的信息释放速度，
                // 把它降级成“路上轻轻扶正”的弱约束。
                const Vector3d measured_specific_force = ToEigen(imu_body_sample.accel_mps2);
                const Vector3d predicted_specific_force = PredictedStaticSpecificForceBody(
                    state_.q_nb,
                    state_.accel_bias_mps2,
                    config_.gravity_mps2
                );
                const Eigen::Matrix<double, 3, 1> innovation =
                    measured_specific_force - predicted_specific_force;
                const Eigen::Matrix<double, 3, kErrorStateDim> H_tilt =
                    GravitySpecificForceJacobian(
                        state_.q_nb,
                        state_.accel_bias_mps2,
                        config_.gravity_mps2
                    );

                Eigen::Matrix<double, 3, 3> R_tilt = Matrix3d::Identity();
                const double base_gravity_vector_std_mps2 = std::max(
                    1e-3,
                    config_.gravity_mps2 * config_.tilt_leveling_std_rad
                );

                // 这里继续保留“time constant”语义，但不再直接混欧拉角。
                //
                // 做法是把每一帧低动态 gravity 量测的信息量摊薄：
                // - dt 很小而 tau 很大时，每帧只释放一小点信息
                // - 连续很多帧都满足低动态时，信息才慢慢累计起来
                //
                // 工程意义：
                // - 保住“路上轻轻扶正”的效果
                // - 但避免单帧误检就把 tilt 硬拉偏
                const double info_release_scale = std::max(
                    config_.tilt_leveling_time_constant_s / std::max(dt_s, 1e-3),
                    1.0
                );
                const double effective_std_mps2 =
                    base_gravity_vector_std_mps2 * std::sqrt(info_release_scale);
                R_tilt *= effective_std_mps2 * effective_std_mps2;

                ErrorVector dx_tilt = ErrorVector::Zero();
                double nis_tilt = 0.0;
                ErrorMatrix covariance_for_tilt_leveling_update = covariance_;
                if (config_.enable_vehicle_reference_lever_arm_xy_state) {
                    covariance_for_tilt_leveling_update =
                        CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_);
                }

                const bool tilt_accepted = RunKalmanUpdate<3>(
                    innovation,
                    H_tilt,
                    R_tilt,
                    config_.tilt_leveling_nis_gate,
                    &covariance_for_tilt_leveling_update,
                    &dx_tilt,
                    &nis_tilt
                );
                result.debug.tilt_leveling.nis = nis_tilt;
                if (tilt_accepted) {
                    covariance_ = covariance_for_tilt_leveling_update;
                    ApplyErrorCorrection(dx_tilt);
                    result.debug.tilt_leveling.applied = true;
                }
            }
        }
    } else {
        const double yaw_rad = NormalizeAngle(
            YawFromQuaternion(state_.q_nb) +
            (imu_body_sample.gyro_radps.z - state_.gyro_bias_radps.z) * dt_s
        );
        state_.q_nb = QuaternionFromYaw(yaw_rad);
    }

    // 当前这一步不直接做“全 IMU 加速度积分”，而是显式维护一份车体系速度缓存：
    // 1. 前向速度主要由轮速/GNSS 速度更新提供
    // 2. 侧向和竖向速度允许短时存在，但会按时间常数自然衰减
    // 3. 如果开启实验性的前向加速度传播，则允许在 wheel 更新之间，
    //    用 accel x + 当前姿态重力补偿，短时推进 body forward speed
    // 4. 每个 IMU tick 最终都把 body velocity 重新映射到导航系
    //
    // 这样做的工程意义是：
    // 1. 不再每次从导航系速度反推 body velocity，避免传播口径来回抖动
    // 2. NHC、轮速、GNSS 速度可以共享同一套 body velocity 内部表述
    // 3. 仍然避免了低成本加速度双积分带来的快速发散
    // 4. 但在 wheel 间隔内又不至于完全丢掉前向加减速细节
    if (config_.enable_forward_accel_propagation &&
        config_.enable_full_3d_nominal_attitude &&
        last_wheel_update_timestamp_ms_ > 0) {
        const double wheel_age_s = std::max(
            0.0,
            static_cast<double>(imu_sample.timestamp_ms - last_wheel_update_timestamp_ms_) * 1e-3
        );
        const Vector3d body_linear_accel_mps2 = BodyLinearAccelerationMps2(imu_body_sample);
        const double forward_linear_accel_mps2 = body_linear_accel_mps2.x();
        result.debug.forward_accel_propagation.wheel_age_s = wheel_age_s;
        result.debug.forward_accel_propagation.forward_linear_accel_mps2 =
            forward_linear_accel_mps2;
        if (wheel_age_s <= config_.forward_accel_propagation_max_wheel_age_s &&
            std::abs(body_forward_speed_mps_) >= config_.forward_accel_propagation_min_speed_mps &&
            std::abs(forward_linear_accel_mps2) <=
                config_.forward_accel_propagation_max_abs_accel_mps2) {
            result.debug.forward_accel_propagation.candidate = true;
            body_forward_speed_mps_ += forward_linear_accel_mps2 * dt_s;
            result.debug.forward_accel_propagation.applied = true;
        }
    }
    body_lateral_speed_mps_ *= lateral_decay;
    body_vertical_speed_mps_ *= vertical_decay;
    SyncNominalVelocityFromBody();
    state_.position_ned_m.x += state_.velocity_ned_mps.x * dt_s;
    state_.position_ned_m.y += state_.velocity_ned_mps.y * dt_s;
    state_.position_ned_m.z += state_.velocity_ned_mps.z * dt_s;
    state_.timestamp_ms = imu_sample.timestamp_ms;

    PropagateCovariance(dt_s);

    result.state = state_;
    result.flags.imu_propagated = true;
    if (config_.enable_full_3d_nominal_attitude) {
        result.note = config_.enable_xy_gyro_tilt_propagation
            ? "3D body-velocity nominal propagation with full gyro tilt propagation"
            : "3D body-velocity nominal propagation with yaw-only tilt hold";
    } else {
        result.note = "yaw-only nominal propagation with explicit body-speed cache";
    }
    FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
    return result;
}

core::ReplayStepResult VehicleEskf3D::UpdateWheelSpeed(const core::WheelSpeedSample& wheel_sample) {
    core::ReplayStepResult result{};
    result.event_kind = core::ReplayEventKind::kWheelSpeed;
    result.event_timestamp_ms = wheel_sample.timestamp_ms;
    result.state = state_;
    result.debug.wheel_speed.attempted = true;
    result.debug.wheel_speed.gate = config_.wheel_speed_nis_gate;

    if (!wheel_sample.valid) {
        result.note = "skip wheel update: invalid sample";
        FinalizeDebugRecord(&result, wheel_sample.timestamp_ms, core::ReplayEventKind::kWheelSpeed);
        return result;
    }

    if (std::abs(wheel_sample.speed_mps) > config_.wheel_reject_speed_mps) {
        result.flags.measurement_rejected = true;
        result.debug.wheel_speed.measured = wheel_sample.speed_mps;
        result.note = "reject wheel update: speed exceeds sanity threshold";
        FinalizeDebugRecord(&result, wheel_sample.timestamp_ms, core::ReplayEventKind::kWheelSpeed);
        return result;
    }

    if (!state_.initialized) {
        body_forward_speed_mps_ = wheel_sample.speed_mps * state_.odo_scale;
        last_wheel_update_timestamp_ms_ = wheel_sample.timestamp_ms;
        result.state = state_;
        result.flags.wheel_applied = true;
        result.debug.wheel_speed.accepted = true;
        result.debug.wheel_speed.measured = body_forward_speed_mps_;
        result.debug.wheel_speed.predicted = body_forward_speed_mps_;
        result.debug.wheel_speed.innovation = 0.0;
        result.note = "cache wheel speed before state initialization";
        FinalizeDebugRecord(&result, wheel_sample.timestamp_ms, core::ReplayEventKind::kWheelSpeed);
        return result;
    }

    const Vector3d velocity = ToEigen(state_.velocity_ned_mps);

    // 轮速量测模型：
    //   z = 0
    //   h(x) = v_body.x - wheel_speed_raw * s_odo
    //
    // 这样写的原因是：
    //   1. 状态里已经包含 odo 比例因子 s_odo
    //   2. 我们希望残差同时对“导航速度”和“比例因子误差”可见
    //
    // 对应残差：
    //   innovation = z - h(x) = wheel_speed_raw * s_odo - v_forward_body_ref
    //
    // 注意这里的前向速度不是“IMU/手机所在点”的前向速度，
    // 而是经过 lever-arm 近似补偿后的“车辆约束参考点前向速度”。
    // 这样 wheel / NHC 才能和支架安装场景更一致。
    const Vector3d body_velocity_at_imu{
        body_forward_speed_mps_,
        body_lateral_speed_mps_,
        body_vertical_speed_mps_,
    };
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    const Vector3d body_velocity_at_vehicle_ref = VehicleReferenceVelocityFromImuPoint(
        body_velocity_at_imu,
        last_body_angular_rate_radps_
    );
    const bool disable_xy_gyro_tilt_wheel_measurement_correction =
        config_.enable_full_3d_nominal_attitude &&
        config_.enable_xy_gyro_tilt_propagation &&
        (!config_.enable_xy_gyro_tilt_measurement_correction ||
         !config_.enable_xy_gyro_tilt_wheel_measurement_correction);
    const bool disable_xy_gyro_tilt_wheel_theta_measurement_correction =
        disable_xy_gyro_tilt_wheel_measurement_correction ||
        (config_.enable_full_3d_nominal_attitude &&
         config_.enable_xy_gyro_tilt_propagation &&
         !config_.enable_xy_gyro_tilt_wheel_theta_measurement_correction);
    const bool disable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction =
        disable_xy_gyro_tilt_wheel_measurement_correction ||
        (config_.enable_full_3d_nominal_attitude &&
         config_.enable_xy_gyro_tilt_propagation &&
         !config_.enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction);
    const LeverArmXyStateProtectionDecision lever_arm_xy_protection =
        EvaluateLeverArmXyStateProtectionDecision(
            wheel_sample.timestamp_ms,
            last_body_angular_rate_radps_
        );
    const double predicted_forward_speed = body_velocity_at_vehicle_ref.x();
    const double scaled_wheel_speed = wheel_sample.speed_mps * state_.odo_scale;
    const double innovation = scaled_wheel_speed - predicted_forward_speed;

    result.debug.wheel_speed.measured = scaled_wheel_speed;
    result.debug.wheel_speed.predicted = predicted_forward_speed;
    result.debug.wheel_speed.innovation = innovation;

    RowVectorState H = RowVectorState::Zero();

    if (config_.enable_full_3d_nominal_attitude) {
        const Matrix3d c_bn = RotationMatrixFromQuaternion(state_.q_nb).transpose();
        const Vector3d body_velocity_at_imu_from_state = c_bn * velocity;
        const Matrix3d body_velocity_skew =
            SkewSymmetricMatrix(body_velocity_at_imu_from_state);

        // d(v_body)/d(dv_ned) = C_bn
        //
        // 所以前向速度对导航系速度误差的 Jacobian，
        // 就是 C_bn 的第一行。
        H.block<1, 3>(0, kVelN) = c_bn.row(0);

        // d(v_body)/d(dtheta) = skew(v_body)
        //
        // 直观理解：
        //   速度向量在车体系里的三个分量，会随着姿态误差发生“分量之间的串动”。
        // 这里取 skew(v_body) 的第一行，表示前向速度对姿态误差的敏感度。
        H.block<1, 3>(0, kThetaX) = body_velocity_skew.row(0);

        // lever-arm 修正项：
        //   v_ref = v_imu - omega x r
        //         = v_imu - (gyro_meas - b_g) x r
        //
        // 所以对陀螺 bias 的 Jacobian 是：
        //   d(v_ref)/d(b_g) = -skew(r)
        //
        // 大白话：
        // - 如果设备离车辆参考点有偏移
        // - 那么“转弯角速度”和“参考点速度”之间就天然耦合
        // - 这条 Jacobian 是让滤波器看见这种耦合，而不是把它全当噪声
        H.block<1, 3>(0, kBiasGx) = LeverArmBiasJacobian().row(0);
        if (disable_xy_gyro_tilt_wheel_theta_measurement_correction) {
            H(0, kThetaX) = 0.0;
            H(0, kThetaY) = 0.0;
        }
        if (disable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction) {
            H(0, kBiasGx) = 0.0;
            H(0, kBiasGy) = 0.0;
        }
    } else {
        const double yaw_rad = YawFromQuaternion(state_.q_nb);
        const double cos_yaw = std::cos(yaw_rad);
        const double sin_yaw = std::sin(yaw_rad);

        // yaw-only nominal 时，前向速度只对平面速度和 yaw 误差敏感。
        H(0, kVelN) = cos_yaw;
        H(0, kVelE) = sin_yaw;
        H(0, kThetaZ) = -sin_yaw * velocity.x() + cos_yaw * velocity.y();
    }

    if (config_.enable_vehicle_reference_lever_arm_xy_state) {
        H.block<1, 2>(0, kLeverArmX) =
            LeverArmStateJacobian(last_body_angular_rate_radps_).row(0);
        if (lever_arm_xy_protection.protect) {
            // 这里不能只保护协方差侧门，
            // 因为 wheel 对 lever-arm x/y 本来就有直接 Jacobian。
            //
            // 大白话：
            // - 如果当前策略说“这次别让 wheel 改安装几何”
            // - 那就得把 H 里的这两列一起关掉
            H.block<1, 2>(0, kLeverArmX).setZero();
        }
    }

    // d(-wheel_speed_raw * s_odo)/d(ds_odo) = -wheel_speed_raw
    //
    // 这项把轮速尺度误差显式放进 Jacobian，
    // 让滤波器可以在长期融合里逐步修正 odo_scale。
    H(0, kOdoScale) = -wheel_sample.speed_mps;

    Eigen::Matrix<double, 1, 1> R;
    R(0, 0) = config_.wheel_speed_std_mps * config_.wheel_speed_std_mps;

    ErrorVector dx = ErrorVector::Zero();
    double nis = 0.0;
    ErrorMatrix covariance_for_wheel_update = covariance_;
    if (disable_xy_gyro_tilt_wheel_theta_measurement_correction ||
        disable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction) {
        std::vector<int> protected_indices;
        if (disable_xy_gyro_tilt_wheel_theta_measurement_correction) {
            protected_indices.push_back(kThetaX);
            protected_indices.push_back(kThetaY);
        }
        if (disable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction) {
            protected_indices.push_back(kBiasGx);
            protected_indices.push_back(kBiasGy);
        }
        covariance_for_wheel_update =
            CovarianceWithProtectedIndicesForCurrentUpdate(
                covariance_for_wheel_update,
                protected_indices
            );
    }
    if (lever_arm_xy_protection.protect) {
        covariance_for_wheel_update =
            CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_for_wheel_update);
    }

    const bool accepted = RunKalmanUpdate<1>(
        Eigen::Matrix<double, 1, 1>::Constant(innovation),
        H,
        R,
        config_.wheel_speed_nis_gate,
        &covariance_for_wheel_update,
        &dx,
        &nis
    );

    if (!accepted) {
        result.state = state_;
        result.flags.measurement_rejected = true;
        result.debug.wheel_speed.nis = nis;
        result.note = "reject wheel update: NIS gate failed (" + FormatNis(nis) + ")";
        FinalizeDebugRecord(&result, wheel_sample.timestamp_ms, core::ReplayEventKind::kWheelSpeed);
        return result;
    }

    // 对当前 land-vehicle 模型来说，轮速本质上是“车体系前向速度”观测。
    //
    // 因此这里做一个明确的工程约束：
    // 1. 轮速更新可以继续修正 yaw / odo_scale / 相关误差协方差
    // 2. 但不让它直接改写当前缓存的 lateral / vertical body speed
    //
    // 原因是前面的真实日志已经暴露出一个很典型的问题：
    // 同样是一条前向轮速量测，如果把 ApplyErrorCorrection() 后反算出来的
    // body velocity 全量照单收下，就可能把本来很小的横向/竖向速度
    // 在单次 wheel update 后突然放大到不合理量级。
    //
    // 对地面车辆来说，这种“前向量测把 v_lat / v_vert 也一起大改掉”的行为
    // 通常不是我们想要的观测效果。
    const double preserved_lateral_speed_mps = body_lateral_speed_mps_;
    const double preserved_vertical_speed_mps = body_vertical_speed_mps_;

    covariance_ = covariance_for_wheel_update;
    ApplyErrorCorrection(dx);
    const Vector3d lever_arm_correction =
        SkewSymmetricMatrix(last_body_angular_rate_radps_) * CurrentVehicleReferenceLeverArmM();
    body_forward_speed_mps_ =
        wheel_sample.speed_mps * state_.odo_scale + lever_arm_correction.x();
    last_wheel_update_timestamp_ms_ = wheel_sample.timestamp_ms;
    body_lateral_speed_mps_ = preserved_lateral_speed_mps;
    body_vertical_speed_mps_ = preserved_vertical_speed_mps;
    SyncNominalVelocityFromBody();
    result.state = state_;
    result.flags.wheel_applied = true;
    result.debug.wheel_speed.accepted = true;
    result.debug.wheel_speed.nis = nis;
    result.note = "apply wheel forward-speed Kalman update";
    if (config_.enable_vehicle_reference_lever_arm_compensation &&
        current_vehicle_ref_to_imu_lever_arm_m.norm() > 1e-6) {
        result.note += " | lever-arm compensated vehicle reference forward speed";
    }
    if (config_.enable_vehicle_reference_lever_arm_xy_state &&
        lever_arm_xy_protection.protect) {
        if (lever_arm_xy_protection.low_yaw_excitation) {
            result.note += " | hold lever-arm xy state: low yaw excitation";
        } else if (lever_arm_xy_protection.gnss_velocity_consistency_missing) {
            result.note += " | hold lever-arm xy state: no recent gnss velocity consistency";
        } else if (lever_arm_xy_protection.gnss_velocity_consistency_failed) {
            result.note +=
                " | hold lever-arm xy state: gnss velocity consistency failed (NIS=" +
                FormatNis(lever_arm_xy_protection.gnss_velocity_nis) + ")";
        }
    }
    if (disable_xy_gyro_tilt_wheel_measurement_correction) {
        result.note += " | ablation: hold xy tilt/bg_x/bg_y from wheel";
    } else {
        if (disable_xy_gyro_tilt_wheel_theta_measurement_correction) {
            result.note += " | ablation: hold xy tilt from wheel";
        }
        if (disable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction) {
            result.note += " | ablation: hold bg_x/bg_y from wheel";
        }
    }
    FinalizeDebugRecord(&result, wheel_sample.timestamp_ms, core::ReplayEventKind::kWheelSpeed);
    return result;
}

core::ReplayStepResult VehicleEskf3D::UpdateNhcConstraint(
    std::int64_t timestamp_ms,
    const core::WheelSpeedSample& wheel_sample,
    const core::ImuSample& imu_sample
) {
    core::ReplayStepResult result{};
    result.event_kind = core::ReplayEventKind::kImu;
    result.event_timestamp_ms = timestamp_ms;
    result.state = state_;

    if (!state_.initialized || !wheel_sample.valid || !imu_sample.valid) {
        result.note = "skip NHC update: uninitialized state or invalid wheel/imu sample";
        FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    // NHC 的动态可信度要基于“补偿到车体系后的 IMU”来判断。
    // 否则安装角没补偿时，原始 IMU 某一轴的转速/加速度并不能代表真实车体转弯和横向动态。
    const core::ImuSample imu_body_sample = TransformImuSampleToVehicleFrame(imu_sample);
    const Vector3d body_angular_rate_radps = CorrectedBodyAngularRateRadps(imu_body_sample);
    const Vector3d body_velocity_at_imu{
        body_forward_speed_mps_,
        body_lateral_speed_mps_,
        body_vertical_speed_mps_,
    };
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    const Vector3d body_velocity_at_vehicle_ref = VehicleReferenceVelocityFromImuPoint(
        body_velocity_at_imu,
        body_angular_rate_radps
    );
    const bool disable_xy_gyro_tilt_measurement_correction =
        config_.enable_full_3d_nominal_attitude &&
        config_.enable_xy_gyro_tilt_propagation &&
        (!config_.enable_xy_gyro_tilt_measurement_correction ||
         !config_.enable_xy_gyro_tilt_nhc_measurement_correction);
    const LeverArmXyStateProtectionDecision lever_arm_xy_protection =
        EvaluateLeverArmXyStateProtectionDecision(
            timestamp_ms,
            body_angular_rate_radps
        );

    const double effective_speed_mps = std::max(
        std::abs(body_velocity_at_vehicle_ref.x()),
        std::abs(wheel_sample.speed_mps * state_.odo_scale)
    );
    const MotionContext motion_context = BuildMotionContext(
        timestamp_ms,
        imu_body_sample,
        &wheel_sample,
        effective_speed_mps
    );
    const MeasurementPolicyDecision policy_decision =
        BuildMeasurementPolicy(motion_context);
    FillMotionContextDebug(motion_context, &result.debug.motion_context);
    FillMeasurementPolicyDebug(policy_decision, &result.debug.policy_decision);

    if (effective_speed_mps < config_.nhc_min_speed_mps) {
        result.note = "skip NHC update: speed below activation threshold";
        FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    if (config_.nhc_min_update_interval_s > 0.0 &&
        last_nhc_attempt_timestamp_ms_ > 0) {
        const double since_last_attempt_s =
            static_cast<double>(timestamp_ms - last_nhc_attempt_timestamp_ms_) * 1e-3;
        if (since_last_attempt_s < config_.nhc_min_update_interval_s) {
            result.note = "skip NHC update: waiting for min update interval";
            FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
            return result;
        }
    }

    result.debug.nhc_velocity.attempted = true;
    result.debug.nhc_velocity.gate = config_.nhc_nis_gate;
    last_nhc_attempt_timestamp_ms_ = timestamp_ms;

    if (!policy_decision.allow_nhc) {
        if (config_.enable_nhc_motion_gate && motion_context.high_dynamic_turn) {
            result.note =
                "skip NHC update: high-dynamic motion gate "
                "(|gyro_z|=" + FormatFixed(std::abs(motion_context.yaw_rate_radps), 3) +
                " rad/s, |a_lat|=" +
                FormatFixed(std::abs(motion_context.lateral_accel_mps2), 3) + " m/s^2)";
        } else if (config_.enable_nhc_outage_aware_gate &&
                   motion_context.nhc_outage_initial_hold_active) {
            result.note =
                "skip NHC update: outage-aware initial hold (" +
                FormatFixed(motion_context.gnss_outage_duration_s, 2) + " s)";
        } else {
            result.note = "skip NHC update: blocked by measurement policy";
        }
        FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    const double predicted_lateral_speed = body_velocity_at_vehicle_ref.y();
    const double predicted_vertical_speed = body_velocity_at_vehicle_ref.z();
    const double predicted_forward_speed = body_velocity_at_vehicle_ref.x();

    Eigen::Matrix<double, 2, 1> innovation;
    innovation << -predicted_lateral_speed, -predicted_vertical_speed;

    result.debug.nhc_velocity.measured = core::Vector3{};
    result.debug.nhc_velocity.predicted = core::Vector3{
        predicted_lateral_speed,
        predicted_vertical_speed,
        0.0,
    };
    result.debug.nhc_velocity.innovation = core::Vector3{
        innovation(0),
        innovation(1),
        0.0,
    };

    Eigen::Matrix<double, 2, kErrorStateDim> H =
        Eigen::Matrix<double, 2, kErrorStateDim>::Zero();

    if (config_.enable_full_3d_nominal_attitude) {
        const Matrix3d c_bn = RotationMatrixFromQuaternion(state_.q_nb).transpose();
        const Vector3d body_velocity_at_imu_from_state =
            c_bn * ToEigen(state_.velocity_ned_mps);
        const Matrix3d body_velocity_skew =
            SkewSymmetricMatrix(body_velocity_at_imu_from_state);

        // NHC 横向 / 竖向速度量测：
        //   z = [0, 0]
        //   h(x) = [v_body.y, v_body.z]
        //
        // 对导航系速度误差的 Jacobian，就是 C_bn 的第 2/3 行；
        // 对姿态误差的 Jacobian，就是 skew(v_body) 的第 2/3 行。
        H.block<2, 3>(0, kVelN) = c_bn.block<2, 3>(1, 0);
        H.block<2, 3>(0, kBiasGx) = LeverArmBiasJacobian().block<2, 3>(1, 0);

        if (config_.enable_xy_gyro_tilt_propagation) {
            H.block<2, 3>(0, kThetaX) = body_velocity_skew.block<2, 3>(1, 0);
            if (disable_xy_gyro_tilt_measurement_correction) {
                H.block<2, 2>(0, kThetaX).setZero();
                H.block<2, 2>(0, kBiasGx).setZero();
            }
        } else {
            // 当前主线虽然 nominal 里保留了 3D quaternion，
            // 但 roll / pitch 并没有走连续 gyro 传播，而是“yaw-only tilt hold”。
            //
            // 这时如果还让 NHC 去修 dtheta_x / dtheta_y，
            // 就会把本来没有被良好传播和建模的 tilt 慢慢推坏。
            // 真实日志里出现的超大 body vertical / lateral speed，
            // 最终就收敛到了这个问题上。
            //
            // 因此在当前工作模式下，NHC 只允许通过 lateral velocity 继续修 yaw，
            // 不再直接碰 roll / pitch。
            H(0, kThetaZ) = body_velocity_skew(1, 2);
        }
    } else {
        const double yaw_rad = YawFromQuaternion(state_.q_nb);
        const double cos_yaw = std::cos(yaw_rad);
        const double sin_yaw = std::sin(yaw_rad);

        H(0, kVelN) = -sin_yaw;
        H(0, kVelE) = cos_yaw;
        H(0, kThetaZ) = -predicted_forward_speed;
        H(1, kVelD) = 1.0;
    }

    if (config_.enable_vehicle_reference_lever_arm_xy_state) {
        H.block<2, 2>(0, kLeverArmX) =
            LeverArmStateJacobian(body_angular_rate_radps).block<2, 2>(1, 0);
        if (lever_arm_xy_protection.protect) {
            // NHC 同理。只切 P 的交叉项还不够，
            // 否则它仍会顺着自己的直接 Jacobian 去改 lever-arm x/y。
            H.block<2, 2>(0, kLeverArmX).setZero();
        }
    }

    Eigen::Matrix<double, 2, 2> R = Eigen::Matrix<double, 2, 2>::Zero();
    const double lateral_std_mps =
        config_.nhc_lateral_velocity_std_mps * policy_decision.nhc_lateral_noise_scale;
    const double vertical_std_mps =
        config_.nhc_vertical_velocity_std_mps * policy_decision.nhc_vertical_noise_scale;
    R(0, 0) = lateral_std_mps * lateral_std_mps;
    R(1, 1) = vertical_std_mps * vertical_std_mps;

    // 这里要特别处理当前的 yaw-only tilt hold 模式。
    //
    // 技术判断：
    // 1. 前面虽然已经把 H 改成“只让 NHC 直接修 yaw，不直接修 roll/pitch”
    // 2. 但只改 H 还不够，因为 Kalman 增益 K = P H' S^-1
    // 3. 如果协方差 P 里仍然存在“theta_x/theta_y 和其它状态”的交叉项，
    //    NHC 仍然会顺着这些交叉项，把 innovation 间接传到 roll/pitch
    //
    // 大白话：
    // - 量测矩阵 H 只是不让 NHC 从正门进 tilt
    // - 协方差交叉项却还可能让它从侧门钻进去
    //
    // 因此在“3D nominal + yaw-only tilt hold”这个工作模式下，
    // 我们对 NHC 再加一层工程保护：
    // - 临时把 P 中和 dtheta_x / dtheta_y 相连的行列清零
    // - 让这次 NHC 更新完全碰不到 roll/pitch
    //
    // 这样做的目标非常务实：
    // 当前 roll/pitch 既没有连续 xy gyro 传播，
    // 也没有稳定可信的在线 tilt 观测链路，
    // 那就不该允许 NHC 通过协方差耦合去“偷偷改 tilt”。
    ErrorMatrix covariance_for_update = covariance_;
    if (disable_xy_gyro_tilt_measurement_correction) {
        covariance_for_update =
            CovarianceWithProtectedXyGyroTiltMeasurementStatesForCurrentUpdate(
                covariance_for_update
            );
    }
    if (config_.enable_full_3d_nominal_attitude &&
        !config_.enable_xy_gyro_tilt_propagation) {
        covariance_for_update.row(kThetaX).setZero();
        covariance_for_update.col(kThetaX).setZero();
        covariance_for_update.row(kThetaY).setZero();
        covariance_for_update.col(kThetaY).setZero();

        // 保留 roll/pitch 自己当前的方差，只切断这次 NHC 更新与其它状态的耦合。
        // 这样不会把“tilt 本身有多不确定”这个事实抹掉，
        // 只是明确声明：这条 NHC 量测这次不负责修 tilt。
        covariance_for_update(kThetaX, kThetaX) = covariance_(kThetaX, kThetaX);
        covariance_for_update(kThetaY, kThetaY) = covariance_(kThetaY, kThetaY);
    }
    if (lever_arm_xy_protection.protect) {
        covariance_for_update =
            CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_for_update);
    }

    ErrorVector dx = ErrorVector::Zero();
    double nis = 0.0;
    const bool accepted = RunKalmanUpdate<2>(
        innovation,
        H,
        R,
        config_.nhc_nis_gate,
        &covariance_for_update,
        &dx,
        &nis
    );

    result.debug.nhc_velocity.nis = nis;
    if (!accepted) {
        result.flags.measurement_rejected = true;
        result.note = "reject NHC update: NIS gate failed (" + FormatNis(nis) + ")";
        if (policy_decision.nhc_lateral_noise_scale > 1.05 ||
            policy_decision.nhc_vertical_noise_scale > 1.05) {
            result.note +=
                " | NHC noise scale lat x" +
                FormatFixed(policy_decision.nhc_lateral_noise_scale, 2) +
                ", vert x" + FormatFixed(policy_decision.nhc_vertical_noise_scale, 2);
        }
        FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    covariance_ = covariance_for_update;
    ApplyErrorCorrection(dx);

    result.state = state_;
    result.flags.nhc_applied = true;
    result.debug.nhc_velocity.accepted = true;
    result.note = "apply throttled NHC lateral/vertical velocity constraint";
    if (policy_decision.nhc_lateral_noise_scale > 1.05 ||
        policy_decision.nhc_vertical_noise_scale > 1.05) {
        result.note +=
            " | NHC noise scale lat x" +
            FormatFixed(policy_decision.nhc_lateral_noise_scale, 2) +
            ", vert x" + FormatFixed(policy_decision.nhc_vertical_noise_scale, 2);
    }
    if (config_.enable_vehicle_reference_lever_arm_compensation &&
        current_vehicle_ref_to_imu_lever_arm_m.norm() > 1e-6) {
        result.note += " | vehicle-reference lever-arm compensated";
    }
    if (config_.enable_vehicle_reference_lever_arm_xy_state &&
        lever_arm_xy_protection.protect) {
        if (lever_arm_xy_protection.low_yaw_excitation) {
            result.note += " | hold lever-arm xy state: low yaw excitation";
        } else if (lever_arm_xy_protection.gnss_velocity_consistency_missing) {
            result.note += " | hold lever-arm xy state: no recent gnss velocity consistency";
        } else if (lever_arm_xy_protection.gnss_velocity_consistency_failed) {
            result.note +=
                " | hold lever-arm xy state: gnss velocity consistency failed (NIS=" +
                FormatNis(lever_arm_xy_protection.gnss_velocity_nis) + ")";
        }
    }
    if (disable_xy_gyro_tilt_measurement_correction) {
        result.note += " | ablation: hold xy tilt/bg_x/bg_y from NHC";
    }
    FinalizeDebugRecord(&result, timestamp_ms, core::ReplayEventKind::kImu);
    return result;
}

core::ReplayStepResult VehicleEskf3D::UpdateGnssPosition(const core::LocalGnssMeasurement& gnss) {
    core::ReplayStepResult result{};
    result.event_kind = core::ReplayEventKind::kGnssPosition;
    result.event_timestamp_ms = gnss.timestamp_ms;
    result.state = state_;

    const auto append_note = [&result](const std::string& text) {
        if (text.empty()) {
            return;
        }
        if (result.note.empty()) {
            result.note = text;
        } else {
            result.note += " | " + text;
        }
    };

    struct GnssPositionAlignmentAssistState {
        GnssPositionAlignmentAssistDecision decision{};
        bool active{false};
        bool without_course_active{false};
        bool near_static_active{false};
    };

    struct GnssRecoveryHoldState {
        GnssRecoveryConfidenceDecision recovery_confidence{};
        bool hold_velocity_after_position_check{false};
        bool hold_course_after_position_check{false};
    };

    struct GnssUpdateContext {
        GnssMeasurementModelBundle measurement_model{};
        Eigen::Matrix<double, 3, 1> position_innovation =
            Eigen::Matrix<double, 3, 1>::Zero();
        double nominal_position_std_m{0.0};
        GnssPositionPreviewBundle preview_bundle{};
        int previous_position_alignment_candidate_count{0};
    };

    struct GnssPrePositionDecision {
        GnssPositionAlignmentAssistState alignment_assist_state{};
        bool allow_position_to_update_device_to_gnss_antenna_xy{false};
        double position_std_m{0.0};
        Eigen::Matrix<double, 3, 3> R_pos_gate = Matrix3d::Zero();
        Eigen::Matrix<double, 3, 3> R_pos_update = Matrix3d::Zero();
        Eigen::Matrix<double, 3, kErrorStateDim> H_pos_for_update =
            Eigen::Matrix<double, 3, kErrorStateDim>::Zero();
        ErrorMatrix covariance_for_position_update = ErrorMatrix::Identity();
    };

    struct GnssPositionUpdateResult {
        bool accepted{false};
        ErrorVector dx = ErrorVector::Zero();
        ErrorMatrix covariance_after_update = ErrorMatrix::Identity();
        double nis_pos{0.0};
    };

    struct GnssPostPositionDecision {
        GnssRecoveryHoldState recovery_hold_state{};
    };

    const auto append_current_yaw_reference_source_note = [&]() {
        if (config_.enable_yaw_mount_residual_state &&
            std::abs(state_.yaw_mount_residual_rad) > 1e-9) {
            append_note(
                "use yaw mount state " +
                FormatFixed(state_.yaw_mount_residual_rad * 180.0 / kPi, 2) +
                " deg"
            );
            return;
        }

        if (gnss_course_yaw_reference_feedback_active_) {
            append_note(
                "use yaw reference feedback " +
                FormatFixed(gnss_course_yaw_reference_feedback_rad_ * 180.0 / kPi, 2) +
                " deg"
            );
        }
    };

    const auto append_outage_prelock_notes = [&](GnssOutageYawPrelockMode prelock_mode) {
        if (prelock_mode == GnssOutageYawPrelockMode::kHardLock) {
            append_note("apply gnss outage-entry yaw pre-lock (hard-lock)");
        } else if (prelock_mode == GnssOutageYawPrelockMode::kBlend) {
            append_note("apply gnss outage-entry yaw pre-lock (blend)");
        }

        if (prelock_mode != GnssOutageYawPrelockMode::kNone) {
            append_current_yaw_reference_source_note();
        }
    };

    const auto update_state_timestamp_if_needed = [&]() {
        if (state_.timestamp_ms < gnss.timestamp_ms) {
            state_.timestamp_ms = gnss.timestamp_ms;
        }
    };

    const auto try_gnss_course_update = [&]() {
        const double gnss_speed_mps = Norm(gnss.velocity_ned_mps);
        if (!gnss.has_velocity ||
            gnss_speed_mps < config_.gnss_course_update_speed_mps ||
            gnss.hdop > config_.gnss_course_max_hdop) {
            return;
        }

        // GNSS course 伪航向量测：
        //   z_course = atan2(v_e_gnss, v_n_gnss)
        //   h_course(x) = yaw
        //
        // 必须强调：
        //   这里不是把 course over ground 当成“严格车头朝向真值”，
        //   而是在车速足够高、GNSS 质量也过关时，把它当成一个保守的伪航向参考。
        //
        // 对当前车载实现来说，这条量测非常重要，
        // 因为现阶段真正能直接约束 yaw 的在线观测并不多。
        const double measured_course_rad = NormalizeAngle(
            std::atan2(gnss.velocity_ned_mps.y, gnss.velocity_ned_mps.x)
        );
        const double predicted_yaw_rad = YawFromQuaternion(state_.q_nb);
        const double predicted_course_rad = PredictedGnssCourseMeasurementRad();
        const double innovation = NormalizeAngle(measured_course_rad - predicted_course_rad);

        result.debug.gnss_course.attempted = true;
        result.debug.gnss_course.measured = measured_course_rad;
        result.debug.gnss_course.predicted = predicted_course_rad;
        result.debug.gnss_course.innovation = innovation;
        result.debug.gnss_course.gate = config_.gnss_course_nis_gate;

        RowVectorState H_course = RowVectorState::Zero();
        H_course(0, kThetaZ) = 1.0;
        if (config_.enable_yaw_mount_residual_state) {
            H_course(0, kYawMountResidual) = 1.0;
        }

        Eigen::Matrix<double, 1, 1> R_course;
        R_course(0, 0) = config_.gnss_course_std_rad * config_.gnss_course_std_rad;

        if (config_.enable_gnss_course_yaw_only_update ||
            config_.enable_yaw_mount_residual_state) {
            // 这条分支是当前主推荐实现：
            // “GNSS course 只修 yaw，不直接去拉速度/位置/bias”。
            //
            // 为什么这么做：
            // 1. course over ground 的物理含义更接近“方向参考”，不是完整状态真值
            // 2. 当前真实日志已经证明，完整 Kalman 回灌会顺着姿态-速度协方差，
            //    把 body lateral speed 拉出很大的单帧尖峰
            // 3. 对车载短时隧道预测来说，我们更想要“稳稳地纠 yaw”，
            //    而不是让一条方向量测去大幅改速度
            //
            // 因此这里采用一个更直观的受限子空间更新：
            // 1. 没开 yaw_mount_state 时：
            //      只修 dtheta_z / yaw
            // 2. 开了 yaw_mount_state 时：
            //      只修 [dtheta_z, d_yaw_mount]
            //      其它状态仍然不直接改
            //
            // 这样虽然比“完整误差态联合回灌”更保守，
            // 但语义更匹配这条量测，也更符合当前低成本车载工程目标。

            const double measurement_variance = R_course(0, 0);
            if (config_.enable_yaw_mount_residual_state) {
                Eigen::Vector2d correction = Eigen::Vector2d::Zero();
                double nis_course = 0.0;
                const bool accepted = RunRestrictedCourseYawMountUpdate(
                    innovation,
                    measurement_variance,
                    config_.gnss_course_nis_gate,
                    &covariance_,
                    &correction,
                    &nis_course
                );

                result.debug.gnss_course.nis = nis_course;
                if (!accepted) {
                    ResetGnssHealthyCourseReferenceState();
                    if (config_.enable_gnss_course_reject_yaw_inflation) {
                        const double min_yaw_variance =
                            config_.gnss_course_reject_inflate_min_yaw_std_rad *
                            config_.gnss_course_reject_inflate_min_yaw_std_rad;
                        covariance_(kThetaZ, kThetaZ) =
                            std::max(covariance_(kThetaZ, kThetaZ), min_yaw_variance);
                    }
                    append_note(
                        "reject gnss course pseudo-heading update by NIS (" +
                        FormatNis(nis_course) + ")"
                    );
                    return;
                }

                // 这里仍然坚持“course 只改方向相关状态”的工程原则：
                // - correction(0) 修 yaw
                // - correction(1) 修 yaw_mount_state
                // - 位置/速度/bias 均值完全不动
                state_.q_nb = ReplaceYawPreserveTilt(
                    state_.q_nb,
                    NormalizeAngle(predicted_yaw_rad + correction(0))
                );
                state_.yaw_mount_residual_rad = std::clamp(
                    state_.yaw_mount_residual_rad + correction(1),
                    -config_.max_abs_yaw_mount_residual_rad,
                    config_.max_abs_yaw_mount_residual_rad
                );
                SyncBodyVelocityFromNominal();

                result.flags.gnss_course_applied = true;
                result.debug.gnss_course.accepted = true;
                UpdateGnssHealthyCourseReference(
                    gnss.timestamp_ms,
                    measured_course_rad,
                    innovation
                );
                append_note("apply gnss course pseudo-heading update (yaw + yaw-mount-state)");
                return;
            }

            const double prior_yaw_variance =
                std::max(covariance_(kThetaZ, kThetaZ), 1e-9);
            const double innovation_variance =
                std::max(prior_yaw_variance + measurement_variance, 1e-9);
            const double nis_course = innovation * innovation / innovation_variance;

            result.debug.gnss_course.nis = nis_course;
            if (nis_course > config_.gnss_course_nis_gate) {
                ResetGnssHealthyCourseReferenceState();
                if (config_.enable_gnss_course_reject_yaw_inflation) {
                    const double min_yaw_variance =
                        config_.gnss_course_reject_inflate_min_yaw_std_rad *
                        config_.gnss_course_reject_inflate_min_yaw_std_rad;
                    covariance_(kThetaZ, kThetaZ) =
                        std::max(covariance_(kThetaZ, kThetaZ), min_yaw_variance);
                }
                append_note(
                    "reject gnss course pseudo-heading update by NIS (" +
                    FormatNis(nis_course) + ")"
                );
                return;
            }

            const double yaw_gain = prior_yaw_variance / innovation_variance;
            const double yaw_correction = yaw_gain * innovation;
            const double corrected_yaw_rad =
                NormalizeAngle(predicted_yaw_rad + yaw_correction);
            state_.q_nb = ReplaceYawPreserveTilt(state_.q_nb, corrected_yaw_rad);

            const double cross_scale = 1.0 - yaw_gain;
            for (int state_index = 0; state_index < kErrorStateDim; ++state_index) {
                if (state_index == kThetaZ) {
                    continue;
                }
                covariance_(state_index, kThetaZ) *= cross_scale;
                covariance_(kThetaZ, state_index) = covariance_(state_index, kThetaZ);
            }
            covariance_(kThetaZ, kThetaZ) =
                cross_scale * cross_scale * prior_yaw_variance +
                yaw_gain * yaw_gain * measurement_variance;

            SyncBodyVelocityFromNominal();

            result.flags.gnss_course_applied = true;
            result.debug.gnss_course.accepted = true;
            UpdateGnssHealthyCourseReference(
                gnss.timestamp_ms,
                measured_course_rad,
                innovation
            );
            append_note("apply gnss course pseudo-heading update (yaw-only)");
            return;
        }

        ErrorVector dx_course = ErrorVector::Zero();
        double nis_course = 0.0;
        const bool course_accepted = RunKalmanUpdate<1>(
            Eigen::Matrix<double, 1, 1>::Constant(innovation),
            H_course,
            R_course,
            config_.gnss_course_nis_gate,
            &covariance_,
            &dx_course,
            &nis_course
        );

        result.debug.gnss_course.nis = nis_course;
        if (!course_accepted) {
            ResetGnssHealthyCourseReferenceState();
            if (config_.enable_gnss_course_reject_yaw_inflation) {
                const double min_yaw_variance =
                    config_.gnss_course_reject_inflate_min_yaw_std_rad *
                    config_.gnss_course_reject_inflate_min_yaw_std_rad;

                // 这里不直接用 GNSS course 硬改 yaw，
                // 而是先把 dtheta_z 的协方差抬高到一个更现实的量级。
                //
                // 工程直觉：
                //   当前 course 已经告诉我们“现有 yaw 很可能不对”，
                //   但单帧又未必值得直接硬重置。
                // 所以先让滤波器降低自信，给下一帧 course 更大的接入空间。
                covariance_(kThetaZ, kThetaZ) =
                    std::max(covariance_(kThetaZ, kThetaZ), min_yaw_variance);
            }
            append_note(
                "reject gnss course pseudo-heading update by NIS (" +
                FormatNis(nis_course) + ")"
            );
            return;
        }

        ApplyErrorCorrection(dx_course);
        result.flags.gnss_course_applied = true;
        result.debug.gnss_course.accepted = true;
        UpdateGnssHealthyCourseReference(
            gnss.timestamp_ms,
            measured_course_rad,
            innovation
        );
        append_note("apply gnss course pseudo-heading update");
    };

    if (!gnss.useful || !gnss.has_position) {
        ResetGnssRecoveryWarmupState();
        consecutive_gnss_reacquire_candidates_ = 0;
        ResetGnssPositionAlignmentAssistState();
        const GnssOutageYawPrelockMode prelock_mode = MarkGnssOutageStart(gnss.timestamp_ms);
        result.flags.measurement_rejected = true;
        result.note = "skip gnss position update: unusable fix";
        append_outage_prelock_notes(prelock_mode);
        FinalizeDebugRecord(&result, gnss.timestamp_ms, core::ReplayEventKind::kGnssPosition);
        return result;
    }

    if (!state_.initialized) {
        state_.position_ned_m = ToCore(MeasuredDevicePointPositionFromGnssMeasurementNedM(gnss));
        if (gnss.has_velocity) {
            state_.velocity_ned_mps = ToCore(MeasuredDevicePointVelocityFromGnssMeasurementNedMps(gnss));
            if (Norm(gnss.velocity_ned_mps) >= config_.gnss_course_init_speed_mps) {
                state_.q_nb = ReplaceYawPreserveTilt(
                    state_.q_nb,
                    AdjustedGnssCourseReference(
                        std::atan2(gnss.velocity_ned_mps.y, gnss.velocity_ned_mps.x)
                    )
                );
            }
        }
        state_.timestamp_ms = gnss.timestamp_ms;
        state_.initialized = true;
        SyncBodyVelocityFromNominal();
        last_nhc_attempt_timestamp_ms_ = 0;
        ResetGnssReacquisitionCounters();
        ResetGnssPositionAlignmentAssistState();
        last_gnss_fix_useful_ = true;
        consecutive_gnss_recovery_stable_fixes_ =
            IsGnssRecoveryStableFixMeasurement(config_, gnss) ? 1 : 0;
        ClearGnssOutage(gnss.timestamp_ms);
        ResetCovariance();
        result.state = state_;
        result.flags.gnss_position_applied = true;
        result.note = "initialize state from first projected gnss fix";
        FinalizeDebugRecord(&result, gnss.timestamp_ms, core::ReplayEventKind::kGnssPosition);
        return result;
    }

    // GNSS 恢复预热计数：
    // 1. 如果上一帧 GNSS 是无效的，而这一帧刚恢复 useful=true，
    //    那就从 0 开始重新累计“连续稳定 fix 数”
    // 2. 只有 HDOP / 卫星数达到基本要求时，才把它算作“稳定 fix”
    // 3. 在连续稳定 fix 数还没达标前，先不让 GNSS 位置/速度真正进滤波器
    //
    // 大白话：
    // - 隧道口第一帧 useful=true 不代表真的恢复稳了
    // - 先让它连续过几次体检，再交给 KF
    const GnssRecoveryTrackingDecision recovery_tracking =
        AdvanceGnssRecoveryTrackingDecision(
            config_,
            GnssRecoveryTrackingInputs{
                last_gnss_fix_useful_,
                consecutive_gnss_recovery_stable_fixes_,
                IsGnssRecoveryStableFixMeasurement(config_, gnss),
            }
        );
    last_gnss_fix_useful_ = true;
    consecutive_gnss_recovery_stable_fixes_ =
        recovery_tracking.next_consecutive_stable_fix_count;

    const GnssRecoveryStageDecision recovery_stage = recovery_tracking.stage;
    const bool recovery_warmup_active = recovery_stage.recovery_warmup_active;

    if (recovery_warmup_active) {
        const GnssReacquisitionDecision warmup_reacquisition =
            EvaluateGnssReacquisitionDecision(
                config_,
                GnssReacquisitionDecisionInputs{
                    consecutive_gnss_position_rejects_,
                    consecutive_gnss_reacquire_candidates_,
                    IsGnssReacquisitionCandidateMeasurement(config_, gnss),
                }
            );
        consecutive_gnss_reacquire_candidates_ =
            warmup_reacquisition.next_consecutive_candidate_count;
        ResetGnssPositionAlignmentAssistState();
        const GnssOutageYawPrelockMode prelock_mode = MarkGnssOutageStart(gnss.timestamp_ms);

        // 注意：恢复预热阶段不能放开 course 伪航向更新。
        //
        // 真实日志已经证明：
        // 1. course 更新虽然量测维度只有 1 维
        // 2. 但由于协方差里 yaw 和速度存在耦合，Kalman 增益可能顺带改到速度状态
        // 3. 在长失锁后的大协方差窗口里，这个副作用会被显著放大
        //
        // 大白话：
        // - 既然这一帧 GNSS 还在恢复预热，还不值得相信
        // - 那就别让它先用 course 偷偷改 yaw 和速度
        // - 等连续稳定帧数够了，再一起走正常 GNSS 更新

        result.note =
            "skip gnss position update: recovery warmup (" +
            std::to_string(consecutive_gnss_recovery_stable_fixes_) +
            "/" +
            std::to_string(config_.gnss_recovery_good_fix_count_threshold) +
            ", hdop=" +
            FormatFixed(gnss.hdop, 3) +
            ", sats=" +
            std::to_string(gnss.satellites_used) +
            ")";
        append_outage_prelock_notes(prelock_mode);
        update_state_timestamp_if_needed();
        FinalizeDebugRecord(&result, gnss.timestamp_ms, core::ReplayEventKind::kGnssPosition);
        return result;
    }

    // 恢复软启动阶段索引：
    // - 0：还没到“真正放行”的阶段
    // - 1：恢复预热刚结束后的第一帧正式放行 fix
    // - 2：第二帧正式放行 fix
    //
    // 大白话：
    // - 预热负责“先别进”
    // - 软启动负责“开始进了，但先轻一点”
    const int recovery_fix_index_after_warmup =
        recovery_stage.recovery_fix_index_after_warmup;
    const bool recovery_soft_start_position_active =
        recovery_stage.recovery_soft_start_position_active;
    const bool hold_velocity_for_recovery_soft_start =
        recovery_stage.hold_velocity_for_soft_start;
    const bool hold_course_for_recovery_soft_start =
        recovery_stage.hold_course_for_soft_start;

    const auto build_gnss_position_preview_bundle =
        [&](const GnssMeasurementModelBundle& measurement_model,
            const Eigen::Matrix<double, 3, 1>& position_innovation) {
            GnssPositionPreviewBundle preview{};
            preview.gnss_has_velocity = gnss.has_velocity;
            preview.gnss_hdop = gnss.hdop;
            preview.gnss_satellites_used = gnss.satellites_used;
            preview.position_innovation_norm_m = position_innovation.norm();
            if (!gnss.has_velocity) {
                return preview;
            }

            preview.gnss_speed_mps = Norm(gnss.velocity_ned_mps);

            const Eigen::Matrix<double, 3, 1> velocity_innovation_preview =
                measurement_model.measured_raw_velocity_ned_mps -
                measurement_model.predicted_gnss_velocity_ned_mps;
            const double velocity_std_mps_preview =
                std::max(
                    config_.gnss_velocity_std_mps,
                    config_.gnss_velocity_std_mps * std::max(1.0, gnss.hdop)
                );
            const Eigen::Matrix<double, 3, 3> velocity_R_preview =
                Matrix3d::Identity() * velocity_std_mps_preview * velocity_std_mps_preview;
            const ErrorMatrix velocity_preview_covariance =
                CovarianceWithProtectedSlowStatesForCurrentUpdate(
                    covariance_,
                    config_.enable_gnss_odo_scale_protection,
                    config_.enable_vehicle_reference_lever_arm_xy_state &&
                        !measurement_model.velocity_directly_observes_lever_arm_xy,
                    config_.enable_device_to_gnss_antenna_xy_state &&
                        !measurement_model.velocity_directly_observes_device_to_gnss_antenna_xy
                );
            const Eigen::Matrix<double, 3, 3> velocity_S_preview =
                measurement_model.H_vel * velocity_preview_covariance *
                    measurement_model.H_vel.transpose() +
                velocity_R_preview;
            const Eigen::LDLT<Eigen::Matrix<double, 3, 3>> velocity_solver(
                velocity_S_preview
            );
            if (velocity_solver.info() == Eigen::Success) {
                preview.velocity_preview_available = true;
                preview.velocity_nis_preview =
                    velocity_innovation_preview.transpose() *
                    velocity_solver.solve(velocity_innovation_preview);
            }

            preview.course_preview_available =
                preview.gnss_speed_mps >= config_.gnss_course_update_speed_mps &&
                gnss.hdop <= config_.gnss_course_max_hdop;
            if (!preview.course_preview_available) {
                return preview;
            }

            const double measured_course_rad = NormalizeAngle(
                std::atan2(gnss.velocity_ned_mps.y, gnss.velocity_ned_mps.x)
            );
            const double predicted_course_rad = PredictedGnssCourseMeasurementRad();
            const double course_innovation =
                NormalizeAngle(measured_course_rad - predicted_course_rad);
            const double course_measurement_variance =
                config_.gnss_course_std_rad * config_.gnss_course_std_rad;
            double course_innovation_variance = std::max(
                covariance_(kThetaZ, kThetaZ) + course_measurement_variance,
                1e-9
            );
            if (config_.enable_yaw_mount_residual_state) {
                course_innovation_variance = std::max(
                    covariance_(kThetaZ, kThetaZ) +
                        covariance_(kYawMountResidual, kYawMountResidual) +
                        2.0 * covariance_(kThetaZ, kYawMountResidual) +
                        course_measurement_variance,
                    1e-9
                );
            }
            preview.course_nis_preview =
                course_innovation * course_innovation / course_innovation_variance;
            return preview;
        };

    const auto evaluate_preview_supervisor =
        [&](double position_nis,
            int previous_position_alignment_candidate_count,
            const GnssPositionPreviewBundle& preview_bundle) {
            return EvaluateGnssPositionPreviewSupervisorDecision(
                config_,
                GnssPositionPreviewSupervisorInputs{
                    recovery_soft_start_position_active,
                    recovery_fix_index_after_warmup,
                    previous_position_alignment_candidate_count,
                    position_nis,
                    preview_bundle,
                }
            );
        };

    const auto build_position_alignment_assist_state =
        [&](const GnssPositionPreviewBundle& preview_bundle,
            int previous_position_alignment_candidate_count) {
            GnssPositionAlignmentAssistState state{};
            state.decision =
                evaluate_preview_supervisor(
                    std::numeric_limits<double>::infinity(),
                    previous_position_alignment_candidate_count,
                    preview_bundle
                )
                    .alignment_assist;
            state.active =
                state.decision.active_mode != GnssPositionAlignmentAssistMode::kNone;
            state.without_course_active =
                state.decision.active_mode == GnssPositionAlignmentAssistMode::kWithoutCourse;
            state.near_static_active =
                state.decision.active_mode == GnssPositionAlignmentAssistMode::kNearStatic;
            return state;
        };

    const auto build_recovery_hold_state =
        [&](double position_nis,
            const GnssPositionPreviewBundle& preview_bundle,
            int previous_position_alignment_candidate_count) {
            GnssRecoveryHoldState state{};
            state.recovery_confidence =
                evaluate_preview_supervisor(
                    position_nis,
                    previous_position_alignment_candidate_count,
                    preview_bundle
                )
                    .recovery_confidence;
            state.hold_velocity_after_position_check =
                hold_velocity_for_recovery_soft_start &&
                !state.recovery_confidence.release_velocity_and_course_for_low_position_nis &&
                !state.recovery_confidence.release_velocity_for_confidence;
            state.hold_course_after_position_check =
                hold_course_for_recovery_soft_start &&
                !state.recovery_confidence.release_velocity_and_course_for_low_position_nis &&
                !state.recovery_confidence.release_course_for_confidence;
            return state;
        };

    const auto append_position_alignment_assist_note =
        [&](const GnssPositionAlignmentAssistState& assist_state) {
            if (!assist_state.active) {
                return;
            }

            append_note(
                std::string(assist_state.near_static_active
                    ? "position alignment assist (near-static): shrink gnss position std x"
                    : (assist_state.without_course_active
                        ? "position alignment assist (without course): shrink gnss position std x"
                        : "position alignment assist: shrink gnss position std x")) +
                FormatFixed(assist_state.decision.position_std_scale, 2) +
                " after " +
                std::to_string(consecutive_gnss_position_alignment_candidates_) +
                " consistent large-innovation fixes"
            );
        };

    const auto build_gnss_update_context = [&]() {
        GnssUpdateContext context{};
        context.measurement_model = BuildGnssMeasurementModelBundle(gnss);

        // 位置量测模型：
        //   z_pos = GNSS raw position measurement
        //   h_pos(x) = bundle.predicted_gnss_position_ned_m
        //
        // 直观理解：
        // - 先让 bundle 明确“这条 GNSS position 量的是哪个点”
        // - 再用 bundle 给出的预测量和 Jacobian 做 KF
        context.position_innovation =
            context.measurement_model.measured_raw_position_ned_m -
            context.measurement_model.predicted_gnss_position_ned_m;
        context.nominal_position_std_m =
            std::max(
                config_.gnss_position_std_m,
                config_.gnss_position_std_m * std::max(1.0, gnss.hdop)
            );
        context.preview_bundle =
            build_gnss_position_preview_bundle(
                context.measurement_model,
                context.position_innovation
            );
        context.previous_position_alignment_candidate_count =
            consecutive_gnss_position_alignment_candidates_;
        return context;
    };

    const auto evaluate_pre_position_decision =
        [&](const GnssUpdateContext& context) {
            GnssPrePositionDecision decision{};
            decision.position_std_m = context.nominal_position_std_m;
            if (recovery_soft_start_position_active) {
                decision.position_std_m *=
                    std::max(1.0, config_.gnss_recovery_first_fix_position_std_scale);
            }

            decision.alignment_assist_state =
                build_position_alignment_assist_state(
                    context.preview_bundle,
                    context.previous_position_alignment_candidate_count
                );
            if (decision.alignment_assist_state.active) {
                decision.position_std_m *=
                    decision.alignment_assist_state.decision.position_std_scale;
            }
            decision.H_pos_for_update = context.measurement_model.H_pos;

            if (context.measurement_model.position_reference_point ==
                GnssMeasurementReferencePoint::kExternalAntennaPoint) {
                const GnssExternalAntennaPositionStateUpdateDecision antenna_position_decision =
                    EvaluateGnssExternalAntennaPositionStateUpdateDecision(
                        config_,
                        GnssExternalAntennaPositionStateUpdateInputs{
                            recovery_soft_start_position_active,
                            consecutive_gnss_recovery_stable_fixes_,
                            std::abs(last_body_angular_rate_radps_.z()),
                            context.preview_bundle,
                        }
                    );
                decision.allow_position_to_update_device_to_gnss_antenna_xy =
                    antenna_position_decision.allow_position_to_update_device_to_gnss_antenna_xy;
            }
            if (!decision.allow_position_to_update_device_to_gnss_antenna_xy) {
                decision.H_pos_for_update.block<3, 2>(0, kDeviceToGnssAntennaX).setZero();
            }

            decision.R_pos_gate =
                Matrix3d::Identity() * context.nominal_position_std_m *
                context.nominal_position_std_m;
            decision.R_pos_update =
                Matrix3d::Identity() * decision.position_std_m * decision.position_std_m;
            decision.covariance_for_position_update = covariance_;
            decision.covariance_for_position_update =
                CovarianceWithProtectedSlowStatesForCurrentUpdate(
                    decision.covariance_for_position_update,
                    config_.enable_gnss_odo_scale_protection,
                    config_.enable_vehicle_reference_lever_arm_xy_state &&
                        !context.measurement_model.position_directly_observes_lever_arm_xy,
                    config_.enable_device_to_gnss_antenna_xy_state &&
                        !(decision.allow_position_to_update_device_to_gnss_antenna_xy &&
                          context.measurement_model
                              .position_directly_observes_device_to_gnss_antenna_xy)
                );
            return decision;
        };

    const auto apply_gnss_position_update =
        [&](const GnssUpdateContext& context,
            const GnssPrePositionDecision& decision) {
            GnssPositionUpdateResult update_result{};
            update_result.dx = ErrorVector::Zero();
            ErrorMatrix covariance_for_position_update =
                decision.covariance_for_position_update;
            update_result.accepted = RunKalmanUpdateWithSeparateGateNoise<3>(
                context.position_innovation,
                decision.H_pos_for_update,
                decision.R_pos_gate,
                decision.R_pos_update,
                config_.gnss_position_nis_gate,
                &covariance_for_position_update,
                &update_result.dx,
                &update_result.nis_pos
            );
            update_result.covariance_after_update = covariance_for_position_update;
            return update_result;
        };

    const auto build_post_position_decision =
        [&](const GnssUpdateContext& context, double position_nis) {
            GnssPostPositionDecision decision{};
            decision.recovery_hold_state =
                build_recovery_hold_state(
                    position_nis,
                    context.preview_bundle,
                    context.previous_position_alignment_candidate_count
                );
            return decision;
        };

    // Stage 1: 先把这一帧 GNSS 的上下文和 preview 体检单准备好。
    const GnssUpdateContext update_context = build_gnss_update_context();
    result.debug.gnss_position.attempted = true;
    result.debug.gnss_position.measured = gnss.position_ned_m;
    result.debug.gnss_position.predicted =
        ToCore(update_context.measurement_model.predicted_gnss_position_ned_m);
    result.debug.gnss_position.innovation = ToCore(update_context.position_innovation);
    result.debug.gnss_position.gate = config_.gnss_position_nis_gate;

    // Stage 2: 在真正做 position KF 更新之前，先决定这帧该怎么接。
    const GnssPrePositionDecision pre_position_decision =
        evaluate_pre_position_decision(update_context);
    consecutive_gnss_position_alignment_candidates_ =
        pre_position_decision.alignment_assist_state.decision
            .next_consecutive_candidate_count;

    // Stage 3: 执行 position 更新，然后根据结果走 rejected/accepted 两条后续链。
    const GnssPositionUpdateResult position_update_result =
        apply_gnss_position_update(update_context, pre_position_decision);
    result.debug.gnss_position.correction_dx = ToCoreArray(position_update_result.dx);

    if (!position_update_result.accepted) {
        ++consecutive_gnss_position_rejects_;
        MarkGnssOutageStart(gnss.timestamp_ms);
        result.state = state_;
        result.flags.measurement_rejected = true;
        result.debug.gnss_position.nis = position_update_result.nis_pos;
        result.note =
            "reject gnss position update: NIS gate failed (" +
            FormatNis(position_update_result.nis_pos) + ")";

        const GnssRejectedPositionHandlingDecision rejected_position_handling =
            EvaluateGnssRejectedPositionHandlingDecision(
                config_,
                GnssRejectedPositionHandlingInputs{
                    consecutive_gnss_position_rejects_,
                    consecutive_gnss_reacquire_candidates_,
                    IsGnssReacquisitionCandidateMeasurement(config_, gnss),
                    hold_course_for_recovery_soft_start,
                    update_context.preview_bundle.gnss_has_velocity,
                    update_context.preview_bundle.gnss_speed_mps,
                    update_context.preview_bundle.gnss_hdop,
                }
            );
        consecutive_gnss_reacquire_candidates_ =
            rejected_position_handling.next_consecutive_reacquire_candidate_count;

        const bool trigger_gnss_reacquisition_reset =
            rejected_position_handling.trigger_reacquisition_reset;

        // 即使位置被拒，如果当前 GNSS 速度方向质量足够好，
        // 仍然值得尝试用 course 去约束 yaw。
        // 这能避免“位置一旦长期拒绝，yaw 也完全失去外部参考”的情况。
        //
        // 但这里再加一层优先级：
        // - 如果这一帧已经满足 reacq reset 条件
        // - 那就直接走 reset，不再让 course 先做一次小修正
        //
        // 大白话：
        // - 同一帧既然都决定“整包重接”了
        // - 就别先来一脚轻微的 course 更新，再马上硬 reset
        if (rejected_position_handling.should_note_soft_start_skip) {
            append_note("skip gnss course pseudo-heading update: recovery soft-start");
        }
        if (rejected_position_handling.allow_course_update) {
            try_gnss_course_update();
        }

        if (trigger_gnss_reacquisition_reset) {
            const bool yaw_reset_from_velocity =
                gnss.has_velocity &&
                Norm(gnss.velocity_ned_mps) >= config_.gnss_reacquire_min_speed_mps;

            ApplyGnssReacquisitionReset(gnss);
            result.flags.measurement_rejected = false;
            result.flags.gnss_position_applied = true;
            if (gnss.has_velocity) {
                result.flags.gnss_velocity_applied = true;
            }
            if (yaw_reset_from_velocity) {
                result.flags.gnss_course_applied = true;
            }
            append_note(
                "apply gnss re-acquisition reset after " +
                std::to_string(consecutive_gnss_position_rejects_) +
                " rejects and " +
                std::to_string(consecutive_gnss_reacquire_candidates_) +
                " good candidates"
            );
            append_current_yaw_reference_source_note();
            ClearGnssOutage(gnss.timestamp_ms);
            ResetGnssReacquisitionCounters();
            ResetGnssPositionAlignmentAssistState();
        }

        update_state_timestamp_if_needed();
        FinalizeDebugRecord(&result, gnss.timestamp_ms, core::ReplayEventKind::kGnssPosition);
        return result;
    }

    covariance_ = position_update_result.covariance_after_update;
    ApplyErrorCorrection(position_update_result.dx);
    result.flags.gnss_position_applied = true;
    result.debug.gnss_position.accepted = true;
    result.debug.gnss_position.nis = position_update_result.nis_pos;
    ClearGnssOutage(gnss.timestamp_ms);
    ResetGnssReacquisitionCounters();
    append_note("apply gnss position Kalman update");
    if (pre_position_decision.allow_position_to_update_device_to_gnss_antenna_xy &&
        (std::abs(position_update_result.dx(kDeviceToGnssAntennaX)) > 1e-9 ||
         std::abs(position_update_result.dx(kDeviceToGnssAntennaY)) > 1e-9)) {
        append_note("external antenna position: direct antenna xy calibration update");
    }
    if (recovery_soft_start_position_active) {
        append_note(
            "recovery soft-start: inflate gnss position std x" +
            FormatFixed(std::max(1.0, config_.gnss_recovery_first_fix_position_std_scale), 1)
        );
    }
    append_position_alignment_assist_note(pre_position_decision.alignment_assist_state);

    const GnssPostPositionDecision post_position_decision =
        build_post_position_decision(update_context, position_update_result.nis_pos);
    const GnssRecoveryHoldState& recovery_hold_state =
        post_position_decision.recovery_hold_state;
    const GnssRecoveryConfidenceDecision& recovery_confidence =
        post_position_decision.recovery_hold_state.recovery_confidence;
    const bool release_velocity_and_course_for_low_position_nis =
        recovery_confidence.release_velocity_and_course_for_low_position_nis;
    const bool release_velocity_for_recovery_confidence =
        recovery_confidence.release_velocity_for_confidence;
    const bool release_course_for_recovery_confidence =
        recovery_confidence.release_course_for_confidence;
    const int recovery_confidence_score =
        recovery_confidence.recovery_confidence_score;
    const bool hold_velocity_after_position_check =
        recovery_hold_state.hold_velocity_after_position_check;
    const bool hold_course_after_position_check =
        recovery_hold_state.hold_course_after_position_check;

    if (release_velocity_and_course_for_low_position_nis) {
        append_note(
            "recovery soft-start: position NIS low, release gnss velocity/course"
        );
    } else if (release_velocity_for_recovery_confidence ||
               release_course_for_recovery_confidence) {
        append_note(
            "recovery confidence release: score=" +
            std::to_string(recovery_confidence_score) +
            ", vel_nis=" +
            FormatFixed(update_context.preview_bundle.velocity_nis_preview, 3) +
            ", course_nis=" +
            FormatFixed(update_context.preview_bundle.course_nis_preview, 3)
        );
    }

    if (gnss.has_velocity) {
        if (hold_velocity_after_position_check) {
            // 这一步虽然还没真正接入 GNSS velocity 更新，
            // 但对 lever-arm x/y 来说，已经足够说明“当前这帧 GNSS 速度还不该拿来当监督依据”。
            //
            // 大白话：
            // - 既然 recovery soft-start 还在拦着这条速度
            // - 那 wheel / NHC 也不该借着旧结论继续收安装几何
            UpdateLeverArmXyStateGnssVelocityConsistency(
                gnss.timestamp_ms,
                false,
                std::numeric_limits<double>::infinity()
            );
            append_note("skip gnss velocity update: recovery soft-start");
        } else {
            // 速度量测模型：
            //   z_vel = GNSS raw velocity measurement
            //   h_vel(x) = bundle.predicted_gnss_velocity_ned_mps
            //
            // 当前稳定主线下，这仍然等价于“设备点速度更新设备点 nominal”；
            // 但现在这层语义已经被 bundle 显式接管。
            Eigen::Matrix<double, 3, 1> velocity_innovation =
                update_context.measurement_model.measured_raw_velocity_ned_mps -
                update_context.measurement_model.predicted_gnss_velocity_ned_mps;
            result.debug.gnss_velocity.attempted = true;
            result.debug.gnss_velocity.measured = gnss.velocity_ned_mps;
            result.debug.gnss_velocity.predicted =
                ToCore(update_context.measurement_model.predicted_gnss_velocity_ned_mps);
            result.debug.gnss_velocity.innovation = ToCore(velocity_innovation);
            result.debug.gnss_velocity.gate = config_.gnss_velocity_nis_gate;

            const double velocity_std_mps =
                std::max(
                    config_.gnss_velocity_std_mps,
                    config_.gnss_velocity_std_mps * std::max(1.0, gnss.hdop)
                );
            Eigen::Matrix<double, 3, 3> R_vel =
                Matrix3d::Identity() * velocity_std_mps * velocity_std_mps;

            ErrorMatrix covariance_for_velocity_update =
                CovarianceWithProtectedSlowStatesForCurrentUpdate(
                    covariance_,
                    config_.enable_gnss_odo_scale_protection,
                    config_.enable_vehicle_reference_lever_arm_xy_state &&
                        !update_context.measurement_model.velocity_directly_observes_lever_arm_xy,
                    config_.enable_device_to_gnss_antenna_xy_state &&
                        !update_context.measurement_model
                             .velocity_directly_observes_device_to_gnss_antenna_xy
                );

            ErrorVector dx_vel = ErrorVector::Zero();
            double nis_vel = 0.0;
            const bool velocity_accepted = RunKalmanUpdate<3>(
                velocity_innovation,
                update_context.measurement_model.H_vel,
                R_vel,
                config_.gnss_velocity_nis_gate,
                &covariance_for_velocity_update,
                &dx_vel,
                &nis_vel
            );
            result.debug.gnss_velocity.correction_dx = ToCoreArray(dx_vel);

            if (velocity_accepted) {
                const bool lever_arm_xy_consistency_ok =
                    nis_vel <=
                    config_.vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_nis;
                UpdateLeverArmXyStateGnssVelocityConsistency(
                    gnss.timestamp_ms,
                    lever_arm_xy_consistency_ok,
                    nis_vel
                );
                covariance_ = covariance_for_velocity_update;
                ApplyErrorCorrection(dx_vel);
                result.flags.gnss_velocity_applied = true;
                result.debug.gnss_velocity.accepted = true;
                result.debug.gnss_velocity.nis = nis_vel;
                append_note("apply gnss velocity Kalman update");
                if (!lever_arm_xy_consistency_ok &&
                    config_.enable_vehicle_reference_lever_arm_xy_state &&
                    config_.enable_vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_gate) {
                    append_note(
                        "gnss velocity accepted but keep lever-arm xy frozen: consistency NIS=" +
                        FormatNis(nis_vel)
                    );
                }
            } else {
                UpdateLeverArmXyStateGnssVelocityConsistency(
                    gnss.timestamp_ms,
                    false,
                    nis_vel
                );
                result.debug.gnss_velocity.nis = nis_vel;
                append_note("reject gnss velocity update by NIS (" + FormatNis(nis_vel) + ")");
            }
        }
    }

    if (hold_course_after_position_check) {
        const double gnss_speed_mps = Norm(gnss.velocity_ned_mps);
        if (gnss.has_velocity &&
            gnss_speed_mps >= config_.gnss_course_update_speed_mps &&
            gnss.hdop <= config_.gnss_course_max_hdop) {
            append_note("skip gnss course pseudo-heading update: recovery soft-start");
        }
    } else {
        try_gnss_course_update();
    }

    update_state_timestamp_if_needed();

    result.state = state_;
    FinalizeDebugRecord(&result, gnss.timestamp_ms, core::ReplayEventKind::kGnssPosition);
    return result;
}

core::ReplayStepResult VehicleEskf3D::UpdateStaticConstraint(
    const core::ImuSample& imu_sample,
    const core::WheelSpeedSample& wheel_sample
) {
    core::ReplayStepResult result{};
    result.event_kind = core::ReplayEventKind::kImu;
    result.event_timestamp_ms = imu_sample.timestamp_ms;
    result.state = state_;

    if (!imu_sample.valid || !wheel_sample.valid) {
        result.note = "skip static constraint: invalid imu or wheel sample";
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    // 静止检测和 ZARU 也必须在补偿后的车体系里做。
    // 否则即使 nominal 传播用的是“车体系 gyro/accel”，
    // 静止检测还在看原始 IMU 轴，也会导致门限和 bias 更新口径不一致。
    const core::ImuSample imu_body_sample = TransformImuSampleToVehicleFrame(imu_sample);

    const core::Vector3 corrected_static_accel_mps2 = ToCore(
        ToEigen(imu_body_sample.accel_mps2) - ToEigen(state_.accel_bias_mps2)
    );
    const double static_effective_speed_mps =
        std::max(std::abs(body_forward_speed_mps_), std::abs(wheel_sample.speed_mps * state_.odo_scale));
    const MotionContext motion_context = BuildMotionContext(
        imu_sample.timestamp_ms,
        imu_body_sample,
        &wheel_sample,
        static_effective_speed_mps
    );
    const MeasurementPolicyDecision policy_decision =
        BuildMeasurementPolicy(motion_context);
    FillMotionContextDebug(motion_context, &result.debug.motion_context);
    FillMeasurementPolicyDebug(policy_decision, &result.debug.policy_decision);
    const double accel_abs_error = motion_context.accel_abs_error_mps2;
    const double gyro_abs_radps = motion_context.gyro_abs_radps;
    const bool static_detected = motion_context.static_candidate;

    result.debug.static_detection.detected = static_detected;
    result.debug.static_detection.wheel_speed_mps = wheel_sample.speed_mps;
    result.debug.static_detection.accel_abs_error_mps2 = accel_abs_error;
    result.debug.static_detection.gyro_abs_radps = gyro_abs_radps;

    if (static_detected) {
        if (static_detected_start_timestamp_ms_ <= 0) {
            static_detected_start_timestamp_ms_ = imu_sample.timestamp_ms;
        }
    } else {
        static_detected_start_timestamp_ms_ = 0;
    }

    if (!static_detected) {
        result.note = "static constraint inactive";
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    // 静止零速更新：
    //   z = [0, 0, 0]
    //   h(x) = v_ned
    //
    // 这是最标准的 ZUPT 形式之一：
    //   一旦确认车辆静止，就把导航速度往 0 拉。
    // 这对隧道出口前后的漂移压制很关键，因为速度误差会直接积分成位置误差。
    Eigen::Matrix<double, 3, 1> zero_velocity_innovation =
        -ToEigen(state_.velocity_ned_mps);
    result.debug.static_zero_velocity.attempted = true;
    result.debug.static_zero_velocity.measured = core::Vector3{};
    result.debug.static_zero_velocity.predicted = state_.velocity_ned_mps;
    result.debug.static_zero_velocity.innovation = ToCore(zero_velocity_innovation);
    result.debug.static_zero_velocity.gate = config_.static_velocity_nis_gate;
    Eigen::Matrix<double, 3, kErrorStateDim> H_vel =
        Eigen::Matrix<double, 3, kErrorStateDim>::Zero();
    H_vel.block<3, 3>(0, kVelN) = Matrix3d::Identity();
    Eigen::Matrix<double, 3, 3> R_vel =
        Matrix3d::Identity() *
        config_.static_velocity_std_mps * config_.static_velocity_std_mps;

    ErrorMatrix covariance_for_static_velocity_update = covariance_;
    if (config_.enable_vehicle_reference_lever_arm_xy_state) {
        covariance_for_static_velocity_update =
            CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_);
    }

    ErrorVector dx_vel = ErrorVector::Zero();
    double nis_vel = 0.0;
    const bool velocity_accepted = RunKalmanUpdate<3>(
        zero_velocity_innovation,
        H_vel,
        R_vel,
        config_.static_velocity_nis_gate,
        &covariance_for_static_velocity_update,
        &dx_vel,
        &nis_vel
    );
    if (velocity_accepted) {
        covariance_ = covariance_for_static_velocity_update;
    }

    result.debug.static_gyro_bias.attempted = true;
    result.debug.static_gyro_bias.gate = config_.static_gyro_nis_gate;
    ErrorVector dx_bias = ErrorVector::Zero();
    double nis_bias = 0.0;
    bool bias_accepted = false;

    if (config_.enable_full_3d_nominal_attitude) {
        // 静止三轴陀螺 bias 更新：
        //   z = gyro_measured_body
        //   h(x) = b_g_body
        //
        // 在静止窗口里，真实角速度可以近似看成 0，
        // 所以三轴陀螺读数都主要由 bias 主导。
        Matrix3xState H_bias = Matrix3xState::Zero();
        H_bias.block<3, 3>(0, kBiasGx) = Matrix3d::Identity();
        result.debug.static_gyro_bias.measured = imu_body_sample.gyro_radps;
        result.debug.static_gyro_bias.predicted = state_.gyro_bias_radps;
        result.debug.static_gyro_bias.innovation = ToCore(
            ToEigen(imu_body_sample.gyro_radps) - ToEigen(state_.gyro_bias_radps)
        );
        Matrix3d R_bias =
            Matrix3d::Identity() *
            config_.static_gyro_bias_std_radps * config_.static_gyro_bias_std_radps;

        ErrorMatrix covariance_for_static_bias_update = covariance_;
        if (config_.enable_vehicle_reference_lever_arm_xy_state) {
            covariance_for_static_bias_update =
                CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_);
        }

        bias_accepted = RunKalmanUpdate<3>(
            ToEigen(imu_body_sample.gyro_radps) - ToEigen(state_.gyro_bias_radps),
            H_bias,
            R_bias,
            config_.static_gyro_nis_gate,
            &covariance_for_static_bias_update,
            &dx_bias,
            &nis_bias
        );
        if (bias_accepted) {
            covariance_ = covariance_for_static_bias_update;
        }
    } else {
        constexpr double kYawOnlyStaticGyroStdRadps = 0.002;
        constexpr double kYawOnlyStaticGyroNisGate = 9.0;
        RowVectorState H_bias = RowVectorState::Zero();
        H_bias(0, kBiasGz) = 1.0;
        result.debug.static_gyro_bias.measured = core::Vector3{
            0.0,
            0.0,
            imu_body_sample.gyro_radps.z,
        };
        result.debug.static_gyro_bias.predicted = core::Vector3{
            0.0,
            0.0,
            state_.gyro_bias_radps.z,
        };
        result.debug.static_gyro_bias.innovation = core::Vector3{
            0.0,
            0.0,
            imu_body_sample.gyro_radps.z - state_.gyro_bias_radps.z,
        };
        result.debug.static_gyro_bias.gate = kYawOnlyStaticGyroNisGate;
        Eigen::Matrix<double, 1, 1> R_bias;
        R_bias(0, 0) =
            kYawOnlyStaticGyroStdRadps * kYawOnlyStaticGyroStdRadps;

        ErrorMatrix covariance_for_static_bias_update = covariance_;
        if (config_.enable_vehicle_reference_lever_arm_xy_state) {
            covariance_for_static_bias_update =
                CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_);
        }

        bias_accepted = RunKalmanUpdate<1>(
            Eigen::Matrix<double, 1, 1>::Constant(
                imu_body_sample.gyro_radps.z - state_.gyro_bias_radps.z
            ),
            H_bias,
            R_bias,
            kYawOnlyStaticGyroNisGate,
            &covariance_for_static_bias_update,
            &dx_bias,
            &nis_bias
        );
        if (bias_accepted) {
            covariance_ = covariance_for_static_bias_update;
        }
    }

    result.debug.static_tilt.gate = config_.static_tilt_nis_gate;
    ErrorVector dx_tilt = ErrorVector::Zero();
    double nis_tilt = 0.0;
    bool tilt_accepted = false;
    bool static_tilt_skipped_due_to_interval = false;
    bool static_tilt_skipped_due_to_dwell = false;

    if (config_.enable_full_3d_nominal_attitude &&
        config_.enable_static_tilt_update) {
        const double min_static_tilt_duration_s = std::max(
            0.0,
            config_.static_tilt_min_static_duration_s
        );
        if (min_static_tilt_duration_s > 0.0 &&
            static_detected_start_timestamp_ms_ > 0) {
            const double static_duration_s = static_cast<double>(
                imu_sample.timestamp_ms - static_detected_start_timestamp_ms_
            ) * 1e-3;
            if (static_duration_s < min_static_tilt_duration_s) {
                static_tilt_skipped_due_to_dwell = true;
            }
        }

        const double min_static_tilt_update_interval_s = std::max(
            0.0,
            config_.static_tilt_min_update_interval_s
        );
        if (!static_tilt_skipped_due_to_dwell &&
            min_static_tilt_update_interval_s > 0.0 &&
            last_static_tilt_update_timestamp_ms_ > 0) {
            const double since_last_static_tilt_update_s = static_cast<double>(
                imu_sample.timestamp_ms - last_static_tilt_update_timestamp_ms_
            ) * 1e-3;
            if (since_last_static_tilt_update_s < min_static_tilt_update_interval_s) {
                static_tilt_skipped_due_to_interval = true;
            }
        }
    }

    if (config_.enable_full_3d_nominal_attitude &&
        config_.enable_static_tilt_update &&
        !static_tilt_skipped_due_to_dwell &&
        !static_tilt_skipped_due_to_interval) {
        // 静止重力量测：
        //   z = accel_measured_body
        //   h(x) = -C_bn(q) * g_n + b_a
        //
        // 大白话：
        // 1. 车静止时，加速度计测到的主要就是“重力在车体系里的样子”
        // 2. 但真实传感器读数里还夹着 accel bias
        // 3. 因此这里不再只问“roll/pitch 角度差多少”，
        //    而是直接比较整根 3D 重力向量
        //
        // 这么做的直接收益是：
        // 1. 静止窗口里，姿态误差和 accel bias 可以开始被区分开
        // 2. 后续如果继续做低动态 gravity leveling，也能复用同一套物理模型
        // 3. 量测仍然走 NIS 和协方差，不需要退回到“硬改四元数”
        result.debug.static_tilt.attempted = true;

        double predicted_roll_rad = 0.0;
        double predicted_pitch_rad = 0.0;
        RollPitchFromQuaternion(state_.q_nb, &predicted_roll_rad, &predicted_pitch_rad);

        double measured_roll_rad = 0.0;
        double measured_pitch_rad = 0.0;
        RollPitchFromAccel(
            corrected_static_accel_mps2,
            &measured_roll_rad,
            &measured_pitch_rad
        );

        result.debug.static_tilt.measured = core::Vector3{
            measured_roll_rad,
            measured_pitch_rad,
            0.0,
        };
        result.debug.static_tilt.predicted = core::Vector3{
            predicted_roll_rad,
            predicted_pitch_rad,
            0.0,
        };
        result.debug.static_tilt.innovation = core::Vector3{
            NormalizeAngle(measured_roll_rad - predicted_roll_rad),
            NormalizeAngle(measured_pitch_rad - predicted_pitch_rad),
            0.0,
        };

        const Vector3d measured_specific_force = ToEigen(imu_body_sample.accel_mps2);
        const Vector3d predicted_specific_force = PredictedStaticSpecificForceBody(
            state_.q_nb,
            state_.accel_bias_mps2,
            config_.gravity_mps2
        );
        const Eigen::Matrix<double, 3, 1> innovation =
            measured_specific_force - predicted_specific_force;
        const Eigen::Matrix<double, 3, kErrorStateDim> H_tilt =
            GravitySpecificForceJacobian(
                state_.q_nb,
                state_.accel_bias_mps2,
                config_.gravity_mps2
            );

        Eigen::Matrix<double, 3, 3> R_tilt = Matrix3d::Identity();

        // 旧配置里的 static_tilt_std_rad 仍然保留“静止 tilt 可信度”语义，
        // 这里只把它换算成一根长度约为 g 的向量允许抖动多大。
        //
        // 小角度下，向量末端弧长近似 g * angle，
        // 因此这是一个很自然的工程换算：
        // - 3 deg 角度不确定度
        // - 约等于 g * 3deg 的向量量测标准差
        const double gravity_vector_std_mps2 = std::max(
            1e-3,
            config_.gravity_mps2 * config_.static_tilt_std_rad
        );
        R_tilt *= gravity_vector_std_mps2 * gravity_vector_std_mps2;

        ErrorMatrix covariance_for_static_tilt_update = covariance_;
        if (config_.enable_vehicle_reference_lever_arm_xy_state) {
            covariance_for_static_tilt_update =
                CovarianceWithProtectedLeverArmXyForCurrentUpdate(covariance_);
        }

        tilt_accepted = RunKalmanUpdate<3>(
            innovation,
            H_tilt,
            R_tilt,
            config_.static_tilt_nis_gate,
            &covariance_for_static_tilt_update,
            &dx_tilt,
            &nis_tilt
        );
        if (tilt_accepted) {
            covariance_ = covariance_for_static_tilt_update;
            last_static_tilt_update_timestamp_ms_ = imu_sample.timestamp_ms;
        }
    }

    if (!velocity_accepted && !bias_accepted && !tilt_accepted) {
        result.state = state_;
        result.flags.measurement_rejected = true;
        result.debug.static_zero_velocity.nis = nis_vel;
        result.debug.static_gyro_bias.nis = nis_bias;
        result.debug.static_tilt.nis = nis_tilt;
        result.note =
            "reject static updates: velocity NIS=" + FormatNis(nis_vel) +
            ", bias NIS=" + FormatNis(nis_bias) +
            ", tilt NIS=" + FormatNis(nis_tilt);
        FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
        return result;
    }

    if (velocity_accepted) {
        ApplyErrorCorrection(dx_vel);
        result.debug.static_zero_velocity.accepted = true;
        result.debug.static_zero_velocity.nis = nis_vel;
    } else {
        result.debug.static_zero_velocity.nis = nis_vel;
    }
    if (bias_accepted) {
        ApplyErrorCorrection(dx_bias);
        result.debug.static_gyro_bias.accepted = true;
        result.debug.static_gyro_bias.nis = nis_bias;
    } else {
        result.debug.static_gyro_bias.nis = nis_bias;
    }
    if (tilt_accepted) {
        ApplyErrorCorrection(dx_tilt);
        result.debug.static_tilt.accepted = true;
        result.debug.static_tilt.nis = nis_tilt;
    } else {
        result.debug.static_tilt.nis = nis_tilt;
    }

    if (config_.enable_full_3d_nominal_attitude &&
        config_.enable_static_gyro_bias_blend &&
        config_.static_gyro_bias_blend_alpha > 0.0) {
        // 这里额外做一次“静止窗口 bias 低通回拉”。
        //
        // 这不是要取代 Kalman，而是给当前 3D 实验链路补一个工程稳定器：
        // 1. 静止时真实角速度近似 0，所以 gyro 实测值本身就是 bias 的直接观测
        // 2. 一旦三轴 bias 因为弱可观性或交叉耦合漂到离谱量级，
        //    后续纯 gyro 传播很容易把 roll/pitch 积到错误姿态
        // 3. 低通回拉比“直接硬重置 bias”更温和，也更适合反复在静止窗口里持续工作
        const double alpha = std::clamp(config_.static_gyro_bias_blend_alpha, 0.0, 1.0);
        const Vector3d measured_static_gyro = ToEigen(imu_body_sample.gyro_radps);
        const Vector3d current_bias = ToEigen(state_.gyro_bias_radps);
        state_.gyro_bias_radps = ToCore(
            (1.0 - alpha) * current_bias + alpha * measured_static_gyro
        );
    }

    body_forward_speed_mps_ = 0.0;
    body_lateral_speed_mps_ = 0.0;
    body_vertical_speed_mps_ = 0.0;

    if (config_.enable_full_3d_nominal_attitude &&
        config_.enable_static_tilt_hard_reset) {
        // 仅作为对照实验保留旧逻辑：
        // 在静止窗口里直接把 tilt 硬重置到当前加速度给出的重力方向。
        //
        // 默认不走这条路径，因为它不会留下协方差和 NIS 的诊断痕迹。
        state_.q_nb = QuaternionFromAccelAndYaw(
            corrected_static_accel_mps2,
            YawFromQuaternion(state_.q_nb)
        );
    }
    SyncNominalVelocityFromBody();

    result.state = state_;
    result.flags.static_zero_applied = true;
    if (tilt_accepted) {
        result.note = "apply ZUPT/ZARU/static-tilt Kalman updates";
    } else if (static_tilt_skipped_due_to_dwell) {
        result.note =
            "apply ZUPT/ZARU Kalman updates | skip static tilt update: waiting for static dwell time";
    } else if (static_tilt_skipped_due_to_interval) {
        result.note =
            "apply ZUPT/ZARU Kalman updates | skip static tilt update: waiting for min update interval";
    } else {
        result.note = "apply ZUPT/ZARU Kalman updates";
    }
    FinalizeDebugRecord(&result, imu_sample.timestamp_ms, core::ReplayEventKind::kImu);
    return result;
}

const core::NominalState3D& VehicleEskf3D::state() const {
    return state_;
}

const VehicleEskf3DConfig& VehicleEskf3D::config() const {
    return config_;
}

bool VehicleEskf3D::initialized() const {
    return state_.initialized;
}

double VehicleEskf3D::current_forward_speed_mps() const {
    return body_forward_speed_mps_;
}

core::Vector3 VehicleEskf3D::current_vehicle_reference_position_ned_m() const {
    return ToCore(PredictedVehicleReferencePositionNedM());
}

core::Vector3 VehicleEskf3D::current_vehicle_reference_velocity_ned_mps() const {
    return ToCore(PredictedVehicleReferenceVelocityNedMps());
}

const VehicleEskf3D::ErrorMatrix& VehicleEskf3D::covariance() const {
    return covariance_;
}

void VehicleEskf3D::ResetCovariance() {
    covariance_.setZero();
    covariance_(kPosN, kPosN) = config_.initial_position_std_m * config_.initial_position_std_m;
    covariance_(kPosE, kPosE) = covariance_(kPosN, kPosN);
    covariance_(kPosD, kPosD) = covariance_(kPosN, kPosN);

    covariance_(kVelN, kVelN) =
        config_.initial_velocity_std_mps * config_.initial_velocity_std_mps;
    covariance_(kVelE, kVelE) = covariance_(kVelN, kVelN);
    covariance_(kVelD, kVelD) = covariance_(kVelN, kVelN);

    covariance_(kThetaX, kThetaX) =
        config_.initial_attitude_std_rad * config_.initial_attitude_std_rad;
    covariance_(kThetaY, kThetaY) = covariance_(kThetaX, kThetaX);
    covariance_(kThetaZ, kThetaZ) = covariance_(kThetaX, kThetaX);

    covariance_(kBiasGx, kBiasGx) =
        config_.initial_bgz_std_radps * config_.initial_bgz_std_radps;
    covariance_(kBiasGy, kBiasGy) = covariance_(kBiasGx, kBiasGx);
    covariance_(kBiasGz, kBiasGz) = covariance_(kBiasGx, kBiasGx);
    covariance_(kBiasAx, kBiasAx) =
        config_.initial_ba_std_mps2 * config_.initial_ba_std_mps2;
    covariance_(kBiasAy, kBiasAy) = covariance_(kBiasAx, kBiasAx);
    covariance_(kBiasAz, kBiasAz) = covariance_(kBiasAx, kBiasAx);
    covariance_(kOdoScale, kOdoScale) =
        config_.initial_odo_scale_std * config_.initial_odo_scale_std;
    covariance_(kYawMountResidual, kYawMountResidual) =
        config_.enable_yaw_mount_residual_state
            ? config_.initial_yaw_mount_residual_std_rad *
                  config_.initial_yaw_mount_residual_std_rad
            : 0.0;
    covariance_(kLeverArmX, kLeverArmX) =
        config_.enable_vehicle_reference_lever_arm_xy_state
            ? config_.initial_lever_arm_xy_std_m * config_.initial_lever_arm_xy_std_m
            : 0.0;
    covariance_(kLeverArmY, kLeverArmY) = covariance_(kLeverArmX, kLeverArmX);
    covariance_(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX) =
        config_.enable_device_to_gnss_antenna_xy_state
            ? config_.initial_device_to_gnss_antenna_xy_std_m *
                  config_.initial_device_to_gnss_antenna_xy_std_m
            : 0.0;
    covariance_(kDeviceToGnssAntennaY, kDeviceToGnssAntennaY) =
        covariance_(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX);
}

void VehicleEskf3D::ResetCovariancePreserveCalibrationStates() {
    const double preserved_yaw_mount_state_rad = state_.yaw_mount_residual_rad;
    const double preserved_yaw_mount_variance_rad2 =
        covariance_(kYawMountResidual, kYawMountResidual);
    const double preserved_lever_arm_x_m = state_.lever_arm_x_m;
    const double preserved_lever_arm_y_m = state_.lever_arm_y_m;
    const double preserved_lever_arm_x_variance_m2 =
        covariance_(kLeverArmX, kLeverArmX);
    const double preserved_lever_arm_y_variance_m2 =
        covariance_(kLeverArmY, kLeverArmY);
    const double preserved_device_to_gnss_antenna_x_m = state_.device_to_gnss_antenna_x_m;
    const double preserved_device_to_gnss_antenna_y_m = state_.device_to_gnss_antenna_y_m;
    const double preserved_device_to_gnss_antenna_x_variance_m2 =
        covariance_(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX);
    const double preserved_device_to_gnss_antenna_y_variance_m2 =
        covariance_(kDeviceToGnssAntennaY, kDeviceToGnssAntennaY);

    ResetCovariance();

    if (!config_.enable_yaw_mount_residual_state ||
        !config_.preserve_yaw_mount_residual_on_gnss_reacquire_reset) {
        state_.yaw_mount_residual_rad = 0.0;
        covariance_(kYawMountResidual, kYawMountResidual) = 0.0;
    } else {
        state_.yaw_mount_residual_rad = std::clamp(
            preserved_yaw_mount_state_rad,
            -config_.max_abs_yaw_mount_residual_rad,
            config_.max_abs_yaw_mount_residual_rad
        );
        covariance_(kYawMountResidual, kYawMountResidual) =
            std::max(preserved_yaw_mount_variance_rad2, 0.0);
    }

    if (!config_.enable_vehicle_reference_lever_arm_xy_state ||
        !config_.preserve_vehicle_reference_lever_arm_xy_state_on_gnss_reacquire_reset) {
        state_.lever_arm_x_m = config_.vehicle_ref_to_imu_x_m;
        state_.lever_arm_y_m = config_.vehicle_ref_to_imu_y_m;
        covariance_(kLeverArmX, kLeverArmX) = 0.0;
        covariance_(kLeverArmY, kLeverArmY) = 0.0;
    } else {
        state_.lever_arm_x_m = std::clamp(
            preserved_lever_arm_x_m,
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
        state_.lever_arm_y_m = std::clamp(
            preserved_lever_arm_y_m,
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
        covariance_(kLeverArmX, kLeverArmX) =
            std::max(preserved_lever_arm_x_variance_m2, 0.0);
        covariance_(kLeverArmY, kLeverArmY) =
            std::max(preserved_lever_arm_y_variance_m2, 0.0);
    }

    if (!config_.enable_device_to_gnss_antenna_xy_state ||
        !config_.preserve_device_to_gnss_antenna_xy_state_on_gnss_reacquire_reset) {
        state_.device_to_gnss_antenna_x_m = config_.device_to_gnss_antenna_x_m;
        state_.device_to_gnss_antenna_y_m = config_.device_to_gnss_antenna_y_m;
        covariance_(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX) = 0.0;
        covariance_(kDeviceToGnssAntennaY, kDeviceToGnssAntennaY) = 0.0;
    } else {
        state_.device_to_gnss_antenna_x_m = std::clamp(
            preserved_device_to_gnss_antenna_x_m,
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
        state_.device_to_gnss_antenna_y_m = std::clamp(
            preserved_device_to_gnss_antenna_y_m,
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
        covariance_(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX) =
            std::max(preserved_device_to_gnss_antenna_x_variance_m2, 0.0);
        covariance_(kDeviceToGnssAntennaY, kDeviceToGnssAntennaY) =
            std::max(preserved_device_to_gnss_antenna_y_variance_m2, 0.0);
    }
}

void VehicleEskf3D::PropagateCovariance(double dt_s) {
    ErrorMatrix F = ErrorMatrix::Identity();

    // 状态转移矩阵 F = I + Fc * dt
    //
    // 位置 block：
    //   dp(k+1) = dp(k) + dv(k) * dt
    //
    // 所以 position 对 velocity 的 Jacobian 是一个 dt * I 的 3x3 block。
    F.block<3, 3>(kPosN, kVelN) = Matrix3d::Identity() * dt_s;

    // 速度和 yaw 的耦合：
    //
    if (config_.enable_full_3d_nominal_attitude) {
        // 当前 nominal 速度由 body velocity 通过 3D 姿态映射到导航系，
        // 因此速度对 3 轴姿态误差的几何耦合仍然保留。
        F.block<3, 3>(kVelN, kThetaX) =
            -SkewSymmetricMatrix(ToEigen(state_.velocity_ned_mps)) * dt_s;

        if (config_.enable_forward_accel_propagation) {
            // 实验性的前向加速度传播只推进 body x 方向速度。
            //
            // 因此对 accel bias 的一阶误差传播，先保留最关键的一项：
            // - b_ax 误差会沿当前车头方向投影到导航系速度
            // - b_ay / b_az 先继续由 process velocity noise 吸收
            //
            // 这还不是完整的 3D INS F 矩阵，
            // 但已经足够表达“前向 accel bias 会影响平面速度传播”这件事。
            F.block<3, 1>(kVelN, kBiasAx) = -ForwardAxisInNav(state_.q_nb) * dt_s;
        }

        if (config_.enable_xy_gyro_tilt_propagation) {
            // 完整 3D gyro 姿态传播时，三轴姿态误差都会和三轴 bias 耦合。
            F.block<3, 3>(kThetaX, kBiasGx) = -Matrix3d::Identity() * dt_s;
        } else {
            // 保守 3D nominal 时，实际只传播 yaw，
            // 因此只保留 dtheta_z 和 b_gz 的耦合。
            F(kThetaZ, kBiasGz) = -dt_s;
        }
    } else {
        // yaw-only nominal 主链路下，只保留平面速度和 yaw 的耦合，
        // 以及 yaw 与 z 轴 gyro bias 的耦合。
        F(kVelN, kThetaZ) = -state_.velocity_ned_mps.y * dt_s;
        F(kVelE, kThetaZ) = state_.velocity_ned_mps.x * dt_s;
        F(kThetaZ, kBiasGz) = -dt_s;
    }

    ErrorMatrix Q = ErrorMatrix::Zero();
    Q(kPosN, kPosN) = config_.process_position_std_m * config_.process_position_std_m * dt_s;
    Q(kPosE, kPosE) = Q(kPosN, kPosN);
    Q(kPosD, kPosD) = Q(kPosN, kPosN);

    Q(kVelN, kVelN) = config_.process_velocity_std_mps * config_.process_velocity_std_mps * dt_s;
    Q(kVelE, kVelE) = Q(kVelN, kVelN);
    Q(kVelD, kVelD) = Q(kVelN, kVelN);

    Q(kThetaX, kThetaX) =
        config_.process_attitude_std_rad * config_.process_attitude_std_rad * dt_s;
    Q(kThetaY, kThetaY) = Q(kThetaX, kThetaX);
    Q(kThetaZ, kThetaZ) = Q(kThetaX, kThetaX);

    Q(kBiasGx, kBiasGx) =
        config_.process_bgz_std_radps * config_.process_bgz_std_radps * dt_s;
    Q(kBiasGy, kBiasGy) = Q(kBiasGx, kBiasGx);
    Q(kBiasGz, kBiasGz) = Q(kBiasGx, kBiasGx);
    Q(kBiasAx, kBiasAx) =
        config_.process_ba_std_mps2 * config_.process_ba_std_mps2 * dt_s;
    Q(kBiasAy, kBiasAy) = Q(kBiasAx, kBiasAx);
    Q(kBiasAz, kBiasAz) = Q(kBiasAx, kBiasAx);
    Q(kOdoScale, kOdoScale) =
        config_.process_odo_scale_std * config_.process_odo_scale_std * dt_s;
    Q(kYawMountResidual, kYawMountResidual) =
        config_.enable_yaw_mount_residual_state
            ? config_.process_yaw_mount_residual_std_rad *
                  config_.process_yaw_mount_residual_std_rad * dt_s
            : 0.0;
    Q(kLeverArmX, kLeverArmX) =
        config_.enable_vehicle_reference_lever_arm_xy_state
            ? config_.process_lever_arm_xy_std_m *
                  config_.process_lever_arm_xy_std_m * dt_s
            : 0.0;
    Q(kLeverArmY, kLeverArmY) = Q(kLeverArmX, kLeverArmX);
    Q(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX) =
        config_.enable_device_to_gnss_antenna_xy_state
            ? config_.process_device_to_gnss_antenna_xy_std_m *
                  config_.process_device_to_gnss_antenna_xy_std_m * dt_s
            : 0.0;
    Q(kDeviceToGnssAntennaY, kDeviceToGnssAntennaY) =
        Q(kDeviceToGnssAntennaX, kDeviceToGnssAntennaX);

    covariance_ = F * covariance_ * F.transpose() + Q;
}

void VehicleEskf3D::ApplyErrorCorrection(const ErrorVector& dx) {
    state_.position_ned_m = ToCore(ToEigen(state_.position_ned_m) + dx.segment<3>(kPosN));
    state_.velocity_ned_mps = ToCore(ToEigen(state_.velocity_ned_mps) + dx.segment<3>(kVelN));

    if (config_.enable_full_3d_nominal_attitude) {
        // 姿态误差回灌使用左乘小角度四元数：
        //   q_new = dq(dtheta) * q_old
        //
        // 这里的 dtheta = [droll, dpitch, dyaw] 不是“重新算一个欧拉角”，
        // 而是当前线性化点附近的微小姿态修正量。
        const Vector3d dtheta = dx.segment<3>(kThetaX);
        core::Quaternion delta_q{
            1.0,
            0.5 * dtheta.x(),
            0.5 * dtheta.y(),
            0.5 * dtheta.z(),
        };
        state_.q_nb = NormalizeQuaternion(QuaternionMultiply(delta_q, state_.q_nb));
    } else {
        const double corrected_yaw =
            NormalizeAngle(YawFromQuaternion(state_.q_nb) + dx(kThetaZ));
        state_.q_nb = QuaternionFromYaw(corrected_yaw);
    }

    state_.gyro_bias_radps = ToCore(
        ToEigen(state_.gyro_bias_radps) + dx.segment<3>(kBiasGx)
    );
    state_.accel_bias_mps2 = ToCore(
        ToEigen(state_.accel_bias_mps2) + dx.segment<3>(kBiasAx)
    );
    state_.odo_scale = std::clamp(
        state_.odo_scale + dx(kOdoScale),
        config_.min_odo_scale,
        config_.max_odo_scale
    );
    if (config_.enable_yaw_mount_residual_state) {
        state_.yaw_mount_residual_rad = std::clamp(
            state_.yaw_mount_residual_rad + dx(kYawMountResidual),
            -config_.max_abs_yaw_mount_residual_rad,
            config_.max_abs_yaw_mount_residual_rad
        );
    } else {
        state_.yaw_mount_residual_rad = 0.0;
    }
    if (config_.enable_vehicle_reference_lever_arm_xy_state) {
        state_.lever_arm_x_m = std::clamp(
            state_.lever_arm_x_m + dx(kLeverArmX),
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
        state_.lever_arm_y_m = std::clamp(
            state_.lever_arm_y_m + dx(kLeverArmY),
            -config_.max_abs_lever_arm_xy_m,
            config_.max_abs_lever_arm_xy_m
        );
    } else {
        state_.lever_arm_x_m = config_.vehicle_ref_to_imu_x_m;
        state_.lever_arm_y_m = config_.vehicle_ref_to_imu_y_m;
    }
    if (config_.enable_device_to_gnss_antenna_xy_state) {
        state_.device_to_gnss_antenna_x_m = std::clamp(
            state_.device_to_gnss_antenna_x_m + dx(kDeviceToGnssAntennaX),
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
        state_.device_to_gnss_antenna_y_m = std::clamp(
            state_.device_to_gnss_antenna_y_m + dx(kDeviceToGnssAntennaY),
            -config_.max_abs_device_to_gnss_antenna_xy_m,
            config_.max_abs_device_to_gnss_antenna_xy_m
        );
    } else {
        state_.device_to_gnss_antenna_x_m = config_.device_to_gnss_antenna_x_m;
        state_.device_to_gnss_antenna_y_m = config_.device_to_gnss_antenna_y_m;
    }

    // 所有误差状态回灌完成后，立刻把 nominal velocity 重新拆回 body velocity。
    //
    // 这样做的目的有两个：
    // 1. 后续轮速 / NHC / 传播层都共用同一份 body velocity 内部表示
    // 2. 避免“状态已经改了，但内部缓存还停留在旧速度”的口径不一致
    SyncBodyVelocityFromNominal();
}

void VehicleEskf3D::ResetGnssHealthyCourseReferenceState() {
    consecutive_gnss_healthy_course_reference_fixes_ = 0;
    has_recent_gnss_healthy_course_reference_ = false;
    last_gnss_healthy_course_rad_ = 0.0;
    last_gnss_healthy_course_delta_abs_rad_ = 0.0;
    last_gnss_healthy_course_innovation_abs_rad_ = 0.0;
    last_gnss_healthy_course_timestamp_ms_ = 0;
}

void VehicleEskf3D::ResetGnssReacquisitionCounters() {
    consecutive_gnss_position_rejects_ = 0;
    consecutive_gnss_reacquire_candidates_ = 0;
}

void VehicleEskf3D::ResetGnssPositionAlignmentAssistState() {
    consecutive_gnss_position_alignment_candidates_ = 0;
}

void VehicleEskf3D::ResetGnssRecoveryWarmupState() {
    consecutive_gnss_recovery_stable_fixes_ = 0;
    last_gnss_fix_useful_ = false;
}

VehicleEskf3D::GnssOutageYawPrelockMode VehicleEskf3D::ApplyGnssOutageEntryYawPrelock(
    std::int64_t timestamp_ms
) {
    const double age_s =
        std::max(
            0.0,
            static_cast<double>(timestamp_ms - last_gnss_healthy_course_timestamp_ms_) * 1e-3
        );
    const bool has_recent_body_motion_sample = last_body_motion_timestamp_ms_ > 0;
    const double motion_age_s = has_recent_body_motion_sample
        ? std::max(
              0.0,
              static_cast<double>(timestamp_ms - last_body_motion_timestamp_ms_) * 1e-3
          )
        : std::numeric_limits<double>::infinity();

    if (!ShouldAttemptGnssOutageEntryYawPrelock(
            config_,
            GnssOutageYawPrelockGateInputs{
                has_recent_gnss_healthy_course_reference_,
                state_.initialized,
                consecutive_gnss_healthy_course_reference_fixes_,
                age_s,
                has_recent_body_motion_sample,
                motion_age_s,
                std::abs(last_body_angular_rate_radps_.z()),
                std::abs(last_body_lateral_accel_mps2_),
                last_gnss_healthy_course_delta_abs_rad_,
                last_gnss_healthy_course_innovation_abs_rad_,
            }
        )) {
        return GnssOutageYawPrelockMode::kNone;
    }

    const double current_yaw_rad = YawFromQuaternion(state_.q_nb);
    const double corrected_reference_yaw_rad =
        AdjustedGnssCourseReference(last_gnss_healthy_course_rad_);
    const double yaw_error_rad =
        NormalizeAngle(corrected_reference_yaw_rad - current_yaw_rad);
    double corrected_yaw_rad = current_yaw_rad;
    GnssOutageYawPrelockMode mode = GnssOutageYawPrelockMode::kNone;

    if (std::abs(yaw_error_rad) <=
        config_.gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad) {
        corrected_yaw_rad = corrected_reference_yaw_rad;
        mode = GnssOutageYawPrelockMode::kHardLock;
    } else if (std::abs(yaw_error_rad) <=
               config_.gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad) {
        corrected_yaw_rad = NormalizeAngle(
            current_yaw_rad +
            std::clamp(config_.gnss_outage_entry_yaw_prelock_blend_alpha, 0.0, 1.0) * yaw_error_rad
        );
        mode = GnssOutageYawPrelockMode::kBlend;
    } else {
        return GnssOutageYawPrelockMode::kNone;
    }

    state_.q_nb = ReplaceYawPreserveTilt(state_.q_nb, corrected_yaw_rad);
    const double prelock_variance =
        config_.gnss_outage_entry_yaw_prelock_std_rad *
        config_.gnss_outage_entry_yaw_prelock_std_rad;
    covariance_(kThetaZ, kThetaZ) = std::min(covariance_(kThetaZ, kThetaZ), prelock_variance);
    SyncBodyVelocityFromNominal();
    return mode;
}

double VehicleEskf3D::PredictedGnssCourseMeasurementRad() const {
    const double predicted_yaw_rad = YawFromQuaternion(state_.q_nb);
    const double yaw_mount_residual_rad =
        config_.enable_yaw_mount_residual_state ? state_.yaw_mount_residual_rad : 0.0;
    return NormalizeAngle(predicted_yaw_rad + yaw_mount_residual_rad);
}

double VehicleEskf3D::AdjustedGnssCourseReference(double raw_course_rad) const {
    double corrected_course_rad = raw_course_rad;

    // 第一阶段的优先级很明确：
    // 1. 如果显式 yaw_mount_state 已经开启，就优先相信状态里的慢偏差
    // 2. legacy 外层 feedback 只在“还没启用状态化”时继续工作
    //
    // 这样可以避免双重修正：
    // - raw_course 先减一次 state
    // - 又再减一次 legacy feedback
    if (config_.enable_yaw_mount_residual_state) {
        corrected_course_rad -= state_.yaw_mount_residual_rad;
    } else if (gnss_course_yaw_reference_feedback_active_) {
        corrected_course_rad -= gnss_course_yaw_reference_feedback_rad_;
    }

    return NormalizeAngle(corrected_course_rad);
}

VehicleEskf3D::GnssMeasurementReferencePoint
VehicleEskf3D::GnssPositionMeasurementReferencePoint() const {
    if (config_.enable_gnss_position_external_antenna_measurement) {
        return GnssMeasurementReferencePoint::kExternalAntennaPoint;
    }
    return config_.enable_gnss_position_vehicle_reference_measurement
        ? GnssMeasurementReferencePoint::kVehicleReferencePoint
        : GnssMeasurementReferencePoint::kDevicePoint;
}

VehicleEskf3D::GnssMeasurementReferencePoint
VehicleEskf3D::GnssVelocityMeasurementReferencePoint() const {
    if (config_.enable_gnss_velocity_external_antenna_measurement) {
        return GnssMeasurementReferencePoint::kExternalAntennaPoint;
    }
    return config_.enable_gnss_velocity_vehicle_reference_measurement
        ? GnssMeasurementReferencePoint::kVehicleReferencePoint
        : GnssMeasurementReferencePoint::kDevicePoint;
}

Vector3d VehicleEskf3D::MeasuredDevicePointPositionFromGnssMeasurementNedM(
    const core::LocalGnssMeasurement& gnss
) const {
    const Vector3d measured_position_ned_m = ToEigen(gnss.position_ned_m);
    switch (GnssPositionMeasurementReferencePoint()) {
        case GnssMeasurementReferencePoint::kDevicePoint:
            return measured_position_ned_m;
        case GnssMeasurementReferencePoint::kVehicleReferencePoint:
            return measured_position_ned_m +
                RotationMatrixFromQuaternion(state_.q_nb) * CurrentVehicleReferenceLeverArmM();
        case GnssMeasurementReferencePoint::kExternalAntennaPoint:
            return measured_position_ned_m -
                RotationMatrixFromQuaternion(state_.q_nb) *
                    CurrentDeviceToGnssAntennaLeverArmM();
    }
    return measured_position_ned_m;
}

Vector3d VehicleEskf3D::MeasuredDevicePointVelocityFromGnssMeasurementNedMps(
    const core::LocalGnssMeasurement& gnss
) const {
    const Vector3d measured_velocity_ned_mps = ToEigen(gnss.velocity_ned_mps);
    switch (GnssVelocityMeasurementReferencePoint()) {
        case GnssMeasurementReferencePoint::kDevicePoint:
            return measured_velocity_ned_mps;
        case GnssMeasurementReferencePoint::kVehicleReferencePoint: {
            const Vector3d body_velocity_at_vehicle_ref =
                BodyVelocityFromNav(state_.q_nb, measured_velocity_ned_mps);
            const Vector3d body_velocity_at_imu =
                body_velocity_at_vehicle_ref +
                SkewSymmetricMatrix(last_body_angular_rate_radps_) * CurrentVehicleReferenceLeverArmM();
            return NominalVelocityFromBody(state_.q_nb, body_velocity_at_imu);
        }
        case GnssMeasurementReferencePoint::kExternalAntennaPoint: {
            const Vector3d body_velocity_at_antenna =
                BodyVelocityFromNav(state_.q_nb, measured_velocity_ned_mps);
            const Vector3d body_velocity_at_device =
                body_velocity_at_antenna -
                SkewSymmetricMatrix(last_body_angular_rate_radps_) *
                    CurrentDeviceToGnssAntennaLeverArmM();
            return NominalVelocityFromBody(state_.q_nb, body_velocity_at_device);
        }
    }
    return measured_velocity_ned_mps;
}

Vector3d VehicleEskf3D::PredictedDevicePointPositionNedM() const {
    return ToEigen(state_.position_ned_m);
}

Vector3d VehicleEskf3D::PredictedDevicePointVelocityNedMps() const {
    return ToEigen(state_.velocity_ned_mps);
}

Vector3d VehicleEskf3D::CurrentDeviceToGnssAntennaLeverArmM() const {
    Vector3d lever_arm_m = device_to_gnss_antenna_lever_arm_m_;
    if (config_.enable_device_to_gnss_antenna_xy_state) {
        lever_arm_m.x() = state_.device_to_gnss_antenna_x_m;
        lever_arm_m.y() = state_.device_to_gnss_antenna_y_m;
    }
    return lever_arm_m;
}

Vector3d VehicleEskf3D::ExternalAntennaPositionFromDevicePointNed(
    const Vector3d& position_ned_at_device_m
) const {
    const Vector3d current_device_to_gnss_antenna_lever_arm_m =
        CurrentDeviceToGnssAntennaLeverArmM();
    if (current_device_to_gnss_antenna_lever_arm_m.norm() <= 1e-6) {
        return position_ned_at_device_m;
    }

    return position_ned_at_device_m +
        RotationMatrixFromQuaternion(state_.q_nb) * current_device_to_gnss_antenna_lever_arm_m;
}

Vector3d VehicleEskf3D::ExternalAntennaVelocityFromDevicePointNed(
    const Vector3d& velocity_ned_at_device_mps
) const {
    const Vector3d current_device_to_gnss_antenna_lever_arm_m =
        CurrentDeviceToGnssAntennaLeverArmM();
    if (current_device_to_gnss_antenna_lever_arm_m.norm() <= 1e-6) {
        return velocity_ned_at_device_mps;
    }

    const Vector3d body_velocity_at_device =
        BodyVelocityFromNav(state_.q_nb, velocity_ned_at_device_mps);
    const Vector3d body_velocity_at_antenna =
        body_velocity_at_device +
        SkewSymmetricMatrix(last_body_angular_rate_radps_) *
            current_device_to_gnss_antenna_lever_arm_m;
    return NominalVelocityFromBody(state_.q_nb, body_velocity_at_antenna);
}

Vector3d VehicleEskf3D::VehicleReferencePositionFromImuPointNed(
    const Vector3d& position_ned_at_imu_m
) const {
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    if (!config_.enable_vehicle_reference_lever_arm_compensation ||
        current_vehicle_ref_to_imu_lever_arm_m.norm() <= 1e-6) {
        return position_ned_at_imu_m;
    }

    // 位置几何和速度几何是同一套参考点语义：
    //   p_imu = p_ref + C_nb * r_ref_to_imu
    //
    // 所以：
    //   p_ref = p_imu - C_nb * r_ref_to_imu
    //
    // 大白话：
    // - 设备点的位置先保留在 nominal / GNSS 主链里
    // - 如果上层想看车辆参考点，就把固定安装偏移旋到导航系再减掉
    return position_ned_at_imu_m -
        RotationMatrixFromQuaternion(state_.q_nb) * current_vehicle_ref_to_imu_lever_arm_m;
}

Vector3d VehicleEskf3D::VehicleReferenceVelocityFromImuPointNed(
    const Vector3d& velocity_ned_at_imu_mps
) const {
    const Vector3d body_velocity_at_imu_mps =
        BodyVelocityFromNav(state_.q_nb, velocity_ned_at_imu_mps);
    const Vector3d body_velocity_at_vehicle_ref = VehicleReferenceVelocityFromImuPoint(
        body_velocity_at_imu_mps,
        last_body_angular_rate_radps_
    );
    return NominalVelocityFromBody(state_.q_nb, body_velocity_at_vehicle_ref);
}

Vector3d VehicleEskf3D::PredictedVehicleReferencePositionNedM() const {
    return VehicleReferencePositionFromImuPointNed(PredictedDevicePointPositionNedM());
}

Vector3d VehicleEskf3D::PredictedVehicleReferenceVelocityNedMps() const {
    return VehicleReferenceVelocityFromImuPointNed(PredictedDevicePointVelocityNedMps());
}

VehicleEskf3D::GnssMeasurementModelBundle
VehicleEskf3D::BuildGnssMeasurementModelBundle(
    const core::LocalGnssMeasurement& gnss
) const {
    GnssMeasurementModelBundle bundle{};
    bundle.position_reference_point = GnssPositionMeasurementReferencePoint();
    bundle.velocity_reference_point = GnssVelocityMeasurementReferencePoint();
    bundle.measured_raw_position_ned_m = ToEigen(gnss.position_ned_m);
    bundle.measured_raw_velocity_ned_mps = ToEigen(gnss.velocity_ned_mps);
    bundle.measured_external_antenna_position_ned_m = bundle.measured_raw_position_ned_m;
    bundle.measured_external_antenna_velocity_ned_mps = bundle.measured_raw_velocity_ned_mps;
    bundle.measured_device_point_position_ned_m =
        MeasuredDevicePointPositionFromGnssMeasurementNedM(gnss);
    bundle.measured_device_point_velocity_ned_mps =
        MeasuredDevicePointVelocityFromGnssMeasurementNedMps(gnss);
    bundle.projected_vehicle_reference_position_ned_m =
        VehicleReferencePositionFromImuPointNed(bundle.measured_device_point_position_ned_m);
    bundle.projected_vehicle_reference_velocity_ned_mps =
        VehicleReferenceVelocityFromImuPointNed(bundle.measured_device_point_velocity_ned_mps);
    bundle.predicted_device_point_position_ned_m = PredictedDevicePointPositionNedM();
    bundle.predicted_device_point_velocity_ned_mps = PredictedDevicePointVelocityNedMps();
    bundle.predicted_external_antenna_position_ned_m =
        ExternalAntennaPositionFromDevicePointNed(bundle.predicted_device_point_position_ned_m);
    bundle.predicted_external_antenna_velocity_ned_mps =
        ExternalAntennaVelocityFromDevicePointNed(bundle.predicted_device_point_velocity_ned_mps);
    bundle.predicted_vehicle_reference_position_ned_m = PredictedVehicleReferencePositionNedM();
    bundle.predicted_vehicle_reference_velocity_ned_mps = PredictedVehicleReferenceVelocityNedMps();
    const Matrix3d c_nb = RotationMatrixFromQuaternion(state_.q_nb);
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    const Vector3d current_device_to_gnss_antenna_lever_arm_m =
        CurrentDeviceToGnssAntennaLeverArmM();
    const bool antenna_xy_state_velocity_observable =
        config_.enable_device_to_gnss_antenna_xy_state &&
        std::abs(last_body_angular_rate_radps_.z()) >=
            config_.device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps;

    const auto fill_theta_jacobian =
        [&](const auto& predict_from_q,
            Eigen::Matrix<double, 3, kErrorStateDim>* H) {
            constexpr double kGnssModelThetaJacobianEpsRad = 1e-5;
            for (int axis = 0; axis < 3; ++axis) {
                Vector3d dtheta = Vector3d::Zero();
                dtheta(axis) = kGnssModelThetaJacobianEpsRad;

                core::Quaternion delta_q_plus{
                    1.0,
                    0.5 * dtheta.x(),
                    0.5 * dtheta.y(),
                    0.5 * dtheta.z(),
                };
                core::Quaternion delta_q_minus{
                    1.0,
                    -0.5 * dtheta.x(),
                    -0.5 * dtheta.y(),
                    -0.5 * dtheta.z(),
                };

                const core::Quaternion q_plus = NormalizeQuaternion(
                    QuaternionMultiply(delta_q_plus, state_.q_nb)
                );
                const core::Quaternion q_minus = NormalizeQuaternion(
                    QuaternionMultiply(delta_q_minus, state_.q_nb)
                );
                H->col(kThetaX + axis) =
                    (predict_from_q(q_plus) - predict_from_q(q_minus)) /
                    (2.0 * kGnssModelThetaJacobianEpsRad);
            }

            if (!config_.enable_full_3d_nominal_attitude) {
                H->col(kThetaX).setZero();
                H->col(kThetaY).setZero();
            }
        };

    switch (bundle.position_reference_point) {
        case GnssMeasurementReferencePoint::kDevicePoint:
            bundle.predicted_gnss_position_ned_m = bundle.predicted_device_point_position_ned_m;
            bundle.H_pos.block<3, 3>(0, kPosN) = Matrix3d::Identity();
            bundle.position_directly_observes_lever_arm_xy = false;
            break;
        case GnssMeasurementReferencePoint::kVehicleReferencePoint:
            bundle.predicted_gnss_position_ned_m =
                bundle.predicted_vehicle_reference_position_ned_m;
            bundle.H_pos.block<3, 3>(0, kPosN) = Matrix3d::Identity();
            if (config_.enable_vehicle_reference_lever_arm_compensation) {
                bundle.lever_arm_xy_position_jacobian_ned = -c_nb.block<3, 2>(0, 0);
                if (config_.enable_vehicle_reference_lever_arm_xy_state) {
                    bundle.H_pos.block<3, 2>(0, kLeverArmX) =
                        bundle.lever_arm_xy_position_jacobian_ned;
                    bundle.position_directly_observes_lever_arm_xy =
                        bundle.lever_arm_xy_position_jacobian_ned.cwiseAbs().maxCoeff() > 0.0;
                }
            }
            if (config_.enable_vehicle_reference_lever_arm_compensation &&
                current_vehicle_ref_to_imu_lever_arm_m.norm() > 1e-6) {
                fill_theta_jacobian(
                    [&](const core::Quaternion& q_nb) {
                        return bundle.predicted_device_point_position_ned_m -
                            RotationMatrixFromQuaternion(q_nb) *
                                current_vehicle_ref_to_imu_lever_arm_m;
                    },
                    &bundle.H_pos
                );
            }
            break;
        case GnssMeasurementReferencePoint::kExternalAntennaPoint:
            bundle.predicted_gnss_position_ned_m =
                bundle.predicted_external_antenna_position_ned_m;
            bundle.H_pos.block<3, 3>(0, kPosN) = Matrix3d::Identity();
            if (config_.enable_device_to_gnss_antenna_xy_state &&
                config_.enable_gnss_position_external_antenna_xy_state_update) {
                // 位置语义：
                //   p_ant = p_dev + C_nb * r_dev_to_ant
                //
                // 所以对平面 antenna x/y 的 Jacobian 就是 C_nb 的前两列。
                //
                // 这里先只把“数学上合法的 Jacobian”写进 model bundle；
                // 至于这一帧到底允不允许 position 真去更新 antenna x/y，
                // 交给上面的 pre-position policy 再做一次强门控。
                bundle.H_pos.block<3, 2>(0, kDeviceToGnssAntennaX) =
                    c_nb.block<3, 2>(0, 0);
                bundle.position_directly_observes_device_to_gnss_antenna_xy =
                    bundle.H_pos.block<3, 2>(0, kDeviceToGnssAntennaX)
                        .cwiseAbs()
                        .maxCoeff() > 0.0;
            } else {
                bundle.position_directly_observes_device_to_gnss_antenna_xy = false;
            }
            if (current_device_to_gnss_antenna_lever_arm_m.norm() > 1e-6) {
                fill_theta_jacobian(
                    [&](const core::Quaternion& q_nb) {
                        return bundle.predicted_device_point_position_ned_m +
                            RotationMatrixFromQuaternion(q_nb) *
                                current_device_to_gnss_antenna_lever_arm_m;
                    },
                    &bundle.H_pos
                );
            }
            bundle.position_directly_observes_lever_arm_xy = false;
            break;
    }

    switch (bundle.velocity_reference_point) {
        case GnssMeasurementReferencePoint::kDevicePoint:
            bundle.predicted_gnss_velocity_ned_mps = bundle.predicted_device_point_velocity_ned_mps;
            bundle.H_vel.block<3, 3>(0, kVelN) = Matrix3d::Identity();
            bundle.velocity_directly_observes_lever_arm_xy = false;
            break;
        case GnssMeasurementReferencePoint::kVehicleReferencePoint:
            bundle.predicted_gnss_velocity_ned_mps =
                bundle.predicted_vehicle_reference_velocity_ned_mps;
            bundle.H_vel.block<3, 3>(0, kVelN) = Matrix3d::Identity();
            if (config_.enable_vehicle_reference_lever_arm_compensation) {
                bundle.lever_arm_xy_velocity_jacobian_ned =
                    c_nb * LeverArmStateJacobian(last_body_angular_rate_radps_);
                if (config_.enable_vehicle_reference_lever_arm_xy_state) {
                    bundle.H_vel.block<3, 2>(0, kLeverArmX) =
                        bundle.lever_arm_xy_velocity_jacobian_ned;
                    bundle.velocity_directly_observes_lever_arm_xy =
                        bundle.lever_arm_xy_velocity_jacobian_ned.cwiseAbs().maxCoeff() > 0.0;
                }
            }
            if (config_.enable_vehicle_reference_lever_arm_compensation &&
                current_vehicle_ref_to_imu_lever_arm_m.norm() > 1e-6) {
                fill_theta_jacobian(
                    [&](const core::Quaternion& q_nb) {
                        const Matrix3d c_nb_local = RotationMatrixFromQuaternion(q_nb);
                        const Vector3d body_velocity_at_imu_mps =
                            c_nb_local.transpose() * bundle.predicted_device_point_velocity_ned_mps;
                        const Vector3d body_velocity_at_vehicle_ref =
                            body_velocity_at_imu_mps -
                            SkewSymmetricMatrix(last_body_angular_rate_radps_) *
                                current_vehicle_ref_to_imu_lever_arm_m;
                        return c_nb_local * body_velocity_at_vehicle_ref;
                    },
                    &bundle.H_vel
                );
                bundle.H_vel.block<3, 3>(0, kBiasGx) =
                    c_nb * LeverArmBiasJacobian();
            }
            break;
        case GnssMeasurementReferencePoint::kExternalAntennaPoint:
            bundle.predicted_gnss_velocity_ned_mps =
                bundle.predicted_external_antenna_velocity_ned_mps;
            bundle.H_vel.block<3, 3>(0, kVelN) = Matrix3d::Identity();
            if (antenna_xy_state_velocity_observable) {
                bundle.H_vel.block<3, 2>(0, kDeviceToGnssAntennaX) =
                    c_nb * SkewSymmetricMatrix(last_body_angular_rate_radps_).block<3, 2>(0, 0);
                bundle.velocity_directly_observes_device_to_gnss_antenna_xy =
                    bundle.H_vel.block<3, 2>(0, kDeviceToGnssAntennaX)
                        .cwiseAbs()
                        .maxCoeff() > 0.0;
            }
            if (current_device_to_gnss_antenna_lever_arm_m.norm() > 1e-6) {
                fill_theta_jacobian(
                    [&](const core::Quaternion& q_nb) {
                        const Matrix3d c_nb_local = RotationMatrixFromQuaternion(q_nb);
                        const Vector3d body_velocity_at_device =
                            c_nb_local.transpose() * bundle.predicted_device_point_velocity_ned_mps;
                        const Vector3d body_velocity_at_antenna =
                            body_velocity_at_device +
                            SkewSymmetricMatrix(last_body_angular_rate_radps_) *
                                current_device_to_gnss_antenna_lever_arm_m;
                        return c_nb_local * body_velocity_at_antenna;
                    },
                    &bundle.H_vel
                );
                bundle.H_vel.block<3, 3>(0, kBiasGx) =
                    c_nb * SkewSymmetricMatrix(current_device_to_gnss_antenna_lever_arm_m);
            }
            bundle.velocity_directly_observes_lever_arm_xy = false;
            break;
    }
    return bundle;
}

void VehicleEskf3D::UpdateGnssHealthyCourseReference(
    std::int64_t timestamp_ms,
    double course_rad,
    double course_innovation_rad
) {
    if (has_recent_gnss_healthy_course_reference_) {
        last_gnss_healthy_course_delta_abs_rad_ =
            std::abs(NormalizeAngle(course_rad - last_gnss_healthy_course_rad_));
    } else {
        last_gnss_healthy_course_delta_abs_rad_ = 0.0;
    }
    ++consecutive_gnss_healthy_course_reference_fixes_;
    has_recent_gnss_healthy_course_reference_ = true;
    last_gnss_healthy_course_rad_ = course_rad;
    last_gnss_healthy_course_innovation_abs_rad_ = std::abs(course_innovation_rad);
    last_gnss_healthy_course_timestamp_ms_ = timestamp_ms;
}

Vector3d VehicleEskf3D::BodyLinearAccelerationMps2(
    const core::ImuSample& imu_body_sample
) const {
    const Vector3d corrected_specific_force =
        ToEigen(imu_body_sample.accel_mps2) - ToEigen(state_.accel_bias_mps2);
    const Matrix3d c_bn = RotationMatrixFromQuaternion(state_.q_nb).transpose();
    const Vector3d gravity_body = c_bn * GravityNed(config_.gravity_mps2);
    return corrected_specific_force + gravity_body;
}

VehicleEskf3D::GnssOutageYawPrelockMode VehicleEskf3D::MarkGnssOutageStart(
    std::int64_t timestamp_ms
) {
    GnssOutageYawPrelockMode prelock_mode = GnssOutageYawPrelockMode::kNone;
    if (!gnss_outage_active_) {
        prelock_mode = ApplyGnssOutageEntryYawPrelock(timestamp_ms);
        gnss_outage_active_ = true;
        gnss_outage_start_timestamp_ms_ = timestamp_ms;
    }
    return prelock_mode;
}

void VehicleEskf3D::ClearGnssOutage(std::int64_t timestamp_ms) {
    gnss_outage_active_ = false;
    gnss_outage_start_timestamp_ms_ = 0;
    last_effective_gnss_timestamp_ms_ = timestamp_ms;
}

double VehicleEskf3D::CurrentGnssOutageDurationS(std::int64_t timestamp_ms) const {
    if (!gnss_outage_active_ || gnss_outage_start_timestamp_ms_ <= 0) {
        return 0.0;
    }

    return std::max(
        0.0,
        static_cast<double>(timestamp_ms - gnss_outage_start_timestamp_ms_) * 1e-3
    );
}

void VehicleEskf3D::ApplyGnssReacquisitionReset(const core::LocalGnssMeasurement& gnss) {
    state_.position_ned_m = ToCore(MeasuredDevicePointPositionFromGnssMeasurementNedM(gnss));

    if (gnss.has_velocity) {
        state_.velocity_ned_mps = ToCore(MeasuredDevicePointVelocityFromGnssMeasurementNedMps(gnss));
        if (Norm(gnss.velocity_ned_mps) >= config_.gnss_reacquire_min_speed_mps) {
            const double raw_reacquire_course_rad =
                std::atan2(gnss.velocity_ned_mps.y, gnss.velocity_ned_mps.x);
            state_.q_nb = ReplaceYawPreserveTilt(
                state_.q_nb,
                AdjustedGnssCourseReference(raw_reacquire_course_rad)
            );
        }
    }

    state_.timestamp_ms = gnss.timestamp_ms;
    SyncBodyVelocityFromNominal();
    last_nhc_attempt_timestamp_ms_ = 0;
    ClearGnssOutage(gnss.timestamp_ms);

    if (config_.gnss_reacquire_reset_covariance) {
        ResetCovariancePreserveCalibrationStates();
    }
}

VehicleEskf3D::MotionContext VehicleEskf3D::BuildMotionContext(
    std::int64_t timestamp_ms,
    const core::ImuSample& imu_body_sample,
    const core::WheelSpeedSample* wheel_sample,
    double effective_speed_mps
) const {
    MotionContext context{};
    context.has_wheel_sample = wheel_sample != nullptr && wheel_sample->valid;
    context.gnss_outage_active = gnss_outage_active_;
    context.gnss_outage_duration_s = CurrentGnssOutageDurationS(timestamp_ms);
    context.wheel_speed_mps =
        context.has_wheel_sample ? wheel_sample->speed_mps : 0.0;
    context.effective_speed_mps = effective_speed_mps;

    const core::Vector3 corrected_accel_mps2 = ToCore(
        ToEigen(imu_body_sample.accel_mps2) - ToEigen(state_.accel_bias_mps2)
    );
    context.accel_abs_error_mps2 =
        std::abs(Norm(corrected_accel_mps2) - config_.gravity_mps2);
    context.longitudinal_accel_mps2 = imu_body_sample.accel_mps2.x;
    context.lateral_accel_mps2 = imu_body_sample.accel_mps2.y;
    context.vertical_accel_mps2 = imu_body_sample.accel_mps2.z;
    context.gyro_abs_radps = config_.enable_full_3d_nominal_attitude
        ? Norm(imu_body_sample.gyro_radps)
        : std::abs(imu_body_sample.gyro_radps.z);
    context.yaw_rate_radps = imu_body_sample.gyro_radps.z;

    context.static_candidate =
        context.has_wheel_sample &&
        std::abs(context.wheel_speed_mps) < config_.static_speed_threshold_mps &&
        context.accel_abs_error_mps2 < config_.static_accel_abs_error_mps2 &&
        context.gyro_abs_radps < config_.static_gyro_threshold_radps;

    context.low_dynamic_tilt_candidate =
        context.accel_abs_error_mps2 <= config_.tilt_leveling_accel_abs_error_mps2 &&
        std::abs(corrected_accel_mps2.x) <=
            config_.tilt_leveling_longitudinal_accel_threshold_mps2 &&
        std::abs(corrected_accel_mps2.y) <=
            config_.tilt_leveling_lateral_accel_threshold_mps2 &&
        context.gyro_abs_radps <= config_.tilt_leveling_gyro_abs_threshold_radps;

    context.high_dynamic_turn =
        std::abs(context.yaw_rate_radps) > config_.nhc_motion_gate_max_gyro_z_radps ||
        std::abs(context.lateral_accel_mps2) > config_.nhc_motion_gate_max_lateral_accel_mps2;

    context.nhc_outage_initial_hold_active =
        config_.enable_nhc_outage_aware_gate &&
        context.gnss_outage_active &&
        context.gnss_outage_duration_s < config_.nhc_outage_initial_hold_s;

    return context;
}

VehicleEskf3D::MeasurementPolicyDecision VehicleEskf3D::BuildMeasurementPolicy(
    const MotionContext& context
) const {
    MeasurementPolicyDecision decision{};

    decision.allow_tilt_leveling =
        config_.enable_full_3d_nominal_attitude &&
        config_.enable_tilt_leveling &&
        config_.tilt_leveling_time_constant_s > 0.0 &&
        context.low_dynamic_tilt_candidate &&
        (!config_.enable_tilt_leveling_only_when_gnss_available ||
         !context.gnss_outage_active);

    decision.allow_nhc =
        context.has_wheel_sample &&
        context.effective_speed_mps >= config_.nhc_min_speed_mps &&
        (!config_.enable_nhc_motion_gate || !context.high_dynamic_turn) &&
        (!config_.enable_nhc_outage_aware_gate || !context.nhc_outage_initial_hold_active);

    double nhc_noise_scale = 1.0;
    if (config_.enable_nhc_adaptive_noise) {
        const double gyro_ref =
            std::max(config_.nhc_adaptive_gyro_z_ref_radps, 1e-6);
        const double lateral_accel_ref =
            std::max(config_.nhc_adaptive_lateral_accel_ref_mps2, 1e-6);

        const double yaw_rate_ratio = std::abs(context.yaw_rate_radps) / gyro_ref;
        const double lateral_accel_ratio =
            std::abs(context.lateral_accel_mps2) / lateral_accel_ref;
        nhc_noise_scale = std::sqrt(
            1.0 +
            yaw_rate_ratio * yaw_rate_ratio +
            lateral_accel_ratio * lateral_accel_ratio
        );
        nhc_noise_scale = std::clamp(
            nhc_noise_scale,
            1.0,
            std::max(1.0, config_.nhc_adaptive_noise_scale_max)
        );
    }

    decision.nhc_lateral_noise_scale = nhc_noise_scale;
    decision.nhc_vertical_noise_scale = nhc_noise_scale;

    if (config_.enable_nhc_relax_lateral_when_gnss_available && !context.gnss_outage_active) {
        decision.nhc_lateral_noise_scale *= std::max(
            1.0,
            config_.nhc_lateral_noise_scale_when_gnss_available
        );
    }

    if (config_.enable_nhc_outage_aware_gate && context.gnss_outage_active) {
        const double ramp_s = std::max(config_.nhc_outage_noise_ramp_s, 1e-6);
        const double hold_s = std::max(config_.nhc_outage_initial_hold_s, 0.0);
        const double ramp_progress =
            std::clamp((context.gnss_outage_duration_s - hold_s) / ramp_s, 0.0, 1.0);
        const double outage_scale =
            1.0 +
            (std::max(1.0, config_.nhc_outage_initial_noise_scale) - 1.0) *
            (1.0 - ramp_progress);
        decision.nhc_lateral_noise_scale *= outage_scale;
    }

    return decision;
}

void VehicleEskf3D::FillMotionContextDebug(
    const MotionContext& context,
    core::MotionContextDebug* output
) const {
    output->gnss_outage_active = context.gnss_outage_active;
    output->static_candidate = context.static_candidate;
    output->low_dynamic_tilt_candidate = context.low_dynamic_tilt_candidate;
    output->high_dynamic_turn = context.high_dynamic_turn;
    output->nhc_outage_initial_hold_active = context.nhc_outage_initial_hold_active;
    output->gnss_outage_duration_s = context.gnss_outage_duration_s;
    output->wheel_speed_mps = context.wheel_speed_mps;
    output->effective_speed_mps = context.effective_speed_mps;
    output->accel_abs_error_mps2 = context.accel_abs_error_mps2;
    output->longitudinal_accel_mps2 = context.longitudinal_accel_mps2;
    output->lateral_accel_mps2 = context.lateral_accel_mps2;
    output->vertical_accel_mps2 = context.vertical_accel_mps2;
    output->gyro_abs_radps = context.gyro_abs_radps;
    output->yaw_rate_radps = context.yaw_rate_radps;
}

void VehicleEskf3D::FillMeasurementPolicyDebug(
    const MeasurementPolicyDecision& decision,
    core::PolicyDecisionDebug* output
) const {
    output->allow_nhc = decision.allow_nhc;
    output->allow_tilt_leveling = decision.allow_tilt_leveling;
    output->nhc_lateral_noise_scale = decision.nhc_lateral_noise_scale;
    output->nhc_vertical_noise_scale = decision.nhc_vertical_noise_scale;
}

core::ImuSample VehicleEskf3D::TransformImuSampleToVehicleFrame(
    const core::ImuSample& imu_sample
) const {
    core::ImuSample transformed_sample = imu_sample;

    // 固定安装补偿只旋转向量，不改时间戳和 valid 标志。
    //
    // 这里同时处理 gyro 和 accel，原因是两者都定义在 IMU 原始坐标系：
    // 1. 姿态传播需要用到补偿后的角速度
    // 2. tilt 初始化 / 静止检测需要用到补偿后的加速度
    transformed_sample.gyro_radps =
        ToCore(imu_to_vehicle_rotation_ * ToEigen(imu_sample.gyro_radps));
    transformed_sample.accel_mps2 =
        ToCore(imu_to_vehicle_rotation_ * ToEigen(imu_sample.accel_mps2));
    return transformed_sample;
}

Vector3d VehicleEskf3D::CorrectedBodyAngularRateRadps(
    const core::ImuSample& imu_body_sample
) const {
    // 当前 lever-arm 补偿用的是“去掉当前 gyro bias 估计后的车体系角速度”。
    //
    // 这样做的目的很朴素：
    // - lever-arm 项本质上是 omega x r
    // - 如果 omega 里还夹着慢变 bias，就会把一个本来几何意义很明确的刚体速度项算偏
    return ToEigen(imu_body_sample.gyro_radps) - ToEigen(state_.gyro_bias_radps);
}

Vector3d VehicleEskf3D::VehicleReferenceVelocityFromImuPoint(
    const Vector3d& body_velocity_at_imu_mps,
    const Vector3d& body_angular_rate_radps
) const {
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    if (!config_.enable_vehicle_reference_lever_arm_compensation ||
        current_vehicle_ref_to_imu_lever_arm_m.norm() <= 1e-6) {
        return body_velocity_at_imu_mps;
    }

    // 刚体运动关系：
    //   v_imu = v_ref + omega x r_ref_to_imu
    //
    // 所以：
    //   v_ref = v_imu - omega x r_ref_to_imu
    //
    // 大白话：
    // - 如果设备装在支架上，它在转弯时会“被带着多跑一点圈”
    // - 我们这里就是把这份“因为离参考点太远而多出来的速度”减掉
    return body_velocity_at_imu_mps -
        SkewSymmetricMatrix(body_angular_rate_radps) * current_vehicle_ref_to_imu_lever_arm_m;
}

Vector3d VehicleEskf3D::CurrentVehicleReferenceLeverArmM() const {
    Vector3d lever_arm_m = vehicle_ref_to_imu_lever_arm_m_;
    if (config_.enable_vehicle_reference_lever_arm_xy_state) {
        lever_arm_m.x() = state_.lever_arm_x_m;
        lever_arm_m.y() = state_.lever_arm_y_m;
    }
    return lever_arm_m;
}

Matrix3d VehicleEskf3D::LeverArmBiasJacobian() const {
    const Vector3d current_vehicle_ref_to_imu_lever_arm_m =
        CurrentVehicleReferenceLeverArmM();
    if (!config_.enable_vehicle_reference_lever_arm_compensation ||
        current_vehicle_ref_to_imu_lever_arm_m.norm() <= 1e-6) {
        return Matrix3d::Zero();
    }

    // v_ref = v_imu - (gyro_meas - b_g) x r
    //       = v_imu - gyro_meas x r + b_g x r
    //
    // 因此：
    //   d(v_ref)/d(b_g) = -skew(r)
    //
    // 这里直接返回完整 3x3 Jacobian，wheel / NHC 各自拿需要的行即可。
    return -SkewSymmetricMatrix(current_vehicle_ref_to_imu_lever_arm_m);
}

Eigen::Matrix<double, 3, 2> VehicleEskf3D::LeverArmStateJacobian(
    const Vector3d& body_angular_rate_radps
) const {
    if (!config_.enable_vehicle_reference_lever_arm_compensation ||
        !config_.enable_vehicle_reference_lever_arm_xy_state) {
        return Eigen::Matrix<double, 3, 2>::Zero();
    }

    // v_ref = v_imu - omega x r = v_imu - skew(omega) * r
    //
    // 所以对 lever-arm x/y 状态的 Jacobian 是：
    //   d(v_ref)/d(r_xy) = -skew(omega)[:, 0:2]
    return -SkewSymmetricMatrix(body_angular_rate_radps).block<3, 2>(0, 0);
}

VehicleEskf3D::LeverArmXyStateProtectionDecision
VehicleEskf3D::EvaluateLeverArmXyStateProtectionDecision(
    std::int64_t timestamp_ms,
    const Vector3d& body_angular_rate_radps
) const {
    LeverArmXyStateProtectionDecision decision{};
    if (!config_.enable_vehicle_reference_lever_arm_xy_state) {
        return decision;
    }

    // 第一层保护：没有足够转弯激励时，lever-arm x/y 在当前状态定义下本来就不太可观。
    decision.low_yaw_excitation =
        std::abs(body_angular_rate_radps.z()) <
        config_.vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps;
    decision.protect = decision.low_yaw_excitation;

    // 第二层保护：GNSS 在线时，用最近一次 GNSS velocity 的一致性来决定
    // lever-arm x/y 该不该继续由 wheel / NHC 慢慢收。
    //
    // 这里刻意不把 GNSS velocity 硬接成 lever-arm 的直接量测，
    // 因为在当前状态定义下它量的是“设备点速度”，对 lever-arm x/y 的直接 Jacobian 为 0。
    // 但它非常适合承担“当前速度链是不是还说得通”的体检职责。
    if (!decision.protect &&
        config_.enable_vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_gate &&
        !gnss_outage_active_) {
        decision.gnss_velocity_age_s =
            last_gnss_velocity_consistency_timestamp_ms_ > 0
                ? std::max(
                      0.0,
                      static_cast<double>(
                          timestamp_ms - last_gnss_velocity_consistency_timestamp_ms_
                      ) *
                          1e-3
                  )
                : std::numeric_limits<double>::infinity();
        const bool has_recent_consistency =
            last_gnss_velocity_consistency_timestamp_ms_ > 0 &&
            decision.gnss_velocity_age_s <=
                config_.vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_age_s;
        if (!has_recent_consistency) {
            decision.gnss_velocity_consistency_missing = true;
            decision.protect = true;
        } else if (!last_gnss_velocity_consistency_ok_for_lever_arm_xy_state_) {
            decision.gnss_velocity_consistency_failed = true;
            decision.gnss_velocity_nis = last_gnss_velocity_consistency_nis_;
            decision.protect = true;
        }
    }

    return decision;
}

void VehicleEskf3D::UpdateLeverArmXyStateGnssVelocityConsistency(
    std::int64_t timestamp_ms,
    bool consistency_ok,
    double nis
) {
    last_gnss_velocity_consistency_timestamp_ms_ = timestamp_ms;
    last_gnss_velocity_consistency_ok_for_lever_arm_xy_state_ = consistency_ok;
    last_gnss_velocity_consistency_nis_ = nis;
}

void VehicleEskf3D::SyncBodyVelocityFromNominal() {
    const Vector3d body_velocity_mps = BodyVelocityFromNominal(state_);
    body_forward_speed_mps_ = body_velocity_mps.x();
    body_lateral_speed_mps_ = body_velocity_mps.y();
    body_vertical_speed_mps_ = body_velocity_mps.z();
}

void VehicleEskf3D::SyncNominalVelocityFromBody() {
    const Vector3d body_velocity_mps{
        body_forward_speed_mps_,
        body_lateral_speed_mps_,
        body_vertical_speed_mps_,
    };
    state_.velocity_ned_mps = ToCore(NominalVelocityFromBody(state_.q_nb, body_velocity_mps));
}

void VehicleEskf3D::FillCovarianceDiag(
    std::array<double, core::kVehicleEskfErrorStateDim>* output
) const {
    for (int index = 0; index < kErrorStateDim; ++index) {
        (*output)[static_cast<std::size_t>(index)] = covariance_(index, index);
    }
}

void VehicleEskf3D::FinalizeDebugRecord(
    core::ReplayStepResult* result,
    std::int64_t timestamp_ms,
    core::ReplayEventKind event_kind
) const {
    result->event_timestamp_ms = timestamp_ms;
    result->event_kind = event_kind;
    result->state = state_;
    result->debug.timestamp_ms = timestamp_ms;
    result->debug.event_kind = event_kind;
    result->debug.current_forward_speed_mps = body_forward_speed_mps_;
    result->debug.current_lateral_speed_mps = body_lateral_speed_mps_;
    result->debug.current_vertical_speed_mps = body_vertical_speed_mps_;
    result->debug.current_vehicle_reference_position_ned_m =
        ToCore(PredictedVehicleReferencePositionNedM());
    result->debug.current_vehicle_reference_velocity_ned_mps =
        ToCore(PredictedVehicleReferenceVelocityNedMps());
    FillCovarianceDiag(&result->debug.covariance_diag);
}

}  // namespace ins_fusion::nav
