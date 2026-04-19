#pragma once

#include <Eigen/Core>

#include "ins_fusion/core/types.h"

namespace ins_fusion::nav {

struct VehicleEskf3DConfig {
    // 初始 z 轴陀螺零偏，默认先假设接近 0。
    // 当前配置接口里仍然只单独暴露 z 轴初值，
    // x/y 轴默认从 0 起步，后续由静止 ZARU 三轴一起收敛。
    // 这样做是为了在升级到 3 轴 gyro bias 后，先尽量保持外部接口稳定。
    double initial_gyro_bias_z_radps{0.0};

    // 初始轮速比例因子，默认 1.0 表示“先相信当前轮速已经是标称量纲”。
    // 实际车轮半径、标定误差、CAN 映射误差都会让它偏离 1，
    // 但第一版以 1 为中心最自然，后续由 GNSS/轮速联合修正。
    double initial_odo_scale{1.0};

    // 单次传播允许的最大 dt，默认 0.1 s。
    // 你的 IMU 日志大约是 50 Hz，正常 dt 约 0.02 s。
    // 这里设成 0.1 s 是为了在掉样/时间戳抖动时避免一次传播跨太大，
    // 否则线性化误差和协方差膨胀都会明显变差。
    double max_prediction_dt_s{0.1};

    // 轮速合理值上限，默认 160 km/h。
    // 之前默认 80 km/h，在当前这批真实高速日志里已经被证明确实过严，
    // 会把 90 km/h 左右的正常车速误判成异常，导致长隧道里本该很重要的 wheel 约束被提前拒掉。
    //
    // 这个阈值的工程职责仍然只是“挡住明显脏数据/单位错读”，
    // 不是业务上的最高车速限制。
    // 因此把默认值抬到 160 km/h，会更符合真实车载日志，
    // 同时又不会放到离谱的程度。
    double wheel_reject_speed_mps{160.0 / 3.6};

    // 这个参数是早期 placeholder 时代留下来的位置 blend 系数。
    // 现在主路径已经改成 Kalman 更新，后续可以删除；
    // 先保留是为了避免影响已有接口和旧脚本。
    double gnss_position_blend{0.35};

    // 静止检测的轮速阈值，默认 0.2 m/s。
    // 车辆停稳时轮速往往还有轻微抖动，设成绝对 0 会过严；
    // 0.2 m/s 对车载日志是一个比较常见、工程上偏保守的起点。
    double static_speed_threshold_mps{0.2};

    // 静止检测时 ||a|-g| 的允许偏差，默认 0.25 m/s^2。
    // 太小会把真实静止样本误判为动态，太大又会把低动态行驶段误吸进静止检测。
    // 对低成本 IMU，这个量级通常能兼顾传感器噪声和轻微振动。
    double static_accel_abs_error_mps2{0.25};

    // 静止检测时 z 轴角速度阈值，默认 0.02 rad/s。
    // 约等于 1.15 deg/s，足够过滤明显转弯，又不会对低成本陀螺太苛刻。
    double static_gyro_threshold_radps{0.02};

    // 局部重力模长，默认 9.81 m/s^2。
    // 这里先不做地区重力精化，因为对当前车载短时定位收益很小。
    double gravity_mps2{9.81};

    // IMU 到车体系的固定安装滚转角，默认 0 rad。
    // 这里定义的是“把 IMU 原始三轴向量旋转到车体系”所需的固定外参，
    // 不是车辆真实姿态，也不是滤波器里要估计的 roll。
    //
    // 约定：
    // 1. 先把原始 gyro / accel 看成在 IMU 自身坐标系下
    // 2. 再通过这组固定安装角，转换到车体系
    // 3. 转换后的结果，才会进入后续的姿态传播、静止检测和 ZARU
    //
    // 第一版先把它做成“固定配置量”，而不是一上来扩成安装角状态，
    // 因为当前最需要先验证的是：
    // “3D nominal 变差，到底是不是因为 IMU 轴向和车体系没对齐”。
    double imu_to_vehicle_roll_rad{0.0};

    // IMU 到车体系的固定安装俯仰角，默认 0 rad。
    // 数值含义和上面的 roll 一样，三者组合后形成一个固定旋转矩阵。
    double imu_to_vehicle_pitch_rad{0.0};

    // IMU 到车体系的固定安装航向角，默认 0 rad。
    // 这项尤其重要，因为即便通过静止重力对准能大致看出 tilt，
    // IMU 平面内是否还绕重力方向转了一个角度，仍然会直接影响 yaw / wheel / NHC 的一致性。
    double imu_to_vehicle_yaw_rad{0.0};

    // 是否启用“yaw 安装角小残差状态”，默认 false。
    //
    // 这一版先把它当成一个很克制的慢状态：
    // 1. 它进入 GNSS course 量测模型
    // 2. 它参与 outage pre-lock / reacq reset 的 yaw 参考修正
    // 3. 它暂时不进入 IMU 连续传播链
    //
    // 大白话：
    // - 先把“course 参考和内部 yaw 参考之间那点稳定小偏差”正式状态化
    // - 但先别让它每一帧都去旋 IMU 外参
    bool enable_yaw_mount_residual_state{false};

    // yaw 安装角小残差的绝对限幅，默认 3 deg。
    //
    // 这个值不是“真实安装角一定不超过 3 deg”的物理结论，
    // 而是当前第一阶段状态化的保险丝：
    // - 既然它被定义成“小残差慢状态”
    // - 就不希望它被单帧异常量测拉成一个大外参变量
    double max_abs_yaw_mount_residual_rad{
        3.0 * 3.14159265358979323846 / 180.0
    };

    // GNSS 重捕获 reset 时是否保留 yaw 小残差状态，默认 true。
    //
    // 位置、速度、yaw 在重捕获点被重置是合理的，
    // 但 yaw 小残差代表的是“参考链里的慢偏差”，不应该因为一帧 GNSS 恢复就被当成无效。
    bool preserve_yaw_mount_residual_on_gnss_reacquire_reset{true};

    // 是否启用“车辆约束参考点”和 IMU/GNSS 点之间的轻量 lever-arm 补偿，默认 true。
    //
    // 这里要区分两个点：
    // 1. IMU / 手机 / 平板自身所在的位置
    // 2. 轮速和 NHC 更接近成立的“车辆约束参考点”
    //
    // 当前场景里，GNSS 和 IMU 往往都在手机/平板上，
    // 但 wheel / NHC 的物理含义更像是在车体参考点上成立。
    // 一旦设备装在支架上、离参考点有明显前后/左右/上下偏移，
    // 转弯时就会出现一个额外的刚体转动速度项：
    //   v_imu = v_ref + omega x r
    //
    // 如果完全不补这项，NHC 很容易把“支架偏置带来的假 lateral velocity”
    // 误当成真实侧滑，从而把 yaw 往错误方向推。
    //
    // 这一版先不上安装杆臂状态估计，
    // 只做一个固定几何补偿，优点是：
    // - 结构轻
    // - 很适合当前工程阶段
    // - 后面也方便继续做离线扫参
    bool enable_vehicle_reference_lever_arm_compensation{true};

    // 是否启用 lever-arm x/y 显式慢状态，默认 false。
    //
    // 19A 第一版只做得很克制：
    // 1. 只把 x/y 两个平面偏移升级成状态
    // 2. 只接到 wheel / NHC 这两条车辆约束量测链
    // 3. GNSS / static / tilt 不允许通过协方差侧门去偷改它们
    //
    // 大白话：
    // - 先只学“前后偏多少、左右偏多少”
    // - 先别一上来把 z 和 GNSS 全卷进来
    bool enable_vehicle_reference_lever_arm_xy_state{false};

    // 车辆约束参考点到 IMU/设备点的前向偏移，单位 m，默认 0。
    // 正值表示 IMU 在车辆参考点前方。
    double vehicle_ref_to_imu_x_m{0.0};

    // 车辆约束参考点到 IMU/设备点的右向偏移，单位 m，默认 0。
    // 正值表示 IMU 在车辆参考点右侧。
    double vehicle_ref_to_imu_y_m{0.0};

    // 车辆约束参考点到 IMU/设备点的下向偏移，单位 m，默认 0。
    // 正值表示 IMU 在车辆参考点下方。
    double vehicle_ref_to_imu_z_m{0.0};

    // 设备点 / IMU 点到 GNSS 外部天线点的前向偏移，单位 m，默认 0。
    // 正值表示 GNSS 天线在设备点前方。
    double device_to_gnss_antenna_x_m{0.0};

    // 设备点 / IMU 点到 GNSS 外部天线点的右向偏移，单位 m，默认 0。
    // 正值表示 GNSS 天线在设备点右侧。
    double device_to_gnss_antenna_y_m{0.0};

    // 设备点 / IMU 点到 GNSS 外部天线点的下向偏移，单位 m，默认 0。
    // 正值表示 GNSS 天线在设备点下方。
    double device_to_gnss_antenna_z_m{0.0};

    // 是否启用 device->GNSS antenna x/y 显式慢状态，默认 false。
    //
    // 当前这一版比 vehicle_ref->device 那条更克制：
    // 1. 只做 external antenna 语义下的 GNSS position/velocity 几何
    // 2. 只先让 GNSS velocity 直接收这两个状态
    // 3. GNSS position / wheel / NHC / static / tilt 先都保护住，避免吸收别的误差
    //
    // 大白话：
    // - 先只学“天线相对 IMU 前后/左右差了多少”
    // - 但只让最像它本职工作的那条量测，也就是转弯时的 GNSS 速度，来慢慢收
    bool enable_device_to_gnss_antenna_xy_state{false};

    // device->GNSS antenna x/y 状态的可观测性激励门限，默认 0.03 rad/s。
    //
    // 这里当前只看车辆最关键的 z 轴转弯激励：
    // - 不转弯或几乎直行时，GNSS velocity 对平面天线杆臂基本看不清
    // - 这时宁可先冻结，也别让它吸收别的误差
    double device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps{0.03};

    // GNSS 重捕获 reset 时是否保留 device->GNSS antenna x/y 状态，默认 true。
    //
    // 这两个量代表设备和天线的安装几何，是慢变量；
    // 一次 GNSS 恢复不应该把它们清空。
    bool preserve_device_to_gnss_antenna_xy_state_on_gnss_reacquire_reset{true};

    // 是否允许 external antenna 语义下的 GNSS position 直接更新 antenna x/y，默认 false。
    //
    // 这一项在数学上是合法的：
    //   p_ant = p_dev + C_nb * r_dev_to_ant
    //
    // 也就是说，只要 GNSS position 量的是“天线点位置”，
    // 它确实对 device->antenna 杆臂有直接 Jacobian。
    //
    // 但工程上它比 GNSS velocity 更危险：
    // - 位置误差、姿态误差、杆臂误差很容易互相背锅
    // - 所以默认先关掉
    // - 只有在 preview bundle 体检也过关时，才让它开正门
    //
    // 大白话：
    // - 这条门本来就存在
    // - 但它很容易把“绝对位置没对齐”误当成“天线装偏了”
    // - 所以要比 velocity 那条门更谨慎
    bool enable_gnss_position_external_antenna_xy_state_update{false};

    // external antenna position 允许直接更新 antenna x/y 所需的最少连续稳定 GNSS fix 数，默认 3。
    int gnss_position_external_antenna_xy_state_min_consecutive_fixes{3};

    // external antenna position 允许直接更新 antenna x/y 的最大 HDOP，默认 1.5。
    double gnss_position_external_antenna_xy_state_max_hdop{1.5};

    // external antenna position 允许直接更新 antenna x/y 的最少卫星数，默认 8。
    int gnss_position_external_antenna_xy_state_min_satellites{8};

    // external antenna position 允许直接更新 antenna x/y 的最小车速，默认 5 m/s。
    //
    // 这里不是 position 本身需要速度，
    // 而是我们希望先用 velocity / course preview 证明“这帧整体 GNSS 几何是顺的”。
    double gnss_position_external_antenna_xy_state_min_speed_mps{5.0};

    // external antenna position 允许直接更新 antenna x/y 时，velocity preview 的最大 NIS，默认 1.5。
    double gnss_position_external_antenna_xy_state_max_velocity_nis_preview{1.5};

    // external antenna position 允许直接更新 antenna x/y 时，course preview 的最大 NIS，默认 1.5。
    double gnss_position_external_antenna_xy_state_max_course_nis_preview{1.5};

    // lever-arm x/y 状态的可观测性激励门限，默认 0.03 rad/s。
    //
    // 19A 当前只打算在“确实有转弯激励”的时候让 wheel / NHC 去收它。
    // 如果基本直行、yaw rate 接近 0，
    // 那就先把 lever-arm x/y 状态在这次量测里保护住，避免它们吸收别的误差。
    double vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps{0.03};

    // GNSS 重捕获 reset 时是否保留 lever-arm x/y 状态，默认 true。
    //
    // 这两个量代表设备安装几何，是慢变量；
    // 一帧 GNSS 恢复不应该把它们也一起忘掉。
    bool preserve_vehicle_reference_lever_arm_xy_state_on_gnss_reacquire_reset{true};

    // GNSS 在线时，是否要求最近一次 GNSS velocity 也通过一致性检查，
    // lever-arm x/y 状态才允许继续由 wheel / NHC 更新，默认 true。
    //
    // 当前状态定义里，GNSS velocity 和 nominal velocity 都是“设备点速度”，
    // 因此它对 lever-arm x/y 没有直接 Jacobian，不能硬接成一条伪量测。
    //
    // 但它仍然可以承担一个很重要的工程职责：
    // - 当 GNSS 在线时，帮我们判断“当前设备点速度链是不是大体靠谱”
    // - 只有它自己也说得通时，才允许 wheel / NHC 继续慢慢收安装几何
    //
    // 大白话：
    // - GNSS velocity 先不直接改 lever-arm
    // - 但它可以先决定“lever-arm 现在该不该继续说话”
    bool enable_vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_gate{true};

    // GNSS velocity 一致性门限，默认 NIS <= 4。
    // 比正式 velocity update 的总门限更严一点，目的是把它用作“可放心放行 lever-arm”的体检分数。
    double vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_nis{4.0};

    // 最近一次 GNSS velocity 一致性结论允许保持多久，默认 1 s。
    //
    // 大白话：
    // - 我们允许 lever-arm 在短时间内继续沿用最近一次 GNSS velocity 的体检结果
    // - 但不希望拿很久之前的一次“看起来还行”去长期放行
    double vehicle_reference_lever_arm_xy_state_gnss_velocity_consistency_max_age_s{1.0};

    // 是否启用完整 3D nominal 姿态框架，默认 false。
    // 当前真实日志已经表明：在 IMU 到车体系安装关系还没明确定义前，
    // 直接把 roll/pitch/3D 旋转映射接进主链路，会显著拉坏 GNSS 接受率。
    // 因此完整状态代码会保留，但默认仍走稳定的 yaw-only nominal 主链路。
    bool enable_full_3d_nominal_attitude{false};

    // 在启用 3D nominal 框架后，是否继续用 gyro x/y 积分传播 tilt，默认 false。
    // 当前这批真实日志的一个核心发现是：
    // 纯粹依赖低成本 MEMS 的 gyro x/y 长时间自由积分，很容易把 roll/pitch 积到错误姿态，
    // 而当前车载系统又缺少持续稳定的 x/y 姿态外部观测去把它拉回来。
    //
    // 因此更务实的默认做法是：
    // 1. yaw 仍然由 gyro z 正常传播
    // 2. roll/pitch 默认保持当前 tilt
    // 3. 只有在低动态门控通过时，再用重力参考慢慢修正 tilt
    //
    // 这样虽然不是“最纯粹的全 IMU 3D strapdown”，
    // 但对当前低成本车载场景更稳定，也更符合工程先求能用的目标。
    bool enable_xy_gyro_tilt_propagation{false};

    // 当 xy_gyro_tilt_propagation 开启时，是否允许 wheel / NHC 继续直接修
    // dtheta_x / dtheta_y / dbg_x / dbg_y，默认 true。
    //
    // 这个开关是专门为 ablation 验证准备的：
    // - 开着时，当前实现会让 wheel / NHC 在 full 3D 模式下继续通过 Jacobian
    //   直接修正 roll/pitch 和 x/y gyro bias
    // - 关掉时，我们只保留“xy gyro 传播”本身，
    //   暂时切断这些量测对 tilt / x/y gyro bias 的正门和协方差侧门
    //
    // 大白话：
    // - 如果关掉它之后爆炸明显收敛，
    //   就说明问题更像“量测修正链太激进 / 不自洽”
    // - 如果关掉它之后还是炸，
    //   问题就更像“纯传播链自己有毛病”
    bool enable_xy_gyro_tilt_measurement_correction{true};

    // 当 xy_gyro_tilt_propagation 开启时，是否允许 wheel 继续直接修
    // dtheta_x / dtheta_y / dbg_x / dbg_y，默认 true。
    //
    // 这个开关比上面的总开关更细：
    // - 方便把锅继续拆到“是 wheel 在推坏 tilt/bias”
    // - 还是“NHC 在推坏 tilt/bias”
    bool enable_xy_gyro_tilt_wheel_measurement_correction{true};

    // 当 xy_gyro_tilt_propagation 开启且 wheel 允许参与修正时，
    // 是否继续允许 wheel 直接修 dtheta_x / dtheta_y，默认 true。
    bool enable_xy_gyro_tilt_wheel_theta_measurement_correction{true};

    // 当 xy_gyro_tilt_propagation 开启且 wheel 允许参与修正时，
    // 是否继续允许 wheel 直接修 dbg_x / dbg_y，默认 true。
    bool enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction{true};

    // 当 xy_gyro_tilt_propagation 开启时，是否允许 NHC 继续直接修
    // dtheta_x / dtheta_y / dbg_x / dbg_y，默认 true。
    bool enable_xy_gyro_tilt_nhc_measurement_correction{true};

    // 是否启用低频重力调平辅助，默认 false。
    // 这里保留开关，但不再默认打开。
    //
    // 原因是当前这批真实日志已经表明：
    // 1. 对车辆来说，accel 向量里经常混有 longitudinal / lateral 动态分量
    // 2. 即便加入 ||a|-g| 和角速度门控，低动态长直道上仍可能把“车辆实际加速度”误当成 tilt 参考
    // 3. 在“yaw 正常传播 + tilt hold”的更保守 3D nominal 下，
    //    关闭动态 tilt leveling 反而能得到更稳定的姿态与更高的 GNSS 接受率
    //
    // 因此默认策略改成：
    // - 静止初始化和静止 re-level 仍然保留
    // - 动态行驶中的连续 tilt leveling 由实验开关按需打开
    bool enable_tilt_leveling{false};

    // 允许参与低频调平的 ||a|-g| 门限，默认 0.15 m/s^2。
    // 这一版把门限收得比最初更紧，原因是最新真实日志已经表明：
    // 对当前这套低成本车载 IMU，如果把门限放到 0.5 m/s^2，
    // 车辆正常加减速时也很容易被误判成“接近纯重力”，
    // 进而把 longitudinal acceleration 错当成 tilt 参考，导致 roll/pitch 被拉偏。
    // 0.15 m/s^2 虽然更保守，但对当前 3D 实验链路更稳。
    double tilt_leveling_accel_abs_error_mps2{0.15};

    // 允许参与低动态 gravity update 的车体系前向加速度门限，默认 0.20 m/s^2。
    //
    // 只看 ||a|-g| 还不够，因为车辆沿前向平稳加速/减速时，
    // 向量模长仍可能接近 g，但 accel x 分量已经明显不再像“纯重力”。
    //
    // 这个门限的职责就是专门挡住这类假低动态。
    double tilt_leveling_longitudinal_accel_threshold_mps2{0.20};

    // 允许参与低动态 gravity update 的车体系横向加速度门限，默认 0.15 m/s^2。
    //
    // 对车辆来说，横向加速度一旦起来，往往就意味着转弯、并线或轻微侧偏。
    // 这时即便 gyro 范数还不算特别大，也不适合继续把 accel 当成准重力参考。
    double tilt_leveling_lateral_accel_threshold_mps2{0.15};

    // 允许参与低频调平的角速度范数门限，默认 0.05 rad/s。
    // 这个门限同样比早期版本更严格。
    // 工程意义是：只有在车辆角运动也足够平缓时，才允许用加速度计慢慢修正 tilt，
    // 尽量避开转弯、并线、隧道口等动态更复杂的时段。
    double tilt_leveling_gyro_abs_threshold_radps{0.05};

    // 低动态重力量测的等效时间常数，默认 5 s。
    //
    // 旧版本这里直接控制 BlendTiltFromAccel 的 alpha；
    // 现在升级成正式 Kalman 更新后，仍然保留这个参数，
    // 但语义改成：
    // “把每一帧低动态 gravity 量测的信息量摊薄到多长时间内逐步释放”。
    //
    // 大白话：
    // - 不是一帧 accel 看起来像重力，就立刻猛修姿态
    // - 而是把它当成一个慢慢生效的弱量测
    // - 时间常数越大，每一帧的 gravity update 越轻
    //
    // 这样更接近我们想要的工程行为：
    // - 路上轻轻扶正
    // - 但别让单帧低动态误判把 tilt 硬拽过去
    double tilt_leveling_time_constant_s{5.0};

    // 低动态 gravity update 的基础角度标准差，默认 4 deg。
    //
    // 这里有意比静止重力量测更松：
    // 1. 低动态不等于真静止
    // 2. accel 里更容易夹着真实车辆加速度
    // 3. 因此它只能当“弱扶正参考”，不能和 static gravity update 同权重
    double tilt_leveling_std_rad{4.0 * 3.14159265358979323846 / 180.0};

    // 低动态 gravity update 的 NIS 门限，默认 16。
    // 含义和其它单次量测门控一致：
    // - 量测和当前状态冲突太大时，宁可拒绝，也不让它硬改姿态
    double tilt_leveling_nis_gate{16.0};

    // 是否只在 GNSS 在线时允许低动态 gravity update，默认 true。
    //
    // 当前短时失锁评估已经给出一个非常明确的信号：
    // - 低动态 gravity update 对 5/10 s 可能有帮助
    // - 但在更长 outage 里，如果它继续持续工作，反而可能慢慢把 tilt 拉偏
    //
    // 因此默认策略改成：
    // - GNSS 在线时，可以把它当成“路上轻轻扶正”的辅助
    // - 一旦进入 GNSS outage，就先让它闭嘴
    //
    // 这样更符合当前工程目标：
    // - 先保住 outage 前的姿态起点
    // - 不在隧道深处继续拿不太可靠的 accel 去慢慢改姿态
    bool enable_tilt_leveling_only_when_gnss_available{true};

    // 车体系侧向速度衰减时间常数，默认 0.5 s。
    // 这是当前“更细致 nominal 传播”里的一个关键工程折中：
    // 我们希望保留短时侧向速度，而不是像旧版本那样每步强行清零；
    // 但也不希望低成本模型把某次短时侧偏一直记很久。
    // 0.5 s 表示侧向速度可以在短时间内存在，但会比较快地回到 0 附近。
    double lateral_velocity_decay_time_constant_s{0.5};

    // 竖向速度衰减时间常数，默认 0.5 s。
    // 当前场景是地面车辆，竖向速度更不应该长时间保留，
    // 所以也采用同量级的快速衰减。
    double vertical_velocity_decay_time_constant_s{0.5};

    // 是否启用“前向加速度辅助速度传播”，默认 false。
    //
    // 这一版不是要把系统直接改成完整 strapdown INS，
    // 而是做一个更克制的增强：
    // - body forward speed 仍然主要由 wheel / GNSS 决定
    // - 但在 wheel 更新之间，如果最近确实有可靠 wheel 参考，
    //   就允许用 accel x + 当前姿态给出的重力补偿，短时间推进前向速度
    //
    // 大白话：
    // - 轮速是主角
    // - accel 只是帮我们把两次 wheel update 之间那段细节补平一点
    bool enable_forward_accel_propagation{false};

    // 允许前向加速度传播继续工作的最大 wheel 新鲜度，默认 0.30 s。
    // 超过这个时间没收到新的 wheel update，就停止用 accel 往前推速度，
    // 避免 accel bias 和重力补偿误差在长时间里慢慢积坏前向速度。
    double forward_accel_propagation_max_wheel_age_s{0.30};

    // 允许前向加速度传播工作的最低前向速度，默认 1.0 m/s。
    // 车速太低时，accel x 的量化噪声和姿态误差更容易占主导，不值得继续积分。
    double forward_accel_propagation_min_speed_mps{1.0};

    // 允许前向加速度传播的最大绝对前向线加速度，默认 4.0 m/s^2。
    // 超过这个量级时，先怀疑是姿态补偿误差、脏数据或极端工况，不直接用于传播。
    double forward_accel_propagation_max_abs_accel_mps2{4.0};

    // 16 维误差状态初始标准差。
    // 这些值不是“真值”，而是滤波器对初始不确定度的主观建模。

    // 初始位置标准差 10 m：
    // 适合当前 autonomous GNSS 起步，不假设高精度 RTK 初值。
    double initial_position_std_m{10.0};

    // 初始速度标准差 3 m/s：
    // 允许起步前后存在较明显速度不确定性，但又不至于让协方差过大失控。
    double initial_velocity_std_mps{3.0};

    // 初始姿态标准差 20 deg：
    // 第一版 roll/pitch/yaw 还没有完整高质量对准链，
    // 所以这里故意设得偏松，让量测有足够空间来修正。
    double initial_attitude_std_rad{20.0 * 3.14159265358979323846 / 180.0};

    // 初始陀螺 bias 标准差 0.03 rad/s：
    // 当前实现会把这个标准差同时用于 x/y/z 三轴 gyro bias。
    // 对低成本 MEMS 属于偏保守设置，目的是承认“姿态传播的慢变误差源一开始并不确定”。
    double initial_bgz_std_radps{0.03};

    // 初始加速度计 bias 标准差 0.20 m/s^2：
    // 这一版新增 accel bias 后，需要明确承认：
    // 1. 低成本 MEMS 的 accel 零偏并不小
    // 2. 我们后续会用 accel 去辅助 tilt
    // 3. 如果初始把 accel bias 方差设得过小，滤波器就会更倾向于把误差硬塞进姿态
    //
    // 0.20 m/s^2 的量级表示：
    // - accel bias 不是“完全未知”
    // - 但也绝不能假设它从一开始就已经很准
    double initial_ba_std_mps2{0.20};

    // 初始轮速比例因子标准差 0.05：
    // 相当于允许约 5% 的尺度误差，对未经精标的车载轮速是合理起点。
    double initial_odo_scale_std{0.05};

    // 初始 yaw 安装角小残差标准差，默认 1.5 deg。
    //
    // 这个量级故意不大：
    // - 它不是完整安装角 bundle
    // - 只是一个小、慢、受限的参考链偏差状态
    // - 既要允许它动起来，又不希望一上来就有很大的自由度
    double initial_yaw_mount_residual_std_rad{
        1.5 * 3.14159265358979323846 / 180.0
    };

    // lever-arm x/y 初始标准差，默认 0.50 m。
    //
    // 这表示：
    // - 我们通常会有一个大概的安装位置猜测
    // - 但也承认手机/平板支架位置并不精确
    double initial_lever_arm_xy_std_m{0.50};

    // device->GNSS antenna x/y 初始标准差，默认 0.50 m。
    //
    // 含义和上面类似：
    // - 往往知道天线大概装在哪
    // - 但不一定有很精确的尺量值
    double initial_device_to_gnss_antenna_xy_std_m{0.50};

    // 离散传播过程噪声标准差。
    // 它们控制“在没有量测时，滤波器愿意让哪些状态随时间变得更不确定”。

    // 位置过程噪声 0.05 m：
    // 位置本身主要通过速度积分传播，这里只给一个较小的附加扩散。
    double process_position_std_m{0.05};

    // 速度过程噪声 0.30 m/s：
    // 车速变化、轮胎打滑、简化模型误差都会先体现到速度层，所以这里比位置大得多。
    double process_velocity_std_mps{0.30};

    // 姿态过程噪声 0.01 rad：
    // 第一版只真正反馈 yaw，但仍需要允许姿态误差随时间缓慢扩散。
    double process_attitude_std_rad{0.01};

    // 陀螺 bias 随机游走 0.001 rad/s：
    // 当前实现会把这个量级用于 x/y/z 三轴 gyro bias。
    // 表示 bias 是慢变量，不希望它跳得太快，但也不能完全冻结。
    double process_bgz_std_radps{0.001};

    // 加速度计 bias 随机游走 0.02 m/s^2：
    // 这一版还没有走完整的“accel 主传播积分”，
    // 因此这里不希望 accel bias 被建模成跳得很快的状态；
    // 但既然它已经进入静止重力量测链，又必须允许它慢慢被修正。
    //
    // 0.02 m/s^2 属于“慢变但不是完全冻结”的保守起点，
    // 更适合当前先做静止/低动态 tilt 扶正的工程阶段。
    double process_ba_std_mps2{0.02};

    // 轮速比例因子随机游走 1e-4：
    // 默认认为尺度因子在单次回放中变化极慢，除非后续验证发现轮胎工况变化很强。
    double process_odo_scale_std{1e-4};

    // yaw 安装角小残差随机游走，默认 0.02 deg / sqrt(s)。
    //
    // 这里强调它是“慢变量”：
    // - 可以跟着长期工况和安装细节慢慢收敛
    // - 但不应在短时间里像普通姿态误差那样快速乱跳
    double process_yaw_mount_residual_std_rad{
        0.02 * 3.14159265358979323846 / 180.0
    };

    // lever-arm x/y 随机游走，默认 0.005 m / sqrt(s)。
    //
    // 它的职责不是去追动态变化，而是允许慢慢把安装几何往更一致的位置收。
    double process_lever_arm_xy_std_m{0.005};

    // device->GNSS antenna x/y 随机游走，默认 0.005 m / sqrt(s)。
    //
    // 这两个量同样是安装慢变量，不希望它们跳得太快。
    double process_device_to_gnss_antenna_xy_std_m{0.005};

    // 第一版量测噪声标准差。
    // 原则是：先按“autonomous GNSS + 低成本 MEMS + 车载轮速”保守建模。

    // GNSS 位置标准差 10 m：
    // 针对当前这批 autonomous fix 实测日志，5 m 会明显偏乐观，
    // 很容易在城市环境或隧道口附近把 GNSS 位置创新放大到过严门控。
    // 先把默认值抬到 10 m，更符合低成本车载自主定位解的现实波动。
    double gnss_position_std_m{10.0};

    // GNSS 速度标准差 1.5 m/s：
    // 先把它当成可用但不算特别强的速度约束，避免过度相信 NMEA 导出的速度。
    double gnss_velocity_std_mps{1.5};

    // GNSS course 伪航向量测标准差 10 deg：
    // 必须明确：course over ground 不是严格车体 heading。
    // 但在车速足够高、GNSS 状态正常时，它依然是非常有价值的航向参考。
    // 这里故意设得比高质量 heading 观测更松，强调“可用但不能无脑重信”。
    double gnss_course_std_rad{10.0 * 3.14159265358979323846 / 180.0};

    // 是否启用“GNSS 位置对齐增强”，默认 true。
    //
    // 这一项针对的不是“GNSS 点突然离群被拒掉”，
    // 而是另一类更隐蔽的问题：
    // - GNSS 位置创新长期保持在 20~40 m 量级
    // - 速度和航向却基本一致
    // - GNSS position update 虽然每次都被 accepted
    // - 但由于位置量测噪声建模偏保守，状态并没有被真正拉回 GNSS 附近
    //
    // 大白话：
    // - 方向和速度都已经对上了
    // - 但绝对位置还一直差一大截
    // - 这时就别继续“轻轻地拉”，而是该更积极一点对齐位置
    bool enable_gnss_position_alignment_assist{true};

    // 触发位置对齐增强所需的最小位置创新范数，默认 20 m。
    // 低于这个量级时，仍然按正常 GNSS 位置更新处理，不额外加力。
    double gnss_position_alignment_innovation_threshold_m{20.0};

    // 触发位置对齐增强所需的最大 GNSS velocity NIS，默认 1.0。
    // 含义是：只有当速度和当前状态已经很一致时，才认为“位置偏差更像纯平移偏差”。
    double gnss_position_alignment_velocity_nis_threshold{1.0};

    // 触发位置对齐增强所需的最大 GNSS course NIS，默认 1.0。
    // 含义同上：航向方向已经基本对齐，才值得更积极地拉位置。
    double gnss_position_alignment_course_nis_threshold{1.0};

    // 连续满足位置对齐增强条件的最少 fix 数，默认 3。
    // 这一步是为了避免单帧偶然大创新就触发更激进的位置拉回。
    int gnss_position_alignment_min_consecutive_fixes{3};

    // 位置对齐增强触发后，对 GNSS 位置量测标准差施加的缩放倍数，默认 0.35。
    // 小于 1 表示增强位置更新拉回力度。
    double gnss_position_alignment_position_std_scale{0.35};

    // 位置对齐增强要求的最大 HDOP，默认 2.0。
    // 只有 GNSS 本身质量还过得去，才允许加力拉回。
    double gnss_position_alignment_max_hdop{2.0};

    // 位置对齐增强要求的最少卫星数，默认 8。
    int gnss_position_alignment_min_satellites{8};

    // 是否启用“低速 / 弱 course 条件下的 GNSS 位置对齐增强”，默认 true。
    //
    // 这一项专门针对另一类 worst case：
    // - 位置创新已经持续很大
    // - GNSS 速度方向也不算离谱
    // - 但车速还没高到足够可靠地启用 course 伪航向约束
    // - 结果原来的位置对齐增强因为“course 还不可用”而触发太晚
    //
    // 大白话：
    // - 不是所有位置对齐增强都要等车开快了才开始
    // - 对低速起步型窗口，也需要一个更保守但更早触发的版本
    bool enable_gnss_position_alignment_assist_without_course{true};

    // 低速位置对齐增强要求的最小 GNSS 速度，默认 1.0 m/s。
    // 太低时更像静止 GNSS 抖动，不值得加力拉位置。
    double gnss_position_alignment_without_course_min_speed_mps{1.0};

    // 低速位置对齐增强适用的最大 GNSS 速度，默认 5.0 m/s。
    // 再高就交给正常“带 course 一致性”的位置对齐增强逻辑。
    double gnss_position_alignment_without_course_max_speed_mps{5.0};

    // 低速位置对齐增强要求的连续 fix 数，默认 2。
    // 比正常位置对齐增强更早触发，但也更容易误用，所以后面的权重会更保守。
    int gnss_position_alignment_without_course_min_consecutive_fixes{2};

    // 低速位置对齐增强的标准差缩放倍数，默认 0.55。
    // 比正常位置对齐增强（0.35）更保守，避免低速阶段过猛硬拉。
    double gnss_position_alignment_without_course_position_std_scale{0.55};

    // 是否启用“近静止位置对齐增强”，默认 true。
    //
    // 这一步专门针对另一类窗口：
    // - 车辆速度已经很低，甚至接近静止
    // - 此时 course 不可靠，velocity 也几乎没有方向信息
    // - 但 GNSS 位置创新仍然长期保持在几十米
    //
    // 大白话：
    // - 既然车几乎不动了，就别再等方向信息
    // - 直接更积极地把绝对位置往 GNSS 拉回去
    bool enable_gnss_position_alignment_assist_near_static{true};

    // 近静止位置对齐增强要求的最大速度，默认 1.0 m/s。
    double gnss_position_alignment_near_static_max_speed_mps{1.0};

    // 近静止位置对齐增强要求的最少连续 fix 数，默认 2。
    int gnss_position_alignment_near_static_min_consecutive_fixes{2};

    // 近静止位置对齐增强的标准差缩放倍数，默认 0.30。
    // 比低速无 course 版本更积极，因为此时方向信息本来也没意义，绝对位置优先。
    double gnss_position_alignment_near_static_position_std_scale{0.30};

    // 是否在 GNSS 位置 / 速度更新时，保护 odo_scale 不被“协方差侧门”直接改写，默认 true。
    //
    // 这项保护是针对当前真实日志里一个非常具体的问题加的：
    // 1. 原始 wheel speed 和高质量 GNSS speed 自己其实是高度一致的
    // 2. 但滤波器里的 odo_scale 却会在 GNSS position / velocity 更新时被连续往下拉
    // 3. 最后常常一路贴到 0.8 下限，等价于“滤波器内部把轮速当小了”
    //
    // 问题关键不在“GNSS 直接量到了 odo_scale”，而在：
    // - wheel update 先在协方差里建立了 velocity / yaw / odo_scale 的耦合
    // - GNSS 再顺着这些交叉协方差，把 odo_scale 从侧门一起改掉
    //
    // 大白话：
    // - GNSS 位置和速度主要负责修位置 / 速度 / 航向相关状态
    // - 不该因为一条 GNSS 速度量测进来，就把轮速比例因子猛地往下拽
    //
    // 因此默认策略改成：
    // - GNSS position / velocity 仍然照常更新位置、速度和相关协方差
    // - 但这次更新临时切断它与 ds_odo 的交叉耦合
    // - ds_odo 主要继续通过 wheel 自己那条观测链慢慢收敛
    bool enable_gnss_odo_scale_protection{true};

    // 是否把 GNSS course 更新限制成“只修 yaw”的工程模式，默认 true。
    // 这是针对当前真实日志里一个非常具体的问题：
    // 1. course over ground 的语义本质上是“运动方向”
    // 2. 它适合拿来给 yaw 提供参考
    // 3. 但不适合顺着协方差直接去拉速度、位置或 bias
    //
    // 当前日志已经表明：
    // - 如果让 course 走完整 Kalman 误差回灌，
    //   它会在恢复窗口里通过姿态-速度耦合把横向速度拉出明显尖峰
    //
    // 因此默认策略改成：
    // - course 仍然保留 NIS 门控
    // - 仍然更新 yaw 协方差
    // - 但状态修正只作用在 dtheta_z / yaw 这一维
    bool enable_gnss_course_yaw_only_update{true};

    // 轮速标准差 0.5 m/s：
    // 既体现轮速是隧道内核心观测，又保留打滑、量化误差和时间不同步带来的不确定性。
    double wheel_speed_std_mps{0.5};

    // 静止零速量测标准差 0.05 m/s：
    // 停车时希望速度被比较强地拉向 0，但仍给一点数值弹性避免过硬。
    double static_velocity_std_mps{0.05};

    // 静止时 gyro bias 伪量测标准差 0.01 rad/s：
    // 升级到三轴陀螺静止观测后，x/y 轴上的安装误差、振动和低成本 MEMS 噪声会更明显。
    // 因此这里不能再沿用过去只看 z 轴时那种特别硬的量测建模。
    double static_gyro_bias_std_radps{0.01};

    // 是否启用“静止 tilt 伪量测”更新，默认 true。
    // 这是本轮新增的关键补充：
    // 1. 车辆静止时，加速度计方向基本就是重力方向
    // 2. 因而 roll / pitch 在静止窗口里是可观的
    // 3. 用 KF 伪量测去修 tilt，比直接把四元数硬重置到重力方向更一致
    //
    // 工程意义：
    // - 它会走创新、NIS 和协方差
    // - 方便离线看“静止调平是否真的被接受”
    // - 也更适合后面继续扩成“低动态 tilt 伪量测”
    bool enable_static_tilt_update{true};

    // 静止 tilt 伪量测标准差，默认 3 deg。
    // 不把它设得特别小，是因为当前 IMU 是低成本 MEMS，
    // 即便车辆静止，accel 里仍可能混有振动、安装残差和量化噪声。
    // 3 deg 的量级表示：
    // - 静止重力方向很有价值
    // - 但它依然只是“较强约束”，不是绝对真值
    double static_tilt_std_rad{3.0 * 3.14159265358979323846 / 180.0};

    // 静止 tilt 伪量测的 NIS 门限，默认 16。
    // 这里用和其它单/低维量测同量级的保守门槛，
    // 目的是避免安装关系暂时不准、或者静止误检时，错误 tilt 量测直接把姿态拉坏。
    double static_tilt_nis_gate{16.0};

    // 静止 tilt 伪量测的最小更新间隔，默认 0 s。
    //
    // 大白话：
    // - 静止时 IMU 往往会连续很多帧都看见几乎同一根重力向量
    // - 如果每一帧都拿来做一次 static tilt 更新，就容易把“相关性很强的同类信息”
    //   当成很多次独立观测来重复加权
    // - 这个间隔就是一个很轻量的工程节流阀，让 static tilt 更像“慢更新”
    //
    // 这里默认仍保留 0 s，保证旧行为不变；
    // 稳定实验主线里可以通过配置把它抬高，例如 0.2 s / 0.5 s。
    double static_tilt_min_update_interval_s{0.0};

    // static tilt 生效前要求“连续静止”维持多久，默认 0 s。
    //
    // 大白话：
    // - 车刚停住、或者 stop-go 边缘，很容易瞬间满足静止门限
    // - 但这类窗口里的重力方向不一定足够干净，太早调平容易把 roll/pitch 拉到错误基线
    // - 所以这里再加一层“先连续静止一小段时间，再允许 static tilt 动手”
    //
    // 这层 dwell time 只约束 static tilt 本身；
    // ZUPT / ZARU 仍然可以继续按现有静止检测工作，避免把整条静止链一刀砍掉。
    double static_tilt_min_static_duration_s{0.0};

    // 是否在静止窗口里保留旧版“硬重置 tilt 到重力方向”的逻辑，默认 false。
    // 默认关闭的原因是：
    // 1. 硬重置不经过协方差和门控
    // 2. 一旦安装关系或静止判定有误，会直接把姿态掰到错误方向
    // 3. 现在已经有更一致的 static tilt KF 更新可用
    //
    // 仍然保留开关，是为了方便和旧结果做 A/B 对照。
    bool enable_static_tilt_hard_reset{false};

    // 是否在静止窗口里，对三轴 gyro bias 额外做一次低通回拉，默认 false。
    // 这一项目前保留为实验开关，而不是默认策略。
    // 原因是它在最新日志上并没有稳定改善 3D 姿态，反而可能把部分异常窗口拉长。
    // 因此代码会保留，便于后续继续实验，但默认不进入主路径。
    bool enable_static_gyro_bias_blend{false};

    // 静止窗口里的 gyro bias 低通回拉系数，默认 0.05。
    // 数值越大，bias 越快被拉回当前静止实测 gyro；
    // 数值越小，越接近“只相信 Kalman 本身”的慢调整。
    // 0.05 在当前日志上属于比较温和的工程折中。
    double static_gyro_bias_blend_alpha{0.05};

    // NHC 横向速度标准差，默认 0.20 m/s。
    // 非完整约束的核心假设是：正常车载行驶时，车体侧向速度接近 0。
    // 这里不把它设成绝对 0，而是给一个小但非零的标准差，
    // 留出轮胎侧偏、转弯时的小滑移和模型简化误差空间。
    double nhc_lateral_velocity_std_mps{0.20};

    // NHC 竖向速度标准差，默认 0.10 m/s。
    // 当前场景以地面车辆为主，竖向速度通常更接近 0，
    // 所以比横向速度约束更强一点。
    double nhc_vertical_velocity_std_mps{0.10};

    // 是否启用“高动态 NHC 自适应降权”，默认 true。
    //
    // 当前真实日志已经说明：
    // - 车辆转弯或高动态时，NHC 仍然强行把 lateral / vertical 速度往 0 压
    // - 这会把姿态和速度一起往错误方向推，随后又和 GNSS velocity / course 冲突
    //
    // 因此这里不再把 NHC 当作“永远同样可信”的硬约束，
    // 而是在高转弯率 / 高横向加速度时自动放松它。
    //
    // 大白话：
    // - 直行时，NHC 可以说话大声一点
    // - 转弯或动态大时，NHC 也要学会闭嘴一点
    bool enable_nhc_adaptive_noise{true};

    // 当车体系 z 轴角速度达到这个参考值时，开始明显放松 NHC，默认 0.03 rad/s。
    // 大约是 1.7 deg/s，属于“已经有持续转弯趋势”的量级。
    double nhc_adaptive_gyro_z_ref_radps{0.03};

    // 当车体系横向加速度达到这个参考值时，开始明显放松 NHC，默认 0.8 m/s^2。
    // 它不是“急打方向”的极端门限，而是较温和地提醒：
    // 当前车可能已经不是理想的零侧滑/零竖向扰动状态。
    double nhc_adaptive_lateral_accel_ref_mps2{0.8};

    // NHC 自适应降权允许的最大噪声放大倍数，默认 8 倍。
    // 这样做不是为了完全关掉 NHC，而是为了防止它在坏工况下仍然过硬。
    double nhc_adaptive_noise_scale_max{8.0};

    // 是否启用 NHC 的“高动态硬门控”，默认 true。
    //
    // 当前手机/平板支架安装场景下，一个非常现实的问题是：
    // 设备并不一定在车辆质心附近，转弯时会带出明显的附加运动分量。
    // 这时如果还把“车体系横向速度≈0”当成强约束持续硬用，
    // 它就可能把 yaw 往错误方向推。
    //
    // 所以这一层保护的思路是：
    // - 低动态、接近直行时：允许 NHC 参与修正
    // - 转弯率或横向加速度明显起来时：直接先跳过 NHC
    //
    // 大白话：
    // - NHC 更适合在“车走得比较规矩”的时候说话
    // - 车在拐弯、动态复杂时，先别让它乱指挥
    bool enable_nhc_motion_gate{true};

    // NHC 高动态硬门控的车体系 z 轴角速度阈值，默认 0.03 rad/s。
    // 大约 1.7 deg/s，已经足够说明车辆不再处于“近似直行”的低动态窗口。
    //
    // 这个值比早期 0.05 rad/s 更保守，
    // 是因为最新短时中断统计已经表明：
    // 对当前手机/平板支架安装场景，转弯早期就继续硬用 NHC，
    // 比“不用 NHC”更容易把 yaw 慢慢推偏。
    double nhc_motion_gate_max_gyro_z_radps{0.03};

    // NHC 高动态硬门控的车体系横向加速度阈值，默认 0.3 m/s^2。
    // 这同样比早期 0.5 m/s^2 更保守。
    //
    // 工程含义很直接：
    // - 只有车体横向动态真的很小，才认为“零侧向速度”近似可靠
    // - 一旦横向动态冒头，就先把 NHC 收住
    //
    // 这样虽然会减少 NHC 的触发次数，
    // 但对当前短时 GNSS outage 目标更合适：
    // 宁可少介入，也不要在转弯里把 yaw 推错。
    double nhc_motion_gate_max_lateral_accel_mps2{0.3};

    // 是否把 GNSS position 显式解释成“车辆参考点位置”，默认 false。
    //
    // 默认主线里，GNSS position 仍按设备点解释：
    // - 手机/平板上的 GNSS 点，直接对设备点 nominal position 做更新
    //
    // 打开这个开关后，bundle 会切成：
    // - z_pos 量的是车辆参考点
    // - h_pos(x) 也改成车辆参考点预测
    // - 这时 lever-arm x/y 才可能在数学上被 GNSS position 直接观到
    //
    // 大白话：
    // - 以前是“GNSS 看手机在哪”
    // - 打开后变成“GNSS 看车体参考点在哪”
    bool enable_gnss_position_vehicle_reference_measurement{false};

    // 是否把 GNSS position 显式解释成“外部天线点位置”，默认 false。
    //
    // 这条语义优先级高于 vehicle-reference 版本：
    // - 一旦开启，位置量测模型直接预测 GNSS 天线点
    // - raw GNSS position 也按“天线点位置”来解释
    // - 再通过固定天线杆臂换算回设备点 nominal
    //
    // 大白话：
    // - GNSS 看的是天线在哪
    // - 不是设备点，也不是车辆参考点
    bool enable_gnss_position_external_antenna_measurement{false};

    // 是否把 GNSS velocity 显式解释成“车辆参考点速度”，默认 false。
    //
    // 默认主线里，GNSS velocity 仍按设备点速度解释。
    // 打开后，bundle 会用车辆参考点速度做预测和 Jacobian，
    // 因此 lever-arm x/y 与 gyro bias 才会通过这条速度量测得到合法观测。
    //
    // 大白话：
    // - 默认是“GNSS 看设备点速度”
    // - 打开后是“GNSS 看车辆参考点速度”
    bool enable_gnss_velocity_vehicle_reference_measurement{false};

    // 是否把 GNSS velocity 显式解释成“外部天线点速度”，默认 false。
    //
    // 一旦开启，速度量测模型会显式加入：
    //   v_ant = v_dev + omega x r_dev_to_ant
    //
    // 这条语义同样优先于 vehicle-reference 版本。
    //
    // 大白话：
    // - 天线离设备点有距离时，转弯里天线点会多出一截刚体速度
    // - 这里就是把这截速度正式建进 GNSS velocity 模型
    bool enable_gnss_velocity_external_antenna_measurement{false};

    // 是否在“GNSS 仍然有效”时，把 NHC 的横向约束额外放松，默认 true。
    //
    // 这一步主要是为了保住短 outage 的前缘：
    // - GNSS 正常时，yaw 已经有 GNSS velocity / course 在帮忙
    // - 这时如果 NHC 横向约束也很强，它反而可能把起点姿态慢慢推偏
    // - 一旦随后进入 5/10 s outage，这个偏差就会直接带进预测窗口
    //
    // 大白话：
    // - GNSS 在线的时候，NHC 横向通道先别太抢戏
    // - GNSS 真断了，再让它逐步接手
    bool enable_nhc_relax_lateral_when_gnss_available{true};

    // 当 GNSS 仍然有效时，NHC 横向通道额外放大的噪声倍数，默认 40 倍。
    // 这里故意只放松 lateral，不放松 vertical：
    // - vertical 约束通常比较安全
    // - lateral 更容易通过 yaw 耦合把状态带偏
    //
    // 40 倍看起来比较大，但它对应的是当前这套工程判断：
    // GNSS 健康时，横向 NHC 基本退到“很轻的辅助角色”。
    // 这样更有利于保住 5/10 s 短 outage 的起点状态。
    double nhc_lateral_noise_scale_when_gnss_available{40.0};

    // 是否启用“GNSS outage 初期先收住 NHC、随后再慢慢放开”的保护，默认 true。
    //
    // 当前真实数据已经说明：
    // - 刚失去 GNSS 的前几秒，滤波器往往还保留着上一段转弯/并线的动态痕迹
    // - 这时立刻让 NHC 全力介入，常常会在最敏感的短时窗口里把 yaw 推偏
    //
    // 所以这里把 NHC 再做成一个“随 outage 时间演化”的约束：
    // 1. outage 刚开始：先别急着用
    // 2. outage 持续一段时间后：逐步恢复到正常权重
    //
    // 大白话：
    // - GNSS 刚断的时候，我们先让 NHC 冷静一点
    // - 等进入更稳定的纯 DR 阶段，再让它慢慢帮忙
    bool enable_nhc_outage_aware_gate{true};

    // GNSS outage 开始后，前多少秒完全跳过 NHC，默认 5 s。
    // 这正好覆盖你最关心的“短隧道前几秒最容易被带偏”的窗口。
    double nhc_outage_initial_hold_s{5.0};

    // 在 initial hold 结束后，额外再用多少秒把 NHC 噪声从“放大状态”平滑收回正常值，默认 10 s。
    // 这能避免从“完全不用”一下子跳到“全力介入”。
    double nhc_outage_noise_ramp_s{10.0};

    // outage-aware 保护开始放开时的额外噪声放大倍数，默认 4 倍。
    // 也就是在 hold 结束后的第一刻，NHC 仍然先轻声说话，再逐步恢复。
    double nhc_outage_initial_noise_scale{4.0};

    // NIS 门限。
    // 本质是“创新相对协方差来说大到什么程度时拒绝更新”。

    // 3 维位置量测门限默认 50：
    // 配合上面的 10 m 自主定位噪声，能明显降低“刚出现 20~40 m GNSS 跳变就彻底失锁”的风险。
    // 如果后续切到更高质量 GNSS，或者引入 RTK / 更严格质量判定，再收紧更合适。
    double gnss_position_nis_gate{50.0};

    // 3 维速度量测同样先用 25，避免因为速度噪声建模不准而大量误拒。
    double gnss_velocity_nis_gate{25.0};

    // 单维 course 伪航向量测先用 16，大约对应 4 sigma。
    // 第一版先偏保守，让它在明显可用时参与修正 yaw，
    // 同时避免把低成本 GNSS 的瞬时航迹角抖动直接硬塞进姿态。
    double gnss_course_nis_gate{16.0};

    // 单维轮速量测先用 16，大约对应 4 sigma 量级，够保守。
    double wheel_speed_nis_gate{16.0};

    // 静止零速门限 25：
    // 先保证 ZUPT 易于触发，后续再根据误报情况收紧。
    double static_velocity_nis_gate{25.0};

    // 静止 gyro bias 门限 25：
    // 当前静止陀螺更新已经升级成三轴联合量测，
    // 不再是过去那个只看 z 轴的单维 NIS。
    // 因此这里把默认门限放宽到和 3 维零速更新同量级，更符合实际统计尺度。
    double static_gyro_nis_gate{25.0};

    // 2 维 NHC 门限默认 16：
    // 先按约 4 sigma 量级做保守门控，避免把急转或强侧滑工况硬塞进约束。
    double nhc_nis_gate{16.0};

    // 用 GNSS 速度方向初始化 yaw 的最低速度，默认 3 m/s。
    // 低于这个速度时 course over ground 很容易乱跳，不适合直接拿来初始化 heading。
    double gnss_course_init_speed_mps{3.0};

    // 主运行阶段允许启用 GNSS course 伪航向更新的最低速度，默认 5 m/s。
    // 这个阈值比初始化阈值更高，是因为运行中一旦把 course 当作 yaw 参考，
    // 需要更强的把握来避免低速工况下的航迹角乱跳。
    double gnss_course_update_speed_mps{5.0};

    // GNSS course 更新允许的最大 HDOP，默认 1.5。
    // 这个门限不是“绝对真理”，只是第一版用于保护航向更新的保守门槛。
    // HDOP 明显偏大时，即便位置还能勉强用，也不一定适合拿 course 去修 yaw。
    double gnss_course_max_hdop{1.5};

    // 是否启用“GNSS 失效入口 yaw 预锁定”，默认 true。
    //
    // 这一步专门针对“进隧道前最后几帧 yaw 还差一点，但马上就要失去外部方向参考”的窗口：
    // - 只要最近几帧高质量 GNSS course 连续健康
    // - 一旦 GNSS 正式进入 outage
    // - 就把 yaw 再对到最后一个健康 course，并把 yaw 方差收紧到更现实的量级
    //
    // 大白话：
    // - 进隧道前再把车头方向扶正一下
    // - 别带着半歪的 yaw 进纯 DR
    bool enable_gnss_outage_entry_yaw_prelock{true};

    // 触发 outage 入口 yaw 预锁定所需的最少连续健康 course fix 数，默认 2。
    int gnss_outage_entry_yaw_prelock_min_consecutive_fixes{2};

    // 触发 outage 入口 yaw 预锁定时，最后一个健康 course 到 outage 起点允许的最大时间间隔，默认 1.5 s。
    double gnss_outage_entry_yaw_prelock_max_age_s{1.5};

    // outage 入口 yaw 预锁定后的最小 yaw 标准差，默认 5 deg。
    // 含义不是“绝对真值”，而是把 yaw 方差收紧到一个更接近刚用高质量 course 扶正后的现实量级。
    double gnss_outage_entry_yaw_prelock_std_rad{5.0 * 3.14159265358979323846 / 180.0};

    // 触发 pre-lock 所允许的最大车体系 yaw rate，默认 0.03 rad/s。
    // 如果车还在明显转弯，就不适合把最后一个 course 当成“入口瞬间真 heading”。
    double gnss_outage_entry_yaw_prelock_max_yaw_rate_radps{0.03};

    // 触发 pre-lock 所允许的最大车体系横向加速度，默认 0.30 m/s^2。
    double gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2{0.30};

    // 触发 pre-lock 所允许的最大相邻健康 course 变化量，默认 3 deg。
    // 用来排除“最后几帧 course 自己就在抖”这种情况。
    double gnss_outage_entry_yaw_prelock_max_course_delta_rad{
        3.0 * 3.14159265358979323846 / 180.0
    };

    // 触发 pre-lock 所允许的最大最后一帧 course 创新，默认 5 deg。
    // 如果 GNSS course 和当前 yaw 自己都严重冲突，就不适合直接拿来做入口预锁定。
    double gnss_outage_entry_yaw_prelock_max_course_innovation_rad{
        5.0 * 3.14159265358979323846 / 180.0
    };

    // 当前 yaw 与最后健康 course 的误差不超过这个阈值时，允许硬锁，默认 5 deg。
    double gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad{
        5.0 * 3.14159265358979323846 / 180.0
    };

    // 当前 yaw 与最后健康 course 的误差超过硬锁阈值，但不超过这个阈值时，允许做部分 blend，默认 20 deg。
    double gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad{
        20.0 * 3.14159265358979323846 / 180.0
    };

    // 当只满足“可 blend，不宜硬锁”时，对 course 施加的 blend 系数，默认 0.5。
    // 0 表示完全不信 course，1 表示等价于直接硬锁。
    double gnss_outage_entry_yaw_prelock_blend_alpha{0.5};

    // 是否启用“GNSS 恢复预热”门控，默认 true。
    // 这是本轮新增的工程保护：
    // 1. 一长段 useful=false 之后，第一帧 useful=true 往往还处在恢复边缘
    // 2. 这时如果直接把位置/速度量测送进滤波器，容易把边缘抖动误当真值
    // 3. 因此先要求连续几帧“质量还过得去”的 useful fix，再重新放开 GNSS 位置更新
    //
    // 大白话：
    // - GNSS 刚冒头时，先观望两眼
    // - 确认不是飘点，再让它真正参与组合导航
    bool enable_gnss_recovery_warmup{true};

    // GNSS 恢复预热要求的连续稳定 fix 数，默认 2。
    // 为什么不是 1：
    // - 1 帧太容易把隧道口边缘漂点放进来
    //
    // 为什么不是更大的 4~5：
    // - 当前日志大致是 1 Hz GNSS
    // - 如果要求太多帧，会把恢复后的重连时间拖得太久
    //
    // 所以先取 2，作为“先挡掉第一帧边缘点，但又不过分拖慢恢复”的工程折中。
    int gnss_recovery_good_fix_count_threshold{2};

    // GNSS 恢复预热里，认为 fix 质量“还过得去”的最大 HDOP，默认 3.0。
    // 这个值故意比 course / reacquire 的阈值更松：
    // - 预热只是判断“能不能开始重新相信 GNSS 位置”
    // - 它不是直接拿来做硬重捕获重置
    //
    // 对当前 autonomous fix 车载日志来说，3.0 能挡住明显偏弱的边缘恢复点，
    // 但又不会把大部分普通城市环境 fix 都拒掉。
    double gnss_recovery_max_hdop{3.0};

    // GNSS 恢复预热里要求的最少卫星数，默认 7。
    // 这个值同样比真正的 gnss_reacquire_min_satellites 稍微宽一点，
    // 用意是：
    // - 先用一个不那么激进的条件判断“GNSS 有没有恢复到基本可用”
    // - 真正做重捕获硬重置时，再用更严的阈值
    int gnss_recovery_min_satellites{7};

    // 是否启用“GNSS 恢复软启动”，默认 true。
    //
    // 这一层保护和“恢复预热”不是一回事：
    // 1. 恢复预热解决的是“第一帧 useful=true 先别急着进滤波器”
    // 2. 恢复软启动解决的是“即便预热结束了，刚放开的第一帧也别一下子太猛”
    //
    // 当前真实日志里最典型的问题就是：
    // - 长时间 GNSS 无效后，第一批恢复帧虽然已经 useful=true 且 HDOP/卫星数过关
    // - 但它们仍可能带着边缘抖动
    // - 如果此时直接按正常权重接 position + velocity，
    //   会通过协方差把速度和轨迹一起拽出单帧尖峰
    //
    // 因此默认策略是：
    // - 第一帧“真正放行”的位置量测先减弱一点
    // - GNSS velocity / course 再额外晚一帧放开
    bool enable_gnss_recovery_soft_start{true};

    // 恢复预热刚结束后，第一帧 GNSS 位置标准差放大倍数，默认 3 倍。
    //
    // 这不是说第一帧位置完全不能用，而是承认它“能用，但不该和稳定期同权重”。
    // 取 3 倍的含义是：
    // - 允许它开始把位置往 GNSS 方向拉回
    // - 但不要一帧就强行把状态拉死
    double gnss_recovery_first_fix_position_std_scale{3.0};

    // 恢复预热结束后，额外再等待多少帧稳定 fix，才放开 GNSS 速度更新。
    // 默认 1，表示：
    // - 第一帧只先放位置
    // - 第二帧开始才重新允许 GNSS velocity 进滤波器
    //
    // 这么做的原因很直接：
    // - 当前数据里最明显的恢复窗口尖峰，主嫌疑已经收敛到 position + velocity 联合接入
    // - 所以先把 velocity 慢半拍放开，更稳也更容易调试
    int gnss_recovery_velocity_hold_fix_count{1};

    // 恢复预热结束后，额外再等待多少帧稳定 fix，才放开 GNSS course 伪航向更新。
    // 默认同样取 1。
    //
    // 虽然当前主问题已经不再是 course 本身，
    // 但既然第一帧恢复点本来就还带着边缘不稳定，那就让 course 一起慢半拍。
    int gnss_recovery_course_hold_fix_count{1};

    // 如果恢复后的第一帧位置 NIS 已经很小，就提前放开 velocity / course，默认阈值 4。
    //
    // 这个阈值的工程含义是：
    // - 位置量测不仅“没被拒”
    // - 而且它和当前预测位置还相当一致
    //
    // 这时如果继续把 velocity / course 强行按住，
    // 反而可能造成“位置改了，但速度方向还没一起纠正”，
    // 最终在车体系里表现成一帧很大的横向速度。
    //
    // 因此默认策略改成：
    // - 第一帧恢复点若位置 NIS 很低，就允许 velocity / course 直接跟进
    // - 只有那些“虽然过门了，但不算特别稳”的恢复点，才继续慢半拍
    double gnss_recovery_release_velocity_course_position_nis_threshold{4.0};

    // 是否启用“GNSS 恢复一致性分数”来提前放开 velocity / course，默认 true。
    //
    // 当前恢复逻辑里已经有一条简单规则：
    // - 如果位置 NIS 很低，就提前放开 velocity / course
    //
    // 但这条规则仍然偏单一，因为有些窗口里：
    // - 位置 NIS 不算特别低
    // - 可速度和航向却已经和当前状态很一致
    //
    // 这种情况下，继续把 velocity/course 死死按住，往往会让恢复过程比需要的更慢。
    bool enable_gnss_recovery_confidence_release{true};

    // 恢复一致性分数里，位置 NIS 的通过阈值，默认 10。
    double gnss_recovery_confidence_position_nis_threshold{10.0};

    // 恢复一致性分数里，速度 NIS 的通过阈值，默认 1。
    double gnss_recovery_confidence_velocity_nis_threshold{1.0};

    // 恢复一致性分数里，course NIS 的通过阈值，默认 1。
    double gnss_recovery_confidence_course_nis_threshold{1.0};

    // 恢复一致性分数要求的最大 HDOP，默认 2.0。
    double gnss_recovery_confidence_max_hdop{2.0};

    // 恢复一致性分数要求的最少卫星数，默认 8。
    int gnss_recovery_confidence_min_satellites{8};

    // 提前放开 GNSS velocity 所需的一致性分数，默认 3。
    int gnss_recovery_confidence_release_velocity_min_score{3};

    // 提前放开 GNSS course 所需的一致性分数，默认 4。
    int gnss_recovery_confidence_release_course_min_score{4};

    // NHC 启用的最低前向速度，默认 1.5 m/s。
    // 车速太低时，侧向速度近似 0 这个约束对 yaw 的信息量很弱，
    // 反而容易把停车和低速抖动误当成有意义的约束。
    double nhc_min_speed_mps{1.5};

    // NHC 最小更新间隔，默认 0.1 s。
    // 当前 IMU 频率大约 50 Hz，如果每个 IMU tick 都做一次 NHC，
    // 很容易在同一段近似相同的信息上反复更新，把协方差压得过小。
    // 先把 NHC 节流到 10 Hz，是一个更稳妥的工程起点。
    double nhc_min_update_interval_s{0.1};

    // 是否启用 GNSS 重捕获策略，默认 true。
    // 这是专门针对“隧道出来后 GNSS 已经恢复，但由于轨迹已经漂远，
    // 导致位置 NIS 一直过大、后续所有 GNSS 都接不回来”的工程死锁问题。
    // 第一版默认打开，因为当前项目目标就是优先提升 GNSS 中断后的重连能力。
    bool enable_gnss_reacquisition{true};

    // 在允许执行 GNSS 重捕获前，至少要累计多少次位置 NIS 拒绝，默认 3 次。
    // 这样做是为了避免对单个离群点或瞬时跳点过度反应。
    // 设成 3 的含义是：先确认“这不是偶发拒绝，而是已经进入长时失锁状态”。
    int gnss_reacquire_reject_count_threshold{3};

    // 在真正执行重捕获前，至少要连续看到多少个“高质量 GNSS 候选”，默认 3 次。
    // 这相当于要求 GNSS 连续稳定几帧，再允许把状态硬拉回 GNSS。
    // 对当前 1 Hz 左右的 GNSS 日志来说，3 次大约对应 3 秒，属于偏保守但可接受的等待时间。
    int gnss_reacquire_candidate_count_threshold{3};

    // GNSS 重捕获候选的最低速度阈值，默认 3 m/s。
    // 原因是低速时 course over ground 很不稳定，速度方向也不适合拿来重置 yaw。
    // 这里沿用和 yaw 初始化接近的速度门槛，避免把停车抖动误判成可靠重捕获机会。
    double gnss_reacquire_min_speed_mps{3.0};

    // GNSS 重捕获候选允许的最大 HDOP，默认 1.5。
    // 比位置更新本身更严格，因为重捕获是“硬重连”，风险比普通 Kalman 更新更高。
    // 当前这批日志里 useful fix 的 HDOP 基本在 0.5~0.9，1.5 足够保守。
    double gnss_reacquire_max_hdop{1.5};

    // GNSS 重捕获候选要求的最少卫星数，默认 8。
    // 当前日志里 useful fix 几乎都在 11~12 颗，这个阈值主要用于挡住边缘弱解。
    int gnss_reacquire_min_satellites{8};

    // 执行 GNSS 重捕获后是否重置协方差，默认 true。
    // 重连之后如果继续沿用“已经发散很久”的旧协方差，后续门控常常还是会不稳定。
    // 这里先选择更务实的做法：状态拉回 GNSS 后，把协方差也恢复到默认初始量级。
    bool gnss_reacquire_reset_covariance{true};

    // 是否在 GNSS course 被拒时，对 yaw 协方差做自适应膨胀，默认 true。
    // 当前版本最大的现实问题不是“没有航向参考”，而是“明明有 course 参考，
    // 但滤波器对自己当前 yaw 过于自信，导致 course 连续几秒都进不来”。
    // 这一项的目标不是直接改状态，而是先承认 yaw 可能已经错了，
    // 给后续 1~2 帧 course 更新重新接入滤波器的机会。
    bool enable_gnss_course_reject_yaw_inflation{true};

    // 当 GNSS course 被拒后，yaw 方差至少膨胀到对应 35 deg 标准差，默认 35 deg。
    // 这个值看起来偏大，但它只会在“高质量 course 已经明确指出当前 yaw 可能错了，
    // 且当前 course 更新又因为滤波器过度自信而被拒”时才触发。
    // 基于当前这批真实日志回放，15~20 deg 仍然偏保守，
    // 很多急转窗口还是要拖到 GNSS 重捕获硬拉回；
    // 提到 35 deg 后，能更早重新接入 course，同时没有观察到明显的坏点误接入。
    double gnss_course_reject_inflate_min_yaw_std_rad{
        35.0 * 3.14159265358979323846 / 180.0
    };

    // 轮速比例因子的下界 0.8，上界 1.2。
    // 相当于允许 20% 的尺度变化，先防止滤波数值发散到物理上明显不合理的区域。
    double min_odo_scale{0.8};
    double max_odo_scale{1.2};

    // lever-arm x/y 状态的绝对限幅，默认 5 m。
    //
    // 这不是说真实安装一定不会超过 5 m，
    // 而是当前 19A 的保险丝：不让它被异常量测拉到明显离谱的范围。
    double max_abs_lever_arm_xy_m{5.0};

    // device->GNSS antenna x/y 状态的绝对限幅，默认 5 m。
    //
    // 这里同样是保险丝，不希望它在早期试验阶段被异常帧拉飞。
    double max_abs_device_to_gnss_antenna_xy_m{5.0};
};

class VehicleEskf3D {
public:
    static constexpr int kErrorStateDim = static_cast<int>(core::kVehicleEskfErrorStateDim);

    using ErrorVector = Eigen::Matrix<double, kErrorStateDim, 1>;
    using ErrorMatrix = Eigen::Matrix<double, kErrorStateDim, kErrorStateDim>;

    // 本文件所有 Jacobian 都严格使用下面这套误差状态顺序：
    //
    // [ dp_n, dp_e, dp_d,
    //   dv_n, dv_e, dv_d,
    //   dtheta_x, dtheta_y, dtheta_z,
    //   dbg_x, dbg_y, dbg_z,
    //   dba_x, dba_y, dba_z,
    //   ds_odo,
    //   d_yaw_mount,
    //   d_lever_arm_x,
    //   d_lever_arm_y,
    //   d_device_to_gnss_antenna_x,
    //   d_device_to_gnss_antenna_y ]
    //
    // 这一版已经升级为完整 3D 姿态误差 + 三轴 gyro bias + 三轴 accel bias。
    // 这样做的直接收益是：
    // 1. roll/pitch 不再被硬锁在 0
    // 2. 车体系速度和导航系速度之间的映射可以真正走 3D 旋转
    // 3. 静止重力量测可以开始区分“姿态歪了”和“accel 自己偏了”
    enum ErrorStateIndex : int {
        kPosN = 0,
        kPosE = 1,
        kPosD = 2,
        kVelN = 3,
        kVelE = 4,
        kVelD = 5,
        kThetaX = 6,
        kThetaY = 7,
        kThetaZ = 8,
        kBiasGx = 9,
        kBiasGy = 10,
        kBiasGz = 11,
        kBiasAx = 12,
        kBiasAy = 13,
        kBiasAz = 14,
        kOdoScale = 15,
        kYawMountResidual = 16,
        kLeverArmX = 17,
        kLeverArmY = 18,
        kDeviceToGnssAntennaX = 19,
        kDeviceToGnssAntennaY = 20,
    };

    explicit VehicleEskf3D(VehicleEskf3DConfig config = {});

    void Reset();
    void Initialize(const core::NominalState3D& initial_state);
    void SetGnssAvailability(bool available, std::int64_t timestamp_ms);
    void SetGnssCourseYawReferenceFeedback(double feedback_rad, bool active);

    core::ReplayStepResult Predict(const core::ImuSample& imu_sample);
    core::ReplayStepResult UpdateWheelSpeed(const core::WheelSpeedSample& wheel_sample);
    core::ReplayStepResult UpdateGnssPosition(const core::LocalGnssMeasurement& gnss);
    core::ReplayStepResult UpdateNhcConstraint(
        std::int64_t timestamp_ms,
        const core::WheelSpeedSample& wheel_sample,
        const core::ImuSample& imu_sample
    );
    core::ReplayStepResult UpdateStaticConstraint(
        const core::ImuSample& imu_sample,
        const core::WheelSpeedSample& wheel_sample
    );

    // 离线调试/分叉回放专用接口：
    // 允许外部把一份已经保存下来的协方差快照重新塞回滤波器。
    //
    // 主要用途不是在线业务主链，而是：
    // 1. Python 里从某个时刻复制一个滤波器分支
    // 2. 临时关闭 GNSS，模拟 5/10/20/30 s 中断
    // 3. 再拿窗口末端真值 GNSS 去评估漂移
    //
    // 大白话：
    // - 只拷 nominal state 还不够
    // - 协方差也得一起拷，分叉出来的滤波器才和原现场一致
    void SetCovariance(const ErrorMatrix& covariance);

    [[nodiscard]] const core::NominalState3D& state() const;
    [[nodiscard]] const VehicleEskf3DConfig& config() const;
    [[nodiscard]] bool initialized() const;
    [[nodiscard]] double current_forward_speed_mps() const;
    [[nodiscard]] core::Vector3 current_vehicle_reference_position_ned_m() const;
    [[nodiscard]] core::Vector3 current_vehicle_reference_velocity_ned_mps() const;
    [[nodiscard]] const ErrorMatrix& covariance() const;

private:
    struct MotionContext {
        bool has_wheel_sample{false};
        bool gnss_outage_active{false};
        bool static_candidate{false};
        bool low_dynamic_tilt_candidate{false};
        bool high_dynamic_turn{false};
        bool nhc_outage_initial_hold_active{false};
        double gnss_outage_duration_s{0.0};
        double wheel_speed_mps{0.0};
        double effective_speed_mps{0.0};
        double accel_abs_error_mps2{0.0};
        double longitudinal_accel_mps2{0.0};
        double lateral_accel_mps2{0.0};
        double vertical_accel_mps2{0.0};
        double gyro_abs_radps{0.0};
        double yaw_rate_radps{0.0};
    };

    struct MeasurementPolicyDecision {
        bool allow_nhc{false};
        bool allow_tilt_leveling{false};
        double nhc_lateral_noise_scale{1.0};
        double nhc_vertical_noise_scale{1.0};
    };

    enum class GnssMeasurementReferencePoint : int {
        kDevicePoint = 0,
        kVehicleReferencePoint = 1,
        kExternalAntennaPoint = 2,
    };

    struct GnssMeasurementModelBundle {
        GnssMeasurementReferencePoint position_reference_point{
            GnssMeasurementReferencePoint::kDevicePoint
        };
        GnssMeasurementReferencePoint velocity_reference_point{
            GnssMeasurementReferencePoint::kDevicePoint
        };
        Eigen::Vector3d measured_raw_position_ned_m{Eigen::Vector3d::Zero()};
        Eigen::Vector3d measured_raw_velocity_ned_mps{Eigen::Vector3d::Zero()};
        Eigen::Vector3d measured_device_point_position_ned_m{Eigen::Vector3d::Zero()};
        Eigen::Vector3d measured_device_point_velocity_ned_mps{Eigen::Vector3d::Zero()};
        Eigen::Vector3d measured_external_antenna_position_ned_m{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d measured_external_antenna_velocity_ned_mps{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d projected_vehicle_reference_position_ned_m{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d projected_vehicle_reference_velocity_ned_mps{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d predicted_device_point_position_ned_m{Eigen::Vector3d::Zero()};
        Eigen::Vector3d predicted_device_point_velocity_ned_mps{Eigen::Vector3d::Zero()};
        Eigen::Vector3d predicted_external_antenna_position_ned_m{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d predicted_external_antenna_velocity_ned_mps{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d predicted_vehicle_reference_position_ned_m{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d predicted_vehicle_reference_velocity_ned_mps{
            Eigen::Vector3d::Zero()
        };
        Eigen::Vector3d predicted_gnss_position_ned_m{Eigen::Vector3d::Zero()};
        Eigen::Vector3d predicted_gnss_velocity_ned_mps{Eigen::Vector3d::Zero()};
        Eigen::Matrix<double, 3, kErrorStateDim> H_pos =
            Eigen::Matrix<double, 3, kErrorStateDim>::Zero();
        Eigen::Matrix<double, 3, kErrorStateDim> H_vel =
            Eigen::Matrix<double, 3, kErrorStateDim>::Zero();
        Eigen::Matrix<double, 3, 2> lever_arm_xy_position_jacobian_ned =
            Eigen::Matrix<double, 3, 2>::Zero();
        Eigen::Matrix<double, 3, 2> lever_arm_xy_velocity_jacobian_ned =
            Eigen::Matrix<double, 3, 2>::Zero();
        bool position_directly_observes_lever_arm_xy{false};
        bool velocity_directly_observes_lever_arm_xy{false};
        bool position_directly_observes_device_to_gnss_antenna_xy{false};
        bool velocity_directly_observes_device_to_gnss_antenna_xy{false};
    };

    enum class GnssOutageYawPrelockMode : int {
        kNone = 0,
        kHardLock = 1,
        kBlend = 2,
    };

    void ResetCovariance();
    void ResetCovariancePreserveCalibrationStates();
    void PropagateCovariance(double dt_s);
    void ApplyErrorCorrection(const ErrorVector& dx);
    void ResetGnssHealthyCourseReferenceState();
    void ResetGnssReacquisitionCounters();
    void ResetGnssPositionAlignmentAssistState();
    void ResetGnssRecoveryWarmupState();
    void ApplyGnssReacquisitionReset(const core::LocalGnssMeasurement& gnss);
    GnssOutageYawPrelockMode MarkGnssOutageStart(std::int64_t timestamp_ms);
    void ClearGnssOutage(std::int64_t timestamp_ms);
    GnssOutageYawPrelockMode ApplyGnssOutageEntryYawPrelock(std::int64_t timestamp_ms);
    [[nodiscard]] double PredictedGnssCourseMeasurementRad() const;
    [[nodiscard]] double AdjustedGnssCourseReference(double raw_course_rad) const;
    [[nodiscard]] GnssMeasurementReferencePoint GnssPositionMeasurementReferencePoint() const;
    [[nodiscard]] GnssMeasurementReferencePoint GnssVelocityMeasurementReferencePoint() const;
    [[nodiscard]] Eigen::Vector3d MeasuredDevicePointPositionFromGnssMeasurementNedM(
        const core::LocalGnssMeasurement& gnss
    ) const;
    [[nodiscard]] Eigen::Vector3d MeasuredDevicePointVelocityFromGnssMeasurementNedMps(
        const core::LocalGnssMeasurement& gnss
    ) const;
    [[nodiscard]] Eigen::Vector3d PredictedDevicePointPositionNedM() const;
    [[nodiscard]] Eigen::Vector3d PredictedDevicePointVelocityNedMps() const;
    [[nodiscard]] Eigen::Vector3d CurrentDeviceToGnssAntennaLeverArmM() const;
    [[nodiscard]] Eigen::Vector3d ExternalAntennaPositionFromDevicePointNed(
        const Eigen::Vector3d& position_ned_at_device_m
    ) const;
    [[nodiscard]] Eigen::Vector3d ExternalAntennaVelocityFromDevicePointNed(
        const Eigen::Vector3d& velocity_ned_at_device_mps
    ) const;
    [[nodiscard]] Eigen::Vector3d VehicleReferencePositionFromImuPointNed(
        const Eigen::Vector3d& position_ned_at_imu_m
    ) const;
    [[nodiscard]] Eigen::Vector3d VehicleReferenceVelocityFromImuPointNed(
        const Eigen::Vector3d& velocity_ned_at_imu_mps
    ) const;
    [[nodiscard]] Eigen::Vector3d PredictedVehicleReferencePositionNedM() const;
    [[nodiscard]] Eigen::Vector3d PredictedVehicleReferenceVelocityNedMps() const;
    [[nodiscard]] GnssMeasurementModelBundle BuildGnssMeasurementModelBundle(
        const core::LocalGnssMeasurement& gnss
    ) const;
    void UpdateGnssHealthyCourseReference(
        std::int64_t timestamp_ms,
        double course_rad,
        double course_innovation_rad
    );
    [[nodiscard]] Eigen::Vector3d BodyLinearAccelerationMps2(
        const core::ImuSample& imu_body_sample
    ) const;
    [[nodiscard]] double CurrentGnssOutageDurationS(std::int64_t timestamp_ms) const;
    [[nodiscard]] core::ImuSample TransformImuSampleToVehicleFrame(
        const core::ImuSample& imu_sample
    ) const;
    [[nodiscard]] Eigen::Vector3d CorrectedBodyAngularRateRadps(
        const core::ImuSample& imu_body_sample
    ) const;
    [[nodiscard]] Eigen::Vector3d VehicleReferenceVelocityFromImuPoint(
        const Eigen::Vector3d& body_velocity_at_imu_mps,
        const Eigen::Vector3d& body_angular_rate_radps
    ) const;
    [[nodiscard]] Eigen::Vector3d CurrentVehicleReferenceLeverArmM() const;
    [[nodiscard]] Eigen::Matrix3d LeverArmBiasJacobian() const;
    [[nodiscard]] Eigen::Matrix<double, 3, 2> LeverArmStateJacobian(
        const Eigen::Vector3d& body_angular_rate_radps
    ) const;
    struct LeverArmXyStateProtectionDecision {
        bool protect{false};
        bool low_yaw_excitation{false};
        bool gnss_velocity_consistency_missing{false};
        bool gnss_velocity_consistency_failed{false};
        double gnss_velocity_nis{0.0};
        double gnss_velocity_age_s{0.0};
    };
    [[nodiscard]] LeverArmXyStateProtectionDecision EvaluateLeverArmXyStateProtectionDecision(
        std::int64_t timestamp_ms,
        const Eigen::Vector3d& body_angular_rate_radps
    ) const;
    void UpdateLeverArmXyStateGnssVelocityConsistency(
        std::int64_t timestamp_ms,
        bool consistency_ok,
        double nis
    );
    [[nodiscard]] MotionContext BuildMotionContext(
        std::int64_t timestamp_ms,
        const core::ImuSample& imu_body_sample,
        const core::WheelSpeedSample* wheel_sample,
        double effective_speed_mps
    ) const;
    [[nodiscard]] MeasurementPolicyDecision BuildMeasurementPolicy(
        const MotionContext& context
    ) const;
    void FillMotionContextDebug(
        const MotionContext& context,
        core::MotionContextDebug* output
    ) const;
    void FillMeasurementPolicyDebug(
        const MeasurementPolicyDecision& decision,
        core::PolicyDecisionDebug* output
    ) const;
    void SyncBodyVelocityFromNominal();
    void SyncNominalVelocityFromBody();
    void FillCovarianceDiag(std::array<double, core::kVehicleEskfErrorStateDim>* output) const;
    void FinalizeDebugRecord(
        core::ReplayStepResult* result,
        std::int64_t timestamp_ms,
        core::ReplayEventKind event_kind
    ) const;

    VehicleEskf3DConfig config_{};
    core::NominalState3D state_{};
    Eigen::Matrix3d imu_to_vehicle_rotation_{Eigen::Matrix3d::Identity()};
    // 这里保留配置里的固定基值；如果 19A lever-arm x/y 状态开启，
    // 当前有效 x/y 由状态提供，z 仍沿用这个固定配置值。
    Eigen::Vector3d vehicle_ref_to_imu_lever_arm_m_{Eigen::Vector3d::Zero()};
    // GNSS 外部天线点相对设备点的固定基值。
    // 如果 antenna x/y 状态开启，当前有效 x/y 由状态提供，z 仍沿用这个固定配置值。
    Eigen::Vector3d device_to_gnss_antenna_lever_arm_m_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d last_body_angular_rate_radps_{Eigen::Vector3d::Zero()};
    double body_forward_speed_mps_{0.0};
    double body_lateral_speed_mps_{0.0};
    double body_vertical_speed_mps_{0.0};
    ErrorMatrix covariance_{ErrorMatrix::Identity()};
    int consecutive_gnss_position_rejects_{0};
    int consecutive_gnss_reacquire_candidates_{0};
    int consecutive_gnss_position_alignment_candidates_{0};
    int consecutive_gnss_recovery_stable_fixes_{0};
    int consecutive_gnss_healthy_course_reference_fixes_{0};
    bool last_gnss_fix_useful_{false};
    bool has_recent_gnss_healthy_course_reference_{false};
    double last_gnss_healthy_course_rad_{0.0};
    double last_gnss_healthy_course_delta_abs_rad_{0.0};
    double last_gnss_healthy_course_innovation_abs_rad_{0.0};
    bool gnss_course_yaw_reference_feedback_active_{false};
    double gnss_course_yaw_reference_feedback_rad_{0.0};
    bool gnss_outage_active_{false};
    bool last_gnss_velocity_consistency_ok_for_lever_arm_xy_state_{false};
    std::int64_t last_gnss_healthy_course_timestamp_ms_{0};
    std::int64_t last_gnss_velocity_consistency_timestamp_ms_{0};
    std::int64_t gnss_outage_start_timestamp_ms_{0};
    std::int64_t last_effective_gnss_timestamp_ms_{0};
    std::int64_t last_wheel_update_timestamp_ms_{0};
    std::int64_t last_nhc_attempt_timestamp_ms_{0};
    std::int64_t last_static_tilt_update_timestamp_ms_{0};
    std::int64_t static_detected_start_timestamp_ms_{0};
    std::int64_t last_body_motion_timestamp_ms_{0};
    double last_body_lateral_accel_mps2_{0.0};
    double last_gnss_velocity_consistency_nis_{0.0};
};

}  // namespace ins_fusion::nav
