#include "ins_fusion/nav/gnss_recovery_policy.h"

#include <algorithm>
#include <cmath>

namespace ins_fusion::nav {
namespace {

int RecoveryAcceptedFixIndexAfterWarmup(
    int consecutive_stable_fix_count,
    int warmup_fix_threshold
) {
    if (warmup_fix_threshold <= 0) {
        return consecutive_stable_fix_count > 0 ? consecutive_stable_fix_count : 0;
    }
    if (consecutive_stable_fix_count < warmup_fix_threshold) {
        return 0;
    }

    return consecutive_stable_fix_count - warmup_fix_threshold + 1;
}

}  // namespace

GnssRecoveryStageDecision BuildGnssRecoveryStageDecision(
    const VehicleEskf3DConfig& config,
    int consecutive_stable_fix_count
) {
    GnssRecoveryStageDecision decision{};
    decision.recovery_warmup_active =
        config.enable_gnss_recovery_warmup &&
        consecutive_stable_fix_count < config.gnss_recovery_good_fix_count_threshold;
    decision.recovery_fix_index_after_warmup = RecoveryAcceptedFixIndexAfterWarmup(
        consecutive_stable_fix_count,
        config.gnss_recovery_good_fix_count_threshold
    );
    decision.recovery_soft_start_position_active =
        config.enable_gnss_recovery_soft_start &&
        decision.recovery_fix_index_after_warmup == 1;
    decision.hold_velocity_for_soft_start =
        config.enable_gnss_recovery_soft_start &&
        decision.recovery_fix_index_after_warmup > 0 &&
        decision.recovery_fix_index_after_warmup <=
            config.gnss_recovery_velocity_hold_fix_count;
    decision.hold_course_for_soft_start =
        config.enable_gnss_recovery_soft_start &&
        decision.recovery_fix_index_after_warmup > 0 &&
        decision.recovery_fix_index_after_warmup <=
            config.gnss_recovery_course_hold_fix_count;
    return decision;
}

GnssRecoveryTrackingDecision AdvanceGnssRecoveryTrackingDecision(
    const VehicleEskf3DConfig& config,
    const GnssRecoveryTrackingInputs& inputs
) {
    GnssRecoveryTrackingDecision decision{};
    decision.recovered_from_unusable = !inputs.previous_fix_useful;

    // 这一步就是把“上一帧 GNSS 不可用，这一帧恢复 useful 之后，
    // 连续稳定 fix 计数到底该怎么推进”集中起来。
    //
    // 大白话：
    // - 只要中间断过，就从 0 重新开始攒
    // - 当前 fix 稳定就 +1，不稳定就清 0
    int next_consecutive_stable_fix_count =
        decision.recovered_from_unusable ? 0 : inputs.previous_consecutive_stable_fix_count;
    if (inputs.current_fix_is_stable) {
        ++next_consecutive_stable_fix_count;
    } else {
        next_consecutive_stable_fix_count = 0;
    }

    decision.next_consecutive_stable_fix_count = next_consecutive_stable_fix_count;
    decision.stage = BuildGnssRecoveryStageDecision(
        config,
        next_consecutive_stable_fix_count
    );
    return decision;
}

bool IsGnssRecoveryStableFixMeasurement(
    const VehicleEskf3DConfig& config,
    const core::LocalGnssMeasurement& gnss
) {
    if (!gnss.useful || !gnss.has_position) {
        return false;
    }

    if (gnss.hdop > config.gnss_recovery_max_hdop) {
        return false;
    }

    if (gnss.satellites_used < config.gnss_recovery_min_satellites) {
        return false;
    }

    return true;
}

GnssRecoveryConfidenceDecision EvaluateGnssRecoveryConfidenceDecision(
    const VehicleEskf3DConfig& config,
    const GnssRecoveryConfidenceInputs& inputs
) {
    GnssRecoveryConfidenceDecision decision{};
    decision.release_velocity_and_course_for_low_position_nis =
        config.enable_gnss_recovery_soft_start &&
        inputs.recovery_fix_index_after_warmup == 1 &&
        inputs.position_nis <=
            config.gnss_recovery_release_velocity_course_position_nis_threshold;

    // 这条 helper 的职责只有一个：
    // 把“恢复后第一帧到底有没有足够一致性，能不能提前放开 velocity/course”
    // 这个判断集中起来。
    //
    // 大白话：
    // - 先看位置自己稳不稳
    // - 再看速度预检、course 预检、GNSS 基本质量
    // - 分数够了就提前放行，不够就继续 hold
    const bool confidence_chain_active =
        config.enable_gnss_recovery_confidence_release &&
        config.enable_gnss_recovery_soft_start &&
        inputs.recovery_fix_index_after_warmup == 1 &&
        inputs.preview.gnss_has_velocity &&
        inputs.preview.gnss_hdop <= config.gnss_recovery_confidence_max_hdop &&
        inputs.preview.gnss_satellites_used >=
            config.gnss_recovery_confidence_min_satellites;

    if (!confidence_chain_active) {
        return decision;
    }

    if (inputs.position_nis <= config.gnss_recovery_confidence_position_nis_threshold) {
        ++decision.recovery_confidence_score;
    }
    if (inputs.preview.velocity_preview_available &&
        inputs.preview.velocity_nis_preview <=
            config.gnss_recovery_confidence_velocity_nis_threshold) {
        ++decision.recovery_confidence_score;
    }
    if (inputs.preview.course_preview_available &&
        inputs.preview.course_nis_preview <=
            config.gnss_recovery_confidence_course_nis_threshold) {
        ++decision.recovery_confidence_score;
    }
    if (inputs.preview.gnss_hdop <= config.gnss_recovery_confidence_max_hdop &&
        inputs.preview.gnss_satellites_used >=
            config.gnss_recovery_confidence_min_satellites) {
        ++decision.recovery_confidence_score;
    }

    decision.release_velocity_for_confidence =
        decision.recovery_confidence_score >=
        config.gnss_recovery_confidence_release_velocity_min_score;
    decision.release_course_for_confidence =
        decision.recovery_confidence_score >=
        config.gnss_recovery_confidence_release_course_min_score;
    return decision;
}

bool ShouldAttemptGnssOutageEntryYawPrelock(
    const VehicleEskf3DConfig& config,
    const GnssOutageYawPrelockGateInputs& inputs
) {
    if (!config.enable_gnss_outage_entry_yaw_prelock ||
        !inputs.has_recent_healthy_course_reference ||
        !inputs.state_initialized) {
        return false;
    }

    if (inputs.consecutive_healthy_course_reference_fixes <
        config.gnss_outage_entry_yaw_prelock_min_consecutive_fixes) {
        return false;
    }

    if (inputs.reference_age_s > config.gnss_outage_entry_yaw_prelock_max_age_s) {
        return false;
    }

    if (inputs.has_recent_body_motion_sample && inputs.motion_age_s <= 0.5) {
        if (inputs.abs_yaw_rate_radps >
                config.gnss_outage_entry_yaw_prelock_max_yaw_rate_radps ||
            inputs.abs_lateral_accel_mps2 >
                config.gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2) {
            return false;
        }
    }

    if (inputs.healthy_course_delta_abs_rad >
            config.gnss_outage_entry_yaw_prelock_max_course_delta_rad ||
        inputs.healthy_course_innovation_abs_rad >
            config.gnss_outage_entry_yaw_prelock_max_course_innovation_rad) {
        return false;
    }

    return true;
}

GnssPositionAlignmentAssistDecision EvaluateGnssPositionAlignmentAssistDecision(
    const VehicleEskf3DConfig& config,
    const GnssPositionAlignmentAssistInputs& inputs
) {
    GnssPositionAlignmentAssistDecision decision{};

    // 这个 helper 只回答“当前这帧是否该把 position alignment assist 打开得更强”，
    // 不直接碰 KF。
    //
    // 大白话：
    // - 先看这帧有没有资格进入 alignment assist 候选池
    // - 再看它属于哪一类工况：正常高速、低速无 course、还是近静止
    // - 最后根据连续命中数，决定是否真的缩小位置量测噪声
    const bool base_gate_passed =
        config.enable_gnss_position_alignment_assist &&
        !inputs.recovery_soft_start_position_active &&
        inputs.preview.gnss_has_velocity &&
        inputs.preview.gnss_hdop <= config.gnss_position_alignment_max_hdop &&
        inputs.preview.gnss_satellites_used >=
            config.gnss_position_alignment_min_satellites;

    if (!base_gate_passed) {
        return decision;
    }

    decision.nominal_candidate =
        inputs.preview.position_innovation_norm_m >=
            config.gnss_position_alignment_innovation_threshold_m &&
        inputs.preview.velocity_preview_available &&
        inputs.preview.velocity_nis_preview <=
            config.gnss_position_alignment_velocity_nis_threshold &&
        inputs.preview.course_preview_available &&
        inputs.preview.course_nis_preview <=
            config.gnss_position_alignment_course_nis_threshold;

    decision.without_course_candidate =
        config.enable_gnss_position_alignment_assist_without_course &&
        inputs.preview.position_innovation_norm_m >=
            config.gnss_position_alignment_innovation_threshold_m &&
        inputs.preview.velocity_preview_available &&
        inputs.preview.velocity_nis_preview <=
            config.gnss_position_alignment_velocity_nis_threshold &&
        !inputs.preview.course_preview_available &&
        inputs.preview.gnss_speed_mps >=
            config.gnss_position_alignment_without_course_min_speed_mps &&
        inputs.preview.gnss_speed_mps <=
            config.gnss_position_alignment_without_course_max_speed_mps;

    decision.near_static_candidate =
        config.enable_gnss_position_alignment_assist_near_static &&
        inputs.preview.position_innovation_norm_m >=
            config.gnss_position_alignment_innovation_threshold_m &&
        inputs.preview.gnss_speed_mps <=
            config.gnss_position_alignment_near_static_max_speed_mps;

    if (decision.nominal_candidate ||
        decision.without_course_candidate ||
        decision.near_static_candidate) {
        decision.next_consecutive_candidate_count =
            inputs.previous_consecutive_candidate_count + 1;
    } else {
        decision.next_consecutive_candidate_count = 0;
        return decision;
    }

    if (decision.nominal_candidate &&
        decision.next_consecutive_candidate_count >=
            config.gnss_position_alignment_min_consecutive_fixes) {
        decision.active_mode = GnssPositionAlignmentAssistMode::kNominal;
        decision.position_std_scale = std::clamp(
            config.gnss_position_alignment_position_std_scale,
            1e-3,
            1.0
        );
    } else if (
        decision.without_course_candidate &&
        decision.next_consecutive_candidate_count >=
            config.gnss_position_alignment_without_course_min_consecutive_fixes
    ) {
        decision.active_mode = GnssPositionAlignmentAssistMode::kWithoutCourse;
        decision.position_std_scale = std::clamp(
            config.gnss_position_alignment_without_course_position_std_scale,
            1e-3,
            1.0
        );
    } else if (
        decision.near_static_candidate &&
        decision.next_consecutive_candidate_count >=
            config.gnss_position_alignment_near_static_min_consecutive_fixes
    ) {
        decision.active_mode = GnssPositionAlignmentAssistMode::kNearStatic;
        decision.position_std_scale = std::clamp(
            config.gnss_position_alignment_near_static_position_std_scale,
            1e-3,
            1.0
        );
    }

    return decision;
}

GnssPositionPreviewSupervisorDecision EvaluateGnssPositionPreviewSupervisorDecision(
    const VehicleEskf3DConfig& config,
    const GnssPositionPreviewSupervisorInputs& inputs
) {
    GnssPositionPreviewSupervisorDecision decision{};

    // 这条 supervisor helper 做的事很简单：
    // - 先拿同一份 preview bundle
    // - 再把 alignment assist / recovery confidence 两类策略结果一起算出来
    //
    // 大白话：
    // - VehicleEskf3D 不再自己到处传一串零散标量
    // - 它只负责“构建这帧 preview 数据”和“执行真正的 KF 更新”
    decision.alignment_assist =
        EvaluateGnssPositionAlignmentAssistDecision(
            config,
            GnssPositionAlignmentAssistInputs{
                inputs.recovery_soft_start_position_active,
                inputs.previous_consecutive_candidate_count,
                inputs.preview,
            }
        );
    decision.recovery_confidence =
        EvaluateGnssRecoveryConfidenceDecision(
            config,
            GnssRecoveryConfidenceInputs{
                inputs.recovery_fix_index_after_warmup,
                inputs.position_nis,
                inputs.preview,
            }
    );
    return decision;
}

GnssExternalAntennaPositionStateUpdateDecision
EvaluateGnssExternalAntennaPositionStateUpdateDecision(
    const VehicleEskf3DConfig& config,
    const GnssExternalAntennaPositionStateUpdateInputs& inputs
) {
    GnssExternalAntennaPositionStateUpdateDecision decision{};

    // 这条 helper 只负责回答一个问题：
    // 当前这帧 external antenna GNSS position，
    // 能不能安全地对 antenna x/y 开正门。
    //
    // 大白话：
    // - 数学上它本来就观到了天线杆臂
    // - 但工程上太容易和位置误差互相背锅
    // - 所以要先让速度 / course 预检、GNSS 基本质量、连续健康 fix 数一起过关
    const bool base_gate_passed =
        config.enable_gnss_position_external_antenna_xy_state_update &&
        !inputs.recovery_soft_start_position_active &&
        inputs.consecutive_stable_fix_count >=
            config.gnss_position_external_antenna_xy_state_min_consecutive_fixes &&
        inputs.abs_yaw_rate_radps >=
            config.device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps &&
        inputs.preview.gnss_has_velocity &&
        inputs.preview.gnss_hdop <=
            config.gnss_position_external_antenna_xy_state_max_hdop &&
        inputs.preview.gnss_satellites_used >=
            config.gnss_position_external_antenna_xy_state_min_satellites &&
        inputs.preview.gnss_speed_mps >=
            config.gnss_position_external_antenna_xy_state_min_speed_mps;

    if (!base_gate_passed) {
        return decision;
    }

    decision.allow_position_to_update_device_to_gnss_antenna_xy =
        inputs.preview.velocity_preview_available &&
        inputs.preview.velocity_nis_preview <=
            config.gnss_position_external_antenna_xy_state_max_velocity_nis_preview &&
        inputs.preview.course_preview_available &&
        inputs.preview.course_nis_preview <=
            config.gnss_position_external_antenna_xy_state_max_course_nis_preview;
    return decision;
}

bool IsGnssReacquisitionCandidateMeasurement(
    const VehicleEskf3DConfig& config,
    const core::LocalGnssMeasurement& gnss
) {
    if (!gnss.useful || !gnss.has_position || !gnss.has_velocity) {
        return false;
    }

    const double gnss_speed_mps = std::sqrt(
        gnss.velocity_ned_mps.x * gnss.velocity_ned_mps.x +
        gnss.velocity_ned_mps.y * gnss.velocity_ned_mps.y +
        gnss.velocity_ned_mps.z * gnss.velocity_ned_mps.z
    );
    if (gnss_speed_mps < config.gnss_reacquire_min_speed_mps) {
        return false;
    }

    if (gnss.hdop > config.gnss_reacquire_max_hdop) {
        return false;
    }

    if (gnss.satellites_used < config.gnss_reacquire_min_satellites) {
        return false;
    }

    return true;
}

GnssReacquisitionDecision EvaluateGnssReacquisitionDecision(
    const VehicleEskf3DConfig& config,
    const GnssReacquisitionDecisionInputs& inputs
) {
    GnssReacquisitionDecision decision{};
    if (!config.enable_gnss_reacquisition) {
        return decision;
    }

    decision.next_consecutive_candidate_count =
        inputs.gnss_reacquisition_candidate
            ? (inputs.previous_consecutive_candidate_count + 1)
            : 0;
    decision.trigger_reacquisition_reset =
        inputs.consecutive_position_rejects >=
            config.gnss_reacquire_reject_count_threshold &&
        decision.next_consecutive_candidate_count >=
            config.gnss_reacquire_candidate_count_threshold;
    return decision;
}

GnssRejectedPositionCourseGateDecision EvaluateGnssRejectedPositionCourseGateDecision(
    const VehicleEskf3DConfig& config,
    const GnssRejectedPositionCourseGateInputs& inputs
) {
    GnssRejectedPositionCourseGateDecision decision{};

    // 这一条 helper 只解决一个优先级问题：
    // 位置已经拒绝时，当前这帧 course 还要不要先试一次。
    //
    // 大白话：
    // - 如果这一帧已经满足 reacq reset，就别先来一次小的 course 修正
    // - 如果还处在 recovery soft-start 且这帧 course 本来也够资格尝试，
    //   那就明确记成“soft-start 暂停了 course”
    // - 只有不满足上面两条时，才允许继续试 course update
    if (inputs.trigger_reacquisition_reset) {
        return decision;
    }

    const bool course_measurement_itself_is_attemptable =
        inputs.gnss_has_velocity &&
        inputs.gnss_speed_mps >= config.gnss_course_update_speed_mps &&
        inputs.gnss_hdop <= config.gnss_course_max_hdop;

    if (inputs.hold_course_for_recovery_soft_start &&
        course_measurement_itself_is_attemptable) {
        decision.should_note_soft_start_skip = true;
        return decision;
    }

    decision.allow_course_update = true;
    return decision;
}

GnssRejectedPositionHandlingDecision EvaluateGnssRejectedPositionHandlingDecision(
    const VehicleEskf3DConfig& config,
    const GnssRejectedPositionHandlingInputs& inputs
) {
    GnssRejectedPositionHandlingDecision decision{};

    // 这条组合决策的目的，是把“位置拒绝之后这帧接下来怎么走”
    // 收成一个 supervisor 级回答：
    // 1. reacq candidate 计数怎么推进
    // 2. 这一帧要不要直接触发 reacq reset
    // 3. 如果不 reset，course 还能不能先试一次
    const GnssReacquisitionDecision reacquisition =
        EvaluateGnssReacquisitionDecision(
            config,
            GnssReacquisitionDecisionInputs{
                inputs.consecutive_position_rejects,
                inputs.previous_consecutive_reacquire_candidate_count,
                inputs.gnss_reacquisition_candidate,
            }
        );
    decision.next_consecutive_reacquire_candidate_count =
        reacquisition.next_consecutive_candidate_count;
    decision.trigger_reacquisition_reset =
        reacquisition.trigger_reacquisition_reset;

    const GnssRejectedPositionCourseGateDecision course_gate =
        EvaluateGnssRejectedPositionCourseGateDecision(
            config,
            GnssRejectedPositionCourseGateInputs{
                decision.trigger_reacquisition_reset,
                inputs.hold_course_for_recovery_soft_start,
                inputs.gnss_has_velocity,
                inputs.gnss_speed_mps,
                inputs.gnss_hdop,
            }
        );
    decision.allow_course_update = course_gate.allow_course_update;
    decision.should_note_soft_start_skip = course_gate.should_note_soft_start_skip;
    return decision;
}

}  // namespace ins_fusion::nav
