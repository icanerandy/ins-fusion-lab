add_library(
    ins_fusion_core
    src/gnss_recovery_policy.cpp
    src/log_readers.cpp
    src/local_frame.cpp
    src/replay_dataset.cpp
    src/realtime_fusion.cpp
    src/vehicle_eskf_3d.cpp
    src/replay_runner.cpp
    src/short_outage_evaluator.cpp
)

add_library(ins_fusion::core ALIAS ins_fusion_core)

target_include_directories(
    ins_fusion_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(ins_fusion_core PUBLIC ${INS_FUSION_EIGEN_TARGET})

target_compile_features(ins_fusion_core PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ins_fusion_core PRIVATE /W4)
else()
    target_compile_options(ins_fusion_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
