add_executable(
    ins_fusion_core_smoke_tests
    vehicle_eskf_3d_smoke.cpp
)

target_link_libraries(ins_fusion_core_smoke_tests PRIVATE ins_fusion::core)

target_compile_features(ins_fusion_core_smoke_tests PRIVATE cxx_std_20)

add_test(
    NAME ins_fusion_core_smoke_tests
    COMMAND ins_fusion_core_smoke_tests
)
