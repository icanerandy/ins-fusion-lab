add_executable(ins_fusion_replay replay_main.cpp)

target_link_libraries(ins_fusion_replay PRIVATE ins_fusion::core)

target_compile_features(ins_fusion_replay PRIVATE cxx_std_20)
