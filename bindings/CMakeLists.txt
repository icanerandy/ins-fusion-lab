pybind11_add_module(ins_fusion_cpp python_module.cpp)

target_link_libraries(ins_fusion_cpp PRIVATE ins_fusion::core)

target_compile_features(ins_fusion_cpp PRIVATE cxx_std_20)
