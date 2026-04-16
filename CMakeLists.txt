cmake_minimum_required(VERSION 3.20)

project(
    ins_fusion_lab
    VERSION 0.1.0
    DESCRIPTION "3D-lite vehicle GNSS/IMU/odometer fusion scaffold"
    LANGUAGES CXX
)

option(INS_FUSION_BUILD_APP "Build the replay CLI target" ON)
option(INS_FUSION_BUILD_PYTHON "Build the pybind11 Python module" OFF)
option(
    INS_FUSION_USE_SYSTEM_EIGEN
    "Prefer a system Eigen3 package when the math layer starts depending on it"
    ON
)
option(
    INS_FUSION_USE_SYSTEM_NLOHMANN_JSON
    "Prefer a system nlohmann_json package when the parser layer starts depending on it"
    ON
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CTest)

message(STATUS "Configuring ${PROJECT_NAME} ${PROJECT_VERSION}")
message(STATUS "Dependency strategy:")
message(STATUS "  pybind11: vendored submodule at extern/pybind11")
message(STATUS "  Eigen3:   prefer extern/eigen, otherwise system package when enabled later")
message(STATUS "  json:     prefer extern/nlohmann_json, otherwise system package when enabled later")
message(STATUS "  vcpkg:    intentionally not required for the initial scaffold")

if(EXISTS "${PROJECT_SOURCE_DIR}/extern/eigen/Eigen/Core")
    add_library(ins_fusion_eigen INTERFACE)
    target_include_directories(
        ins_fusion_eigen
        SYSTEM
        INTERFACE
            "${PROJECT_SOURCE_DIR}/extern/eigen"
    )
    set(INS_FUSION_EIGEN_TARGET ins_fusion_eigen)
    message(STATUS "  Eigen3:   using vendored headers from extern/eigen")
elseif(INS_FUSION_USE_SYSTEM_EIGEN)
    find_package(Eigen3 QUIET NO_MODULE)
    if(NOT Eigen3_FOUND)
        find_package(Eigen3 QUIET)
    endif()

    if(NOT Eigen3_FOUND)
        message(
            FATAL_ERROR
            "Eigen3 is required by the ESKF implementation. "
            "Install a system Eigen3 package or add extern/eigen."
        )
    endif()

    set(INS_FUSION_EIGEN_TARGET Eigen3::Eigen)
    message(STATUS "  Eigen3:   using system package")
else()
    message(
        FATAL_ERROR
        "Eigen3 support is disabled. Either enable INS_FUSION_USE_SYSTEM_EIGEN "
        "or vendor Eigen under extern/eigen."
    )
endif()

add_subdirectory(cpp_core)

if(BUILD_TESTING)
    add_subdirectory(cpp_core/tests)
endif()

if(INS_FUSION_BUILD_APP)
    add_subdirectory(app)
endif()

if(INS_FUSION_BUILD_PYTHON)
    if(EXISTS "${PROJECT_SOURCE_DIR}/extern/pybind11/CMakeLists.txt")
        add_subdirectory("${PROJECT_SOURCE_DIR}/extern/pybind11" EXCLUDE_FROM_ALL)
        add_subdirectory(bindings)
    else()
        message(FATAL_ERROR "INS_FUSION_BUILD_PYTHON=ON requires extern/pybind11")
    endif()
endif()
