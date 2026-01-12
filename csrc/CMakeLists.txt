# NOTES: this CMake is only for debugging; for setup, please use Torch extension
cmake_minimum_required(VERSION 3.10)

if(DEFINED ENV{MUSA_PATH})
  set(MUSA_PATH $ENV{MUSA_PATH})
else()
  set(MUSA_PATH /usr/local/musa)
endif()

project(deep_ep LANGUAGES CXX)
set(CMAKE_VERBOSE_MAKEFILE ON)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -fPIC")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fPIC")
add_definitions(-DMARCH_TYPE=310)

message("MUSA_PATH :${MUSA_PATH}")
list(APPEND CMAKE_MODULE_PATH ${MUSA_PATH}/cmake)
find_package(MUSAToolkit REQUIRED)
set(CMAKE_CXX_CREATE_SHARED_MODULE
  "${MUSA_PATH}/bin/mcc <CMAKE_SHARED_LIBRARY_CXX_FLAGS> <LANGUAGE_COMPILE_FLAGS> <LINK_FLAGS> <CMAKE_SHARED_LIBRARY_CREATE_CXX_FLAGS> <SONAME_FLAG><TARGET_SONAME> -o <TARGET> <OBJECTS> <LINK_LIBRARIES>"
)

if(DEFINED ENV{PYTHON_PACKAGE_PATH})
  set(PYTHON_PACKAGE_PATH $ENV{PYTHON_PACKAGE_PATH})
else()
  set(PYTHON_PACKAGE_PATH /usr/local/lib/python3.10/dist-packages)
endif()
message("PYTHON_PACKAGE_PATH: ${PYTHON_PACKAGE_PATH}")

find_package(pybind11 REQUIRED HINTS ${PYTHON_PACKAGE_PATH}/pybind11/share/cmake/pybind11)
include(TorchMusaConfig.cmake)

if(DEFINED ENV{NVSHMEM_DIR})
  set(NVSHMEM_ROOT_DIR $ENV{NVSHMEM_DIR})
else()
set(NVSHMEM_ROOT_DIR /usr/local/mtshmem)
endif()
find_package(NVSHMEM REQUIRED HINTS ${NVSHMEM_ROOT_DIR}/lib/cmake/nvshmem)

add_library(nvshmem ALIAS nvshmem::nvshmem)
add_library(nvshmem_host ALIAS nvshmem::nvshmem_host)
add_library(nvshmem_device ALIAS nvshmem::nvshmem_device)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

message("MUSAToolkit_TARGET_DIR: ${MUSAToolkit_TARGET_DIR}")
message("PYTHON_INCLUDE_DIRS: ${PYTHON_INCLUDE_DIRS}")
message("NVSHMEM_INCLUDE_DIR: ${NVSHMEM_INCLUDE_DIR}")

set(MUSA_INCLUDE_DIR ${MUSAToolkit_TARGET_DIR}/include)
set(MUDNN_INCLUDE_DIR ${MUSA_INCLUDE_DIR}/mudnncxx)
include_directories(${MUDNN_INCLUDE_DIR} ${MUSA_INCLUDE_DIR} ${PYTHON_INCLUDE_DIRS} ${NVSHMEM_INCLUDE_DIR})
link_directories(${MUSAToolkit_TARGET_DIR}/lib ${NVSHMEM_LIB_DIR})

set(EXTRA_FLAGS ) # -DDISABLE_SM90_FEATURES -DDISABLE_NVSHMEM

if(ENABLE_FAST_DEBUG)
    list(APPEND EXTRA_FLAGS -DENABLE_FAST_DEBUG)
    message("ENABLE_FAST_DEBUG: ON")
else()
    message("ENABLE_FAST_DEBUG: OFF")
endif()

if(ENABLE_TIMEOUT_CHECK)
    list(APPEND EXTRA_FLAGS -DENABLE_TIMEOUT_CHECK)
    message("ENABLE_TIMEOUT_CHECK: ON")
else()
    message("ENABLE_TIMEOUT_CHECK: OFF")
endif()

add_subdirectory(kernels)

# Link CPP and MUSA together
pybind11_add_module(deep_ep_cpp NO_EXTRAS deep_ep.cpp)
set_target_properties(deep_ep_cpp PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
target_compile_options(deep_ep_cpp PRIVATE ${EXTRA_FLAGS})
message("TorchMusa_LIBRARIES: ${TorchMusa_LIBRARIES}")
target_link_libraries(deep_ep_cpp PRIVATE ${EP_MUSA_LIBRARIES} ${TorchMusa_LIBRARIES})
