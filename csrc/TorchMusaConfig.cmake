include(FindPackageHandleStandardArgs)

find_library(TorchMusa_LIBRARY REQUIRED NAMES musa_python PATHS "${PYTHON_PACKAGE_PATH}/torch_musa/lib" REQUIRED)
list(APPEND TorchMusa_LIBRARIES ${TorchMusa_LIBRARY})

find_library(MusaKernels_LIBRARY REQUIRED NAMES musa_kernels PATHS "${PYTHON_PACKAGE_PATH}/torch_musa/lib" REQUIRED)
list(APPEND TorchMusa_LIBRARIES ${MusaKernels_LIBRARY})

find_library(TorchPython_LIBRARY torch_python PATHS "${PYTHON_PACKAGE_PATH}/torch/lib" REQUIRED)
list(APPEND TorchMusa_LIBRARIES ${TorchPython_LIBRARY})

list(APPEND CMAKE_PREFIX_PATH "${PYTHON_PACKAGE_PATH}/torch/share/cmake/Torch")
find_package(Torch REQUIRED)

find_library(PYTHON_LIBRARY python${Python_VERSION} PATHS "${PYTHON_PACKAGE_PATH}/../.." REQUIRED)
list(APPEND TorchMusa_LIBRARIES ${PYTHON_LIBRARY})

list(APPEND TorchMusa_INCLUDE_DIRS ${PYTHON_PACKAGE_PATH})
message("TORCH_INCLUDE_DIRS: ${TORCH_INCLUDE_DIRS}")
message("TorchMusa_INCLUDE_DIRS: ${TorchMusa_INCLUDE_DIRS}")
include_directories(${TorchMusa_INCLUDE_DIRS})
include_directories(${TORCH_INCLUDE_DIRS})

find_package_handle_standard_args(TorchMusa DEFAULT_MSG TorchMusa_LIBRARIES TorchMusa_INCLUDE_DIRS)
