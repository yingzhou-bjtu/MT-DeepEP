set(CMAKE_CXX_COMPILER "${MUSAToolkit_TARGET_DIR}/bin/mcc" CACHE PATH "Root of MUSA Toolkit." FORCE)
set(MUSA_ARCHS mp_31)

set(EP_MUSA_SOURCE
  runtime.cu
  layout.cu
  intranode.cu
  internode.cu
  internode_ll.cu
  intranode_ace.cu
)

set(COMMON_FLAGS
  -x musa
  -fgpu-rdc
  ${EXTRA_FLAGS}
)

if (DEFINED ENV{MCC_EXTRA_ARGS})
    foreach(arg  $ENV{MCC_EXTRA_ARGS})
        message("MCC_EXTRA_ARGS: ${arg}")
        LIST(APPEND COMMON_FLAGS ${arg})
    endforeach()
endif()

set(DEVICE_COMMON_FLAGS
  --offload-arch=${MUSA_ARCHS}
  -resource-usage
  "SHELL:-mllvm -mtgpu-assume-nested-constant-as-global"
  "SHELL:-mllvm -misched-topdown"
  "SHELL:-mllvm -mtgpu-complex-promote-alloca-opt=1"
  "SHELL:-mllvm -mtgpu-promote-alloca-to-vector-limit=512"
  "SHELL:-mllvm -mtgpu-promote-alloca-to-vector-num-reg-limit=128"
  "-ffast-math"
)

foreach(file ${EP_MUSA_SOURCE})
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
endforeach()

set_source_files_properties(intranode_ace.cu PROPERTIES
  COMPILE_OPTIONS "-O3"
)

set_source_files_properties(internode_ll.cu PROPERTIES
  COMPILE_OPTIONS "-Od3;-mllvm;-mtgpu-normal-access-GV=1"
)

add_library(kernels STATIC ${EP_MUSA_SOURCE})
set_target_properties(kernels PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(kernels PRIVATE ${COMMON_FLAGS} ${DEVICE_COMMON_FLAGS})
target_link_options(kernels PUBLIC -rdc=true --offload-arch=${MUSA_ARCHS})
target_link_libraries(kernels PUBLIC nvshmem_host nvshmem_device musart mlx5)
set(EP_MUSA_LIBRARIES kernels PARENT_SCOPE)
