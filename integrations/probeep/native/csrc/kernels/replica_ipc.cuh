#pragma once

#include <torch/extension.h>

namespace deep_ep::moonep {
void register_replica_ipc(pybind11::module_& module);
}
