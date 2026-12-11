#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "admission_score.hpp"

namespace probeep_cpu_score {
inline Inputs parse_admission_score_inputs(const pybind11::dict& state) {
    Inputs input;
    input.loads = state["loads"].cast<std::vector<Integer>>();
    input.queued = state["queued"].cast<std::vector<double>>();
    input.rank_completion = state["rank_completion"].cast<std::vector<double>>();
    input.banks = state["slot_counts"].cast<Banks>();
    input.pending = state["pending"].cast<std::vector<Candidate>>();
    input.copy_queue = state["copy_queue"].cast<std::vector<double>>();
    input.server_copy_queue = state["server_copy_queue"].cast<std::vector<double>>();
    input.server_copy_counts = state["server_copy_counts"].cast<std::vector<Integer>>();
    input.search_before = state["search_before"].cast<std::vector<double>>();
    input.home = state["home_experts"].cast<Integer>();
    input.ranks_per_node = state["ranks_per_node"].cast<Integer>();
    input.alignment = state["alignment"].cast<Integer>();
    input.horizon = state["horizon"].cast<Integer>();
    input.max_transfers = state["max_transfers"].cast<Integer>();
    input.row_ms = state["ms_per_route"].cast<double>();
    input.route_ms = state["route_ms"].cast<double>();
    input.transfer_ms = state["transfer_ms"].cast<double>();
    input.transfer_ms_local = state["transfer_ms_local"].cast<double>();
    input.control_ms = state["control_ms"].cast<double>();
    input.plan_copy_ms = state["plan_copy_ms"].cast<double>();
    input.marginal_ms = state["copy_marginal_ms"].cast<std::optional<double>>();
    return input;
}

inline void bind_admission_score(pybind11::module_& module) {
    namespace py = pybind11;
    module.attr("cpu_score_abi") = 1;
    module.attr("compiler") = __VERSION__;
    module.def(
        "score_normal_disjoint_prefix",
        [](const py::dict& state) -> py::object {
            const Inputs input = parse_admission_score_inputs(state);
            Winner winner;
            {
                py::gil_scoped_release release;
                winner = score_prefix(input);
            }
            if (!winner.found)
                return py::none();
            py::dict result;
            result["index"] = winner.index;
            result["rows"] = winner.rows;
            result["loads"] = py::cast(winner.loads);
            result["queued"] = py::cast(winner.queued);
            result["key"] = py::make_tuple(py::tuple(py::cast(winner.completion)), !winner.resident, winner.destination, winner.expert);
            result["search_completion"] = py::tuple(py::cast(winner.search_completion));
            result["pair_gain"] = winner.pair_gain;
            result["plan_delay"] = winner.plan_delay;
            return std::move(result);
        },
        py::arg("state"));
}
}  // namespace probeep_cpu_score
