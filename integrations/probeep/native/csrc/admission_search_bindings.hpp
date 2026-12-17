#pragma once
#include "admission_score_bindings.hpp"
#include "admission_search.hpp"

namespace probeep_cpu_score {
inline pybind11::object audit_winner(const Winner& winner, const Banks& banks) {
    namespace py = pybind11;
    if (!winner.found)
        return py::none();
    const py::tuple key = py::make_tuple(py::tuple(py::cast(winner.completion)), !winner.resident, winner.destination, winner.expert);
    return py::make_tuple(key,
                          winner.destination,
                          winner.expert,
                          winner.rows,
                          winner.resident,
                          py::cast(winner.loads),
                          py::cast(winner.queued),
                          py::cast(banks),
                          py::none(),
                          winner.pair_gain,
                          winner.plan_delay);
}
inline Integer group_integer(pybind11::handle value, Integer minimum = 0) {
    require(PyLong_CheckExact(value.ptr()), "group integers must be builtin int, never bool/opaque");
    int overflow = 0;
    const long long number = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    require(!overflow && number >= minimum && number <= kMaxExactInteger, "invalid group integer bound");
    return Integer(number);
}
inline bool group_sequence(pybind11::handle value) {
    return PyList_CheckExact(value.ptr()) || PyTuple_CheckExact(value.ptr());
}
inline double group_price(pybind11::handle value) {
    namespace py = pybind11;
    require(PyLong_CheckExact(value.ptr()) || PyFloat_CheckExact(value.ptr()), "group prices must be builtin numbers");
    const py::float_ lower(0.), upper(1e100);
    require(
        PyObject_RichCompareBool(value.ptr(), lower.ptr(), Py_GE) == 1 && PyObject_RichCompareBool(value.ptr(), upper.ptr(), Py_LE) == 1,
        "invalid group price bound");
    const double number = py::cast<double>(value);
    finite_nonnegative(number);
    return number;
}
inline std::vector<GroupPair> group_pairs(pybind11::handle value) {
    namespace py = pybind11;
    require(group_sequence(value), "group pairs require builtin sequences");
    std::vector<GroupPair> pairs;
    for (py::handle item : py::reinterpret_borrow<py::sequence>(value)) {
        require(group_sequence(item), "group pair requires a builtin sequence");
        const auto pair = py::reinterpret_borrow<py::sequence>(item);
        require(pair.size() == 2, "group pair must have two integers");
        pairs.emplace_back(group_integer(pair[0]), group_integer(pair[1]));
    }
    return pairs;
}
inline GroupInputs parse_group_inputs(pybind11::handle payload) {
    namespace py = pybind11;
    require(PyDict_CheckExact(payload.ptr()), "group admission requires a builtin dictionary");
    const auto state = py::reinterpret_borrow<py::dict>(payload);
    require(PyUnicode_CheckExact(state["routing_scope"].ptr()) &&
                state["routing_scope"].cast<std::string>() == "controlled_complete_owner_pools",
            "unsupported group routing scope");
    GroupInputs input;
    input.home = group_integer(state["home_experts"], 1);
    input.replicas = group_integer(state["replica_slots"], 1);
    input.alignment = group_integer(state["alignment"], 1);
    input.ranks_per_node = group_integer(state["ranks_per_node"], 1);
    input.horizon = group_integer(state["horizon"], 1);
    input.max_transfers = group_integer(state["max_transfers"]);
    input.max_choices = group_integer(state["max_choices"], 1);
    if (!state["max_cross_transfers"].is_none())
        input.max_cross_transfers = group_integer(state["max_cross_transfers"]);
    if (!state["max_admissions"].is_none())
        input.max_admissions = group_integer(state["max_admissions"]);
    require(group_sequence(state["source_counts"]), "source counts require builtin sequences");
    const auto source = state["source_counts"].cast<py::sequence>();
    require(source.size() > 0 && source.size() <= 64 && input.home <= 64 && input.replicas <= 64 && input.alignment <= 4096 &&
                input.ranks_per_node <= Integer(source.size()) && input.max_choices <= Integer(source.size()) + 1,
            "unsupported group geometry");
    const std::size_t experts = source.size() * input.home;
    for (py::handle item : source) {
        require(group_sequence(item), "source counts require builtin rows");
        const auto row = py::reinterpret_borrow<py::sequence>(item);
        require(row.size() == experts, "source count geometry differs");
        std::vector<Integer> counts;
        counts.reserve(experts);
        for (py::handle count : row)
            counts.push_back(group_integer(count));
        input.source_counts.push_back(std::move(counts));
    }
    input.groups = group_pairs(state["groups"]);
    input.resident_pairs = group_pairs(state["resident_pairs"]);
    input.row_ms = group_price(state["ms_per_route"]);
    input.route_ms = group_price(state["route_ms"]);
    input.transfer_ms = group_price(state["transfer_ms"]);
    input.transfer_ms_local = state["transfer_ms_local"].is_none() ? input.transfer_ms : group_price(state["transfer_ms_local"]);
    input.control_ms = group_price(state["control_ms"]);
    input.min_gain_ms = group_price(state["min_gain_ms"]);
    if (!state["copy_marginal_ms"].is_none())
        input.marginal_ms = group_price(state["copy_marginal_ms"]);
    return input;
}
inline pybind11::dict group_output(const GroupInputs& input, const GroupResult& result) {
    namespace py = pybind11;
    py::list path, selected, admitted;
    for (const auto& pair : result.selected)
        selected.append(py::list(py::make_tuple(pair.first, pair.second)));
    for (const auto& pair : result.admitted_pairs)
        admitted.append(py::list(py::make_tuple(pair.first, pair.second)));
    for (const auto& step : result.path) {
        py::dict item;
        item["destination"] = step.destination;
        item["owner"] = step.owner;
        item["experts"] = py::cast(step.experts);
        item["cold_experts"] = py::cast(step.cold_experts);
        item["work_max_ms"] = step.work_max;
        item["estimated_plan_delay_ms"] = step.delay;
        item["estimated_global_gain_ms"] = step.gain;
        path.append(item);
    }
    py::dict report;
    report["candidate_count"] = input.groups.size();
    report["eligible_group_count"] = result.eligible;
    report["evaluated_prefixes"] = result.path.size();
    report["candidate_evaluations"] = result.evaluations;
    report["admitted_groups"] = result.best_length;
    report["admitted_count"] = result.admitted_pairs.size();
    report["new_transfers"] = result.queues.cold;
    report["new_cross_transfers"] = result.queues.cross_cold;
    report["max_cross_transfers"] = py::cast(input.max_cross_transfers);
    report["max_transfers"] = input.max_transfers;
    report["max_choices"] = input.max_choices;
    report["max_admissions"] = py::cast(input.max_admissions);
    report["initial_completion_ms"] = result.initial;
    report["completion_ms"] = result.occupancy.completion[0];
    report["predicted_net_gain_ms"] = result.best_length ? result.best_gain - input.control_ms : 0.;
    report["control_ms"] = input.control_ms;
    report["min_gain_ms"] = input.min_gain_ms;
    report["horizon"] = input.horizon;
    report["routing_scope"] = "controlled_complete_owner_pools";
    report["limitations"] = py::make_tuple("source count marginals do not attest arbitrary TopK row correlation",
                                           "cross budget charges nonresident experts even if a posted address could be reused");
    report["limitations"] = py::list(report["limitations"]);
    py::dict output;
    output["scope"] = "controlled_complete_owner_pools";
    output["selected_groups"] = selected;
    output["admitted_pairs"] = admitted;
    output["path"] = path;
    output["best_length"] = result.best_length;
    output["execution_counts"] = py::cast(result.occupancy.counts);
    output["loads"] = py::cast(result.occupancy.loads);
    output["route_queues"] = py::cast(result.occupancy.routes);
    output["copy_queues"] = py::cast(result.queues.ranks);
    output["server_copy_queues"] = py::cast(result.queues.servers);
    output["server_copy_counts"] = py::cast(result.queues.server_counts);
    output["plan_copy_ms"] = result.queues.delay;
    output["best_gain_ms"] = result.best_gain;
    output["report"] = report;
    return output;
}

inline void bind_admission_search(pybind11::module_& module) {
    namespace py = pybind11;
    module.attr("cpu_search_abi") = 1;
    module.attr("cpu_group_search_abi") = 1;
    module.def(
        "run_normal_group_search",
        [](const py::object& payload) {
            const GroupInputs input = parse_group_inputs(payload);
            GroupResult result;
            {
                py::gil_scoped_release release;
                result = run_normal_group_search(input);
            }
            return group_output(input, result);
        },
        py::arg("state"));
    module.def(
        "run_normal_disjoint_search",
        [](const py::dict& payload, bool audit) {
            const Inputs input = parse_admission_score_inputs(payload);
            const double initial = payload["initial"].cast<double>();
            const double best_gain = payload["best_gain"].cast<double>();
            const auto max_admissions = payload["max_admissions"].cast<std::optional<Integer>>();
            SearchResult result;
            {
                py::gil_scoped_release release;
                result = run_normal_disjoint_search(input, initial, best_gain, max_admissions, audit);
            }
            py::list path;
            for (const auto& step : result.path) {
                py::dict item;
                item["destination"] = step.destination;
                item["expert"] = step.expert;
                item["rows"] = step.rows;
                item["resident"] = step.resident;
                item["estimated_plan_delay_ms"] = step.delay;
                item["estimated_global_gain_ms"] = step.gain;
                item["estimated_transfer_ms"] = step.transfer;
                path.append(item);
            }
            py::dict output;
            output["loads"] = py::cast(result.final_state.loads);
            output["path"] = path;
            output["best_length"] = result.best_length;
            output["best_gain"] = result.best_gain;
            output["best_slots"] = py::cast(result.best_banks);
            output["prefix_calls"] = result.prefix_calls;
            py::list winners;
            if (audit)
                for (std::size_t i = 0; i < result.audit.size(); ++i)
                    winners.append(audit_winner(result.audit[i], result.audit_banks[i]));
            output["audit"] = winners;
            return output;
        },
        py::arg("state"),
        py::arg("audit") = false);
}
}  // namespace probeep_cpu_score
