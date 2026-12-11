#pragma once
#include <set>

#include "admission_score.hpp"

namespace probeep_cpu_score {
struct Step {
    Integer destination = 0, expert = 0, rows = 0;
    bool resident = false;
    double delay = 0., gain = 0., transfer = 0.;
};
struct SearchResult {
    Inputs final_state;
    std::vector<Step> path;
    std::size_t best_length = 0;
    double best_gain = 0.;
    std::optional<Banks> best_banks;
    std::vector<Winner> audit;
    std::vector<Banks> audit_banks;
    std::size_t prefix_calls = 0;
};

inline SearchResult run_normal_disjoint_search(
    const Inputs& initial_state, double initial, double best_gain, std::optional<Integer> max_admissions, bool collect_audit) {
    require(std::fegetround() == FE_TONEAREST, "FE_TONEAREST is required");
    finite_nonnegative(initial);
    finite_nonnegative(best_gain);
    require(!max_admissions || *max_admissions >= 0, "negative admission budget");
    SearchResult result;
    result.final_state = initial_state;
    result.best_gain = best_gain;
    auto& state = result.final_state;
    while (!state.pending.empty() && (!max_admissions || result.path.size() < std::size_t(*max_admissions))) {
        state.rank_completion.resize(state.loads.size());
        for (std::size_t rank = 0; rank < state.loads.size(); ++rank)
            state.rank_completion[rank] = double(state.loads[rank]) * state.row_ms + state.queued[rank];
        Winner winner = score_prefix(state);
        ++result.prefix_calls;
        if (!winner.found) {
            if (collect_audit) {
                result.audit.push_back(winner);
                result.audit_banks.emplace_back();
            }
            break;
        }
        const Integer owner = winner.expert / state.home;
        const double link =
            owner / state.ranks_per_node == winner.destination / state.ranks_per_node ? state.transfer_ms_local : state.transfer_ms;
        const double finish = !winner.resident ? next_copy_finish(state, owner, winner.destination, link) : 0.;
        state.banks[owner][winner.expert] -= winner.rows;
        state.banks[winner.destination][winner.expert] = add(lookup(state.banks[winner.destination], winner.expert), winner.rows);
        if (collect_audit) {
            result.audit.push_back(winner);
            result.audit_banks.push_back(state.banks);
        }
        state.loads = winner.loads;
        state.queued = winner.queued;
        if (!winner.resident) {
            state.copy_queue[owner] = state.copy_queue[winner.destination] = finish;
            state.plan_copy_ms = winner.plan_delay;
            const Integer source_server = owner / state.ranks_per_node;
            const Integer destination_server = winner.destination / state.ranks_per_node;
            state.server_copy_queue[source_server] = finish;
            state.server_copy_counts[source_server] = add(state.server_copy_counts[source_server], 1);
            if (destination_server != source_server) {
                state.server_copy_queue[destination_server] = finish;
                state.server_copy_counts[destination_server] = add(state.server_copy_counts[destination_server], 1);
            }
        }
        state.search_before.resize(state.loads.size());
        for (std::size_t rank = 0; rank < state.loads.size(); ++rank)
            state.search_before[rank] = double(state.loads[rank]) * state.row_ms + state.queued[rank];
        std::stable_sort(state.search_before.begin(), state.search_before.end(), std::greater<double>());
        const double work_relief = initial - (winner.completion[0] - winner.plan_delay);
        const double horizon_gain = double(state.horizon) * work_relief - winner.plan_delay;
        require(std::isfinite(horizon_gain), "nonfinite horizon gain");
        result.path.push_back(Step{
            winner.destination, winner.expert, winner.rows, winner.resident, winner.plan_delay, horizon_gain, winner.resident ? 0. : link});
        if (horizon_gain > result.best_gain + 1e-9) {
            result.best_gain = horizon_gain;
            result.best_length = result.path.size();
            result.best_banks = state.banks;
        }
        if (!winner.resident)
            --state.max_transfers;
        const Integer destination = winner.destination, expert = winner.expert;
        state.pending.erase(std::remove_if(state.pending.begin(),
                                           state.pending.end(),
                                           [destination, expert](const Candidate& item) {
                                               return std::get<0>(item) == destination && std::get<1>(item) == expert;
                                           }),
                            state.pending.end());
    }
    return result;
}

using GroupPair = std::pair<Integer, Integer>;
// Exact only for complete owner pools whose valid rows are a per-source prefix.
// Equal count marginals do not certify arbitrary TopK row correlation.
struct GroupInputs {
    std::vector<std::vector<Integer>> source_counts;
    std::vector<GroupPair> groups, resident_pairs;
    Integer home = 0, replicas = 0, alignment = 0, ranks_per_node = 0;
    Integer horizon = 0, max_transfers = 0, max_choices = 0;
    std::optional<Integer> max_cross_transfers, max_admissions;
    double row_ms = 0., route_ms = 0., transfer_ms = 0., transfer_ms_local = 0.;
    double control_ms = 0., min_gain_ms = 0.;
    std::optional<double> marginal_ms;
};
struct GroupOccupancy {
    std::vector<std::vector<Integer>> counts;
    std::vector<Integer> loads;
    std::vector<double> routes, completion;
};
struct GroupQueues {
    std::vector<double> ranks, servers;
    std::vector<Integer> server_counts;
    double delay = 0.;
    Integer cold = 0, cross_cold = 0;
};
struct GroupStep {
    Integer destination = 0, owner = 0;
    std::vector<Integer> experts, cold_experts;
    double work_max = 0., delay = 0., gain = 0.;
};
struct GroupResult {
    std::vector<GroupPair> selected, admitted_pairs;
    std::vector<GroupStep> path;
    GroupOccupancy occupancy;
    GroupQueues queues;
    std::size_t best_length = 0, eligible = 0, evaluations = 0;
    double initial = 0., best_gain = 0.;
};

inline GroupOccupancy group_occupancy(const GroupInputs& input,
                                      const std::vector<std::vector<Integer>>& pools,
                                      const std::vector<GroupPair>& selected) {
    const std::size_t world = input.source_counts.size(), experts = world * input.home;
    GroupOccupancy result;
    result.counts.assign(world, std::vector<Integer>(experts, 0));
    std::vector<Integer> moved(world, 0);
    for (std::size_t owner = 0; owner < world; ++owner) {
        if (pools[owner].empty())
            continue;
        std::vector<Integer> destinations;
        for (const auto& pair : selected)
            if (pair.second == Integer(owner))
                destinations.push_back(pair.first);
        std::sort(destinations.begin(), destinations.end());
        destinations.insert(destinations.begin(), Integer(owner));
        const Integer width = Integer(destinations.size());
        for (std::size_t source = 0; source < world; ++source) {
            const Integer offset = (Integer(owner) + Integer(source)) % width;
            for (Integer expert : pools[owner]) {
                const Integer count = input.source_counts[source][expert];
                const Integer quotient = count / width, remainder = count % width;
                for (Integer index = 0; index < width; ++index) {
                    const Integer rows = quotient + ((index - offset + width) % width < remainder);
                    const Integer destination = destinations[index];
                    result.counts[destination][expert] = add(result.counts[destination][expert], rows);
                    if (destination != Integer(owner)) {
                        moved[owner] = add(moved[owner], rows);
                        moved[destination] = add(moved[destination], rows);
                    }
                }
            }
        }
    }
    result.loads.assign(world, 0);
    result.routes.resize(world);
    result.completion.resize(world);
    for (std::size_t rank = 0; rank < world; ++rank) {
        for (Integer rows : result.counts[rank])
            result.loads[rank] = add(result.loads[rank], padded(rows, input.alignment));
        require(result.loads[rank] <= kMaxExactInteger, "group load exceeds exact integer range");
        result.routes[rank] = double(moved[rank]) * input.route_ms;
        result.completion[rank] = double(result.loads[rank]) * input.row_ms + result.routes[rank];
        finite_nonnegative(result.routes[rank]);
        finite_nonnegative(result.completion[rank]);
    }
    std::stable_sort(result.completion.begin(), result.completion.end(), std::greater<double>());
    return result;
}

inline std::pair<GroupQueues, std::vector<Integer>> group_copy(const GroupInputs& input,
                                                               const GroupQueues& before,
                                                               Integer destination,
                                                               Integer owner,
                                                               const std::vector<Integer>& pool,
                                                               const std::set<GroupPair>& residents) {
    GroupQueues queues = before;
    Inputs copy;
    copy.ranks_per_node = input.ranks_per_node;
    copy.copy_queue = before.ranks;
    copy.server_copy_queue = before.servers;
    copy.server_copy_counts = before.server_counts;
    copy.marginal_ms = input.marginal_ms;
    const Integer source_server = owner / input.ranks_per_node;
    const Integer destination_server = destination / input.ranks_per_node;
    const double link = source_server == destination_server ? input.transfer_ms_local : input.transfer_ms;
    std::vector<Integer> cold;
    for (Integer expert : pool) {
        if (residents.count({destination, expert}))
            continue;
        const double finish = next_copy_finish(copy, owner, destination, link);
        copy.copy_queue[owner] = copy.copy_queue[destination] = finish;
        copy.server_copy_queue[source_server] = finish;
        copy.server_copy_counts[source_server] = add(copy.server_copy_counts[source_server], 1);
        if (source_server != destination_server) {
            copy.server_copy_queue[destination_server] = finish;
            copy.server_copy_counts[destination_server] = add(copy.server_copy_counts[destination_server], 1);
        }
        queues.delay = std::max(queues.delay, finish);
        cold.push_back(expert);
    }
    queues.ranks = std::move(copy.copy_queue);
    queues.servers = std::move(copy.server_copy_queue);
    queues.server_counts = std::move(copy.server_copy_counts);
    queues.cold = add(queues.cold, Integer(cold.size()));
    if (source_server != destination_server)
        queues.cross_cold = add(queues.cross_cold, Integer(cold.size()));
    return {std::move(queues), std::move(cold)};
}

inline GroupResult run_normal_group_search(const GroupInputs& input) {
    require(std::fegetround() == FE_TONEAREST, "FE_TONEAREST is required");
    const std::size_t world = input.source_counts.size();
    require(world > 0 && world <= 64 && input.home > 0 && input.home <= 64 && input.replicas > 0 && input.replicas <= 64 &&
                input.alignment > 0 && input.alignment <= 4096 && input.ranks_per_node > 0 && std::size_t(input.ranks_per_node) <= world &&
                input.horizon > 0 && input.max_transfers >= 0 && input.max_choices > 0 && input.max_choices <= Integer(world) + 1,
            "unsupported group geometry");
    require(input.horizon <= kMaxExactInteger && input.max_transfers <= kMaxExactInteger, "group integer exceeds exact supported bound");
    require(!input.max_cross_transfers || (*input.max_cross_transfers >= 0 && *input.max_cross_transfers <= kMaxExactInteger),
            "invalid group cross budget");
    require(!input.max_admissions || (*input.max_admissions >= 0 && *input.max_admissions <= kMaxExactInteger),
            "invalid group admission budget");
    for (double value : {input.row_ms, input.route_ms, input.transfer_ms, input.transfer_ms_local, input.control_ms, input.min_gain_ms}) {
        finite_nonnegative(value);
        require(value <= 1e100, "group price exceeds supported bound");
    }
    require(input.row_ms > 0., "group row price must be positive");
    if (input.marginal_ms) {
        finite_nonnegative(*input.marginal_ms);
        require(*input.marginal_ms <= 1e100, "group marginal price exceeds supported bound");
    }
    const std::size_t experts = world * input.home;
    std::vector<Integer> totals(experts, 0);
    for (const auto& row : input.source_counts) {
        require(row.size() == experts, "source count geometry differs");
        for (std::size_t expert = 0; expert < experts; ++expert) {
            require(row[expert] >= 0 && row[expert] <= (Integer{1} << 31), "invalid source count");
            totals[expert] = add(totals[expert], row[expert]);
        }
    }
    std::vector<std::vector<Integer>> pools(world);
    std::size_t active_owners = 0;
    for (std::size_t owner = 0; owner < world; ++owner) {
        for (Integer slot = 0; slot < input.home; ++slot) {
            const Integer expert = Integer(owner) * input.home + slot;
            if (totals[expert])
                pools[owner].push_back(expert);
        }
        if (pools[owner].empty())
            continue;
        ++active_owners;
        for (const auto& row : input.source_counts)
            for (Integer expert : pools[owner])
                require(row[expert] == row[pools[owner][0]], "controlled owner expert marginals differ");
    }
    std::set<GroupPair> seen, residents;
    std::vector<GroupPair> pending;
    for (const auto& pair : input.groups) {
        const auto [destination, owner] = pair;
        require(
            destination >= 0 && std::size_t(destination) < world && owner >= 0 && std::size_t(owner) < world && seen.insert(pair).second,
            "invalid or duplicate group");
        if (pools[owner].empty() || destination == owner || !pools[destination].empty() ||
            pools[owner].size() > std::size_t(input.replicas) ||
            (active_owners > 1 && destination / input.ranks_per_node != owner / input.ranks_per_node))
            continue;
        pending.push_back(pair);
    }
    for (const auto& pair : input.resident_pairs) {
        require(pair.first >= 0 && std::size_t(pair.first) < world && pair.second >= 0 && std::size_t(pair.second) < experts,
                "invalid resident pair");
        residents.insert(pair);
    }
    GroupResult result;
    result.eligible = pending.size();
    std::vector<GroupPair> selected;
    GroupOccupancy occupancy = group_occupancy(input, pools, selected);
    result.initial = occupancy.completion[0];
    auto before = occupancy.completion;
    GroupQueues queues;
    queues.ranks.assign(world, 0.);
    queues.servers.assign((world + input.ranks_per_node - 1) / input.ranks_per_node, 0.);
    queues.server_counts.assign(queues.servers.size(), 0);
    result.queues = queues;
    double best_gain = input.min_gain_ms + input.control_ms;
    Integer selected_pairs = 0;
    while (!pending.empty()) {
        bool found = false;
        GroupPair winner;
        GroupOccupancy winner_occupancy;
        GroupQueues winner_queues;
        std::vector<Integer> winner_cold;
        std::vector<double> winner_key;
        for (const auto& pair : pending) {
            const auto [destination, owner] = pair;
            bool occupied = false;
            Integer owner_choices = 1;
            for (const auto& previous : selected) {
                occupied = occupied || previous.first == destination;
                if (previous.second == owner)
                    ++owner_choices;
            }
            if (occupied || owner_choices >= input.max_choices ||
                (input.max_admissions && add(selected_pairs, Integer(pools[owner].size())) > *input.max_admissions))
                continue;
            auto copied = group_copy(input, queues, destination, owner, pools[owner], residents);
            if (copied.first.cold > input.max_transfers ||
                (input.max_cross_transfers && copied.first.cross_cold > *input.max_cross_transfers))
                continue;
            auto trial = selected;
            trial.push_back(pair);
            auto after = group_occupancy(input, pools, trial);
            ++result.evaluations;
            const int improvement = compare(after.completion, before);
            if (!(improvement < 0 || (input.horizon > 1 && improvement == 0)))
                continue;
            auto key = after.completion;
            for (double& value : key) {
                value += copied.first.delay;
                finite_nonnegative(value);
            }
            const int order = found ? compare(key, winner_key) : -1;
            if (!found || order < 0 ||
                (order == 0 &&
                 std::make_tuple(copied.second.size(), destination, owner) <
                     std::make_tuple(winner_cold.size(), winner.first, winner.second))) {
                found = true;
                winner = pair;
                winner_key = std::move(key);
                winner_occupancy = std::move(after);
                winner_queues = std::move(copied.first);
                winner_cold = std::move(copied.second);
            }
        }
        if (!found)
            break;
        selected.push_back(winner);
        selected_pairs = add(selected_pairs, Integer(pools[winner.second].size()));
        occupancy = std::move(winner_occupancy);
        queues = std::move(winner_queues);
        before = occupancy.completion;
        const double gain = double(input.horizon) * (result.initial - before[0]) - queues.delay;
        require(std::isfinite(gain), "nonfinite group gain");
        result.path.push_back(
            GroupStep{winner.first, winner.second, pools[winner.second], std::move(winner_cold), before[0], queues.delay, gain});
        if (gain > best_gain + 1e-9) {
            best_gain = gain;
            result.best_length = result.path.size();
            result.selected = selected;
            result.queues = queues;
        }
        pending.erase(std::remove(pending.begin(), pending.end(), winner), pending.end());
    }
    result.occupancy = group_occupancy(input, pools, result.selected);
    result.best_gain = result.best_length ? best_gain : 0.;
    for (const auto& pair : result.selected)
        for (Integer expert : pools[pair.second])
            result.admitted_pairs.emplace_back(pair.first, expert);
    std::sort(result.admitted_pairs.begin(), result.admitted_pairs.end());
    return result;
}

}  // namespace probeep_cpu_score
