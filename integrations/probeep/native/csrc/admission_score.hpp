#pragma once

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __FAST_MATH__
#error "Admission scoring requires strict floating point, never fast-math"
#endif

namespace probeep_cpu_score {
using Integer = std::int64_t;
using Candidate = std::tuple<Integer, Integer, Integer, bool>;
using Banks = std::vector<std::unordered_map<Integer, Integer>>;
constexpr Integer kMaxExactInteger = Integer{1} << 52;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "Python-compatible binary64 arithmetic is required");

struct Inputs {
    std::vector<Integer> loads;
    std::vector<double> queued, rank_completion, copy_queue, server_copy_queue, search_before;
    std::vector<Integer> server_copy_counts;
    Banks banks;
    std::vector<Candidate> pending;
    Integer home = 0, ranks_per_node = 0, alignment = 0, horizon = 0, max_transfers = 0;
    double row_ms = 0., route_ms = 0., transfer_ms = 0., transfer_ms_local = 0.;
    double control_ms = 0., plan_copy_ms = 0.;
    std::optional<double> marginal_ms;
};

struct Winner {
    bool found = false, resident = false;
    std::size_t index = 0;
    Integer destination = 0, expert = 0, rows = 0;
    std::vector<Integer> loads;
    std::vector<double> queued, completion, search_completion;
    double pair_gain = 0., plan_delay = 0.;
};

inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}
inline void finite_nonnegative(double value) {
    require(std::isfinite(value) && value >= 0., "finite nonnegative scalar required");
}
inline Integer add(Integer a, Integer b) {
    if ((b > 0 && a > std::numeric_limits<Integer>::max() - b) || (b < 0 && a < std::numeric_limits<Integer>::min() - b))
        throw std::overflow_error("int64 addition overflow");
    return a + b;
}
inline Integer padded(Integer rows, Integer alignment) {
    require(rows >= 0, "negative expert occupancy");
    const Integer tiles = add(rows, alignment - 1) / alignment;
    if (tiles > std::numeric_limits<Integer>::max() / alignment)
        throw std::overflow_error("padded occupancy overflow");
    return tiles * alignment;
}
inline Integer lookup(const std::unordered_map<Integer, Integer>& bank, Integer expert) {
    const auto found = bank.find(expert);
    return found == bank.end() ? 0 : found->second;
}
inline int compare(const std::vector<double>& left, const std::vector<double>& right) {
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (left[i] < right[i])
            return -1;
        if (left[i] > right[i])
            return 1;
    }
    return 0;
}
inline bool key_less(const std::vector<double>& completion, bool resident, Integer destination, Integer expert, const Winner& best) {
    const int order = compare(completion, best.completion);
    if (order != 0)
        return order < 0;
    return std::make_tuple(!resident, destination, expert) < std::make_tuple(!best.resident, best.destination, best.expert);
}

inline double next_copy_finish(const Inputs& input, Integer owner, Integer destination, double link) {
    const Integer source_server = owner / input.ranks_per_node;
    const Integer destination_server = destination / input.ranks_per_node;
    const bool existing = input.server_copy_counts[source_server] && input.server_copy_counts[destination_server];
    const double price = existing && input.marginal_ms ? std::min(link, *input.marginal_ms) : link;
    const double finish = std::max({input.copy_queue[owner],
                                    input.copy_queue[destination],
                                    input.server_copy_queue[source_server],
                                    input.server_copy_queue[destination_server]}) +
        price;
    finite_nonnegative(finish);
    return finish;
}

inline Winner score_prefix(const Inputs& input) {
    require(std::fegetround() == FE_TONEAREST, "FE_TONEAREST is required");
    const std::size_t world = input.loads.size();
    require(world > 0 && input.home > 0 && input.ranks_per_node > 0 && input.alignment > 0 && input.alignment <= 4096 &&
                input.horizon >= 1 && input.max_transfers >= 0,
            "invalid scoring geometry");
    require(input.queued.size() == world && input.rank_completion.size() == world && input.copy_queue.size() == world &&
                input.banks.size() == world && input.search_before.size() == world,
            "rank vector size mismatch");
    require(world <= std::size_t(kMaxExactInteger / input.home), "expert geometry overflow");
    const Integer experts = Integer(world) * input.home;
    const std::size_t servers = (world + input.ranks_per_node - 1) / input.ranks_per_node;
    require(input.server_copy_queue.size() == servers && input.server_copy_counts.size() == servers, "server vector size mismatch");
    for (double value : {input.row_ms, input.route_ms, input.transfer_ms, input.transfer_ms_local, input.control_ms, input.plan_copy_ms})
        finite_nonnegative(value);
    require(input.row_ms > 0., "row price must be positive");
    if (input.marginal_ms)
        finite_nonnegative(*input.marginal_ms);
    for (std::size_t rank = 0; rank < world; ++rank) {
        require(input.loads[rank] >= 0 && input.loads[rank] <= kMaxExactInteger, "rank load exceeds exact supported integer range");
        finite_nonnegative(input.queued[rank]);
        finite_nonnegative(input.rank_completion[rank]);
        finite_nonnegative(input.copy_queue[rank]);
        finite_nonnegative(input.search_before[rank]);
        for (const auto& item : input.banks[rank])
            require(item.first >= 0 && item.first < experts && item.second >= 0 && item.second <= kMaxExactInteger,
                    "invalid expert occupancy");
    }
    for (std::size_t server = 0; server < servers; ++server) {
        finite_nonnegative(input.server_copy_queue[server]);
        require(input.server_copy_counts[server] >= 0, "negative server copy count");
    }
    Winner best;
    for (std::size_t index = 0; index < input.pending.size(); ++index) {
        const auto [destination, expert, raw_rows, resident] = input.pending[index];
        require(destination >= 0 && std::size_t(destination) < world && expert >= 0 && expert < experts && raw_rows >= -kMaxExactInteger &&
                    raw_rows <= kMaxExactInteger,
                "invalid candidate");
        const Integer owner = expert / input.home;
        if (owner == destination || raw_rows <= 0 || (!resident && input.max_transfers == 0))
            continue;
        const Integer available = lookup(input.banks[owner], expert);
        const Integer rows = std::min(raw_rows, available);
        if (rows <= 0)
            continue;
        auto loads = input.loads;
        auto queued = input.queued;
        for (Integer rank : {owner, destination}) {
            const Integer old_rows = lookup(input.banks[rank], expert);
            const Integer new_rows = add(old_rows, rank == owner ? -rows : rows);
            loads[rank] = add(loads[rank], padded(new_rows, input.alignment) - padded(old_rows, input.alignment));
            require(loads[rank] >= 0 && loads[rank] <= kMaxExactInteger, "trial load exceeds exact supported integer range");
            queued[rank] += double(rows) * input.route_ms;
            finite_nonnegative(queued[rank]);
        }
        const double old_owner = double(input.loads[owner]) * input.row_ms + input.queued[owner];
        const double old_destination = double(input.loads[destination]) * input.row_ms + input.queued[destination];
        const double next_owner = double(loads[owner]) * input.row_ms + queued[owner];
        const double next_destination = double(loads[destination]) * input.row_ms + queued[destination];
        const double pair_gain = (std::max(old_owner, old_destination) - std::max(next_owner, next_destination)) - input.control_ms;
        require(std::isfinite(pair_gain), "nonfinite pair gain");
        auto search = input.rank_completion;
        search[owner] = next_owner;
        search[destination] = next_destination;
        for (double value : search)
            finite_nonnegative(value);
        std::stable_sort(search.begin(), search.end(), std::greater<double>());
        const int improvement = compare(search, input.search_before);
        double delay = input.plan_copy_ms;
        if (!resident) {
            const Integer source_server = owner / input.ranks_per_node;
            const Integer destination_server = destination / input.ranks_per_node;
            const double link = source_server == destination_server ? input.transfer_ms_local : input.transfer_ms;
            const double finish = next_copy_finish(input, owner, destination, link);
            delay = std::max(delay, finish);
        }
        auto completion = search;
        for (double& value : completion) {
            value += delay;
            finite_nonnegative(value);
        }
        if (!(improvement < 0 || (input.horizon > 1 && improvement == 0)))
            continue;
        if (!best.found || key_less(completion, resident, destination, expert, best)) {
            best.found = true;
            best.index = index;
            best.destination = destination;
            best.expert = expert;
            best.rows = rows;
            best.resident = resident;
            best.loads = std::move(loads);
            best.queued = std::move(queued);
            best.completion = std::move(completion);
            best.search_completion = std::move(search);
            best.pair_gain = pair_gain;
            best.plan_delay = delay;
        }
    }
    return best;
}
}  // namespace probeep_cpu_score
