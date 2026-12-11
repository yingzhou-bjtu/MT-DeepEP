"""The production bridge requires row geometry, not equal marginals alone."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from group_placement import complete_pool_groups


def test_masked_gate_witness_implies_real_group_rejection():
    import torch
    from group_placement import masked_group_impossible
    counts = torch.tensor([[3, 0, 3, 0], [4, 0, 4, 0]])

    def check(matrix, rows, slots=4, width=1):
        return masked_group_impossible(matrix, torch.tensor(rows), 2, slots, width)

    assert check(counts, [4, 4])
    assert complete_pool_groups([[-1] * 4] * 2, counts.tolist(), [4, 4], home=2, topk=2)[0] == []
    assert not check(counts, [3, 4])  # asymmetric but every input row is real
    assert not check(counts, [4, 4], slots=2)
    assert not check(counts, [4, 4], width=2)  # local-only selector is not covered
    counts[0, 1] = 1
    assert not check(counts, [4, 4])


def test_locality_transport_keeps_admitted_load_and_reaches_cross_node_lower_bound():
    from group_placement import locality_runs
    from collections import Counter
    for rows, dests, per_node in [([1812] * 16, (8, 0, 9, 10, 11), 8), ([0, 41, 3, 9, 12, 1], (4, 1, 3), 2), ([3, 0, 4,
                                                                                                               1], (0, 1, 2, 3), 2)]:
        target, actual = Counter(), Counter()
        traffic = 0
        for src, n in enumerate(rows):
            target.update(dests[(i + dests[0] + src) % len(dests)] for i in range(n))
            runs = locality_runs(rows, dests, per_node, src)
            assert sum(count for _, count in runs) == n
            for j, count in runs:
                actual[dests[j]] += count
                traffic += count * (src // per_node != dests[j] // per_node)
        assert actual == target
        lower = sum(
            max(0,
                sum(rows[s:s + per_node]) - sum(target[d] for d in range(s, s + per_node))) for s in range(0, len(rows), per_node))
        assert traffic == lower


def test_complete_dense_pool_only_proposes_complete_rows():
    counts = [[7, 7, 0, 0], [3, 3, 0, 0]]
    assert complete_pool_groups([[2, -1], [0, 1]], counts, [7, 3], home=2, topk=2) == (
        [[1, 0]],
        "dense_distinct_topk_complete_pool",
    )


def test_equal_marginals_do_not_prove_dense_rows():
    # Token rows [0,2], [1,3], [0,2], [1,3] have equal marginals, but
    # their residue classes make a count-only round-robin estimate incorrect.
    counts = [[2, 2, 2, 2], [2, 2, 2, 2]]
    assert complete_pool_groups([[2, 3], [0, 1]], counts, [4, 4], home=2, topk=4)[1] == ("source_rows_not_dense_complete_pool")


def test_missing_current_source_certificate_cannot_price_groups():
    assert (complete_pool_groups([[2, 3], [0, 1]], [[2, 2, 0, 0]] * 2, None, home=2, topk=2)[1] == "source_row_certificate_missing")


def test_partial_destination_pool_is_never_completed_by_invention():
    assert (complete_pool_groups([[-1, -1], [0, -1]], [[2, 2, 0, 0]] * 2, [2, 2], home=2, topk=2)[0] == [])


def test_different_source_lengths_and_empty_source_are_supported():
    assert complete_pool_groups([[-1, -1], [0, 1]], [[0, 0, 0, 0], [9, 9, 0, 0]], [0, 9], home=2, topk=2)[0] == [[1, 0]]
