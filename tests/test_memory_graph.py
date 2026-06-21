import pytest
from memoria.graph.memory_graph import MemoryGraph


@pytest.fixture
def graph():
    g = MemoryGraph()
    g.add_relation("a", "knows", "b")
    g.add_relation("b", "likes", "c")
    g.add_relation("a", "depends_on", "d")
    g.add_relation("c", "parent_of", "e")
    return g


def test_add_relation_and_counts(graph):
    assert graph.node_count == 5  # a, b, c, d, e
    assert graph.edge_count == 4


def test_bfs_traversal(graph):
    result = graph.bfs("a", max_depth=2)
    ids = {mid for mid, _ in result}
    assert "a" in ids
    assert "b" in ids
    assert "c" in ids
    assert "d" in ids
    assert "e" not in ids  # depth 2 from a: a→b→c (depth 2), a→d (depth 1), e is depth 3


def test_bfs_max_depth_restriction(graph):
    shallow = graph.bfs("a", max_depth=1)
    ids = {mid for mid, _ in shallow}
    assert "a" in ids
    assert "b" in ids
    assert "d" in ids
    assert "c" not in ids  # depth 2


def test_bfs_with_predicate_filter(graph):
    result = graph.bfs("a", max_depth=3, predicate="depends_on")
    ids = {mid for mid, _ in result}
    assert "a" in ids
    assert "d" in ids
    assert "b" not in ids  # knows, not depends_on


def test_get_out_neighbors(graph):
    neighbors = graph.get_neighbors("a", direction="out")
    assert len(neighbors) == 2
    predicates = {p for _, p, _ in neighbors}
    assert predicates == {"knows", "depends_on"}


def test_get_in_neighbors(graph):
    neighbors = graph.get_neighbors("b", direction="in")
    assert len(neighbors) == 1
    assert neighbors[0][0] == "a"
    assert neighbors[0][1] == "knows"


def test_get_filtered_neighbors(graph):
    neighbors = graph.get_neighbors("a", predicate="knows")
    assert len(neighbors) == 1
    assert neighbors[0][2] == "b"


def test_get_both_direction(graph):
    # a knows b, so a has out edge to b
    # b has in edge from a
    out_from_a = graph.get_neighbors("a", direction="out")
    in_to_b = graph.get_neighbors("b", direction="in")
    both_for_a = graph.get_neighbors("a", direction="both")
    both_for_b = graph.get_neighbors("b", direction="both")
    assert len(out_from_a) == 2
    assert len(in_to_b) == 1
    assert len(both_for_a) == 2  # a only has outgoing (knows→b, depends_on→d)
    assert len(both_for_b) == 2  # b has outgoing (likes→c) + incoming (a→knows→b)


def test_find_paths_direct(graph):
    paths = graph.find_paths("a", "c")
    assert len(paths) >= 1
    assert ["a", "b", "c"] in paths


def test_find_paths_no_path(graph):
    paths = graph.find_paths("a", "e", max_depth=2)
    assert len(paths) == 0


def test_find_paths_self(graph):
    paths = graph.find_paths("a", "a")
    assert paths == [["a"]]


def test_remove_relation(graph):
    assert graph.edge_count == 4
    ok = graph.remove_relation("a", "knows", "b")
    assert ok
    assert graph.edge_count == 3
    neighbors = graph.get_neighbors("a", predicate="knows")
    assert len(neighbors) == 0


def test_remove_relation_nonexistent(graph):
    ok = graph.remove_relation("x", "y", "z")
    assert not ok
    assert graph.edge_count == 4


def test_remove_node(graph):
    count = graph.remove_node("b")
    assert count >= 1  # removed outgoing edges from b
    assert "b" not in graph._adj
    # b→c edge should also be gone
    assert graph.edge_count <= 3


def test_remove_node_nonexistent(graph):
    count = graph.remove_node("nonexistent")
    assert count == 0


def test_clear(graph):
    graph.clear()
    assert graph.node_count == 0
    assert graph.edge_count == 0


def test_add_non_string_target(graph):
    """Target can be a scalar value, not just memory IDs."""
    g = MemoryGraph()
    g.add_relation("m1", "has_score", 0.95)
    g.add_relation("m1", "has_label", "approved")
    assert g.edge_count == 2
    assert g.node_count == 2  # m1 (source) + "approved" (string target), scalar 0.95 not counted


def test_bfs_with_scalar_targets():
    """BFS should skip scalar (non-string) targets."""
    g = MemoryGraph()
    g.add_relation("a", "knows", "b")
    g.add_relation("a", "has_score", 0.95)
    result = g.bfs("a", max_depth=1)
    ids = {mid for mid, _ in result}
    assert "a" in ids
    assert "b" in ids


# ── BFS edge cases ──


def test_bfs_start_not_in_graph():
    """bfs() with a start node not in graph should return only the start node."""
    from memoria.graph.memory_graph import MemoryGraph

    graph = MemoryGraph()
    result = graph.bfs("nonexistent")
    assert len(result) == 1
    assert result[0][0] == "nonexistent"
    assert result[0][1] == 0


def test_bfs_max_depth_zero():
    """bfs() with max_depth=0 should return only the start node."""
    from memoria.graph.memory_graph import MemoryGraph

    graph = MemoryGraph()
    graph.add_relation("a", "knows", "b")
    graph.add_relation("b", "knows", "c")

    result = graph.bfs("a", max_depth=0)
    assert len(result) == 1
    assert result[0][0] == "a"


# ── find_paths edge cases ──


def test_find_paths_max_depth_one():
    """find_paths() with max_depth=1 and direct path should work."""
    from memoria.graph.memory_graph import MemoryGraph

    graph = MemoryGraph()
    graph.add_relation("x", "relates_to", "y")

    paths = graph.find_paths("x", "y", max_depth=1)
    assert len(paths) == 1
    assert paths[0] == ["x", "y"]


def test_find_paths_cyclic():
    """find_paths() should not loop infinitely on cyclic graphs."""
    from memoria.graph.memory_graph import MemoryGraph

    graph = MemoryGraph()
    graph.add_relation("a", "next", "b")
    graph.add_relation("b", "next", "c")
    graph.add_relation("c", "next", "a")

    paths = graph.find_paths("a", "c")
    assert len(paths) > 0
    assert paths[0] == ["a", "b", "c"]


def test_find_paths_multiple_equal_length():
    """find_paths() should return all shortest paths when multiple exist."""
    from memoria.graph.memory_graph import MemoryGraph

    graph = MemoryGraph()
    graph.add_relation("a", "knows", "b")
    graph.add_relation("a", "knows", "c")
    graph.add_relation("b", "knows", "d")
    graph.add_relation("c", "knows", "d")

    paths = graph.find_paths("a", "d")
    assert len(paths) == 2
    assert ["a", "b", "d"] in paths
    assert ["a", "c", "d"] in paths
