import pytest
from vic3_agent.runtime.dag_runtime import build_dag, edges_sorted, DagCycleError

def test_parses_subtask_edges_and_all_nodes_present():
    dag = build_dag("subtask 1 -> subtask 2\nsubtask 2 -> subtask 3", 3)
    assert sorted(dag.nodes) == [1, 2, 3]
    assert edges_sorted(dag) == [[1, 2], [2, 3]]

def test_ignores_self_edges_and_blank_lines():
    dag = build_dag("subtask 1 -> subtask 1\n\nsubtask 1 -> subtask 2", 2)
    assert edges_sorted(dag) == [[1, 2]]

def test_transitive_reduction_applied():
    dag = build_dag("subtask 1 -> subtask 2\nsubtask 2 -> subtask 3\nsubtask 1 -> subtask 3", 3)
    assert edges_sorted(dag) == [[1, 2], [2, 3]]

def test_cycle_raises_dagcycleerror():
    with pytest.raises(DagCycleError):
        build_dag("subtask 1 -> subtask 2\nsubtask 2 -> subtask 1", 2)

def test_edge_referencing_out_of_range_node_raises():
    with pytest.raises(ValueError):
        build_dag("subtask 1 -> subtask 5", 2)

def test_no_edges_keeps_all_isolated_nodes():
    dag = build_dag("", 3)
    assert sorted(dag.nodes) == [1, 2, 3] and edges_sorted(dag) == []

def test_isolated_node_preserved_after_transitive_reduction():
    dag = build_dag("subtask 1 -> subtask 2", 3)
    assert sorted(dag.nodes) == [1, 2, 3]
    assert edges_sorted(dag) == [[1, 2]]
