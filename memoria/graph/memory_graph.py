from collections import deque
from typing import Any


class MemoryGraph:
    """记忆关系图：邻接表存储，支持 BFS 遍历和三元组查询。

    每条边为三元组 (subject_id, predicate, object_id)，
    object_id 可以是另一个 memory_id 或任意标量值。
    """

    def __init__(self):
        self._adj: dict[str, list[tuple[str, str, Any]]] = {}
        self._triples: list[tuple[str, str, Any]] = []
        self._mysql_store = None

    def add_relation(self, source: str, predicate: str, target: Any) -> None:
        """添加单向关系 source --predicate--> target。"""
        self._adj.setdefault(source, []).append((source, predicate, target))
        self._triples.append((source, predicate, target))

    def remove_relation(self, source: str, predicate: str, target: Any) -> bool:
        """删除匹配的关系，返回是否成功。"""
        self._triples = [
            (s, p, o) for s, p, o in self._triples
            if not (s == source and p == predicate and o == target)
        ]
        if source in self._adj:
            before = len(self._adj[source])
            self._adj[source] = [
                (s, p, o) for s, p, o in self._adj[source]
                if not (p == predicate and o == target)
            ]
            return len(self._adj[source]) < before
        return False

    def remove_node(self, memory_id: str) -> int:
        """删除节点及其所有关联边，返回删除的边数。"""
        count = 0
        if memory_id in self._adj:
            count = len(self._adj[memory_id])
            del self._adj[memory_id]
        self._triples = [
            (s, p, o) for s, p, o in self._triples
            if s != memory_id and o != memory_id
        ]
        for src in list(self._adj):
            self._adj[src] = [
                (s, p, o) for s, p, o in self._adj[src]
                if o != memory_id
            ]
        return count

    def get_neighbors(
        self, memory_id: str, predicate: str | None = None, direction: str = "out"
    ) -> list[tuple[str, str, Any]]:
        """获取邻居边。direction: out | in | both。"""
        results: list[tuple[str, str, Any]] = []
        if direction in ("out", "both"):
            for s, p, o in self._adj.get(memory_id, []):
                if predicate is None or p == predicate:
                    results.append((s, p, o))
        if direction in ("in", "both"):
            for src, edges in self._adj.items():
                for s, p, o in edges:
                    if o == memory_id and (predicate is None or p == predicate):
                        results.append((s, p, o))
        return results

    def bfs(
        self, start: str, max_depth: int = 3, predicate: str | None = None
    ) -> list[tuple[str, int]]:
        """BFS 遍历，返回 (memory_id, depth) 列表（含起始节点）。

        Args:
            start: 起始节点 ID。
            max_depth: 最大遍历深度。
            predicate: 可选，仅沿指定关系类型遍历。
        """
        visited: dict[str, int] = {start: 0}
        queue: deque[str] = deque([start])
        while queue:
            current = queue.popleft()
            depth = visited[current]
            if depth >= max_depth:
                continue
            for _, p, o in self._adj.get(current, []):
                if predicate is not None and p != predicate:
                    continue
                if isinstance(o, str) and o not in visited:
                    visited[o] = depth + 1
                    queue.append(o)
        return [(mid, d) for mid, d in visited.items()]

    def find_paths(
        self, source: str, target: str, max_depth: int = 4
    ) -> list[list[str]]:
        """BFS 最短路径搜索，返回所有最短路径的节点序列。"""
        if source == target:
            return [[source]]
        queue: deque[list[str]] = deque([[source]])
        found_depth: int | None = None
        paths: list[list[str]] = []
        while queue:
            path = queue.popleft()
            if found_depth is not None and len(path) >= found_depth:
                break
            current = path[-1]
            for _, _, o in self._adj.get(current, []):
                if not isinstance(o, str):
                    continue
                new_path = path + [o]
                if o == target:
                    found_depth = len(new_path)
                    paths.append(new_path)
                elif o not in path and len(new_path) < max_depth:
                    queue.append(new_path)
        return paths

    @property
    def node_count(self) -> int:
        nodes: set[str] = set(self._adj)
        for edges in self._adj.values():
            for _, _, o in edges:
                if isinstance(o, str):
                    nodes.add(o)
        return len(nodes)

    @property
    def edge_count(self) -> int:
        return len(self._triples)

    def clear(self) -> None:
        self._adj.clear()
        self._triples.clear()

    async def persist(self, store) -> None:
        """将三元组持久化到 MySQL/Postgres store（通过 store.insert）。

        store 需支持 insert(MemoryRecord) — 关系作为 meta 类型记忆存储。
        """
        from memoria.record import MemoryRecord

        for s, p, o in self._triples:
            record = MemoryRecord(
                layer=store._table_prefix.replace("_", "") if hasattr(store, "_table_prefix") else "relation",
                types=["relational", "meta"],
                content={"source": s, "predicate": p, "target": o},
                source="memory_graph",
                lifecycle="recorded",
            )
            await store.insert(record)

    async def load(self, records: list) -> None:
        """从 MemoryRecord 列表恢复关系。

        每条 record.content 应为 {"source": ..., "predicate": ..., "target": ...}。
        """
        for r in records:
            content = r.content
            if isinstance(content, dict) and "source" in content:
                self.add_relation(
                    content["source"], content["predicate"], content["target"]
                )
