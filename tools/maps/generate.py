#!/usr/bin/env python
"""Deterministic, seed-driven UDMF map generator for DoomEnv.

Creates small combat arenas, branching/looping floorplans, key-lock backtracks,
and multi-lock gauntlets. Maps are generated as project-authored UDMF and do
not require an external node builder.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from doom_env.wad import Lump, write_wad

GENERATOR_VERSION = "rooms_udmf_v2"
FAMILY_TAGS = {
    "arena": ["combat", "survival"],
    "branching": ["exploration", "multi_room", "navigation", "combat", "survival"],
    "progression": ["progression", "keys", "locked_door", "exploration", "combat"],
    "gauntlet": ["gauntlet", "progression", "exploration", "combat", "mixed"],
}
LOCK_IDS = {"blue": 2, "yellow": 3, "red": 1}
KEY_THINGS = {"blue": 5, "yellow": 6, "red": 13}

Cell = tuple[int, int]
Edge = tuple[Cell, Cell]


def edge(a: Cell, b: Cell) -> Edge:
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _neighbors(cell: Cell, width: int, height: int) -> list[Cell]:
    x, y = cell
    return [
        p for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
        if 0 <= p[0] < width and 0 <= p[1] < height
    ]


def _graph_path(nodes: set[Cell], edges: set[Edge], start: Cell, goal: Cell) -> list[Cell]:
    adj = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    queue = deque([start])
    parent: dict[Cell, Cell | None] = {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            break
        for nxt in adj[node]:
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    if goal not in parent:
        return []
    path: list[Cell] = []
    cur: Cell | None = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return list(reversed(path))


def _layout_arena(rng: random.Random) -> dict:
    width = rng.randint(3, 7)
    height = rng.randint(3, 6)
    nodes = {(x, y) for x in range(width) for y in range(height)}
    # Keep every room reachable, then vary the openings between adjacent rooms.
    # This creates different cover and route structures rather than copies of
    # one open rectangle.
    start = (0, rng.randrange(height))
    edges: set[Edge] = set()
    visited = {start}
    stack = [start]
    while stack:
        cur = stack[-1]
        choices = [p for p in _neighbors(cur, width, height) if p not in visited]
        if not choices:
            stack.pop()
            continue
        nxt = rng.choice(choices)
        edges.add(edge(cur, nxt))
        visited.add(nxt)
        stack.append(nxt)
    candidates = [edge(n, q) for n in nodes for q in _neighbors(n, width, height)
                  if n < q and edge(n, q) not in edges]
    rng.shuffle(candidates)
    loop_count = rng.randint(max(1, len(candidates) // 5), max(1, len(candidates) * 4 // 5))
    edges.update(candidates[:loop_count])
    goal = (width - 1, rng.randrange(height))
    path = _graph_path(nodes, edges, start, goal)
    return {"nodes": nodes, "edges": edges, "start": start, "exit": goal,
            "door_nodes": {}, "door_parents": {}, "keys": {}, "exit_parent": path[-2]}


def _layout_branching(rng: random.Random) -> dict:
    width, height = rng.choice(((5, 4), (5, 5), (6, 4), (6, 5)))
    nodes = {(x, y) for x in range(width) for y in range(height)}
    start = (0, 0)
    edges: set[Edge] = set()
    visited = {start}
    stack = [start]
    while stack:
        cur = stack[-1]
        choices = [p for p in _neighbors(cur, width, height) if p not in visited]
        if not choices:
            stack.pop()
            continue
        nxt = rng.choice(choices)
        edges.add(edge(cur, nxt))
        visited.add(nxt)
        stack.append(nxt)

    candidates = [edge(n, q) for n in nodes for q in _neighbors(n, width, height) if n < q and edge(n, q) not in edges]
    rng.shuffle(candidates)
    for e in candidates[: rng.randint(2, 6)]:
        edges.add(e)
    goal = (width - 1, height - 1)
    path = _graph_path(nodes, edges, start, goal)
    door_node = path[len(path) // 2] if len(path) >= 5 else None
    door_nodes = {door_node: None} if door_node is not None else {}
    door_parents = {door_node: path[len(path) // 2 - 1]} if door_node is not None else {}
    return {"nodes": nodes, "edges": edges, "start": start, "exit": goal,
            "door_nodes": door_nodes, "door_parents": door_parents, "keys": {}, "exit_parent": path[-2]}


def _layout_progression(rng: random.Random) -> dict:
    width = 7
    base_y = 2
    path = [(x, base_y) for x in range(width)]
    nodes = set(path)
    edges = {edge(path[i], path[i + 1]) for i in range(len(path) - 1)}
    door_x = rng.choice((3, 4, 4))
    key_attach_x = rng.randrange(1, door_x - 1)
    key_dir = rng.choice((-1, 1))
    key_len = rng.choice((1, 2))
    key_node = (key_attach_x, base_y + key_dir * key_len)
    prev = path[key_attach_x]
    for step in range(1, key_len + 1):
        nxt = (key_attach_x, base_y + key_dir * step)
        nodes.add(nxt)
        edges.add(edge(prev, nxt))
        prev = nxt

    # Add a couple of non-objective branches to break the single-corridor cue.
    for _ in range(rng.randint(1, 3)):
        attach_x = rng.choice([x for x in range(1, width - 1) if x not in (key_attach_x, door_x)])
        direction = rng.choice((-1, 1))
        branch = (attach_x, base_y + direction)
        if branch not in nodes:
            nodes.add(branch)
            edges.add(edge(path[attach_x], branch))

    door_node = path[door_x]
    door_parent = path[door_x - 1]
    return {"nodes": nodes, "edges": edges, "start": path[0], "exit": path[-1],
            "door_nodes": {door_node: "blue"}, "door_parents": {door_node: door_parent},
            "keys": {key_node: "blue"}, "exit_parent": path[-2]}


def _layout_gauntlet(rng: random.Random) -> dict:
    width = 9
    base_y = 2
    path = [(x, base_y) for x in range(width)]
    nodes = set(path)
    edges = {edge(path[i], path[i + 1]) for i in range(len(path) - 1)}
    first_door_x, second_door_x = rng.choice(((3, 6), (3, 7), (4, 7)))
    first_key_x = rng.randrange(1, first_door_x - 1)
    second_key_x = rng.randrange(first_door_x + 1, second_door_x)
    keys: dict[Cell, str] = {}

    for attach_x, color in ((first_key_x, "blue"), (second_key_x, "yellow")):
        direction = rng.choice((-1, 1))
        length = rng.choice((1, 2))
        prev = path[attach_x]
        for step in range(1, length + 1):
            nxt = (attach_x, base_y + direction * step)
            nodes.add(nxt)
            edges.add(edge(prev, nxt))
            prev = nxt
        keys[prev] = color

    # Optional side branches vary topology and enemy approaches.
    for _ in range(rng.randint(1, 4)):
        attach_x = rng.randrange(1, width - 1)
        if attach_x in (first_key_x, second_key_x, first_door_x, second_door_x):
            continue
        direction = rng.choice((-1, 1))
        branch = (attach_x, base_y + direction)
        if branch not in nodes:
            nodes.add(branch)
            edges.add(edge(path[attach_x], branch))

    d1, d2 = path[first_door_x], path[second_door_x]
    return {"nodes": nodes, "edges": edges, "start": path[0], "exit": path[-1],
            "door_nodes": {d1: "blue", d2: "yellow"},
            "door_parents": {d1: path[first_door_x - 1], d2: path[second_door_x - 1]},
            "keys": keys, "exit_parent": path[-2]}


LAYOUTS = {
    "arena": _layout_arena,
    "branching": _layout_branching,
    "progression": _layout_progression,
    "gauntlet": _layout_gauntlet,
}


def _thing(x: int, y: int, angle: int, thing_type: int) -> str:
    flags = " ".join(f"skill{i} = true;" for i in range(1, 6))
    return (
        f"thing {{ x = {x}; y = {y}; angle = {angle}; type = {thing_type}; "
        f"{flags} single = true; }}"
    )


def _side(sector: int, texture: str) -> str:
    return (
        f'sidedef {{ sector = {sector}; offsetx = 0; offsety = 0; '
        f'texturetop = "-"; texturemiddle = "{texture}"; texturebottom = "-"; }}'
    )


def _udmf(layout: dict, rng: random.Random) -> tuple[str, dict]:
    nodes: set[Cell] = layout["nodes"]
    edges: set[Edge] = layout["edges"]
    ordered = sorted(nodes, key=lambda p: (p[1], p[0]))
    sector_of = {cell: i for i, cell in enumerate(ordered)}
    tile = rng.choice((160, 192, 224, 256))
    margin = 128
    # All three names occur in the bundled Freedoom2 IWAD. Keeping the palette
    # inside that IWAD makes generated WADs portable to the scorer.
    wall = rng.choice(("STONE2", "STARTAN2", "GRAY1"))
    floor = rng.choice(("FLOOR0_1", "FLOOR4_8", "FLAT5_4"))
    vertices: list[tuple[int, int]] = []
    vertex_index: dict[tuple[int, int], int] = {}
    sides: list[str] = []
    lines: list[str] = []

    def vertex(p: tuple[int, int]) -> int:
        if p not in vertex_index:
            vertex_index[p] = len(vertices)
            vertices.append(p)
        return vertex_index[p]

    def side(sec: int, texture: str) -> int:
        sides.append(_side(sec, texture))
        return len(sides) - 1

    # Each occupied grid cell is a rectangular room sector. Shared lines are
    # passable only for graph edges; other shared boundaries are solid walls.
    for cell in ordered:
        x, y = cell
        x0, y0 = margin + x * tile, margin + y * tile
        x1, y1 = x0 + tile, y0 + tile
        sec = sector_of[cell]

        # Outer/empty-neighbor boundaries.
        for a, b, neighbor, edge_front in (
            ((x0, y0), (x1, y0), (x, y - 1), True),  # bottom, reverse below
            ((x0, y1), (x1, y1), (x, y + 1), False),
            ((x0, y0), (x0, y1), (x - 1, y), False),
            ((x1, y1), (x1, y0), (x + 1, y), False),
        ):
            if neighbor in nodes:
                continue
            # Ensure the cell sector is on the linedef's front side.
            if edge_front:
                a, b = b, a
            sf = side(sec, wall)
            lines.append(
                f"linedef {{ v1 = {vertex(a)}; v2 = {vertex(b)}; sidefront = {sf}; "
                "blocking = true; dontpegbottom = true; }"
            )

    # Internal shared edges are emitted exactly once with correct front/back
    # sector orientation for Doom's right-hand linedef convention.
    for cell in ordered:
        x, y = cell
        x0, y0 = margin + x * tile, margin + y * tile
        x1, y1 = x0 + tile, y0 + tile
        for neighbor, a, b, front_cell in (
            ((x + 1, y), (x1, y1), (x1, y0), cell),  # vertical, left cell front
            ((x, y + 1), (x0, y0 + tile), (x1, y0 + tile), cell),  # horizontal, lower cell front
        ):
            if neighbor not in nodes:
                continue
            e = edge(cell, neighbor)
            if cell > neighbor:
                continue
            front = sector_of[front_cell]
            back = sector_of[neighbor if front_cell == cell else cell]
            connected = e in edges
            special = 0
            args = ""
            flags = "twosided = true;"
            door_nodes = layout["door_nodes"]
            door_parents = layout["door_parents"]
            door_sector_cell: Cell | None = None
            if connected and neighbor in door_nodes and door_parents[neighbor] == cell:
                door_sector_cell = neighbor
            elif connected and cell in door_nodes and door_parents[cell] == neighbor:
                door_sector_cell = cell
            door_entry = door_sector_cell is not None
            texture = wall if (not connected or door_entry) else "-"
            if door_entry:
                color = door_nodes[door_sector_cell]
                # Hexen/ZDoom door actions target a sector tag. Give every
                # generated door sector a unique non-zero id and reference it
                # from arg0; relying on tag 0 here leaves the action inert in
                # ViZDoom even though the map parser can infer the back sector.
                door_tag = sector_of[door_sector_cell] + 1
                if color is None:
                    special = 12
                    args = f" arg0 = {door_tag}; arg1 = 16; arg2 = 150; arg3 = 0; arg4 = 0;"
                else:
                    lock = LOCK_IDS[color]
                    special = 13
                    args = f" arg0 = {door_tag}; arg1 = 16; arg2 = 150; arg3 = {lock}; arg4 = 0;"
                flags += " playeruse = true; monsteruse = true; repeatspecial = true;"

            # Put the door sector on sideback so DoomEnv's map scanner can
            # identify its lock directly from the UDMF linedef. The spanning
            # tree path can approach a door from either coordinate direction.
            if door_entry:
                parent_cell = door_parents[door_sector_cell]
                front = sector_of[parent_cell]
                back = sector_of[door_sector_cell]
                if parent_cell != cell:
                    a, b = b, a

            # The exit trigger is a vanilla walk-over special on the boundary
            # into the goal room.
            exit_edge = connected and {cell, neighbor} == {layout["exit"], layout["exit_parent"]}
            if exit_edge:
                special = 243
                args = ""
                flags += " playercross = true;"

            sf = side(front, texture)
            sb = side(back, texture)
            special_text = f" special = {special};" if special else ""
            lines.append(
                f"linedef {{ v1 = {vertex(a)}; v2 = {vertex(b)}; sidefront = {sf}; sideback = {sb}; "
                f"{flags}{special_text}{args} }}"
            )

    # The normal door family has a single unlocked use-door sector on a
    # branching path. (Progression/gauntlet maps use explicit key locks.)
    door_nodes = dict(layout["door_nodes"])
    door_parents = dict(layout["door_parents"])

    sectors: list[str] = []
    for cell in ordered:
        is_door = cell in door_nodes
        ceiling = 0 if is_door else 128
        sector_id = f"id = {sector_of[cell] + 1}; " if is_door else ""
        sectors.append(
            f'sector {{ {sector_id}texturefloor = "{floor}"; textureceiling = "CEIL1_1"; '
            f"heightfloor = 0; heightceiling = {ceiling}; lightlevel = 176; }}"
        )

    things: list[str] = []
    start = layout["start"]
    sx, sy = margin + start[0] * tile + tile // 2, margin + start[1] * tile + tile // 2
    things.append(_thing(sx, sy, rng.randrange(0, 360, 45), 1))
    for cell, color in layout["keys"].items():
        x, y = margin + cell[0] * tile + tile // 2, margin + cell[1] * tile + tile // 2
        things.append(_thing(x, y, 0, KEY_THINGS[color]))

    safe_cells = [c for c in ordered if c not in {start, layout["exit"]} and c not in door_nodes and c not in layout["keys"]]
    rng.shuffle(safe_cells)
    if layout["family"] == "arena":
        enemy_count = rng.randint(4, 8)
    elif layout["family"] == "branching":
        enemy_count = rng.randint(3, 6)
    elif layout["family"] == "progression":
        enemy_count = rng.randint(4, 7)
    else:
        enemy_count = rng.randint(6, 10)
    enemy_types = (3004, 9, 3001, 3002)
    for cell in safe_cells[:enemy_count]:
        x, y = margin + cell[0] * tile + tile // 2, margin + cell[1] * tile + tile // 2
        things.append(_thing(x, y, rng.randrange(0, 360, 45), rng.choice(enemy_types)))

    # Recovery and ammunition are scattered through the authored progression.
    for cell, thing_type in zip(safe_cells[enemy_count::3], (2011, 2007, 2012, 2008, 2018, 2007)):
        x, y = margin + cell[0] * tile + tile // 2, margin + cell[1] * tile + tile // 2
        things.append(_thing(x, y, 0, thing_type))

    text_lines = ['namespace = "zdoom";']
    text_lines.extend(f"vertex {{ x = {x}; y = {y}; }}" for x, y in vertices)
    text_lines.extend(sectors)
    text_lines.extend(sides)
    text_lines.extend(lines)
    text_lines.extend(things)
    metadata = {
        "nodes": [list(c) for c in sorted(nodes)],
        "edges": [[list(a), list(b)] for a, b in sorted(edges)],
        "start": list(start),
        "exit": list(layout["exit"]),
        "exit_parent": list(layout["exit_parent"]),
        "door_sectors": [
            {"node": list(c), "sector": sector_of[c], "color": color, "lock": LOCK_IDS[color] if color else 0}
            for c, color in sorted(door_nodes.items())
        ],
        "keys": [{"node": list(c), "color": color} for c, color in sorted(layout["keys"].items())],
        "enemy_count": sum(1 for block in things if "type = 300" in block or "type = 9;" in block),
        "tile_size": tile,
        "grid_size": [max(c[0] for c in nodes) + 1, max(c[1] for c in nodes) + 1],
    }
    return "\n".join(text_lines) + "\n", metadata


def _reachable_with_keys(graph: dict, doors: list[dict], keys: list[dict]) -> bool:
    nodes = {tuple(x) for x in graph["nodes"]}
    adjacency = {n: [] for n in nodes}
    for a_raw, b_raw in graph["edges"]:
        a, b = tuple(a_raw), tuple(b_raw)
        adjacency[a].append(b)
        adjacency[b].append(a)
    lock_at = {tuple(d["node"]): d["color"] for d in doors}
    keys_at: dict[Cell, set[str]] = {}
    for k in keys:
        keys_at.setdefault(tuple(k["node"]), set()).add(k["color"])
    queue = deque([(tuple(graph["start"]), frozenset())])
    seen = set(queue)
    goal = tuple(graph["exit"])
    while queue:
        node, held = queue.popleft()
        held = held | frozenset(keys_at.get(node, set()))
        if node == goal:
            return True
        for nxt in adjacency[node]:
            lock = lock_at.get(nxt)
            if lock is not None and lock not in held:
                continue
            state = (nxt, held | frozenset(keys_at.get(nxt, set())))
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return False


def topology_signature(graph: dict) -> str:
    """Stable identity for a map's route structure, excluding combat RNG and split name."""
    payload = {
        "nodes": graph["nodes"],
        "edges": graph["edges"],
        "start": graph["start"],
        "exit": graph["exit"],
        "doors": [(d["node"], d["color"]) for d in graph["door_sectors"]],
        "keys": [(k["node"], k["color"]) for k in graph["keys"]],
        "tile_size": graph["tile_size"],
    }
    return json.dumps(payload, sort_keys=True)


def generate_one(output: Path, *, split: str, family: str, seed: int, map_id: str) -> dict:
    rng = random.Random(seed)
    layout = LAYOUTS[family](rng)
    layout["family"] = family
    textmap, map_meta = _udmf(layout, rng)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_wad(output, [Lump("MAP01", b""), Lump("TEXTMAP", textmap.encode("utf-8")), Lump("ENDMAP", b"")])

    expected_path = _graph_path(layout["nodes"], layout["edges"], layout["start"], layout["exit"])
    if not expected_path:
        raise RuntimeError(f"Generator emitted disconnected graph for seed {seed}")
    tags = FAMILY_TAGS[family]
    episode_ticks = 2100 if family in ("arena", "branching") else (3150 if family == "progression" else 4200)
    objectives = {
        "keys": sorted(set(layout["keys"].values())),
        "doors": len(layout["door_nodes"]),
        "locked_doors": sum(color is not None for color in layout["door_nodes"].values()),
        "exit": True,
        "enemies": map_meta["enemy_count"],
    }
    try:
        wad_ref = str(output.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        wad_ref = str(output.resolve())
    record = {
        "map_id": map_id,
        "wad": wad_ref,
        "lump": "MAP01",
        "split": split,
        "tier_tags": tags,
        "layout_family": f"{split}_{family}_{GENERATOR_VERSION}",
        "template": family,
        "template_seed": seed,
        "generator_version": GENERATOR_VERSION,
        "episode_ticks": episode_ticks,
        "source": "team_generator",
        "license": "project-owned",
        "objectives": objectives,
        "graph": {
            **map_meta,
            "nodes": [list(c) for c in sorted(layout["nodes"])],
            "edges": [[list(a), list(b)] for a, b in sorted(layout["edges"])],
            "start": list(layout["start"]),
            "exit": list(layout["exit"]),
        },
        "qa": {"status": "pending", "load": False, "spawn": False, "exit_reachable": False},
    }
    if not _reachable_with_keys(record["graph"], record["graph"]["door_sectors"], record["graph"]["keys"]):
        raise RuntimeError(f"Generated progression is not solvable for seed {seed}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "maps")
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--dev", type=int, default=16)
    parser.add_argument("--val", type=int, default=8)
    parser.add_argument("--seed", type=int, default=24001)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    output_root = args.output if args.output.is_absolute() else (ROOT / args.output).resolve()
    manifest_path = args.manifest or output_root / "manifest.json"
    counts = {"train": args.train, "dev": args.dev, "val": args.val}
    records: list[dict] = []
    family_order = tuple(LAYOUTS)
    seen_split: dict[str, str] = {}
    for split, count in counts.items():
        for index in range(count):
            family = family_order[index % len(family_order)]
            base_seed = args.seed + {"train": 0, "dev": 100_000, "val": 200_000}[split] + index * 101
            map_id = f"gen_v2_{split}_{index + 1:04d}"
            out = output_root / split / f"{map_id}_{family}.wad"
            for retry in range(1000):
                record = generate_one(out, split=split, family=family, seed=base_seed + retry, map_id=map_id)
                signature = topology_signature(record["graph"])
                if seen_split.get(signature) in (None, split):
                    seen_split[signature] = split
                    records.append(record)
                    break
            else:
                raise RuntimeError(f"Could not produce a split-unique topology for {map_id}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"generator_version": GENERATOR_VERSION, "maps": records}, indent=2), encoding="utf-8")
    print(f"Generated {len(records)} maps: train={args.train}, dev={args.dev}, val={args.val}")
    print(f"Manifest: {manifest_path}")
    print("Run `python -m tools.maps.qa` before training; pending maps are excluded by the sampler.")


if __name__ == "__main__":
    main()
