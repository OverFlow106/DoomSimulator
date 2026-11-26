#!/usr/bin/env python
"""Static and DoomEnv runtime QA for generated map manifests.

Only maps that pass both WAD inspection and engine reset checks are marked
qa.status=pass and become eligible for training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from doom_env import make_env
from doom_env.mapinfo import load_mapinfo, parse_udmf, udmf_namespace
from doom_env.wad import map_lumps, read_wad
from tools.maps.generate import _reachable_with_keys, topology_signature


def _topology_fingerprint(rec: dict) -> str:
    return hashlib.sha256(topology_signature(rec["graph"]).encode()).hexdigest()


def _static_checks(rec: dict, wad_path: Path) -> dict:
    lumps = map_lumps(read_wad(wad_path), rec["lump"])
    text = lumps.get("TEXTMAP", b"").decode("utf-8", "replace")
    if udmf_namespace(text) != "zdoom":
        raise ValueError("expected a ZDoom UDMF TEXTMAP")
    blocks = parse_udmf(text)
    info = load_mapinfo(wad_path, rec["lump"])
    if info.num_sectors <= 0 or info.num_sectors > 2048:
        raise ValueError(f"sector count {info.num_sectors} is outside (0, 2048]")

    things = blocks.get("thing", [])
    starts = [t for t in things if int(t.get("type", 0)) == 1]
    if len(starts) != 1:
        raise ValueError(f"expected exactly one player start, found {len(starts)}")
    if any(not t.get("skill3", False) or not t.get("single", False) for t in things):
        raise ValueError("a thing is missing skill3 or single-player flags")
    exits = [line for line in blocks.get("linedef", []) if int(line.get("special", 0)) == 243]
    if not exits:
        raise ValueError("no ZDoom Exit_Normal (special 243) line")

    graph = rec["graph"]
    if not _reachable_with_keys(graph, graph["door_sectors"], graph["keys"]):
        raise ValueError("exit is not reachable after acquiring required keys")
    expected_doors = {int(d["sector"]): int(d["lock"] or 0) for d in graph["door_sectors"]}
    if info.door_sectors != expected_doors:
        raise ValueError(f"door metadata mismatch: expected {expected_doors}, parsed {info.door_sectors}")

    door_lines = [line for line in blocks.get("linedef", []) if int(line.get("special", 0) or 0) in (12, 13)]
    if len(door_lines) != len(expected_doors):
        raise ValueError(f"expected {len(expected_doors)} actionable doors, found {len(door_lines)}")
    sides = blocks.get("sidedef", [])
    sectors = blocks.get("sector", [])
    for line in door_lines:
        tag = int(line.get("arg0", 0) or 0)
        speed = int(line.get("arg1", 0) or 0)
        sideback = int(line.get("sideback", -1))
        back_sector = int(sides[sideback].get("sector", -1)) if 0 <= sideback < len(sides) else -1
        sector_tag = int(sectors[back_sector].get("id", 0) or 0) if 0 <= back_sector < len(sectors) else 0
        if tag <= 0 or speed <= 0:
            raise ValueError(f"door line has inert target/speed arguments: tag={tag}, speed={speed}")
        if sector_tag != tag:
            raise ValueError(f"door line tag {tag} does not target its back sector tag {sector_tag}")

    expected_keys = Counter(k["color"] for k in graph["keys"])
    key_things = {"blue": 5, "yellow": 6, "red": 13}
    actual_keys = Counter()
    for thing in things:
        for color, thing_type in key_things.items():
            if int(thing.get("type", 0)) == thing_type:
                actual_keys[color] += 1
    if actual_keys != expected_keys:
        raise ValueError(f"key thing mismatch: expected {expected_keys}, found {actual_keys}")

    return {
        "sectors": info.num_sectors,
        "door_sectors": len(info.door_sectors),
        "locked_door_sectors": sum(lock > 0 for lock in info.door_sectors.values()),
        "things": len(things),
        "exit_lines": len(exits),
    }


def _runtime_checks(rec: dict, wad_path: Path) -> dict:
    env = make_env(wad_path, rec["lump"], episode_ticks=int(rec["episode_ticks"]), render_buffers=False)
    try:
        obs, _ = env.reset(seed=int(rec.get("template_seed", 0)))
        state = env.privileged_state()
        if float(state["health"]) <= 0:
            raise ValueError("player did not spawn alive")
        graph = rec["graph"]
        tile = float(graph["tile_size"])
        gx, gy = graph["grid_size"]
        # All generated cell centers are within the padded grid bounds.
        if not (0 <= state["x"] <= 128 + gx * tile + 128 and 0 <= state["y"] <= 128 + gy * tile + 128):
            raise ValueError(f"spawn is outside map bounds at ({state['x']:.1f}, {state['y']:.1f})")
        rays = obs["rays"]
        entities = obs["visible_entities"]
        if rays["distance"].shape != (64,) or not np.isfinite(rays["distance"]).all():
            raise ValueError("ray observations are malformed")
        if np.any(rays["distance"] < 0) or np.any(rays["distance"] > 1):
            raise ValueError("ray distances fall outside [0, 1]")
        if entities["features"].shape != (32, 5) or entities["mask"].shape != (32,):
            raise ValueError("visible-entity observations are malformed")
        return {"spawn_health": float(state["health"]), "spawn": [round(state["x"], 1), round(state["y"], 1)],
                "rays_valid": True, "entities_valid": True}
    finally:
        env.close()


def qa_manifest(manifest_path: Path, repo_root: Path, *, engine: bool = True) -> dict:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = raw["maps"] if isinstance(raw, dict) else raw
    ids = [str(r["map_id"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate map_id values in manifest")

    seen_topology: dict[str, tuple[str, str]] = {}
    for rec in records:
        fingerprint = _topology_fingerprint(rec)
        prior = seen_topology.get(fingerprint)
        if prior is not None and prior[0] != rec["split"]:
            raise ValueError(f"exact topology leakage across splits: {prior[1]} and {rec['map_id']}")
        seen_topology[fingerprint] = (rec["split"], rec["map_id"])

    report: dict = {"manifest": str(manifest_path), "maps": [], "passed": 0, "failed": 0}
    for rec in records:
        wad = Path(rec["wad"])
        wad_path = wad if wad.is_absolute() else (repo_root / wad).resolve()
        qa = {"status": "pending", "load": False, "spawn": False, "exit_reachable": False}
        try:
            static = _static_checks(rec, wad_path)
            qa["exit_reachable"] = True
            runtime = _runtime_checks(rec, wad_path) if engine else {"skipped": True}
            qa["load"] = bool(engine)
            qa["spawn"] = bool(engine)
            qa["status"] = "pass" if engine else "static_pass"
            qa["details"] = {**static, **runtime}
            report["passed"] += int(engine)
        except Exception as exc:
            qa["status"] = "fail"
            qa["reason"] = f"{type(exc).__name__}: {exc}"
            report["failed"] += 1
        rec["qa"] = qa
        report["maps"].append({"map_id": rec.get("map_id"), **qa})
        print(f"{qa['status'].upper():<12} {rec.get('map_id')}: {qa.get('reason', qa.get('details', {}))}", flush=True)

    if isinstance(raw, dict):
        raw["maps"] = records
        manifest_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    else:
        manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    report_path = manifest_path.with_name("qa_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"QA complete: {report['passed']} pass, {report['failed']} fail; report={report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "maps" / "manifest.json")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--static-only", action="store_true", help="Do not create DoomEnv instances; does not mark maps pass")
    args = parser.parse_args()
    report = qa_manifest(args.manifest.resolve(), args.repo_root.resolve(), engine=not args.static_only)
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
