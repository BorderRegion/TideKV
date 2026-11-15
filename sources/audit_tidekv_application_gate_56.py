"""Audit existing native-time and service evidence; do not load a model."""

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-source", type=Path)
    parser.add_argument("--model-config", type=Path)
    args = parser.parse_args()
    root = args.root
    source = args.engine_source or root / "TideKV_Dependency_02_sources/world_engine.py"
    assert digest(source) == "b73f07ab28abd355819c751671faa9ebcb54e31594499b709edea0244c4d02e6"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorldEngine")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    statements = []
    for n in ast.walk(init):
        if isinstance(n, ast.Assign):
            targets = [ast.unparse(t) for t in n.targets]
            if targets in [["latent_fps"], ["self.ts_mult"]]:
                statements.append(n)
        elif isinstance(n, ast.Assert) and "latent_fps" in ast.unparse(n.test):
            statements.append(n)
    statements.sort(key=lambda n: n.lineno)
    assert len(statements) == 3
    assert [type(n).__name__ for n in statements] == ["Assign", "Assert", "Assign"]
    code = compile(ast.Module(body=statements, type_ignores=[]), str(source), "exec")
    config_path = args.model_config or root / "Waypoint_Asset_Manifest_01/config.yaml"
    config = {}
    for line in config_path.read_text().splitlines():
        if line.startswith(("base_fps:", "temporal_compression:", "inference_fps:")):
            key, value = line.split(":", 1)
            config[key] = int(value)
    assert config == {"inference_fps": 60, "temporal_compression": 4, "base_fps": 15}
    checks = []
    for fps in [30, 40, 60]:
        obj = SimpleNamespace(model_cfg=SimpleNamespace(**{**config, "inference_fps": fps}))
        namespace = {"self": obj, "__builtins__": {"int": int}}
        try:
            exec(code, namespace)
            result = {"passed": True, "ts_mult": obj.ts_mult}
        except AssertionError:
            result = {"passed": False, "exception": "AssertionError", "ts_mult": None}
        checks.append({"requested_fps": fps, "latent_fps": namespace["latent_fps"], **result})
    assert [x["passed"] for x in checks] == [True, False, True]
    assert [x["ts_mult"] for x in checks] == [2, None, 1]

    time_path = root / "Waypoint_Timebase_11_summary.json"
    cost_path = root / "Waypoint_Cost_P8_33_summary.json"
    time_runs = json.loads(time_path.read_text())["runs"]
    windows = json.loads(cost_path.read_text())["windows"]
    native_p8 = [r for r in windows if r["arm"] == "native_P8"]
    assert len(native_p8) == 4 and len(time_runs) == 2
    budget60 = config["temporal_compression"] * 1000 / 60
    budget30 = config["temporal_compression"] * 1000 / 30
    service60 = [{"episode": r["episode"], "repeat": r["repeat"],
                  "complete_block_ms": r["mean_complete_block_ms"],
                  "service_fps": r["service_fps"],
                  "mean_demand_over_native_budget": r["mean_complete_block_ms"] / budget60}
                 for r in native_p8]
    assert all(r["mean_demand_over_native_budget"] > 1 for r in service60)
    service30 = [{"ordinal": r["ordinal"], "model_fps": r["model_fps"],
                  "ts_mult": r["ts_mult"],
                  "generation_host_mean_ms": r["generation_host_ms"]["mean"],
                  "active_cycle_mean_ms": r["active_cycle_ms"]["mean"],
                  "active_cycle_max_ms": r["active_cycle_ms"]["max"],
                  "minimum_observed_headroom_ms": budget30 - r["active_cycle_ms"]["max"],
                  "all_observed_cycles_fit": r["all_observed_active_cycles_fit133ms"]}
                 for r in time_runs]
    assert all(r["model_fps"] == 30 and r["ts_mult"] == 2 and
               r["all_observed_cycles_fit"] and r["minimum_observed_headroom_ms"] > 0
               for r in service30)
    output = {
        "schema": "tidekv_application_gate/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed_source_execution_and_existing_measurement_audit",
        "source_sha256": {str(p.relative_to(root) if p.is_relative_to(root) else p): digest(p)
                          for p in [source, config_path, time_path, cost_path]},
        "source_execution": {
            "method": "Execute exactly three AST statements from the pinned constructor with scalar configuration only.",
            "source_lines": [n.lineno for n in statements],
            "statements": [ast.unparse(n) for n in statements],
            "checks": checks,
            "scope": "Constructor timebase gate only; not a full engine instantiation or quality qualification.",
        },
        "existing_native60_P8": {"budget_ms": budget60, "runs": service60,
                                 "decision": "Existing equal-work same-cost schedule cannot sustain native60."},
        "existing_native30_P4": {"budget_ms": budget30, "runs": service30,
                                 "decision": "No maintenance-induced admission backlog at the measured fixed cadence; not a universal no-benefit theorem."},
        "candidate_native40_P16": {
            "status": "rejected_before_GPU_launch",
            "reason": "40FPS fails the pinned official timebase gate, independently of maintenance period.",
            "P16_measured": False,
            "guardrail": "Changing base_fps, bypassing the assertion or relabelling slow native60 as40 changes the time semantics and requires separate justification.",
        },
        "first_principles": {
            "capacity": "With unchanged serialized work and costs, finite buffering/reordering cannot repair mean service demand greater than the native block period.",
            "opportunity": "After ordinary causal scheduling and buffering, an exposed urgent wait must remain for ROB timing to improve application deadlines or freshness.",
            "quality": "AcceptedQ, native-time capacity and strong-baseline incremental value must be supported at the same configuration; historical accepted batches remain valid separately.",
            "memory": "Last-reader55 removes transient overlapping lifetimes; unchanged arithmetic and copies explain lack of stable speedup.",
            "speculation": "Internal information needs decision value beyond available masks, cadence and completion events; future user actions are never predicted.",
        },
        "new_GPU_runs": 0,
        "new_generated_frames": 0,
        "new_model_download_bytes": 0,
        "new_media_or_tensor_transfer_bytes": 0,
        "next_GPU_gate": "A new natural workload or implementation change must alter the accepted-quality, feasible-capacity or exposed-critical-wait evidence before another paired application trial.",
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": output["status"], "timebase_checks": checks,
                      "native60_demand_ratios": [x["mean_demand_over_native_budget"] for x in service60],
                      "native30_minimum_headroom_ms": [x["minimum_observed_headroom_ms"] for x in service30],
                      "new_GPU_runs": 0}))


if __name__ == "__main__":
    main()
