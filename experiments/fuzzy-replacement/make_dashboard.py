"""Build dashboard.html from the run directories under runs/.

The page is self-contained: the snapshot of the chosen run (and a table of every run) is embedded as JSON.
Re-run after every training check, then republish the artifact.

Usage: uv run python make_dashboard.py [--run pythia-L3-K4]
"""

from __future__ import annotations

import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "runs"


def read_json(p: pathlib.Path):
    return json.loads(p.read_text()) if p.exists() else None


def read_rows(p: pathlib.Path) -> list[dict]:
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_summary(d: pathlib.Path) -> dict | None:
    cfg = read_json(d / "config.json")
    if cfg is None:
        return None
    st = read_json(d / "status.json") or {}
    rows = read_rows(d / "log.jsonl")
    last = rows[-1] if rows else {}
    return dict(
        name=d.name,
        layer=cfg.get("layer"),
        rules=cfg.get("rules"),
        total=cfg.get("steps"),
        step=st.get("step", last.get("step", 0)),
        state=st.get("state", "unknown"),
        teacher_mlp_params=cfg.get("teacher_mlp_params"),
        fuzzy_params=cfg.get("fuzzy_params"),
        final_gap=last.get("val_gap"),
        final_cka=last.get("train_cka"),
        updated=st.get("updated", ""),
        _mtime=(d / "status.json").stat().st_mtime if (d / "status.json").exists() else 0,
    )


def groups() -> list[dict]:
    """One row per configuration: seeds are grouped by stripping the -s<seed> suffix."""
    import re
    import statistics as st

    buckets: dict[str, list[tuple[dict, dict]]] = {}
    for d in sorted(RUNS.glob("*/")):
        s = read_json(d / "summary.json")
        cfg = read_json(d / "config.json")
        if not s or s.get("state") != "done" or not cfg:
            continue
        buckets.setdefault(re.sub(r"-s\d+$", "", d.name), []).append((s, cfg))
    out = []
    for key, items in buckets.items():
        gaps = [s["final"]["val_gap"] for s, _ in items]
        teacher = items[0][0]["final"]["val_ce_teacher"]
        cfg = items[0][1]
        out.append(dict(
            config=key,
            layers=str(cfg.get("layer")),
            rules=cfg.get("rules"),
            n=len(gaps),
            mean=st.mean(gaps),
            sd=st.stdev(gaps) if len(gaps) > 1 else None,
            min=min(gaps),
            max=max(gaps),
            pct=100 * st.mean(gaps) / teacher,
            fuzzy_params=cfg.get("fuzzy_params"),
        ))
    out.sort(key=lambda g: (g["layers"] == "all", g["layers"], g["rules"] or 0, g["config"]))
    return out


def build(run: str | None) -> dict:
    runs = []
    for d in sorted(RUNS.glob("*/")):
        s = run_summary(d)
        if s:
            runs.append(s)
    if not runs:
        raise SystemExit("no runs found under runs/")
    chosen = next((r for r in runs if r["name"] == run), None) if run else max(runs, key=lambda r: r["_mtime"])
    if chosen is None:
        raise SystemExit(f"run {run!r} not found")
    d = RUNS / chosen["name"]
    rows = read_rows(d / "log.jsonl")
    base = next((r["val_ce_teacher"] for r in rows if r.get("val_ce_teacher") is not None), None)
    for r in runs:
        r.pop("_mtime", None)
    return dict(
        config=read_json(d / "config.json"),
        status=read_json(d / "status.json"),
        baseCE=base,
        rows=rows,
        runs=runs,
        groups=groups(),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run name to show (default: most recently updated)")
    args = ap.parse_args()
    data = build(args.run)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (HERE / "dashboard_template.html").read_text().replace("/*DATA*/null", payload)
    out = HERE / "dashboard.html"
    out.write_text(html)
    last = data["rows"][-1] if data["rows"] else {}
    print(f"wrote {out} ({len(html)//1024} KB) run={data['status'].get('name') if data['status'] else '?'} "
          f"state={data['status'].get('state') if data['status'] else '?'} rows={len(data['rows'])} "
          f"last_step={last.get('step')}")


if __name__ == "__main__":
    main()
