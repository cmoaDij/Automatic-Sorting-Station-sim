"""Reserve fresh run directories and publish the report and its local evidence index."""

import json
from datetime import datetime
from hashlib import sha256
from itertools import count
from pathlib import Path
from urllib.parse import quote

from .config import PROJECT, STATION_DIR
from .versions import artifact_path, environment_id


def simulation_source_hashes(*, cooperative=False):
    """Record the implementation behind each CLI in new trial and campaign receipts."""
    package = Path(__file__).resolve().parent
    if cooperative:
        sources = [package / name for name in ("__init__.py", "config.py", "results.py")]
        sources.extend((package / "cooperative").glob("*.py"))
    else:
        sources = package.glob("*.py")
    return {str(path.relative_to(STATION_DIR)): sha256(path.read_bytes()).hexdigest() for path in sorted(sources)}


def create_run_directory(args, workflow):
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
        return output

    root = PROJECT / "outputs/automatic_sorting_station"
    if getattr(args, "station_version", None):
        root = root / "versions" / args.station_version / args.layout
    parent = root / "phyagentos/runs" if args.phyagentos else root / "runs" / workflow
    if getattr(args, "station_version", None):
        parent = artifact_path(parent, environment_id(args))
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    route = "green_box_to_dock" if args.green_box_transfer else f"{args.source}_to_{args.destination}"
    # Slot names are also used in the default directory name before the scene validates them.
    if Path(route).name != route:
        raise ValueError("Slot names must be single path components.")
    for number in count():
        suffix = f"_{number}" if number else ""
        output = parent / f"{route}_{stamp}{suffix}"
        try:
            output.mkdir()
            return output
        except FileExistsError:
            continue


def write_json(path, data, *, indent=2):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, indent=indent) + "\n", encoding="utf-8")
    pending.replace(path)


def write_run_results(output, report, title, *, vial_route=False):
    write_json(output / "report.json", report)
    status = report.get("status") or ("completed" if report["ok"] else "incomplete")
    lines = [f"# {title}", "", f"**Simulation outcome**  {status}", ""]
    if vial_route:
        lines.extend([f"**Vial route**  {report['source_slot']} → {report['destination_slot']}", ""])
    controller = report.get("skill_controller", {})
    if controller.get("phase"):
        lines.extend([f"**Skill controller**  {controller['phase']}", ""])
    motion = report.get("last_state") or (report.get("phases") or [{}])[-1].get("phase")
    if motion:
        lines.extend([f"**Last motion state**  {motion}", ""])
    outcome = report.get("outcome", {})
    if "placed" in outcome:
        placement = "verified" if outcome["placed"] else "unverified"
        lines.extend([f"**Vial placement**  {placement} · XY error {outcome['destination_xy_error_mm']:.3f} mm", ""])
    if report.get("error"):
        lines.extend(["**Stop reason**", ""])
        lines.extend("> " + line for line in str(report["error"]).splitlines())
        lines.append("")
    lines.extend(["[Full simulation report](report.json)", "", "## Evidence", ""])

    groups = {}
    # Link large frame and training directories once. Their own recorders index individual samples.
    for path in sorted(output.iterdir()):
        if path.name in {"report.json", "README.md"}:
            continue
        if path.is_dir():
            group = "Evidence directories"
        elif path.suffix in {".png", ".jpg", ".jpeg"}:
            group = "Camera images"
        elif path.suffix == ".mp4":
            group = "Video"
        elif path.suffix in {".csv", ".jsonl", ".log"}:
            group = "Traces and logs"
        else:
            group = "Records and data"
        groups.setdefault(group, []).append(path)
    for group in ("Records and data", "Video", "Traces and logs", "Evidence directories", "Camera images"):
        paths = groups.get(group, [])
        if not paths:
            continue
        links = [f"[{path.name}]({quote(path.name)}{'/' if path.is_dir() else ''})" for path in paths]
        if group == "Camera images":
            lines.extend([f"<details><summary>Camera images ({len(links)})</summary>", ""])
            lines.extend(f"- {link}" for link in links)
            lines.extend(["", "</details>", ""])
        else:
            lines.extend([f"**{group}**  " + " · ".join(links), ""])
    if not groups:
        lines.append("Only the run report was produced.")
    summary = output / "README.md"
    pending = summary.with_suffix(".md.pending")
    pending.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    pending.replace(summary)
    print(f"Run report: {output / 'report.json'}", flush=True)
    print(f"Run summary: {summary}", flush=True)
