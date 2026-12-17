"""Combine three actual 30 Hz RTX recordings with telemetry at the same physics ticks."""

import argparse
import json
import subprocess
from pathlib import Path

PHASE = {
    "reset": "Start at survey pose",
    "survey": "Observe both racks",
    "approach": "Approach {src}",
    "settle": "Align over {src}",
    "descent": "Descend to 8 mm pinch depth",
    "pause": "Settle before closing",
    "clamp": "Close stock fingers",
    "close": "Verify both pad loads",
    "lift": "Lift from {src}",
    "hold": "Hold for 0.5 seconds",
    "rise": "Clear the rack",
    "travel": "Carry to {dst}",
    "brake": "Stop over {dst}",
    "entry": "Approach the opening",
    "align": "Align with {dst}",
    "insert": "Insert into {dst}",
    "fine": "Correct the final millimetre",
    "seat": "Seat on the floor",
    "support": "Confirm floor support",
    "opening": "Open fingers",
    "withdraw": "Withdraw from {dst}",
    "settle_out": "Check for re-lift",
    "dwell": "Verify all 199 supports",
}


def stamp(frame):
    seconds, cs = divmod(100 * frame // 30, 100)
    return f"0:{seconds // 60:02}:{seconds % 60:02}.{cs:02}"


def compose(folder, movie):
    data = folder / "data"
    result = json.loads((data / "result.json").read_text())
    summary = result["lanes"][0]
    if "orders" in result:
        ((src, dst),) = result["orders"]
    else:
        src, dst = result["source"], result["destination"]
    negative = result["control"] == "no-close"
    if result["envs"] != 1 or not result["success"] and result.get("status") != "rejected":
        raise ValueError("Choose one recorded transfer or rejection")
    kind = "Open-jaw control" if negative else "Stock gripper"
    frames = [json.loads(s) for s in (data / "frames.jsonl").read_text().splitlines()]
    if [f["step"] for f in frames] != list(range(50, result["step"] + 1, 16)):
        raise ValueError("Incomplete camera series")
    ticks = {f["step"] for f in frames}
    selected = {}
    for line in (data / "ticks.jsonl").open():
        row = json.loads(line)
        if row["step"] in ticks:
            selected[row["step"]] = row
    labels = movie.with_suffix(".ass")
    with labels.open("x") as f:

        def line(text):
            print(text, file=f)

        line("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 2\n[V4+ Styles]")
        line(
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
            "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding"
        )
        for name, size, color, bold in [
            ("Title", 44, "F5F6FA", -1),
            ("Context", 26, "E1BE65", 0),
            ("Name", 24, "CEC0AE", 0),
            ("Phase", 36, "DFE9F0", -1),
            ("Data", 36, "F5F6FA", 0),
            ("Accent", 36, "E1D256", -1),
            ("Stop", 36, "85A0FF", -1),
        ]:
            line(
                f"Style: {name},DejaVu Sans,{size},&H00{color},&H00FFFFFF,&H00000000,&H00000000,"
                f"{bold},0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
            )
        line("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

        # This labeled tail is editorial. It contains no additional solved motion.
        last_frame = len(frames) + 75

        def text(style, x, y, value, i=0, end=last_frame, align=7):
            line(f"Dialogue: 0,{stamp(i)},{stamp(end)},{style},,0,0,0,,{{\\an{align}\\pos({x},{y})}}{value}")

        text("Title", 32, 23, f"I3      {src}   →   {dst}      /      {kind}")
        text("Context", 1888, 35, "ISAAC SIM 5.1.0      /      PHYSX GPU      /      SIMULATION", align=9)
        text("Name", 32, 91, "Rack detail   ·   review camera")
        text("Name", 1248, 91, "Side D415   ·   RTX RGB")
        text("Name", 1248, 510, "Wrist RGB   ·   640 × 480")
        for x, value in zip(
            (32, 451, 865), ("Pad 1 / pad 2 force", "Target on floor A / B", "Shaft clearance"), strict=True
        ):
            text("Name", x, 908, value, end=len(frames))
        text(
            "Name",
            32,
            1011,
            "Privileged controller     •     480 Hz physics     /     120 Hz commands     /     30 Hz RGB",
        )
        for i, frame in enumerate(frames):
            step = frame["step"]
            phase = frame["phase"]
            label = PHASE[phase].format(src=src, dst=dst)
            if negative and phase == "clamp":
                label = "Leave both fingers open"
            text("Stop" if negative else "Accent", 32, 836, label, i, i + 1)
            text("Data", 1216, 837, f"{frame['simulation_s']:5.3f} s    /    step {step}", i, i + 1, 9)
            if phase == "reset":
                values = ["—", "—", "—"]
            else:
                s = selected[step]
                if phase != s["phase"] or frame["simulation_s"] != s["simulation_s"]:
                    raise ValueError(f"Camera clock mismatch at step {step}")
                wall = s["immersed_wall_clearance_mm"]
                values = [
                    f"{s['pad_N'][0]:.3f} / {s['pad_N'][1]:.3f} N",
                    f"{s['foot_N'][0]:.3f} / {s['foot_N'][1]:.3f} N",
                    f"{1000 * wall:.1f} µm" if wall is not None else "Above rack",
                ]
            for x, value in zip((32, 451, 865), values, strict=True):
                text("Data", x, 945, value, i, i + 1)
        end = result["step"]
        if result["success"]:
            style = "Accent"
            verdict = f"Passed    /    {summary['final_supported']} supported    /    source empty"
            detail = (
                f"Lift   {summary['lift_mm']:.3f} mm       "
                f"XY error   {summary['destination_xy_error_mm'] * 1000:.2f} µm       "
                f"Terminal samples   {len(summary['terminal_samples'])}"
            )
        else:
            style = "Stop"
            verdict = "Rejected    /    " + result["reason"].replace("_", " ")
            last = result["last"][0]
            detail = (
                f"Pad loads   {last['pad_N'][0]:.3f} / {last['pad_N'][1]:.3f} N"
                f"       Floor support   {last['floor_normal_N']:.5f} N"
            )
        text(style, 32, 836, verdict, len(frames))
        text("Name", 1216, 845, f"Result at step {end}", len(frames), align=9)
        text(
            "Name",
            32,
            908,
            f"End of recording    /    still image from step {frames[-1]['step']}",
            len(frames),
        )
        text("Data", 32, 945, detail, len(frames))
    graph = (
        "[0:v]scale=1184:666:flags=lanczos,pad=1920:1080:32:130:color=0x0b1726[main];"
        "[1:v]scale=640:360:flags=lanczos[right];[main][right]overlay=1248:130:shortest=1[detail];"
        "[detail][2:v]overlay=1248:550:shortest=1,drawbox=32:889:1184:2:0x2d4258:t=fill,"
        f"tpad=stop_mode=clone:stop=75,ass={labels.name}[video]"
    )
    command = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "3"]
    for stream in ("detail", "SideD415", "wrist"):
        command.extend(["-threads", "2", "-i", str((data / (stream + ".mp4")).resolve())])
    command.extend(
        [
            "-filter_complex",
            graph,
            "-map",
            "[video]",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-n",
            movie.name,
        ]
    )
    subprocess.run(command, cwd=movie.parent, check=True)
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_read_frames",
                "-of",
                "json",
                movie,
            ]
        )
    )["streams"][0]
    if int(stream["nb_read_frames"]) != last_frame or stream["avg_frame_rate"] != "30/1":
        raise ValueError("Unexpected review frame count or rate")
    report = {
        "run": folder.name,
        "order": [src, dst],
        "control": result["control"],
        "success": result["success"],
        "reason": result.get("reason"),
        "solved_through": end,
        "camera_frames": len(frames),
        "last_camera_step": frames[-1]["step"],
        "end_card_frames": 75,
        "stream": stream,
    }
    with movie.with_suffix(".json").open("x") as fp:
        json.dump(report, fp, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("movie", type=Path)
    args = parser.parse_args()
    compose(args.folder, args.movie)
