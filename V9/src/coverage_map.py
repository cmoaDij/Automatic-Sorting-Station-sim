"""Create a self-contained offline drilldown, one result group at a time."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = "ABCDEFGHJK"
SLOTS = [rack + row + str(i) for rack in "AB" for row in ROWS for i in range(1, 11)]


def zone(a):
    return ("内部", "边缘", "角位")[int(a[1] in "AK") + int(a[2:] in ("1", "10"))]


def read(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def test(
    title,
    note,
    seq,
    *,
    passes="success",
    by="source",
    repeats=1,
    slots=SLOTS,
    label=None,
):
    assert Counter(r[by] for r in seq) == Counter(dict.fromkeys(slots, repeats)), title
    cells = {q: [0, 0, []] for q in slots}
    for r in seq:
        case = cells[r[by]]
        passed = int(r[passes])
        assert passed in (0, 1)
        case[0] += passed
        case[1] += 1
        if not passed:
            case[2].append(label(r) if label else r["failure"])
    return {"title": title, "note": note, "cells": cells}


def build(folder):
    loaded = read(folder, "loaded")
    high = read(folder, "shallow")
    depth = {r["source"]: r for r in read(folder, "depth")}
    raised = {r["source"]: r for r in high}
    zero = read(folder, "zero")
    slide = {(r["source"], r["group"]): r["slide_mm"] for r in zero}
    coverage = {
        r["source"]: r
        for r in read(folder, "contact_zones")
        if r["group"] == "nominal" and r["phase"] == "hold"
    }
    numbers = {}
    for r in loaded:
        a = r["source"]
        numbers[a] = [
            zone(a),
            float(depth[a]["lower_center_mm"]),
            float(raised[a]["lower_center_mm"]),
            float(r["max_grip_drift_mm"]),
            float(r["min_load_N"]),
            *[
                float(slide[a, k]) if slide[a, k] else None
                for k in ("nominal", "high", "extension")
            ],
            int(coverage[a]["both_on_cap"]),
            int(coverage[a]["both_on_body"]),
        ]
    route = read(folder, "orders") + read(folder, "returns")
    weights = read(folder, "weight")
    offsets = read(folder, "offsets")
    carry = read(folder, "carry")
    groups = {}
    groups["满架提起"] = [
        test(
            "原高度",
            "每孔放回初始状态再试。200 支自由管，提起 36 mm 后保持 0.5 s。",
            loaded,
        ),
        test(
            "偏高 2.20 mm",
            "仅将抓取轨迹升高 2.20 mm，模拟夹得太浅。夹指本身的长度不变。",
            high,
        ),
    ]
    for name, title, offset in (
        ("extremes", "三轴偏差组合", "Z ±0.11 mm"),
        ("high_extremes", "偏高加三轴偏差", "Z 抬高 2.09 或 2.31 mm"),
    ):
        groups["满架提起"].append(
            test(
                title,
                f"每孔 8 次。X、Y 各 ±0.09 mm，{offset}，摩擦系数 0.20。仅检查八个端点组合。",
                read(folder, name),
                repeats=8,
                label=lambda r: (
                    "XYZ "
                    + r["group"][3:].replace("m", "−").replace("p", "+")
                    + " · "
                    + r["failure"]
                ),
            )
        )
    groups["0 mm 目标"] = [
        test(
            label,
            "把仿真最终闭合目标改为 0 mm，保留接触、限力及碰撞检查。满架提离后保持 0.5 秒。",
            [r for r in zero if r["group"] == k],
        )
        for label, k in (
            ("原高度", "nominal"),
            ("偏高 2.20 mm", "high"),
            ("偏高 5.20 mm", "extension"),
        )
    ]
    groups["0 mm 目标"].append(
        test(
            "持续零目标 · 完整抓放",
            "闭合后一直保持零目标至放置开爪。每起点配对一个空目标。独立滑块模型中的漂移另见试验记录。",
            read(folder, "zero_transfer"),
            passes="order",
            label=lambda r: r["destination"] + " · " + r["failure"],
        )
    )
    groups["0 mm 目标"].append(
        test(
            "提离后恢复常规目标 · 完整抓放",
            "同一批 200 单，闭合和提离仍为零目标，提起后的 0.5 秒内恢复常规设定，再搬运。仅为仿真对照。",
            read(folder, "staged_transfer"),
            passes="order",
            label=lambda r: r["destination"] + " · " + r["failure"],
        )
    )
    groups["0 mm 目标"].append(
        test(
            "零目标与三轴偏差",
            "原高，闭合目标为 0 mm。每孔测 X、Y 各 ±0.09 mm 与 Z ±0.11 mm 的 8 个组合，摩擦系数 0.20。",
            read(folder, "zero_extremes"),
            repeats=8,
            label=lambda r: (
                "XYZ "
                + r["group"][3:].replace("m", "−").replace("p", "+")
                + " · "
                + r["failure"]
            ),
        )
    )
    groups["0 mm 目标"].append(
        test(
            "浅夹、加重和三轴偏差",
            "抬高 5.20 mm，管重 14 g，目标为零，摩擦系数 0.20。每孔测 X、Y 各 ±0.09 mm 与 Z ±0.11 mm 的 8 个组合。",
            read(folder, "shallow_heavy"),
            repeats=8,
            label=lambda r: (
                "XYZ "
                + r["group"][3:].replace("m", "−").replace("p", "+")
                + " · "
                + r["failure"]
            ),
        )
    )
    groups["加重"] = [
        test(
            f"{3.5 * k:g} g",
            "全部试管按比例改变质量和惯量。摩擦系数 0.20，质心不变。未模拟液体晃动，不能推算额定载荷。",
            [r for r in weights if int(r["scale"]) == k],
        )
        for k in (1, 2, 4)
    ]
    stress_slots = sorted({r["source"] for r in offsets})
    assert len(stress_slots) == 14
    lateral = read(folder, "lateral")
    groups["横向偏心"] = [
        test(
            f"全架 · 半径 {radius} mm",
            "两架共 200 孔，每孔 8 个方向。0.1475 mm 为居中管身距隔板的名义余隙。后两档包含原 14 孔样本。",
            [r for r in lateral if float(r["radius_mm"]) == radius],
            repeats=8,
            label=lambda r: r["angle"] + "° · " + r["phase"] + " · " + r["failure"],
        )
        for radius in (0.1475, 0.18, 0.28)
    ] + [
        test(
            f"14 孔对照 · 半径 {k / 100:.2f} mm",
            "每架抽 7 孔，每孔 8 个方向。灰色孔未参与这组测试。角度按模型 XY 坐标记录。",
            [r for r in offsets if r["group"].startswith("xy" + str(k) + "_")],
            repeats=8,
            slots=stress_slots,
            label=lambda r: r["group"].split("_")[1] + "° · " + r["failure"],
        )
        for k in (18, 28)
    ]
    groups["扰动运输"] = [
        test(
            "第 " + str(i) + " 组",
            "每孔一条轨迹。第 1 组改变管位、转角和摩擦，第 2、3 组叠加定位偏差。判定到运输制动。",
            [r for r in carry if r["group"] == group],
            passes="transport",
            label=lambda r: (
                r["destination"] + " · " + r["phase"] + " · " + r["failure"]
            ),
        )
        for i, group in enumerate(("physical", "drift", "replicate"), 1)
    ]
    groups["跨架抓放"] = []
    for mode, dataset, detail in [
        ("常规", route, "模型常规抓取目标为 5.40 mm。"),
        (
            "分段",
            read(folder, "staged_matrix"),
            "零目标提离，利用原有保持时间恢复模型常规开度。含原分段对照的 200 单。BK2 → AA10 在静置时侧壁余量为负，保留为停止。",
        ),
    ]:
        for title, field, by in (
            ("提起 · 按起点", "lift", "source"),
            ("终检 · 按起点", "order", "source"),
            ("终检 · 按终点", "order", "destination"),
        ):
            groups["跨架抓放"].append(
                test(
                    mode + " · " + title,
                    detail
                    + "双向各 10,000 条。每种时序的三个视图使用同一批订单，请勿相加。",
                    dataset,
                    passes=field,
                    by=by,
                    repeats=100,
                    label=lambda r: (
                        r["source"]
                        + " → "
                        + r["destination"]
                        + " · "
                        + r["phase"]
                        + " · "
                        + r["failure"]
                    ),
                )
            )
    vision = read(folder, "vision_trials")
    vision.extend(dict(row, method="replay") for row in read(folder, "rgb_replay"))
    for row in read(folder, "midline"):
        for tag, method in (("midline", "midline"), ("original", "rims")):
            if tag == "original" and row["block"] != "confirm":
                continue
            vision.append(
                {
                    "method": method,
                    "block": row["block"],
                    "source": row["source"],
                    "mode": row["mode"],
                    "success": row[tag],
                    "failure": row[tag + "_failure"],
                }
            )
    names = {
        "nominal": "标称",
        "mixed": "混合",
        "lighting": "照明",
        "camera": "相机",
        "register": "配准",
        "tube": "管位",
        "pad": "硬面摩擦",
        "micro": "微扰",
    }
    for method, title, note in [
        ("stock", "原视觉", "原始 A3 双目参考。"),
        ("rims", "逐孔视觉", "同一策略，另用源地址选择预先标定的静态参考。"),
        ("replay", "视觉复测", "相同逐孔参考、相同扰动和模型，改用 Linux 软件渲染。"),
        ("midline", "中间轮廓", "同一逐孔参考，加入夹指之间可见的管盖轮廓。"),
    ]:
        groups[title] = []
        modes = {(r["block"], r["mode"]) for r in vision if r["method"] == method}
        assert len(modes) == (9 if method == "stock" else 10)
        for block, mode in sorted(
            modes,
            key=lambda p: (
                ("protocol", "fresh", "confirm").index(p[0]),
                p[1] != "nominal",
                p[1] != "mixed",
                p[1],
            ),
        ):
            cases = [
                r
                for r in vision
                if (r["block"], r["method"], r["mode"]) == (block, method, mode)
            ]
            label = {"fresh": "追加混合", "confirm": "新种子混合"}.get(
                block, names[mode]
            )
            groups[title].append(
                test(
                    label,
                    note + "判定到提起保持，单因素试验仅含 A 架。每组独立显示。",
                    cases,
                    slots=SLOTS if len(cases) == 200 else SLOTS[:100],
                )
            )
    groups["孔心复核"] = []
    nominal = read(folder, "registered")
    for setting, title in (("regular", "常规"), ("zero", "零目标")):
        for block, mode in (
            ("protocol", k)
            for k in (
                "nominal",
                "mixed",
                "camera",
                "lighting",
                "micro",
                "pad",
                "register",
                "tube",
            )
        ):
            groups["孔心复核"].append(
                registered_view(nominal, setting, title, block, mode, names[mode])
            )
        for block, label in (("fresh", "追加混合"), ("confirm", "新种子混合")):
            groups["孔心复核"].append(
                registered_view(nominal, setting, title, block, "mixed", label)
            )
    groups["相机位姿"] = []
    calibration = [r for r in read(folder, "mount_pairs") if r["reset"] == "both"]
    for block, mode, title in (
        ("protocol", "mixed", "混合"),
        ("protocol", "camera", "相机单因素"),
        ("fresh", "mixed", "追加混合"),
        ("confirm", "mixed", "新种子混合"),
    ):
        rows = [r for r in calibration if (r["block"], r["mode"]) == (block, mode)]
        previous = sum(int(r["previous"]) for r in rows)
        groups["相机位姿"].append(
            test(
                title,
                f"将两台相机的安装位姿复原至标定值，保留其他扰动和视觉策略。原场景提离 {previous} / {len(rows)}。仅作敏感性对照。",
                rows,
                slots=SLOTS[:100] if mode == "camera" else SLOTS,
            )
        )
    photo = read(folder, "overhead")
    for title, method, note in [
        ("上方对中", "prealign", "第一次下降前先横移。对照为原路径。"),
        ("两段对中", "two_moves", "两次下降前均先横移。对照为仅在上方先横移。"),
        (
            "取像前对中",
            "overhead",
            "第一张图前先移动到配准孔位上方，再执行两段对中。对照为原两段对中。",
        ),
    ]:
        groups[title] = []
        pick_paths = photo if method == "overhead" else read(folder, method)
        for setting, desc in (("repeat", "原扰动"), ("both", "相机复原")):
            for block, mode in (
                ("protocol", "nominal"),
                ("protocol", "mixed"),
                ("protocol", "camera"),
                ("protocol", "lighting"),
                ("protocol", "micro"),
                ("protocol", "pad"),
                ("protocol", "register"),
                ("protocol", "tube"),
                ("fresh", "mixed"),
                ("confirm", "mixed"),
            ):
                if setting == "both" and mode not in ("camera", "mixed"):
                    continue
                rows = [
                    r
                    for r in pick_paths
                    if (r["reset"], r["block"], r["mode"]) == (setting, block, mode)
                ]
                label = {"fresh": "追加混合", "confirm": "新种子混合"}.get(
                    block, names[mode]
                )
                n = sum(int(r["previous"]) for r in rows)
                groups[title].append(
                    test(
                        desc + " · " + label,
                        f"{note}对照路径提离 {n} / {len(rows)}。两相机复原组只重算外参有变化的场景。",
                        rows,
                        slots=SLOTS if len(rows) == 200 else SLOTS[:100],
                    )
                )
    fresh = read(folder, "holdout")
    groups["新批配对"] = [
        test(
            "原路径",
            "仅含新一批 200 孔，两台相机均处于标定位姿。光照、管位等保留混合扰动。",
            fresh,
            passes="previous",
            label=lambda r: r["previous_reason"],
        ),
        test(
            "两段对中",
            "首次与第二次下降均先横移。原路径与本组共用逐孔配对输入。",
            fresh,
        ),
    ]
    groups["新批配对"].append(
        test(
            "给定孔心",
            "同一批管偏心、朝向、摩擦和下降残差，按已知孔心走常规闭合。单列机械对照，不计入视觉成功。",
            read(folder, "holdout_registered"),
        )
    )
    # The first pair has already been shown under 新批配对. Only add the new leg.
    selected = [r for r in photo if r["study"] == "matched"]
    groups["新批配对"].append(
        test(
            "取像前对中",
            "同一批含 BK9 的 200 个孔。第一张图前在当前高度横移至配准孔位上方，仍保留配准误差。此批用于定位问题。",
            selected,
        )
    )
    repeated = [r for r in photo if r["study"] == "fresh"]
    groups["独立复测"] = [
        test(
            "原两段对中",
            "独立混合扰动，两相机处于标定位姿。与本页下一项共用起始状态。",
            repeated,
            passes="previous",
            label=lambda r: r["previous_reason"],
        ),
        test(
            "取像前再对中",
            "同一批扰动，在第一张图前先移动到配准孔位上方，再按两段对中路径提离。未改模型或保护。",
            repeated,
        ),
    ]
    return {"numbers": numbers, "groups": groups}


def registered_view(data, setting, title, block, mode, label):
    rows = [
        r
        for r in data
        if (r["setting"], r["block"], r["mode"]) == (setting, block, mode)
    ]
    stops = sum(r["visual"] == "0" for r in rows)
    again = sum(r["visual"] == "0" and r["success"] == "1" for r in rows)
    return test(
        title + " · " + label,
        f"按视觉场景配对，保留管位、朝向、摩擦和预设偏移，改走已知孔心轨迹。原视觉停止 {stops} 次，其中 {again} 次在本组提起。两项分别计数。",
        rows,
        slots=SLOTS if len(rows) == 200 else SLOTS[:100],
    )


def render(data, path):
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    page = Path(__file__).with_name("coverage_map.html").read_text(encoding="utf8")
    assert page.count("__RESULTS__") == 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("__RESULTS__", payload), encoding="utf8")
    print(
        path.name,
        len(data["numbers"]),
        "slots",
        sum(map(len, data["groups"].values())),
        "views",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "results")
    p.add_argument("--output", type=Path, default=ROOT / "work/coverage.html")
    args = p.parse_args()
    render(build(args.data), args.output)
