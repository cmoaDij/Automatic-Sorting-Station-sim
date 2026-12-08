"""Fit anisotropic Gaussians to the registered, masked, fixed-light SDGS photographs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import DefaultStrategy, rasterization
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def gpu(value):
    return torch.as_tensor(value, dtype=torch.float32, device="cuda")


def fit(data, output, iterations):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    photos = {}
    cameras = json.loads((data / "cameras.json").read_text())
    for name, record in cameras.items():
        rgb = cv2.imread(str(data / name))[:, :, ::-1].copy() / 255.0
        mask = cv2.imread(str(data / (name + ".mask.png")), 0) > 0
        photos[name] = gpu(rgb), gpu(mask), gpu(record["world_to_camera"])[None], gpu(record["K"])[None]
    fit_names = [name for name, c in cameras.items() if not c["held_out_rgb"]]
    seeds = np.load(data / "seeds.npz")
    xyz = seeds["xyz"]
    sigma = np.maximum(cKDTree(xyz).query(xyz, k=4)[0][:, 1:].mean(1), 1e-4)
    params = torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(gpu(v))
            for k, v in {
                "means": xyz,
                "quats": np.tile([1.0, 0.0, 0.0, 0.0], (len(xyz), 1)),
                "scales": np.log(sigma[:, None]).repeat(3, 1),
                "opacities": np.full(len(xyz), -2.2),
                "sh0": (seeds["rgb"] / 255.0 - 0.5) / 0.2820947918,
                "sh1": np.zeros((len(xyz), 3, 3)),
            }.items()
        }
    )
    lrs = {"means": 0.00032, "quats": 0.001, "scales": 0.005, "opacities": 0.04, "sh0": 0.007, "sh1": 0.0006}
    opts = {k: torch.optim.Adam([p], lr=lrs[k], eps=1e-15) for k, p in params.items()}
    strategy = DefaultStrategy(
        refine_start_iter=150, refine_stop_iter=int(iterations * 0.86), reset_every=2000, refine_every=75
    )
    state = strategy.initialize_state(scene_scale=1.3)
    strategy.check_sanity(params, opts)

    def draw(name):
        rgb, mask, view, intrinsics = photos[name]
        return rasterization(
            params["means"],
            params["quats"],
            params["scales"].exp(),
            params["opacities"].sigmoid(),
            torch.cat((params["sh0"][:, None], params["sh1"]), dim=1),
            view,
            intrinsics,
            rgb.shape[1],
            rgb.shape[0],
            sh_degree=1,
            packed=False,
        )

    for i in range(iterations):
        if i % len(fit_names) == 0:
            rng.shuffle(fit_names)
        name = fit_names[i % len(fit_names)]
        rgb, mask, _, _ = photos[name]
        pred, _, info = draw(name)
        strategy.step_pre_backward(params, opts, state, i, info)
        loss = ((pred[0] - rgb).abs() * mask[..., None]).sum() / (3 * mask.sum())
        loss.backward()
        opts["means"].param_groups[0]["lr"] = lrs["means"] * (0.06 ** (i / iterations))
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, opts, state, i, info, packed=False)
        if i % 500 == 0:
            print(i, len(params["means"]), float(loss.detach()), flush=True)

    # Excise foreground even when a Gaussian has grown across the mask boundary.
    boxes = json.loads((data / "registration.json").read_text())["exclusion_boxes"]
    with torch.no_grad():
        means = params["means"]
        from gsplat.utils import normalized_quat_to_rotmat

        axes = normalized_quat_to_rotmat(torch.nn.functional.normalize(params["quats"]))
        extent = 2 * torch.linalg.vector_norm(axes * params["scales"].exp()[:, None, :], dim=-1)
        keep = torch.ones(len(means), dtype=torch.bool, device="cuda")
        for lo, hi in boxes:
            keep &= ~((means + extent >= gpu(lo)) & (means - extent <= gpu(hi))).all(dim=1)
        keep &= params["opacities"].sigmoid() > 0.005
        before = len(means)
        for k in list(params):
            params[k] = torch.nn.Parameter(params[k][keep])

        reviews, metrics = [], {}
        for name, record in cameras.items():
            if not record["held_out_rgb"]:
                continue
            pred, alpha, _ = draw(name)
            photo, mask, _, _ = photos[name]
            mse = (((pred[0] - photo).square().mean(-1) * mask).sum() / mask.sum()).item()
            metrics[name] = {
                "background_psnr_db": -10 * np.log10(mse),
                "background_pixels": int(mask.sum()),
                "mean_background_alpha": float((alpha[0, :, :, 0] * mask).sum() / mask.sum()),
            }
            row = torch.cat((photo, pred[0]), dim=1).clamp(0, 1).cpu().numpy()
            reviews.append((row[:, :, ::-1] * 255).astype(np.uint8))
        cv2.imwrite(str(output / "held_out.jpg"), np.vstack(reviews))

        def array(key):
            return params[key].detach().cpu().numpy()

        fields = {"x": array("means")[:, 0], "y": array("means")[:, 1], "z": array("means")[:, 2]}
        for prefix, values in [
            ("f_dc", array("sh0")),
            ("f_rest", array("sh1").transpose(0, 2, 1).reshape(-1, 9)),
            ("scale", array("scales")),
            ("rot", torch.nn.functional.normalize(params["quats"]).cpu().numpy()),
        ]:
            fields.update({f"{prefix}_{j}": v for j, v in enumerate(values.T)})
        fields["opacity"] = array("opacities")
        vertices = np.empty(len(params["means"]), dtype=[(k, "f4") for k in fields])
        for key, values in fields.items():
            vertices[key] = values
        PlyData([PlyElement.describe(vertices, "vertex")]).write(output / "background.ply")
        (output / "fit.json").write_text(
            json.dumps(
                dict(
                    device=torch.cuda.get_device_name(),
                    iterations=iterations,
                    views=len(fit_names),
                    held_out_rgb=metrics,
                    gaussians_before_crop=before,
                    gaussians=len(vertices),
                    lighting="single fixed real side lamp",
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--iterations", type=int, default=5000)
    args = p.parse_args()
    fit(args.data, args.output, args.iterations)
