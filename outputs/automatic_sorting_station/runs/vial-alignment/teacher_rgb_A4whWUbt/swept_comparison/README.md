# Vial insertion alignment comparison

Native Isaac station development trials.

| Policy | Seed | Label yaw (deg) | Verified placement | Error before → after alignment (mm) | Seated XY error (mm) | Run |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| zero | 101 | 0 | No | 2.847 → 2.788 | — | [Report](zero_101/report.json) |
| teacher | 101 | 0 | Yes | 2.672 → 0.529 | 0.852 | [Report](teacher_101/report.json) |
| clone | 101 | 0 | Yes | 2.571 → 0.329 | 0.376 | [Report](clone_101/report.json) |
| dagger | 101 | 0 | Yes | 2.442 → 0.223 | 0.277 | [Report](dagger_101/report.json) |
| zero | 202 | 90 | Yes | 0.830 → 0.778 | 1.055 | [Report](zero_202/report.json) |
| teacher | 202 | 90 | Yes | 0.466 → 0.233 | 0.291 | [Report](teacher_202/report.json) |
| clone | 202 | 90 | Yes | 0.352 → 0.208 | 0.831 | [Report](clone_202/report.json) |
| dagger | 202 | 90 | Yes | 0.286 → 0.372 | 0.276 | [Report](dagger_202/report.json) |
| zero | 303 | 0 | Yes | 0.278 → 0.282 | 0.650 | [Report](zero_303/report.json) |
| teacher | 303 | 0 | Yes | 0.704 → 0.686 | 0.533 | [Report](teacher_303/report.json) |
| clone | 303 | 0 | Yes | 0.158 → 0.179 | 0.431 | [Report](clone_303/report.json) |
| dagger | 303 | 0 | Yes | 0.294 → 0.226 | 0.206 | [Report](dagger_303/report.json) |
| zero | 404 | 90 | Yes | 0.205 → 0.207 | 0.945 | [Report](zero_404/report.json) |
| teacher | 404 | 90 | Yes | 0.125 → 0.362 | 0.505 | [Report](teacher_404/report.json) |
| clone | 404 | 90 | Yes | 0.149 → 0.198 | 0.093 | [Report](clone_404/report.json) |
| dagger | 404 | 90 | Yes | 0.616 → 0.605 | 0.742 | [Report](dagger_404/report.json) |

Each run uses the original guarded descent and independent physical placement checks.
All starts use the same rack and slot. Real-robot validation is pending.

## Stopped trials

- zero_101 · place_vial — Collision predicted between /World/Tubes/Rack_A_R06_C01/Body and /World/Tubes/Rack_B_R07_C02/Cap.
