# Vial insertion alignment comparison

Native Isaac station development trials.

| Policy | Seed | Label yaw (deg) | Verified placement | Error before → after alignment (mm) | Seated XY error (mm) | Run |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| zero | 101 | 0 | No | 2.391 → 2.480 | — | [Report](zero_101/report.json) |
| teacher | 101 | 0 | Yes | 2.680 → 0.177 | 0.308 | [Report](teacher_101/report.json) |
| clone | 101 | 0 | No | 2.288 → 0.316 | — | [Report](clone_101/report.json) |
| dagger | 101 | 0 | No | 2.372 → 0.462 | — | [Report](dagger_101/report.json) |
| zero | 202 | 90 | No | — | — | [Report](zero_202/report.json) |
| teacher | 202 | 90 | Yes | 0.181 → 0.052 | 0.564 | [Report](teacher_202/report.json) |
| clone | 202 | 90 | No | — | — | [Report](clone_202/report.json) |
| dagger | 202 | 90 | No | 0.473 → 0.113 | — | [Report](dagger_202/report.json) |

Each run uses the original guarded descent and independent physical placement checks.
All starts use the same rack and slot. Real-robot validation is pending.
