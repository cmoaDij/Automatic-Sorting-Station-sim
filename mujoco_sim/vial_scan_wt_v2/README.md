# Wrist and top camera scanner alignment

Use [the results and videos](../../outputs/m2_scan_wrist_top_v2/RESULTS.md) for the final open V4 simulation. The [runbook](../../outputs/m2_scan_wrist_top_v2/RUNBOOK.md) covers training, fresh replays and audits. Keep the transfer and scanner camera pairs separate.

- `top_route.py` executes the lift, preturn, tilted inspection, alignment and presentation. `orient_evaluate.py` sequences pick, inspect, match and placement with the stock station checks.
- `train_bearing.py` learns circular headings from an optical receipt table. `bearing.py` defines the RGB features. `registered.py` aligns the overhead crop. `simulation.py` confines device optics to a code-only port.
- `train_top_place.py` and `train_rack.py` fit post-scan seating actions from actual loaded prefixes. The transfer actors retain wrist and side D415 RGB.
- `top_coverage.py`, `verify_top.py`, `audit_optics.py`, `audit_registration.py` and `alignment_audit.py` execute or check the final results. The [recorded inputs](../../outputs/m2_scan_wrist_top_v2/orders.html) are available by order.
- `export_rgb.py` packages the two-image plan for `predict.py`. Its [standalone archive](../../outputs/m2_scan_wrist_top_v2/wrist_top_rgb.zip) needs only Python, PyTorch, Pillow and NumPy for offline inference.

The early in-place search, its training, tilt probes and controls remain for reproducibility. The release uses the registered bearing policy and the rack-specific placement actor. No module in this directory sends robot or inventory commands.
