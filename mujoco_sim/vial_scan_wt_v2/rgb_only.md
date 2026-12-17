# Wrist and overhead RGB scanner alignment

This is the standalone orientation policy for the simulated V4 inspection station. It has no motion or scanner driver. It reads two image files and predicts relative headings. The vial must already be held at the registered inspection pose, after the half-turn and 30 degree tilt. An arbitrary scene or different camera calibration can still produce a number without a valid interpretation.

## Quick check

Tested with Python 3.11, PyTorch 2.7.1, Pillow 11 and NumPy 2.2.6 on CPU. Run from this directory.

~~~bash
python predict.py example/wrist.png example/top.png
~~~

The included A/G3 case should begin at −95 degrees. Both image files must be native 640 by 480 color images, with the original RGB channel order, no resize, flipping or overlays. Wrist comes first. The supplied example has the printed side facing away from the wrist.

## API

~~~python
import torch

actor = torch.jit.load("scan_rgb.pt", map_location="cpu").eval()
with torch.inference_mode():
    offsets = actor(wrist, overhead)
~~~

The two inputs are uint8 tensors of shape [480, 640, 3] without a batch dimension. Output is a nine-element int64 tensor of relative joint 6 offsets in degrees. The first value is the learned bearing, the others alternate around it in multiples of 12° with wraparound. Use them as separate offsets from the same simulated clearance pose. Do not sum them. They belong to this simulation frame. The model uses wrist and overhead pixels only. It neither sees nor decodes scanner images.

The CLI prints a plan and exits. The full simulator uses the first offset after restoring an upright vial, lowers the vial with its heading held, and checks the code received from a separate device. A wrong code terminates the transaction. An empty response allows the next planned pose. Do not infer a successful scan from a predicted heading.

The model searches for a local tube outline in a four-pixel radius. It rejects malformed tensors and spatially blank central patches. It does not certify a tube is present or the calibration is valid. Real camera pose, lighting, dimensions, timing and label appearance remain unverified.

The packaged wrapper was compared with all 140 logged scan plans including the unused alternative offsets. See `verified.json`.
