# Additional D415 RGB view for the V4 station

The side stand is independent of the existing overhead camera. The D455 is not moved, replaced or reconfigured. The registered V4 MuJoCo model has an Overhead view but no calibrated overhead D455 body. The original 18 camera records remain unchanged. SideD415 is the only added camera. The V4 assets and previous deliveries are preserved.

## CAD rebuild

Use a private Python 3.12 environment and run these commands from the source directory. The design was checked with CadQuery 2.6.1, trimesh 5.2.5, ReportLab 5.1.3, Pillow 13.0.0 and VTK 9.3.1. PyMuPDF is used to export the installation preview. On Windows, the Microsoft Visual C++ runtime must be available for NLopt and PyMuPDF. Use new output folders.

```bash
python -m pip install cadquery==2.6.1 trimesh==5.2.5 reportlab==5.1.3 pillow pymupdf
python cad.py build/CAD
python gauge.py build/CAD/Fit_check_A4.pdf
python install.py build
python preview.py build/Assembly.png
```

The prototype uses a 30 degree pitch and a 300 mm solid bar. The STEP assembly uses millimeters and a local origin at the center of the base underside. X and Y remain parallel to the registered table axes. Add (481.5, -409.5, 773) mm to position it in the world. The head STEP and STL are in manufacturing coordinates with local +X facing forward. The camera and USB in the assembly are reference solids. They are excluded from the manufacturing parts.

## MuJoCo reproduction

The simulation runtime is a derivative of the original V4 archive. Extract Simulation/D415_runtime.tar.gz into a new Linux directory. Use Python 3.11 and the supplied requirements.lock. From the extracted mujoco_sim directory, use the root simulator environment script directly. The normal V4 source-checkout profile would instead select the unmodified V4 geometry.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
source ./env.sh
timeout -k 2s 56s python -m vial_stock_center_v4 --tips stock --source A/F5 --destination B/F6 --record --out ../demo
```

The installed camera name is SideD415. The programmatic comparison tools use environmental paths V4 (original V4 outputs), OUT (this study, containing checks and runtime) and PKG (this source folder). Run compare.py and scene.py with --tips stock from the V4 simulator. The comparison reads forward, rear and the four supplied checks. To rebuild the side-camera runtime, extract the original V4 runtime into a separate OUT/runtime tree before running scene.py --tips stock --build right_front. This writes station.xml only inside that derivative. Playback uses the installed runtime and the six recorded transfers, plus the V4 sweep groups and mounted run. Use a new output tree when rebuilding CSV and video files. The mount in MuJoCo is a set of static clearance envelopes. Use the CAD parts for fabrication.
