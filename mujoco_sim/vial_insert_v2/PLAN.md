# M2 insertion sensitivity v2

Use the 12.5 mm slim tool, refined two-center motion, 199 free vials, 720 Hz
MuJoCo dynamics and 120 Hz arm commands on leaf. No model edits, training,
sealed evaluation or hardware access. Each open development trial starts
from reset and runs the original strict stages through place or the first
stop. Use stock simulator state for the teacher only. Report placement
divider contacts separately from source contacts. "Touch" means a strict
pass with nonnegative divider separation, with duration and force reported
independently. No safe hardware force or duration is assumed.

First inspect a nominal center control against the previous run and run
small signed and mixed probes before expanding. Sites are B/F6 (center),
B/E1 (edge), B/A1 (limiting corner), and A/K9 (historical divider touch).
Use axis translations, diagonals, height, persistent commanded tilt, off-axis
pickup, moved racks, camera-to-arm registration residuals and mixed inputs.
Bracket boundaries with additional signed points. Preserve states and
review clips of all failures. Any correction is an independent matched
test. Results describe these sampled conditions only.
