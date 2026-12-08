# V2 wrist views for the 10 × 10 red and yellow racks

Each link opens an unmarked 640 × 480 RGB PNG rendered by the mounted D435 in Isaac Sim 5.1 RTX. Slot names follow the workstation convention and skip the letter I. The contact sheets mark the projected center of the requested cap or opening. The gripper, a vial or a divider can occlude that center in the original frame.

| Rack | Near-view contact sheet | Fixed observation contact sheet |
| --- | --- | --- |
| Red, pickup | [100 approach frames](pick_wrist_contact_sheet.jpg) | [100 observation 2 frames](pick_observation_contact_sheet.jpg) |
| Yellow, placement | [100 approach frames](place_wrist_contact_sheet.jpg) | [100 observation 1 frames](place_observation_contact_sheet.jpg) |

The December 6 placement wrist images use a softer local light over the yellow rack and less simulated light from its white dividers. All 100 target centers have a clear line of sight into the cell in the simulated D435 depth image. For 53 cells the arm turned to a different feasible wrist orientation at the same 14.26 mm approach clearance. The CSV records the lighting profile and the camera-axis depth beyond the target opening in each new frame. The ring in the full-frame sheet marks the center used for that check. [100 opening details](place_wrist_openings.jpg) · [Same-pose lighting comparison at F5 and D8](place_wrist_lighting_comparison.jpg) · [Load the stock V2 scene with these lights](place_wrist_lighting.usda)

Each address is a separate staged photograph using the V2 open layout and the episode-2 wrist optics. The red target is occupied and the yellow target is vacant in its respective case. If a red cell was originally empty, the yellow B8 vial is temporarily placed in it. For placement, the red D4 vial is staged in the gripper and any occupant of the target yellow cell is temporarily parked outside the view. Surrounding cells otherwise follow the December inventory.

The fixed views use the six joint angles in the station program (observation 2 for pickup, observation 1 for placement). The camera consequently has the same framing across a rack. At the near pose the empty jaw is 30 mm wide with the fingertip 20 mm above the red cap. On placement the jaw uses the recorded 7.21 mm reading and the modeled vial bottom is 14.26 mm above the yellow grid. The nominal orientation comes from episode 2. At the corners a reachable, collision-checked approach can require a different heading or inclination. PhysX positions the arm for each still. The vial is staged kinematically for this image set. The CSV jaw gap is the command or recorded opening, in millimetres.

[Camera poses, joint angles, target pixels and staging per frame](frames.csv)

| Slot | Red wrist | Red observation 2 | Yellow wrist | Yellow observation 1 |
| --- | --- | --- | --- | --- |
| A1 | [Approach](pick/wrist/A1.png) | [Observation](pick/observation/A1.png) | [Approach](place/wrist/A1.png) | [Observation](place/observation/A1.png) |
| A2 | [Approach](pick/wrist/A2.png) | [Observation](pick/observation/A2.png) | [Approach](place/wrist/A2.png) | [Observation](place/observation/A2.png) |
| A3 | [Approach](pick/wrist/A3.png) | [Observation](pick/observation/A3.png) | [Approach](place/wrist/A3.png) | [Observation](place/observation/A3.png) |
| A4 | [Approach](pick/wrist/A4.png) | [Observation](pick/observation/A4.png) | [Approach](place/wrist/A4.png) | [Observation](place/observation/A4.png) |
| A5 | [Approach](pick/wrist/A5.png) | [Observation](pick/observation/A5.png) | [Approach](place/wrist/A5.png) | [Observation](place/observation/A5.png) |
| A6 | [Approach](pick/wrist/A6.png) | [Observation](pick/observation/A6.png) | [Approach](place/wrist/A6.png) | [Observation](place/observation/A6.png) |
| A7 | [Approach](pick/wrist/A7.png) | [Observation](pick/observation/A7.png) | [Approach](place/wrist/A7.png) | [Observation](place/observation/A7.png) |
| A8 | [Approach](pick/wrist/A8.png) | [Observation](pick/observation/A8.png) | [Approach](place/wrist/A8.png) | [Observation](place/observation/A8.png) |
| A9 | [Approach](pick/wrist/A9.png) | [Observation](pick/observation/A9.png) | [Approach](place/wrist/A9.png) | [Observation](place/observation/A9.png) |
| A10 | [Approach](pick/wrist/A10.png) | [Observation](pick/observation/A10.png) | [Approach](place/wrist/A10.png) | [Observation](place/observation/A10.png) |
| B1 | [Approach](pick/wrist/B1.png) | [Observation](pick/observation/B1.png) | [Approach](place/wrist/B1.png) | [Observation](place/observation/B1.png) |
| B2 | [Approach](pick/wrist/B2.png) | [Observation](pick/observation/B2.png) | [Approach](place/wrist/B2.png) | [Observation](place/observation/B2.png) |
| B3 | [Approach](pick/wrist/B3.png) | [Observation](pick/observation/B3.png) | [Approach](place/wrist/B3.png) | [Observation](place/observation/B3.png) |
| B4 | [Approach](pick/wrist/B4.png) | [Observation](pick/observation/B4.png) | [Approach](place/wrist/B4.png) | [Observation](place/observation/B4.png) |
| B5 | [Approach](pick/wrist/B5.png) | [Observation](pick/observation/B5.png) | [Approach](place/wrist/B5.png) | [Observation](place/observation/B5.png) |
| B6 | [Approach](pick/wrist/B6.png) | [Observation](pick/observation/B6.png) | [Approach](place/wrist/B6.png) | [Observation](place/observation/B6.png) |
| B7 | [Approach](pick/wrist/B7.png) | [Observation](pick/observation/B7.png) | [Approach](place/wrist/B7.png) | [Observation](place/observation/B7.png) |
| B8 | [Approach](pick/wrist/B8.png) | [Observation](pick/observation/B8.png) | [Approach](place/wrist/B8.png) | [Observation](place/observation/B8.png) |
| B9 | [Approach](pick/wrist/B9.png) | [Observation](pick/observation/B9.png) | [Approach](place/wrist/B9.png) | [Observation](place/observation/B9.png) |
| B10 | [Approach](pick/wrist/B10.png) | [Observation](pick/observation/B10.png) | [Approach](place/wrist/B10.png) | [Observation](place/observation/B10.png) |
| C1 | [Approach](pick/wrist/C1.png) | [Observation](pick/observation/C1.png) | [Approach](place/wrist/C1.png) | [Observation](place/observation/C1.png) |
| C2 | [Approach](pick/wrist/C2.png) | [Observation](pick/observation/C2.png) | [Approach](place/wrist/C2.png) | [Observation](place/observation/C2.png) |
| C3 | [Approach](pick/wrist/C3.png) | [Observation](pick/observation/C3.png) | [Approach](place/wrist/C3.png) | [Observation](place/observation/C3.png) |
| C4 | [Approach](pick/wrist/C4.png) | [Observation](pick/observation/C4.png) | [Approach](place/wrist/C4.png) | [Observation](place/observation/C4.png) |
| C5 | [Approach](pick/wrist/C5.png) | [Observation](pick/observation/C5.png) | [Approach](place/wrist/C5.png) | [Observation](place/observation/C5.png) |
| C6 | [Approach](pick/wrist/C6.png) | [Observation](pick/observation/C6.png) | [Approach](place/wrist/C6.png) | [Observation](place/observation/C6.png) |
| C7 | [Approach](pick/wrist/C7.png) | [Observation](pick/observation/C7.png) | [Approach](place/wrist/C7.png) | [Observation](place/observation/C7.png) |
| C8 | [Approach](pick/wrist/C8.png) | [Observation](pick/observation/C8.png) | [Approach](place/wrist/C8.png) | [Observation](place/observation/C8.png) |
| C9 | [Approach](pick/wrist/C9.png) | [Observation](pick/observation/C9.png) | [Approach](place/wrist/C9.png) | [Observation](place/observation/C9.png) |
| C10 | [Approach](pick/wrist/C10.png) | [Observation](pick/observation/C10.png) | [Approach](place/wrist/C10.png) | [Observation](place/observation/C10.png) |
| D1 | [Approach](pick/wrist/D1.png) | [Observation](pick/observation/D1.png) | [Approach](place/wrist/D1.png) | [Observation](place/observation/D1.png) |
| D2 | [Approach](pick/wrist/D2.png) | [Observation](pick/observation/D2.png) | [Approach](place/wrist/D2.png) | [Observation](place/observation/D2.png) |
| D3 | [Approach](pick/wrist/D3.png) | [Observation](pick/observation/D3.png) | [Approach](place/wrist/D3.png) | [Observation](place/observation/D3.png) |
| D4 | [Approach](pick/wrist/D4.png) | [Observation](pick/observation/D4.png) | [Approach](place/wrist/D4.png) | [Observation](place/observation/D4.png) |
| D5 | [Approach](pick/wrist/D5.png) | [Observation](pick/observation/D5.png) | [Approach](place/wrist/D5.png) | [Observation](place/observation/D5.png) |
| D6 | [Approach](pick/wrist/D6.png) | [Observation](pick/observation/D6.png) | [Approach](place/wrist/D6.png) | [Observation](place/observation/D6.png) |
| D7 | [Approach](pick/wrist/D7.png) | [Observation](pick/observation/D7.png) | [Approach](place/wrist/D7.png) | [Observation](place/observation/D7.png) |
| D8 | [Approach](pick/wrist/D8.png) | [Observation](pick/observation/D8.png) | [Approach](place/wrist/D8.png) | [Observation](place/observation/D8.png) |
| D9 | [Approach](pick/wrist/D9.png) | [Observation](pick/observation/D9.png) | [Approach](place/wrist/D9.png) | [Observation](place/observation/D9.png) |
| D10 | [Approach](pick/wrist/D10.png) | [Observation](pick/observation/D10.png) | [Approach](place/wrist/D10.png) | [Observation](place/observation/D10.png) |
| E1 | [Approach](pick/wrist/E1.png) | [Observation](pick/observation/E1.png) | [Approach](place/wrist/E1.png) | [Observation](place/observation/E1.png) |
| E2 | [Approach](pick/wrist/E2.png) | [Observation](pick/observation/E2.png) | [Approach](place/wrist/E2.png) | [Observation](place/observation/E2.png) |
| E3 | [Approach](pick/wrist/E3.png) | [Observation](pick/observation/E3.png) | [Approach](place/wrist/E3.png) | [Observation](place/observation/E3.png) |
| E4 | [Approach](pick/wrist/E4.png) | [Observation](pick/observation/E4.png) | [Approach](place/wrist/E4.png) | [Observation](place/observation/E4.png) |
| E5 | [Approach](pick/wrist/E5.png) | [Observation](pick/observation/E5.png) | [Approach](place/wrist/E5.png) | [Observation](place/observation/E5.png) |
| E6 | [Approach](pick/wrist/E6.png) | [Observation](pick/observation/E6.png) | [Approach](place/wrist/E6.png) | [Observation](place/observation/E6.png) |
| E7 | [Approach](pick/wrist/E7.png) | [Observation](pick/observation/E7.png) | [Approach](place/wrist/E7.png) | [Observation](place/observation/E7.png) |
| E8 | [Approach](pick/wrist/E8.png) | [Observation](pick/observation/E8.png) | [Approach](place/wrist/E8.png) | [Observation](place/observation/E8.png) |
| E9 | [Approach](pick/wrist/E9.png) | [Observation](pick/observation/E9.png) | [Approach](place/wrist/E9.png) | [Observation](place/observation/E9.png) |
| E10 | [Approach](pick/wrist/E10.png) | [Observation](pick/observation/E10.png) | [Approach](place/wrist/E10.png) | [Observation](place/observation/E10.png) |
| F1 | [Approach](pick/wrist/F1.png) | [Observation](pick/observation/F1.png) | [Approach](place/wrist/F1.png) | [Observation](place/observation/F1.png) |
| F2 | [Approach](pick/wrist/F2.png) | [Observation](pick/observation/F2.png) | [Approach](place/wrist/F2.png) | [Observation](place/observation/F2.png) |
| F3 | [Approach](pick/wrist/F3.png) | [Observation](pick/observation/F3.png) | [Approach](place/wrist/F3.png) | [Observation](place/observation/F3.png) |
| F4 | [Approach](pick/wrist/F4.png) | [Observation](pick/observation/F4.png) | [Approach](place/wrist/F4.png) | [Observation](place/observation/F4.png) |
| F5 | [Approach](pick/wrist/F5.png) | [Observation](pick/observation/F5.png) | [Approach](place/wrist/F5.png) | [Observation](place/observation/F5.png) |
| F6 | [Approach](pick/wrist/F6.png) | [Observation](pick/observation/F6.png) | [Approach](place/wrist/F6.png) | [Observation](place/observation/F6.png) |
| F7 | [Approach](pick/wrist/F7.png) | [Observation](pick/observation/F7.png) | [Approach](place/wrist/F7.png) | [Observation](place/observation/F7.png) |
| F8 | [Approach](pick/wrist/F8.png) | [Observation](pick/observation/F8.png) | [Approach](place/wrist/F8.png) | [Observation](place/observation/F8.png) |
| F9 | [Approach](pick/wrist/F9.png) | [Observation](pick/observation/F9.png) | [Approach](place/wrist/F9.png) | [Observation](place/observation/F9.png) |
| F10 | [Approach](pick/wrist/F10.png) | [Observation](pick/observation/F10.png) | [Approach](place/wrist/F10.png) | [Observation](place/observation/F10.png) |
| G1 | [Approach](pick/wrist/G1.png) | [Observation](pick/observation/G1.png) | [Approach](place/wrist/G1.png) | [Observation](place/observation/G1.png) |
| G2 | [Approach](pick/wrist/G2.png) | [Observation](pick/observation/G2.png) | [Approach](place/wrist/G2.png) | [Observation](place/observation/G2.png) |
| G3 | [Approach](pick/wrist/G3.png) | [Observation](pick/observation/G3.png) | [Approach](place/wrist/G3.png) | [Observation](place/observation/G3.png) |
| G4 | [Approach](pick/wrist/G4.png) | [Observation](pick/observation/G4.png) | [Approach](place/wrist/G4.png) | [Observation](place/observation/G4.png) |
| G5 | [Approach](pick/wrist/G5.png) | [Observation](pick/observation/G5.png) | [Approach](place/wrist/G5.png) | [Observation](place/observation/G5.png) |
| G6 | [Approach](pick/wrist/G6.png) | [Observation](pick/observation/G6.png) | [Approach](place/wrist/G6.png) | [Observation](place/observation/G6.png) |
| G7 | [Approach](pick/wrist/G7.png) | [Observation](pick/observation/G7.png) | [Approach](place/wrist/G7.png) | [Observation](place/observation/G7.png) |
| G8 | [Approach](pick/wrist/G8.png) | [Observation](pick/observation/G8.png) | [Approach](place/wrist/G8.png) | [Observation](place/observation/G8.png) |
| G9 | [Approach](pick/wrist/G9.png) | [Observation](pick/observation/G9.png) | [Approach](place/wrist/G9.png) | [Observation](place/observation/G9.png) |
| G10 | [Approach](pick/wrist/G10.png) | [Observation](pick/observation/G10.png) | [Approach](place/wrist/G10.png) | [Observation](place/observation/G10.png) |
| H1 | [Approach](pick/wrist/H1.png) | [Observation](pick/observation/H1.png) | [Approach](place/wrist/H1.png) | [Observation](place/observation/H1.png) |
| H2 | [Approach](pick/wrist/H2.png) | [Observation](pick/observation/H2.png) | [Approach](place/wrist/H2.png) | [Observation](place/observation/H2.png) |
| H3 | [Approach](pick/wrist/H3.png) | [Observation](pick/observation/H3.png) | [Approach](place/wrist/H3.png) | [Observation](place/observation/H3.png) |
| H4 | [Approach](pick/wrist/H4.png) | [Observation](pick/observation/H4.png) | [Approach](place/wrist/H4.png) | [Observation](place/observation/H4.png) |
| H5 | [Approach](pick/wrist/H5.png) | [Observation](pick/observation/H5.png) | [Approach](place/wrist/H5.png) | [Observation](place/observation/H5.png) |
| H6 | [Approach](pick/wrist/H6.png) | [Observation](pick/observation/H6.png) | [Approach](place/wrist/H6.png) | [Observation](place/observation/H6.png) |
| H7 | [Approach](pick/wrist/H7.png) | [Observation](pick/observation/H7.png) | [Approach](place/wrist/H7.png) | [Observation](place/observation/H7.png) |
| H8 | [Approach](pick/wrist/H8.png) | [Observation](pick/observation/H8.png) | [Approach](place/wrist/H8.png) | [Observation](place/observation/H8.png) |
| H9 | [Approach](pick/wrist/H9.png) | [Observation](pick/observation/H9.png) | [Approach](place/wrist/H9.png) | [Observation](place/observation/H9.png) |
| H10 | [Approach](pick/wrist/H10.png) | [Observation](pick/observation/H10.png) | [Approach](place/wrist/H10.png) | [Observation](place/observation/H10.png) |
| J1 | [Approach](pick/wrist/J1.png) | [Observation](pick/observation/J1.png) | [Approach](place/wrist/J1.png) | [Observation](place/observation/J1.png) |
| J2 | [Approach](pick/wrist/J2.png) | [Observation](pick/observation/J2.png) | [Approach](place/wrist/J2.png) | [Observation](place/observation/J2.png) |
| J3 | [Approach](pick/wrist/J3.png) | [Observation](pick/observation/J3.png) | [Approach](place/wrist/J3.png) | [Observation](place/observation/J3.png) |
| J4 | [Approach](pick/wrist/J4.png) | [Observation](pick/observation/J4.png) | [Approach](place/wrist/J4.png) | [Observation](place/observation/J4.png) |
| J5 | [Approach](pick/wrist/J5.png) | [Observation](pick/observation/J5.png) | [Approach](place/wrist/J5.png) | [Observation](place/observation/J5.png) |
| J6 | [Approach](pick/wrist/J6.png) | [Observation](pick/observation/J6.png) | [Approach](place/wrist/J6.png) | [Observation](place/observation/J6.png) |
| J7 | [Approach](pick/wrist/J7.png) | [Observation](pick/observation/J7.png) | [Approach](place/wrist/J7.png) | [Observation](place/observation/J7.png) |
| J8 | [Approach](pick/wrist/J8.png) | [Observation](pick/observation/J8.png) | [Approach](place/wrist/J8.png) | [Observation](place/observation/J8.png) |
| J9 | [Approach](pick/wrist/J9.png) | [Observation](pick/observation/J9.png) | [Approach](place/wrist/J9.png) | [Observation](place/observation/J9.png) |
| J10 | [Approach](pick/wrist/J10.png) | [Observation](pick/observation/J10.png) | [Approach](place/wrist/J10.png) | [Observation](place/observation/J10.png) |
| K1 | [Approach](pick/wrist/K1.png) | [Observation](pick/observation/K1.png) | [Approach](place/wrist/K1.png) | [Observation](place/observation/K1.png) |
| K2 | [Approach](pick/wrist/K2.png) | [Observation](pick/observation/K2.png) | [Approach](place/wrist/K2.png) | [Observation](place/observation/K2.png) |
| K3 | [Approach](pick/wrist/K3.png) | [Observation](pick/observation/K3.png) | [Approach](place/wrist/K3.png) | [Observation](place/observation/K3.png) |
| K4 | [Approach](pick/wrist/K4.png) | [Observation](pick/observation/K4.png) | [Approach](place/wrist/K4.png) | [Observation](place/observation/K4.png) |
| K5 | [Approach](pick/wrist/K5.png) | [Observation](pick/observation/K5.png) | [Approach](place/wrist/K5.png) | [Observation](place/observation/K5.png) |
| K6 | [Approach](pick/wrist/K6.png) | [Observation](pick/observation/K6.png) | [Approach](place/wrist/K6.png) | [Observation](place/observation/K6.png) |
| K7 | [Approach](pick/wrist/K7.png) | [Observation](pick/observation/K7.png) | [Approach](place/wrist/K7.png) | [Observation](place/observation/K7.png) |
| K8 | [Approach](pick/wrist/K8.png) | [Observation](pick/observation/K8.png) | [Approach](place/wrist/K8.png) | [Observation](place/observation/K8.png) |
| K9 | [Approach](pick/wrist/K9.png) | [Observation](pick/observation/K9.png) | [Approach](place/wrist/K9.png) | [Observation](place/observation/K9.png) |
| K10 | [Approach](pick/wrist/K10.png) | [Observation](pick/observation/K10.png) | [Approach](place/wrist/K10.png) | [Observation](place/observation/K10.png) |
