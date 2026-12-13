# Fixed overhead RGB camera

Open the [registered station USD](../inner_grip/shaft_11p8/station_top_camera.usda) in Isaac Sim and select **TopCamera** in the viewport camera menu. For a scripted RGB capture, create a 640 × 480 Replicator render product for `/World/Cameras/TopCamera` and attach the `rgb` annotator. The camera is available in the default M1 and M2 development scene.

The view matches the 640 × 480 overhead reference with the yellow and red racks at the top and the white staging table on the left. The USD uses the fitted perspective view and a visual mast, boom and housing based on the installation photos. It inherits the registered 11.8 mm station and its contact profile. [Top RGB reference](../../../真机场景/20261210顶部相机/微信图片_20261209164554_728_127.png) · [Installation photographs](../../../真机场景/20261210顶部相机)

The fit uses the 25 mm pitch of the optical plate. The photographed plate has a centered 23 × 35 hole grid. The two oblique installation photos constrain the lens height to approximately 727 mm above the plate. The pinhole fit fixes the principal point at the center of the 640 × 480 image and fits a focal length of 387.4 px. Reprojection RMS is 0.42 px on the 240 fitting holes and 0.42 px on 80 held-out holes. The height, lens intrinsics and housing dimensions are estimates from the photographs. [Calibration](calibration.json) · [Plate correspondences](plate_holes.csv)

Isaac Sim 5.1 rendered both views on an RTX 5880 Ada. The RGB preview shows the simulation's two arms and open rack lids. In an unobstructed region, 132 rendered plate holes matched their projected positions with an RMS difference of 0.56 px. [Top camera RGB](top_view.png) · [Mount inspection](mount_view.png)

The default M2 scene passed the A/F5 pickup short check on PhysX GPU PGS at 480 Hz. The vial rose 35.98 mm and stayed in opposed pad contact through a 0.5 s hold. The USD comparison covered all 21,152 base prims, and all 15 grip and insertion unit tests passed. [Verification](verification.json)
