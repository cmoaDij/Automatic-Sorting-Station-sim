"""RTX camera acquisition, recording views and viewport setup."""

import cv2
import numpy as np
import omni.replicator.core as rep
from motion import WRIST, MotionError, pose
from pxr import Gf, UsdGeom
from recording import CycleVideo


class Camera:
    def __init__(self, world, path, resolution, *, depth=False):
        self.world = world
        self.path, self.resolution, self.has_depth = path, resolution, depth
        self.shape = resolution[::-1]
        self.warmup_reads = 0
        self.rebinds = 0
        self.rendered_frames = 0
        self.ready = False
        self._retired_products = []
        self.attach()

    def attach(self, *, force_new=False):
        self.product = rep.create.render_product(self.path, self.resolution, force_new=force_new)
        self.sensor = rep.AnnotatorRegistry.get_annotator("rgb")
        self.sensor.attach([self.product.path])
        self.depth = None
        if self.has_depth:
            self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth.attach([self.product.path])

    def capture(self, frames=6):
        # A cold RTX product can expose an empty host buffer until shader and
        # sensor initialization finishes. Render only, at the same physics pose.
        for attempt, renders in enumerate((frames, 16, 32, 64)):
            if attempt == 2 and not self.ready and not self.rebinds:
                # An empty startup texture can persist for the life of a reused
                # render product. Rebind optics before returning the first frame.
                # Removing a render product from USD can invalidate physics views.
                self.pause()
                self._retired_products.append((self.product, self.sensor, self.depth))
                self.world.render()
                self.rendered_frames += 1
                self.attach(force_new=True)
                self.rebinds += 1
            for _ in range(renders):
                self.world.render()
            self.rendered_frames += renders
            if attempt:
                self.warmup_reads += 1
            rgba = self.sensor.get_data()
            if (isinstance(rgba, np.ndarray) and rgba.ndim == 3 and
                    rgba.shape[:2] == self.shape and rgba.shape[2] >= 3):
                self.ready = True
                return cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        raise MotionError(f"The RTX camera returned an invalid {type(rgba).__name__} buffer of shape {getattr(rgba, 'shape', None)}.")

    def capture_rgbd(self, frames):
        for renders in (frames, 6):
            image = self.capture(renders)
            values = self.depth.get_data()
            if isinstance(values, np.ndarray) and values.shape[:2] == self.shape and values.size == image.size // 3:
                return image, values.reshape(self.shape).copy()
        raise MotionError("The D435 did not return depth aligned to the color frame.")

    def pause(self):
        self.product.hydra_texture.set_updates_enabled(False)

    def close(self):
        for product, sensor, depth in [(self.product, self.sensor, self.depth), *self._retired_products]:
            for annotator in (depth, sensor):
                if annotator is not None:
                    try:
                        annotator.detach([product.path])
                    except TypeError as error:
                        # A failed cold texture can already have an invalidated graph
                        # node. Keep the original acquisition error and destroy its product.
                        if "Invalid NodeObj" not in str(error):
                            raise
            product.destroy()
        self._retired_products.clear()


class StationCameras:
    def __init__(self, world):
        self.world = world
        self.cameras = []
        self.video = None
        self.side_stream = None
        self.side_calibration = None
        self.side_world_from_optical = None

    def camera(self, path, resolution, *, depth=False):
        return Camera(self.world, path, resolution, depth=depth)

    def open(self, args, output, report, vision, lid_params):
        stage = self.world.stage
        use_depth = args.real_sequence or "vial_rim_radius_m" in vision.rack
        self.cameras.append(self.camera(WRIST, vision.resolution,
                                        depth=use_depth and not getattr(args, "rgb_only_wrist", False)))
        overview_path = "/World/Cameras/Overview"
        dual_view = stage.GetPrimAtPath("/World/Cameras/DualArmOverview")
        if dual_view:
            overview_path = str(dual_view.GetPath())
            eye = pose(stage, overview_path)[:3, 3].tolist()
            target = list(dual_view.GetCustomDataByKey("lookAtWorldM"))
        elif args.video:
            overview_path = "/World/Cameras/CycleOverview"
            view = UsdGeom.Camera.Define(stage, overview_path)
            # Face the EW-3200 reading window across the racks from the robot's left.
            eye = (-.76, -.121, 1.57)
            target = (.24, eye[1], 1.035)
            view.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0., 0., 1.)).GetInverse())
            view.CreateFocalLengthAttr(50.)
            view.CreateHorizontalApertureAttr(36.)
            view.CreateVerticalApertureAttr(27.)
            view.CreateClippingRangeAttr(Gf.Vec2f(.025, 8.))
        if args.video:
            report["recording_camera"] = {"path": overview_path, "eye_world_m": list(eye),
                                          "target_world_m": list(target)}
            self.video = CycleVideo(output)
        self.cameras.append(self.camera(overview_path, CycleVideo.render_size if args.video else CycleVideo.overview_size))
        if args.side_d455:
            from isaac_vision_torque import save_side_view
            from side_d455 import (
                DEPTH_FAR_M,
                DEPTH_NEAR_M,
                PRIM,
                RESOLUTION,
                RGBDStream,
                author_camera,
            )

            self.side_calibration = author_camera(stage, pixel_center_intrinsics=bool(
                lid_params and lid_params.get("box_rgbd_geometry")))
            self.side_world_from_optical = np.asarray(self.side_calibration["world_from_color_optical"])
            self.side_stream = RGBDStream(rep, PRIM, RESOLUTION, depth_range=(DEPTH_NEAR_M, DEPTH_FAR_M))
            self.cameras.append(self.side_stream)
            for _ in range(16):
                self.world.render()
            side = self.side_stream.frame(self.side_world_from_optical, 0.)
            save_side_view(output, side)
            report["side_d455"] = {**self.side_calibration, "image": "side_d455.png",
                                   "valid_depth_pixels": int(np.isfinite(side.depth_m).sum())}
            if args.video:
                report["recording_camera"] = self.side_calibration
        if self.video is not None:
            self.cameras[0].capture(16)
        if args.gui:
            from isaacsim.core.utils.viewports import set_camera_view

            if self.side_stream is not None:
                from omni.kit.viewport.utility import get_active_viewport

                get_active_viewport().camera_path = self.side_calibration["prim"]
            elif dual_view:
                set_camera_view(eye=eye, target=target)
            else:
                set_camera_view(eye=[.98, -.92, 1.48], target=[.28, -.12, .91])

    def close(self):
        for camera in reversed(self.cameras):
            camera.close()
