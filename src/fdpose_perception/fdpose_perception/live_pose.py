"""Desktop CLI: track a configured part with Orbbec Gemini RGB-D via FoundationPose."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("FDPOSE_ROOT", CODE_ROOT)).resolve()
sys.path.insert(0, str(CODE_ROOT / "src/fdpose_perception"))
from fdpose_perception.camera import RGBDTimeout
from fdpose_perception.adapters.detector import Sam2Segmenter, TargetDetector
from fdpose_perception.adapters.foundationpose import draw_pose, make_validate
from fdpose_perception.adapters.ros2 import PosePublisher
from fdpose_perception.tracking import PosePipeline, TrackingSession, UNIT_TO_M, load_cad_from_target
from fdpose_perception.parts import load_part, sha256_file
from fdpose_perception.pipe_catalog import load_catalog, load_mesh_file, load_pipe_mesh
from fdpose_perception.preview import make_preview
from fdpose_perception.recording import Recorder, write_json


def add_common_args(parser, root):
    parser.add_argument("--foundationpose", type=Path, default=root / "third_party/FoundationPose")
    parser.add_argument("--part", default="dn110_u031",
                        help="Part profile under config/parts/ (default dn110_u031; see config/parts/)")
    parser.add_argument("--mesh", type=Path, help="Override the profile mesh")
    parser.add_argument("--mesh-units", choices=tuple(UNIT_TO_M), help="Override the profile mesh units")
    parser.add_argument("--geometry", type=Path, help="Override the profile CAD-to-target transform JSON")
    parser.add_argument("--weights", type=Path, help="Override the profile YOLO weights, only used with --detector yolo")
    parser.add_argument("--detector", choices=("roi-sam2", "yolo"), help="Override the profile detector")
    parser.add_argument("--target-roi", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Normalized pipe box (0..1); without this, --show opens a box selector")
    parser.add_argument("--orientation-mode", choices=("raw", "axis-stable"), default="raw",
                        help="axis-stable adds a stable axial reference for axis-only tasks; roll is unobserved")
    parser.add_argument("--class-id", type=int, help="Override the profile class ID in YOLO weights")
    parser.add_argument("--sam2-checkpoint", type=Path, default=root / "weights/sam2.1_hiera_small.pt")
    parser.add_argument("--camera-namespace", default="/gemini", help="ROS 2 namespace for Orbbec")
    parser.add_argument("--serial", required=True, help="Expected camera serial number")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=60,
                        help="Tracking frames after initialization, 0 for continuous")
    parser.add_argument("--init-width", type=int, default=640,
                        help="Downscale RGB, depth and mask for registration to this width")
    parser.add_argument("--est-refine-iter", type=int, default=3,
                        help="Registration refinement iterations")


def resolve_part(parser, args):
    """Fill unset arguments from the selected part profile; explicit CLI values win."""
    try:
        profile = load_part(ROOT, args.part)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for key in ("mesh", "geometry", "weights"):
        if getattr(args, key) is None and profile.get(key):
            setattr(args, key, Path(profile[key]))
    if args.mesh_units is None:
        args.mesh_units = profile["mesh_units"]
    if args.detector is None:
        args.detector = profile.get("detector", "yolo")
    if args.class_id is None:
        args.class_id = profile.get("class_id", 0)
    args.class_name = profile.get("class_name")
    args.part_profile = profile
    if args.detector == "yolo" and args.weights is None:
        parser.error(f"Part profile {args.part!r} has no weights; pass --weights or edit "
                     f"config/parts/{args.part}.json")


def validate_inputs(parser, args):
    """File-existence checks; numeric checks stay in the CLI."""
    if not (args.foundationpose / "estimater.py").is_file():
        parser.error(f"Project FoundationPose source not found: {args.foundationpose}")
    if args.detector == "roi-sam2":
        if args.target_roi is None and not getattr(args, "show", False):
            parser.error("Headless pipe mode needs --target-roi X0 Y0 X1 Y1 (normalized 0..1)")
        if args.target_roi is not None:
            x0, y0, x1, y1 = args.target_roi
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                parser.error("--target-roi must satisfy 0 <= X0 < X1 <= 1 and 0 <= Y0 < Y1 <= 1")
    if args.detector == "yolo" and args.weights.suffix.lower() != ".engine":
        parser.error(f"Pipe detector needs a TensorRT .engine: {args.weights}")
    if args.pipe_targets:
        paths = []
    else:
        paths = [args.mesh, args.geometry]
    if args.detector == "yolo":
        paths.append(args.weights)
    for path in paths:
        if path is None or not path.is_file():
            parser.error(f"Input file not found: {path}")
    if not args.sam2_checkpoint.is_file():
        parser.error(f"SAM2 checkpoint not found: {args.sam2_checkpoint}")
    checkpoints = [args.sam2_checkpoint]
    if args.detector == "yolo":
        checkpoints.append(args.weights)
    lfs_header = b"version https://git-lfs.github.com/spec/v1"
    for path in checkpoints:
        with path.open("rb") as checkpoint:
            is_lfs_pointer = checkpoint.read(len(lfs_header)) == lfs_header
        if is_lfs_pointer:
            parser.error(f"Model weights not downloaded: {path} is a Git LFS pointer. "
                         "Install git-lfs, then run 'git lfs install --local' and "
                         "'git lfs pull' from the repository root.")
    profile_weights = args.part_profile.get("weights")
    engine_sha256 = args.part_profile.get("engine_sha256")
    if (args.detector == "yolo" and engine_sha256 and profile_weights
            and args.weights.suffix.lower() == ".engine"
            and Path(profile_weights).resolve() == args.weights.resolve()):
        actual = sha256_file(args.weights)
        if actual != engine_sha256:
            parser.error(f"Engine checksum mismatch: {args.weights} is {actual}, but "
                         f"{args.part_profile['path']} expects {engine_sha256}. "
                         "Rebuild the engine on this GPU/TensorRT and update engine_sha256.")


def bootstrap(args, root, *, pipe_target=None, previous=None):
    """Prepare the output directory and build the mesh, detector, estimator and session."""
    import torch

    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("FDONPOSE_TMP", str(args.output / "tmp"))
    if previous is None:
        sys.path.insert(0, str(args.foundationpose.resolve()))
        from estimater import FoundationPose, set_seed

        logging.getLogger().setLevel(logging.WARNING)
        set_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("FoundationPose requires CUDA")
    if pipe_target is None:
        mesh = load_mesh_file(args.mesh, args.mesh_units)
    else:
        mesh = load_pipe_mesh(pipe_target)
        args.mesh, args.geometry = pipe_target.mesh, pipe_target.geometry
        args.mesh_units = pipe_target.units
    corners = np.asarray(list(product(*mesh.bounds.T)))
    if previous is not None:
        previous.detector.select_class(args.class_id, args.class_name)
        estimator = previous.estimator
        estimator.debug_dir = str(args.output)
        estimator.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
        session = TrackingSession(estimator, torch.cuda.synchronize)
        session.reset_after_stream_gap()
        return SimpleNamespace(mesh=mesh, corners=corners, detector=previous.detector,
                               segmenter=previous.segmenter, estimator=estimator, session=session)
    segmenter = Sam2Segmenter(args.sam2_checkpoint, root / "third_party/sam2")
    if args.detector == "roi-sam2":
        from fdpose_perception.adapters.pipe_roi import PipeRoiDetector
        detector = PipeRoiDetector(segmenter, args.target_roi, args.output)
    else:
        detector = TargetDetector(args.weights, args.class_id, args.class_name)
    estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                               mesh=mesh, debug=0, debug_dir=str(args.output))
    session = TrackingSession(estimator, torch.cuda.synchronize)
    return SimpleNamespace(mesh=mesh, corners=corners, detector=detector, segmenter=segmenter,
                           estimator=estimator, session=session)


def tracking_statistics(recorder):
    return {"statistics_sample_frames": len(recorder.times),
            "tracking_latency_p50_ms": float(np.median(recorder.times)) if recorder.times else None,
            "tracking_latency_p95_ms": float(np.percentile(recorder.times, 95)) if recorder.times else None,
            "position_std_xyz_mm": (np.std(recorder.translations, axis=0) * 1000).tolist() if recorder.translations else None,
            "last_position_xyz_m": recorder.translations[-1].tolist() if recorder.translations else None}


def build_summary(args, metadata, recorder, segmenter, *, extra=None):
    summary = {"camera_serial": metadata["serial"], "camera_backend": "orbbec-ros",
               "camera_metadata": metadata, "resolution": metadata["rgb_resolution"],
               "initialization_mask": "SAM2.1_hiera_small",
               "part": args.part,
               "class_id": args.class_id if args.detector == "yolo" else None,
               "detector": args.detector, "target_roi": args.target_roi,
               "weights": str(args.weights) if args.weights else None,
               "class_name": args.class_name if args.detector == "yolo" else None,
               "mesh": str(args.mesh), "geometry": str(args.geometry),
               "mesh_units": args.mesh_units,
               "orientation_mode":args.orientation_mode,
               "axial_angle_observed":False if args.orientation_mode=="axis-stable" else None,
               "est_refine_iter": args.est_refine_iter,
               "register_ms": recorder.init_ms, "registrations": recorder.registrations,
               "tracked_poses": recorder.tracked_poses, "tracking_checks": recorder.checks,
               "tracking_recoveries": recorder.recoveries, "tracking_resets": recorder.resets,
               "tracking_fps": recorder.tracked_poses / recorder.duration if recorder.tracked_poses else None,
               "calibration_independently_validated": False, "pose_accuracy_validated": False}
    if extra:
        summary.update(extra)
    return summary


def write_summary(output, summary):
    write_json(Path(output) / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, ROOT)
    parser.add_argument("--show", action="store_true",
                        help="Show live RGB and pose overlays on the desktop")
    parser.add_argument("--select-pipe", action="store_true",
                        help="Open the 8-class dropdown and switch pipe targets without reloading the engine")
    parser.add_argument("--ros-pose-topic", help="Publish target poses as geometry_msgs/PoseStamped")
    parser.add_argument("--ros-axis-pose-topic", help="Separate topic for axis-stable reference poses; roll is unobserved")
    args = parser.parse_args(argv)
    resolve_part(parser, args)
    args.pipe_targets = ()
    if args.ros_axis_pose_topic:
        if args.orientation_mode != "axis-stable" or not args.ros_axis_pose_topic.startswith("/"):
            parser.error("--ros-axis-pose-topic needs --orientation-mode axis-stable and an absolute topic")
        if args.ros_axis_pose_topic == args.ros_pose_topic:
            parser.error("Raw and axis-stable ROS topics must be different")
    if args.class_id < 0:
        parser.error("--class-id must be nonnegative")
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if args.init_width <= 0:
        parser.error("--init-width must be positive")
    if args.est_refine_iter < 1:
        parser.error("--est-refine-iter must be positive")
    if args.ros_pose_topic is not None and not args.ros_pose_topic.startswith('/'):
        parser.error("--ros-pose-topic must be an absolute ROS topic")
    if args.show and not os.environ.get("DISPLAY"):
        parser.error("--show needs a desktop display. Run from a desktop terminal.")
    if args.select_pipe:
        if not args.show:
            parser.error("--select-pipe needs --show")
        if args.detector != "yolo" or not args.weights or args.weights.suffix.lower() != ".engine":
            parser.error("--select-pipe needs the 8-class TensorRT engine")
        if args.orientation_mode != "raw" or args.ros_pose_topic or args.ros_axis_pose_topic:
            parser.error("--select-pipe needs raw orientation and does not publish ROS poses")
        try:
            args.pipe_targets = load_catalog(ROOT / "weights/pipe_yolo/classes.txt",
                                             ROOT / "config/parts", ROOT)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not 0 <= args.class_id < len(args.pipe_targets):
            parser.error(f"--class-id must be 0-{len(args.pipe_targets) - 1} with --select-pipe")
    validate_inputs(parser, args)
    return args


def run_pose_session(args, model, cad_from_target, camera, live_preview, preview, stack, *, selection=None):
    target_name = getattr(args, "class_name", "dn110mm-U031")

    def closed():
        return bool(preview and (preview.closed or
                    (selection is not None and preview.selected() != selection)))

    def present(bgr, status):
        if selection is not None:
            return live_preview.present(bgr, f"{target_name} | {status}", target=selection)
        return preview.present(bgr, status) if preview else True

    K = camera.K
    frame_stamp_ns = None
    pose_publisher = None
    axis_publisher = None
    if args.ros_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        pose_publisher = PosePublisher(args.ros_pose_topic, frame_id)
        stack.callback(pose_publisher.close)

    if args.ros_axis_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        axis_publisher = PosePublisher(args.ros_axis_pose_topic, frame_id, node_name="fdpose_axis_pose")
        stack.callback(axis_publisher.close)

    stream_gap = [False]
    timeout_count = [0]

    def consume_stream_gap():
        gap = stream_gap[0]
        stream_gap[0] = False
        return gap

    def read_frame():
        nonlocal frame_stamp_ns
        deadline = time.monotonic() + 60.0
        interrupted = False
        while True:
            try:
                frame = camera.read_frame()
                break
            except RGBDTimeout as exc:
                timeout_count[0] += 1
                interrupted = True
                print(json.dumps({"event":"rgbd_wait", "reason":str(exc),
                                  "timeout_count":timeout_count[0]}),flush=True)
                if preview:
                    if live_preview:
                        live_preview.source = (0, 0)
                    blank = np.zeros((camera.metadata["rgb_resolution"][1],
                                      camera.metadata["rgb_resolution"][0],3),dtype=np.uint8)
                    if not present(blank,"Camera stream interrupted | waiting for synchronized RGB-D | Q to quit"):
                        raise KeyboardInterrupt
                if time.monotonic() >= deadline:
                    raise RGBDTimeout("Camera stream did not recover within 60 s; check camera driver/USB. " + str(exc)) from exc
        if interrupted:
            stream_gap[0] = True
            print(json.dumps({"event":"rgbd_stream_recovered", "action":"reset_pose_before_reinitialization"}),flush=True)
        if pose_publisher or axis_publisher:
            publisher = pose_publisher or axis_publisher
            frame_stamp_ns = camera.ros_stamp_ns() if camera.ros_stamp_ns else publisher.now_ns()
        if live_preview:
            live_preview.source = frame[2:4]
        return frame
    if args.detector == "roi-sam2" and model.detector.roi is None:
        from fdpose_perception.adapters.pipe_roi import choose_roi
        def selection_bgr():
            rgb = camera.read_frame()[0]
            return np.ascontiguousarray(rgb[:, :, ::-1])
        model.detector.roi = choose_roi(selection_bgr(), read_bgr=selection_bgr)
        args.target_roi = model.detector.roi

    publish = (lambda target_pose: pose_publisher.publish(target_pose, frame_stamp_ns)) if pose_publisher else None
    publish_axis = (lambda pose: axis_publisher.publish(pose,frame_stamp_ns)) if axis_publisher else None
    recorder = Recorder(args.output, K, cad_from_target, publish=publish,
                        orientation_mode=args.orientation_mode, publish_axis=publish_axis)
    def draw_output(bgr, cad_pose, target_pose):
        if args.orientation_mode == "axis-stable" and recorder.display_target_pose is not None:
            target_pose = recorder.display_target_pose
            cad_pose = target_pose @ np.linalg.inv(cad_from_target)
        return draw_pose(K,bgr,cad_pose,target_pose,model.mesh.bounds)

    def present_output(bgr,status):
        if args.orientation_mode == "axis-stable":
            status += " | Axis stable: axial angle UNOBSERVED"
        return present(bgr, status)

    print(json.dumps({"event":"orientation_output", "mode":args.orientation_mode,
                      "raw_field":"T_camera_target_m",
                      "axis_stable_field":"T_camera_target_axis_stable_m" if args.orientation_mode=="axis-stable" else None,
                      "axial_angle_observed":False if args.orientation_mode=="axis-stable" else None}),flush=True)
    pipeline = PosePipeline(model.session, model.detector,
                            model.segmenter.segment_box,
                            model.corners, K, make_validate(model.corners, model.estimator, K),
                            init_width=args.init_width, est_refine_iter=args.est_refine_iter,
                            target_name=target_name, show_yolo_box=selection is not None)
    ui = SimpleNamespace(
        read_frame=read_frame,
        consume_stream_gap=consume_stream_gap,
        present=present_output,
        emit=lambda obj: print(json.dumps({"class_name": target_name, **obj}
                                          if selection is not None else obj), flush=True),
        log=lambda msg: print(msg, flush=True),
        draw=draw_output,
        interactive=bool(preview),
        closed=closed)
    pipeline.run(ui, recorder, args.frames,
                 warmup_frames=12 if selection is None or selection[0] == 0 else 0)
    extra = {"rgbd_timeout_events": timeout_count[0]}
    if selection is not None:
        extra["selection_revision"] = selection[0]
    extra.update(tracking_statistics(recorder))
    if live_preview:
        extra.update(live_preview.measurements())
    write_summary(args.output, build_summary(args, camera.metadata, recorder, model.segmenter,
                                             extra=extra))


def main():
    args = parse_args()
    with ExitStack() as stack:
        from fdpose_perception.orbbec_ros import open_orbbec_ros

        camera = stack.enter_context(open_orbbec_ros(args.serial, args.camera_namespace))
        live_preview, preview = make_preview(camera.metadata["camera"], show=args.show,
                                             spawned=True,
                                             names=tuple(t.name for t in args.pipe_targets),
                                             initial_class=args.class_id)
        if preview:
            stack.callback(preview.close)
        print(json.dumps(camera.metadata), flush=True)
        if not args.pipe_targets:
            cad_from_target = load_cad_from_target(args.geometry)
            model = bootstrap(args, ROOT)
            run_pose_session(args, model, cad_from_target, camera, live_preview, preview, stack)
            return

        args.output.mkdir(parents=True, exist_ok=False)
        os.environ.setdefault("FDONPOSE_TMP", str(args.output / "tmp"))
        model = None
        with (args.output / "target_switches.jsonl").open("x", encoding="utf-8") as switches:
            while not preview.closed:
                selection = preview.selected()
                revision, class_id = selection
                target = args.pipe_targets[class_id]
                active = argparse.Namespace(**vars(args))
                active.part = target.part
                active.class_id, active.class_name = target.class_id, target.name
                active.mesh, active.geometry = target.mesh, target.geometry
                active.mesh_units = target.units
                active.output = args.output / f"{revision:03d}-{target.part}"
                event = {"event": "pipe_selected", "revision": revision, "class_id": target.class_id,
                         "class_name": target.name, "part": target.part,
                         "mesh": str(target.mesh), "mesh_units": target.units,
                         "output": str(active.output)}
                switches.write(json.dumps(event) + "\n")
                switches.flush()
                print(json.dumps(event), flush=True)
                model = bootstrap(active, ROOT, pipe_target=target, previous=model)
                cad_from_target = load_cad_from_target(active.geometry)
                run_pose_session(active, model, cad_from_target, camera, live_preview, preview, stack,
                                 selection=selection)
                if preview.selected() == selection:
                    break


if __name__ == "__main__":
    main()
