"""VALIDATION_SIM: compose an annotated video from local H2 5k rollouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim2sim/sim2sim_ros2_jazzy"))
from sim2sim_ros2_jazzy.mujoco_env import TitaMujocoEnv

WIDTH, HEIGHT, FPS = 1280, 720, 25
VIEW_W, VIEW_H = 776, 496
ACTOR = "17ab3692382c71552e74addb32fc1bcb5cdc9f93957ce1314576e665a359100e"
ONNX = "c3391a5f3a15a123528636c83640de168792638a9cc72e635407fc59a97d884f"
ARCHIVE = ROOT / "docs/exp/2026-11-24/posture_height_followup/eval/H2_s42_5000/sim100"
CHAPTERS = (
    ("forward_high", "높은 자세로 직진", "전진 0.80 m/s · 목표 높이 370 mm", ((0, 7), (50, 55))),
    ("combined", "곡선 주행과 자세 동시 추종", "전진 0.80 m/s · 회전 0.80 rad/s · Roll +10° · Pitch +5° · 높이 370 mm",
     ((0, 8), (50, 56))),
    ("stop", "공칭 자세에서 정지 유지", "전후진·회전 0 명령 · 고정 카메라", ((0, 5),)),
    ("sequence", "회전에서 정지로 전환", "40초에 정지 명령 · 노란 십자는 정지 시작 위치", ((36, 60),)),
)
UNITS = ("m/s", "m/s", "rad/s", "°", "°", "mm")
NAMES = ("전후 속도", "횡속도", "회전 속도", "Roll", "Pitch", "높이")
SCALE = np.array([1, 1, 1, 180/np.pi, 180/np.pi, 1000])
BACKGROUND, PANEL = "#111923", "#1a2532"
TEXT, MUTED = "#f0f5fb", "#b2c3d4"
COMMAND, ACTUAL, WARNING = "#ffd37b", "#80e0d0", "#ffb99a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def font(size, weight="Regular"):
    path = f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc"
    return ImageFont.truetype(path, size, index=1)


F = {size: font(size) for size in (13, 15, 17, 18, 20, 21)}
B = {size: font(size, "Bold") for size in (15, 17, 20, 22, 34)}


def load_case(folder, name):
    case = folder / "rollouts" / name
    manifest = json.loads((case / "manifest.json").read_text())
    if (manifest["checkpoint_sha256"], manifest["onnx_sha256"], manifest["impratio"]) != (ACTOR, ONNX, 100.):
        raise ValueError(f"Unexpected policy or solver for {name}")
    with np.load(case / "policy.npz") as data, np.load(ARCHIVE / name / "policy.npz") as original:
        for key in ("qpos", "qvel", "body_gt", "action", "command_applied"):
            np.testing.assert_array_equal(data[key], original[key])
        trace = {key: data[key] for key in ("qpos", "qvel", "body_gt", "command_applied", "t_post", "phase")}
    ticks = len(trace["t_post"])
    np.testing.assert_allclose(trace["t_post"], np.arange(1, ticks+1)*.02, atol=2e-10, rtol=0)
    assert ticks == 3000
    config_path = case / "config.json"
    cfg = json.loads(config_path.read_text())
    for xml, sha in manifest["xml_sha256"].items():
        assert digest((ROOT / cfg["model"]["scene_xml"]).with_name(xml)) == sha
    trace["ref"] = trace["command_applied"] * SCALE
    trace["actual"] = trace["body_gt"][:, [0, 1, 5, 6, 7, 9]] * SCALE
    start = np.flatnonzero(trace["phase"] == 5)[0] if name == "sequence" else 0
    with np.load(case / "initial.npz") as initial:
        trace["origin"] = trace["qpos"][start-1, :2] if start else initial["qpos"][:2]
    trace["distance"] = np.linalg.norm(trace["qpos"][:, :2] - trace["origin"], axis=1)
    trace["stop_index"] = start
    meta = {
        "record_sha256": digest(case / "policy.npz"),
        "effective_config_sha256": digest(config_path),
        "existing_trace_exact_match": True,
        "late_mae": np.abs(trace["ref"][-500:] - trace["actual"][-500:]).mean(axis=0).tolist(),
        "max_phase_displacement_m": float(trace["distance"][start:].max()),
    }
    return cfg, trace, meta


def add_ground_markers(scene, origin, positions):
    for size in ([.15, .013, .004], [.013, .15, .004]):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array(size),
                            np.r_[origin, .008], np.eye(3).ravel(), np.array([1., .74, .30, 1.]))
        scene.ngeom += 1
    if len(positions) > 1:
        points = positions[np.linspace(0, len(positions)-1, min(100, len(positions)), dtype=int), :2]
        for start, end in zip(points[:-1], points[1:]):
            if np.linalg.norm(end-start) < .002:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), np.array([.55, 1., .91, 1.]))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 3.,
                                 np.r_[start, .012], np.r_[end, .012])
            scene.ngeom += 1


def trend(draw, ref, actual, current, label, stop_line=None):
    left, top, right, bottom = 852, 539, 1228, 615
    low, high = min(float(ref.min()), float(actual.min()), -.08), max(float(ref.max()), float(actual.max()), .08)
    lo, hi = low-.08*(high-low), high+.08*(high-low)
    x = np.linspace(left, right, len(ref))
    y = lambda a: bottom - (a-lo)/(hi-lo)*(bottom-top)
    draw.text((left, 512), label, font=B[15], fill=MUTED)
    draw.rounded_rectangle((left, top, right, bottom), radius=5, fill="#141e29")
    draw.line((left, y(0.), right, y(0.)), fill="#3e5063")
    if stop_line is not None:
        draw.line((x[stop_line], top, x[stop_line], bottom), fill="#657183")
    for v, color in ((ref, COMMAND), (actual, ACTUAL)):
        point = list(zip(x, y(v)))
        draw.line(point, fill="#665d46" if color == COMMAND else "#375c5c", width=2)
        if current > 0:
            draw.line(point[:current+1], fill=color, width=2)
        xp, yp = point[current]
        draw.ellipse((xp-3, yp-3, xp+3, yp+3), fill=color)
    draw.line((x[current], top, x[current], bottom), fill="#818996")


def compose(renderer, env, camera, trace, chapter, idx, start, end, title, description):
    name = CHAPTERS[chapter][0]
    data, model = env.data, env.model
    data.qpos[:], data.qvel[:] = trace["qpos"][idx], trace["qvel"][idx]
    mujoco.mj_forward(model, data)
    has_anchor = name in ("stop", "sequence")
    if has_anchor:
        path = trace["qpos"][start:end, :2]
        camera.lookat[:] = np.r_[(path.max(0)+path.min(0))/2, .22]
        camera.distance = max(1.65, np.max(np.ptp(path, axis=0))*1.65)
        camera.azimuth, camera.elevation = 132., -26.
    else:
        camera.lookat[:] = trace["qpos"][idx, :3] - [0., 0., .12]
        camera.distance, camera.azimuth, camera.elevation = 1.6, 135., -16.
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    if has_anchor and idx >= trace["stop_index"]:
        add_ground_markers(renderer.scene, trace["origin"], trace["qpos"][trace["stop_index"]:idx+1])

    canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 19), f"H2 5k   /   {chapter+1:02d} · {len(CHAPTERS):02d}", font=B[17], fill=ACTUAL)
    draw.text((26, 45), title, font=B[34], fill=TEXT)
    draw.text((26, 99), description, font=F[18], fill=MUTED)
    draw.text((1254, 22), "로컬 Sim2Sim · impratio 100", font=F[15], anchor="ra", fill=MUTED)
    draw.text((1254, 59), f"시험 시각  {trace['t_post'][idx]:05.2f} s", font=B[20], anchor="ra", fill=TEXT)
    window = f"{start*.02:.0f}–{end*.02:.0f}초 발췌 · 1배속"
    draw.text((1254, 104), window, font=F[15], anchor="ra", fill=MUTED)

    canvas.paste(Image.fromarray(renderer.render()), (24, 142))
    draw.rounded_rectangle((824, 142, 1256, 638), radius=12, fill=PANEL)
    draw.text((850, 163), "신호", font=B[17], fill=TEXT)
    draw.text((1083, 163), "적용 명령", font=B[17], fill=COMMAND, anchor="ra")
    draw.text((1230, 163), "시뮬레이션 값", font=B[17], fill=ACTUAL, anchor="ra")
    for i, (signal, unit) in enumerate(zip(NAMES, UNITS)):
        y = 205 + i*49
        draw.line((850, y-9, 1230, y-9), fill="#344456")
        draw.text((850, y+3), signal, font=F[17], fill=TEXT)
        draw.text((1083, y), f"{trace['ref'][idx,i]:.0f} {unit}" if i == 5 else
                  f"{trace['ref'][idx,i]:+.2f} {unit}", font=F[18], fill=COMMAND, anchor="ra")
        draw.text((1230, y), f"{trace['actual'][idx,i]:.0f} {unit}" if i == 5 else
                  f"{trace['actual'][idx,i]:+.2f} {unit}", font=F[18], fill=ACTUAL, anchor="ra")
    stop_line = trace["stop_index"]-start if name == "sequence" else None
    trend(draw, trace["ref"][start:end,0], trace["actual"][start:end,0], idx-start, "전후 속도 (m/s)", stop_line)

    if has_anchor:
        enabled = idx >= trace["stop_index"]
        current_distance = trace["distance"][idx] if enabled else 0.
        draw.rounded_rectangle((41, 582, 371, 625), radius=7, fill=BACKGROUND)
        note = f"시작 위치에서 {current_distance:.3f} m 이동" if enabled else "정지 명령 전 · 제자리 회전"
        draw.text((55, 590), note, font=B[17], fill=WARNING if name == "sequence" else TEXT)
        distance = trace["distance"][trace["stop_index"]:].max()
        tail = f"20초 정지 구간 최대 이동  {distance:.2f} m" if name == "sequence" else f"60초 시험 최대 이동  {distance*100:.1f} cm"
        draw.text((26, 671), tail, font=B[20], fill=WARNING if name == "sequence" else ACTUAL)
    else:
        errors = np.abs(trace["ref"][-500:]-trace["actual"][-500:]).mean(0)
        line = f"50–60초 MAE   전후 속도 {errors[0]:.3f} m/s   ·   높이 {errors[5]:.1f} mm"
        if name == "combined":
            line += f"   ·   회전 {errors[2]:.3f} rad/s   ·   Roll {errors[3]:.1f}° / Pitch {errors[4]:.1f}°"
        draw.text((26, 671), line, font=B[20], fill=TEXT)
    return canvas


def frames(folder, preview, stream):
    summary = {}
    for i, (name, title, description, windows) in enumerate(CHAPTERS):
        cfg, trace, meta = load_case(folder, name)
        env = TitaMujocoEnv(cfg)
        model = env.model
        model.vis.global_.offwidth, model.vis.global_.offheight = VIEW_W, VIEW_H
        model.vis.global_.fovy = 40.
        model.vis.quality.offsamples = 2
        model.vis.headlight.ambient[:] = .48
        model.vis.headlight.diffuse[:] = .76
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        try:
            with mujoco.Renderer(model, height=VIEW_H, width=VIEW_W) as renderer:
                for a, b in windows:
                    start, end = int(a*50), int(b*50)
                    indices = range(start, end, int(50/FPS))
                    if preview:
                        indices = [end-2] if (a, b) == windows[-1] else []
                    for idx in indices:
                        image = compose(renderer, env, camera, trace, i, idx, start, end, title, description)
                        if preview:
                            image.save(folder / f"preview_{name}.png")
                        else:
                            stream.write(image.tobytes())
        finally:
            env.close()
        summary[name] = dict(meta, clips_sim_s=windows)
        print(f"[VALIDATION_SIM] Rendered {name}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        frames(args.folder, True, None)
        return
    video = args.folder / "tita_h2_5k_performance.mp4"
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "19",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with (args.folder / "encode.log").open("w") as log, subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=log) as encoder:
        summary = frames(args.folder, False, encoder.stdin)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed. See encode.log.")
    info = dict(execution_domain="VALIDATION_SIM", evidence_status="PASS", checkpoint_sha256=ACTOR,
                onnx_sha256=ONNX, video_sha256=digest(video), solver_impratio=100, width=WIDTH, height=HEIGHT,
                frames_per_second=FPS, metrics_order=NAMES, chapters=summary)
    (args.folder / "video_manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
