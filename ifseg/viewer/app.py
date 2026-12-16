"""Viser-based interactive 3DGS viewer calling only InteractiveSession."""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from ifseg.config import Config, load_config
from ifseg.data import load_scene
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.interact.session import InteractiveSession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion ``[w, x, y, z]``."""
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def _wxyz_to_rotmat(wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in wxyz]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


class ViewerController:
    """UI-independent controller driving :class:`InteractiveSession` and rendering."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: torch.Tensor,
        cfg: Config | None = None,
        downscale: int = 1,
        teacher_dir: str | None = None,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.cfg = cfg if cfg is not None else Config()
        self.downscale = int(downscale)
        self.session = InteractiveSession(
            gs=gs,
            scene=scene,
            feats=feats,
            cfg=self.cfg.interact,
            mode="continuous",
            feat_source=self.cfg.interact.feat_source,
            credit=self.cfg.interact.credit,
            teacher_dir=teacher_dir,
            downscale=self.downscale,
        )
        self.highlight_enabled: bool = True
        self.delete_preview: bool = False
        self.click_positive: bool = True

    def add_click(
        self,
        cam: Camera,
        pixel_xy: tuple[int, int],
        positive: bool | None = None,
        precomputed_weights: torch.Tensor | None = None,
        precomputed_pixel_feat: torch.Tensor | None = None,
    ) -> dict[str, float | int]:
        """Forward a click to ``InteractiveSession`` and return timing/selection stats."""
        pos = self.click_positive if positive is None else bool(positive)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.session.add_click(
            cam,
            pixel_xy,
            pos,
            precomputed_weights=precomputed_weights,
            precomputed_pixel_feat=precomputed_pixel_feat,
        )
        sel = self.session.selection()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "latency_ms": float(ms),
            "n_clicks": len(self.session.clicks),
            "n_selected": int(sel.sum().item()),
        }

    def undo(self) -> None:
        """Undo the last click."""
        self.session.undo()

    def reset(self) -> None:
        """Clear all clicks and reset selection."""
        self.session.reset()

    def export_ply(self, out_path: str | Path) -> int:
        """Export currently selected Gaussians to ``.ply`` and return count."""
        sel = self.session.selection()
        count = int(sel.sum().item())
        self.gs.subset(sel).save_ply(out_path)
        return count

    @torch.no_grad()
    def render_view(self, cam: Camera, downscale: int | None = None) -> torch.Tensor:
        """Render ``[H, W, 3]`` RGB float32 in ``[0, 1]`` with optional highlight or deletion."""
        ds = self.downscale if downscale is None else int(downscale)
        if self.delete_preview and self.session.clicks:
            keep = ~self.session.selection()
            if not keep.any():
                h = max(1, cam.height // max(1, ds))
                w = max(1, cam.width // max(1, ds))
                return torch.zeros((h, w, 3), device=self.gs.device, dtype=torch.float32)
            out = rasterize(self.gs.subset(keep), cam, colors=None, downscale=ds)
            return out.image.clamp(0.0, 1.0)

        out = rasterize(self.gs, cam, colors=None, downscale=ds)
        rgb = out.image.clamp(0.0, 1.0)
        if self.highlight_enabled and self.session.clicks:
            s_col = self.session.scores()[:, None]
            s_out = rasterize(self.gs, cam, colors=s_col, downscale=ds)
            mask = (s_out.image[..., 0] / s_out.alpha[..., 0].clamp_min(1e-6)) > 0.5
            tint = torch.tensor([0.1, 0.95, 0.25], device=rgb.device, dtype=torch.float32)
            rgb = rgb.clone()
            rgb[mask] = 0.55 * rgb[mask] + 0.45 * tint
        return rgb


def _viser_camera_to_ifseg(client_cam, width: int, height: int) -> Camera:
    """Convert a viser ``ClientCameraHandle`` to an :class:`ifseg.data.base.Camera`."""
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = _wxyz_to_rotmat(np.asarray(client_cam.wxyz, dtype=np.float32))
    c2w[:3, 3] = np.asarray(client_cam.position, dtype=np.float32)
    w2c = np.linalg.inv(c2w).astype(np.float32)

    fov = float(client_cam.fov)
    fy = 0.5 * float(height) / max(np.tan(0.5 * fov), 1e-6)
    K = np.array(
        [[fy, 0.0, 0.5 * width], [0.0, fy, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return Camera(
        name="viewer_cam",
        K=torch.from_numpy(K),
        viewmat=torch.from_numpy(w2c),
        width=int(width),
        height=int(height),
        image_path="",
        split="test",
    )


def _load_scene_and_features(dataset: str, scene_name: str, cfg: Config):
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    downscale = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    lift_path = cache_root / "lift" / dataset / base_name / f"ludvig_cont_ds{downscale}.pt"
    if lift_path.exists():
        feats = torch.load(lift_path, map_location="cuda", weights_only=False)["feats"]
    else:
        feats = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=downscale, teacher_dir=tdir)
        lift_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"feats": feats.cpu(), "seconds": 0.0}, lift_path)
    return scene, gs, feats, downscale, tdir


def run_viewer(dataset: str, scene_name: str, port: int = 8080, cfg_path: str = "configs/default.yaml") -> None:
    """Launch the interactive viser web server."""
    import viser

    cfg = load_config(cfg_path)
    scene, gs, feats, downscale, tdir = _load_scene_and_features(dataset, scene_name, cfg)
    # Use rendered feature lookup in free-viewpoint navigation when view has no cached SAM2 map
    cfg.interact.feat_source = "rendered"
    ctrl = ViewerController(gs=gs, scene=scene, feats=feats, cfg=cfg, downscale=downscale, teacher_dir=tdir)

    ref_cam = scene.cameras[0]
    render_w, render_h = ref_cam.width, ref_cam.height
    c2w0 = torch.linalg.inv(ref_cam.viewmat).cpu().numpy()
    init_wxyz = _rotmat_to_wxyz(c2w0[:3, :3])
    init_pos = c2w0[:3, 3]
    init_fov = float(2.0 * np.arctan(0.5 * ref_cam.height / max(float(ref_cam.K[1, 1]), 1e-6)))

    server = viser.ViserServer(host="0.0.0.0", port=port)
    lock = threading.Lock()

    mode_btn = server.gui.add_dropdown("Click Mode", options=["Positive (+)", "Negative (-)"], initial_value="Positive (+)")
    hl_cb = server.gui.add_checkbox("Highlight Selection", initial_value=True)
    del_cb = server.gui.add_checkbox("Preview Deleted", initial_value=False)
    undo_btn = server.gui.add_button("Undo")
    reset_btn = server.gui.add_button("Reset")
    exp_root = Path(os.environ.get("IFSEG_EXP", "experiments")) / "viewer_exports"
    export_path_inp = server.gui.add_text("Export PLY Path", initial_value=str(exp_root / f"{dataset}_{scene_name}_selected.ply"))
    export_btn = server.gui.add_button("Export Selected PLY")
    status_md = server.gui.add_markdown("Clicks: `0` | Selected: `0` | Last latency: `-`")

    def _render_all_clients() -> None:
        for client in server.get_clients().values():
            with lock:
                vcam = _viser_camera_to_ifseg(client.camera, render_w, render_h)
                rgb = ctrl.render_view(vcam, downscale=downscale)
            img = (rgb.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            client.scene.set_background_image(img, format="jpeg")

    def _update_status(msg: str | None = None) -> None:
        n_sel = int(ctrl.session.selection().sum().item()) if ctrl.session.clicks else 0
        base = f"Clicks: `{len(ctrl.session.clicks)}` | Selected: `{n_sel}`"
        status_md.content = f"{base} | {msg}" if msg else base

    @mode_btn.on_update
    def _(_) -> None:
        ctrl.click_positive = mode_btn.value == "Positive (+)"

    @hl_cb.on_update
    def _(_) -> None:
        ctrl.highlight_enabled = bool(hl_cb.value)
        _render_all_clients()

    @del_cb.on_update
    def _(_) -> None:
        ctrl.delete_preview = bool(del_cb.value)
        _render_all_clients()

    @undo_btn.on_click
    def _(_) -> None:
        with lock:
            ctrl.undo()
        _update_status("Undone")
        _render_all_clients()

    @reset_btn.on_click
    def _(_) -> None:
        with lock:
            ctrl.reset()
        _update_status("Reset")
        _render_all_clients()

    @export_btn.on_click
    def _(_) -> None:
        with lock:
            n_exp = ctrl.export_ply(export_path_inp.value)
        _update_status(f"Exported `{n_exp}` Gaussians to `{export_path_inp.value}`")

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.wxyz = init_wxyz
        client.camera.position = init_pos
        client.camera.fov = init_fov

        @client.camera.on_update
        def _(_) -> None:
            with lock:
                vcam = _viser_camera_to_ifseg(client.camera, render_w, render_h)
                rgb = ctrl.render_view(vcam, downscale=downscale)
            img = (rgb.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            client.scene.set_background_image(img, format="jpeg")

        @client.scene.on_pointer_event(event_type="click")
        def _(event: viser.ScenePointerEvent) -> None:
            sx, sy = event.screen_pos[0]
            px = int(np.clip(round(sx * render_w), 0, render_w - 1))
            py = int(np.clip(round(sy * render_h), 0, render_h - 1))
            with lock:
                vcam = _viser_camera_to_ifseg(client.camera, render_w, render_h)
                stats = ctrl.add_click(vcam, (px, py))
            _update_status(f"Last click: `{stats['latency_ms']:.1f}ms`")
            _render_all_clients()

        _render_all_clients()

    print(f"[VIEWER] Serving {dataset}/{scene_name} at http://0.0.0.0:{port}")
    while True:
        time.sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch interactive 3DGS segmentation viewer.")
    parser.add_argument("--scene", type=str, required=True, help="Scene specifier '<dataset>/<scene>' or '<scene>'")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    if "/" in args.scene and args.dataset is None:
        ds, sname = args.scene.split("/", 1)
    else:
        ds = args.dataset or "spinnerf"
        sname = args.scene
    run_viewer(dataset=ds, scene_name=sname, port=args.port, cfg_path=args.config)


if __name__ == "__main__":
    main()
