"""Reproducible EM(pi) iteration sweep (T in {1,2,3,5,10}) with oracle linear probe on one scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.gt_lift import lift_gt_labels
from ifseg.eval.probe import eval_linear_probe
from ifseg.eval.subsets import boundary_subset, floater_subset
from ifseg.gs.model import GaussianModel
from ifseg.lift.em import lift_em
from ifseg.lift.ludvig import lift_ludvig_features, lift_ludvig_pi
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--scene", default="spinnerf/1")
    parser.add_argument("--Ts", nargs="+", type=int, default=[1, 2, 3, 5, 10])
    parser.add_argument("--out", default="experiments/20261217_em_tsweep/em_tsweep.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset, scene_name = args.scene.split("/", 1)
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    protos = fit_prototypes(scene, M=cfg.proto.M, n_samples=cfg.proto.n_samples, seed=cfg.seed, out_dir=tdir)
    ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

    tr = scene.cameras_by_split("train")
    fl_cams = tr[:: max(1, len(tr) // 60)][:60] if len(tr) > 60 else tr
    fl_mask = floater_subset(gs, scene, cams=fl_cams, downscale=ds)

    objs = []
    for obj in scene.objects:
        labels, valid = lift_gt_labels(gs, scene, obj, downscale=ds)
        b_mask = boundary_subset(gs, scene, obj, radius=3, downscale=ds)
        objs.append((obj.object_id, labels, valid, b_mask))

    def _probe(feat) -> dict:
        res = [eval_linear_probe(feat, l, v, b, fl_mask, seed=cfg.seed) for _, l, v, b in objs]
        return {k: float(sum(r[k] for r in res) / len(res)) for k in ("all", "boundary", "floater")}

    out = {"scene": args.scene, "M": cfg.proto.M, "beta": cfg.proto.beta, "a0": cfg.em.a0, "use_bg": cfg.em.use_bg, "downscale": ds}
    out["ludvig_pi"] = _probe(lift_ludvig_pi(gs, scene, protos, beta=cfg.proto.beta, downscale=ds, teacher_dir=tdir))
    out["ludvig_cont"] = _probe(lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=ds, teacher_dir=tdir))
    print(f"LUDVIG(pi)   {out['ludvig_pi']}")
    print(f"LUDVIG(cont) {out['ludvig_cont']}")

    out["em_pi"] = {}
    for T in args.Ts:
        res = lift_em(gs, scene, protos, beta=cfg.proto.beta, a0=cfg.em.a0, T=T, use_bg=cfg.em.use_bg, downscale=ds, teacher_dir=tdir)
        p = _probe(res.q)
        p["seconds"] = res.seconds
        out["em_pi"][str(T)] = p
        print(f"EM(pi) T={T:2d} all={p['all']*100:.2f} bnd={p['boundary']*100:.2f} flt={p['floater']*100:.2f} ({res.seconds:.1f}s)")

    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {op}")


if __name__ == "__main__":
    main()
