"""Zero-shot scene perception: frozen SAM 3 finds cubes and bins from text; nothing here is trained on our table.

The segmenter answers "where are the cubes / bins"; colour is decided separately by comparing the found
objects with each other (one-to-one assignment), so a colour cast that shifts every object the same way
does not flip labels.
"""
import itertools

import cv2
import numpy as np

COLOURS = ("red", "green", "blue")
PROTO = {"red": 30.0, "green": 150.0, "blue": 275.0}  # hue angle (deg) in the Lab a-b plane
CUBE_PROMPTS = ("cube", "small colored block")
BIN_PROMPTS = ("bowl", "cup", "open container")


class Segmenter:
    def __init__(self, device=None, name="facebook/sam3"):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.proc = Sam3Processor.from_pretrained(name)
        self.model = Sam3Model.from_pretrained(name, dtype=torch.float32).to(self.dev).eval()

    def __call__(self, rgb, prompts, thr=0.4):
        """-> {prompt: [(score, mask bool HxW), ...]}; the image is encoded once for all prompts."""
        from PIL import Image
        img, out, vis = Image.fromarray(rgb), {}, None
        with self.torch.no_grad(), self.torch.autocast("cuda", self.torch.float16, enabled=self.dev == "cuda"):
            for p in prompts:
                inp = self.proc(images=img, text=p, return_tensors="pt").to(self.dev)
                if vis is None:
                    vis = self.model.get_vision_features(pixel_values=inp["pixel_values"])
                o = self.model(vision_embeds=vis, input_ids=inp["input_ids"], attention_mask=inp.get("attention_mask"))
                r = self.proc.post_process_instance_segmentation(
                    o, threshold=thr, mask_threshold=0.5, target_sizes=inp["original_sizes"].tolist())[0]
                out[p] = [(float(s), m.cpu().numpy() > 0) for s, m in zip(r["scores"].float().cpu(), r["masks"])]
        return out


def dedupe(dets, iou=0.5):
    keep = []
    for s, m in sorted(dets, key=lambda d: -d[0]):
        if m.sum() < 30:
            continue
        if all((m & k).sum() / max(1, min(m.sum(), k.sum())) < iou for _, k in keep):
            keep.append((s, m))
    return keep


def border_sliver(m, margin=2):
    ys, xs = np.nonzero(m)
    h, w = m.shape
    touches = ys.min() < margin or xs.min() < margin or ys.max() >= h - margin or xs.max() >= w - margin
    bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
    return bool(touches and max(bh, bw) / min(bh, bw) > 1.8)


def grey_point(rgb, exclude):
    """Median a,b of everything that is not an object: the scene's own white reference."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    return lab, np.median(lab[~exclude][:, 1:], axis=0)


def assign_colours(rgb, dets, max_ang=70.0):
    """Give each colour at most one detection, minimising total hue error. dets: [(score, mask)].
    Hue is measured against the grey of the scene, which corrects for coloured light. But on a coloured table top the median is the table's own colour and no grey:
    so half of it and none of it are tried too, and the reference under which the things look most like red, green and blue wins."""
    if not dets:
        return {}
    lab, ref = grey_point(rgb, np.any([m for _, m in dets], axis=0)); px = [lab[m][:, 1:] for _, m in dets]; cost, best, feats = 1e9, {}, []
    for share in (1., .5, 0.):
        F = []
        for p in px:
            p = p - share * ref; c = np.linalg.norm(p, axis=1)
            v = p[c >= np.percentile(c, 50)].mean(0)  # most saturated half: ignores glare, tape and steel rims
            F.append((np.degrees(np.arctan2(v[1], v[0])) % 360, float(np.linalg.norm(v))))
        for perm in set(itertools.permutations(list(range(len(dets))) + [None] * 3, 3)):
            c = 0.0
            for col, k in zip(COLOURS, perm):
                if k is None:
                    c += max_ang
                    continue
                d = abs(F[k][0] - PROTO[col]) % 360
                d = min(d, 360 - d)
                c += d + 40 * (1 - dets[k][0]) + (30 if F[k][1] < 12 else 0) if d <= max_ang else 1e6
            if c < cost:
                cost, best, feats = c, {col: k for col, k in zip(COLOURS, perm) if k is not None}, F
    return {col: dict(score=dets[k][0], mask=dets[k][1], hue=feats[k][0], chroma=feats[k][1]) for col, k in best.items()}


def perceive(seg, rgb, bin_prompts=BIN_PROMPTS, where=None):
    """where: pixels in which things on the table can be (localize.reachable). What lies outside belongs to the room, whatever its colour"""
    r = seg(rgb, CUBE_PROMPTS + tuple(bin_prompts))
    if where is not None: r = {p: [d for d in v if d[1].any() and where[d[1]].mean() > .6] for p, v in r.items()}
    bins = [d for p in bin_prompts for d in r[p]]; cubes = [d for p in CUBE_PROMPTS for d in r[p]]
    # One object can answer to words of both kinds (a cube is a "box" too, a square bin a "cube"): the better score decides, never the size,
    # because near cubes look as big as far bins. Slivers cut by the image border are not graspable objects.
    same = lambda a, b: (a & b).sum() / max(1, (a | b).sum()) >= 0.5  # noqa: E731
    best = lambda d, own: max([s for s, m in own if same(m, d[1])])  # noqa: E731
    beaten = lambda d, own, other: any(s > best(d, own) for s, m in other if same(m, d[1]))  # noqa: E731
    cubes, bins = [d for d in cubes if d[1].any() and not beaten(d, cubes, bins)], [d for d in bins if d[1].any() and not beaten(d, bins, cubes)]
    cubes = [d for d in dedupe(cubes) if not border_sliver(d[1])]; bins = dedupe(bins)
    return dict(cubes=assign_colours(rgb, cubes), bins=assign_colours(rgb, bins), n_cubes=len(cubes), n_bins=len(bins))
