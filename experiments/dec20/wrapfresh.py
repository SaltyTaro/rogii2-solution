"""Score a single pen at a proposed scale using the clipped-path network."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import pandas as pd

import archive
import strips as st
import wells as w
import wrapnet_data as wd

JOB = {}
H = 512
PAD = 96
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)


def draw(s, left_x, r, g, top):
    p = np.rint(wd.to_tile(s, top, left_x, r) * 4).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(g, [p], False, 1, 2, cv2.LINE_8, 2)


def tile(img, curve, top, left_x, r):
    g = np.zeros((H, wd.TW), np.uint8)
    for part in wd.N.clip(curve, top - 5, top + H + 5):
        s = wd.N.sampled([part])
        u = 0
        for a, b in wd.split_lines(s, left_x, r):
            if a > u:
                draw(s[u : a + 1], left_x, r, g, top)
            u = b
        if len(s) - u > 1:
            draw(s[u:], left_x, r, g, top)
    c = max(0, round((wd.M + 8) * wd.TW / (r - left_x + 2 * wd.M)))
    g[:, :c] = g[:, wd.TW - c :] = 0
    patch = wd.strip(img, top, left_x, r)[:H]
    jpeg = cv2.imencode(".jpg", patch[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    rgb = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.dstack((rgb, g))


def patches(key):
    a = JOB["args"]
    d = JOB["groups"][key]
    img = np.asarray(Image.open(st.JOB["paths"][key]).convert("RGB"))
    curves = archive.load(a.source, key)
    raw = []
    events = []
    for (slot, left_x, r), q in d.sort_values("y").groupby(["slot", "l", "r"]):
        y = q.y.to_numpy()
        i = 0
        while i < len(y):
            j = np.searchsorted(y, y[i] + H - 2 * PAD, side="right")
            top = round(0.5 * (y[i] + y[j - 1] - H))
            events.extend(
                [
                    (key, len(raw), v.event, v.yl - top, v.yr - top)
                    for v in q.iloc[i:j].itertuples()
                ]
            )
            raw.append(tile(img, curves[slot], top, left_x, r))
            i = j
    np.save(a.folder / f"{key}.npy", np.stack(raw))
    return events


def generate(a):
    st.init("test" if a.test else "train")
    a.folder.mkdir(exist_ok=True)
    d = pd.read_parquet(a.detail).merge(
        pd.read_parquet(a.edge), on="event", validate="one_to_one"
    )
    d = d[
        (d.linep > 0.42)
        & (d.pc > 0.42)
        & (d.pw > 0.42)
        & (d.risk < 0.52)
        & (d.joint > 0.22)
    ]
    groups = dict(list(d.groupby("id")))
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    JOB.update(args=a, groups=groups)
    with w.fork().Pool(a.jobs) as pool:
        events = [v for chunk in pool.map(patches, keys, chunksize=1) for v in chunk]
    meta = pd.DataFrame(events, columns=["id", "idx", "event", "left", "right"])
    meta.to_parquet(a.folder / "meta.parquet", index=False)
    print(
        f"{len(d)} events, {len(meta.drop_duplicates(['id', 'idx']))} tiles on {len(keys)} wells"
    )


def values(hm, pos):
    u = 1.0 + 2 * np.arange(hm.shape[1])
    dist = u[None, :] - pos[:, None]
    v = hm * (np.abs(dist) < 8)
    mean = (v * dist).sum(1) / np.maximum(1e-5, v.sum(1))
    return np.stack(
        (
            v.max(1),
            v.sum(1),
            mean,
            (hm * (np.abs(dist) < 4)).max(1),
            (hm * ((np.abs(dist) > 10) & (np.abs(dist) < 35))).max(1),
        ),
        axis=1,
    )


def infer(a):
    import torch
    from kernels.wrapnet.wrapnet import WrapNet

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = WrapNet(ck["name"], ck["dim"], pretrained=False)
    model.load_state_dict(
        {
            k: v.float() if v.dtype.is_floating_point else v
            for k, v in ck["state"].items()
        }
    )
    model = model.eval().to(memory_format=torch.channels_last)
    m = pd.read_parquet(a.folder / "meta.parquet")
    offset = 0
    arrays = []
    index = np.zeros(len(m), int)
    for key, q in m.groupby("id"):
        a1 = np.load(a.folder / f"{key}.npy", mmap_mode="r")
        arrays.append(a1)
        index[q.index] = q.idx + offset
        offset += len(a1)
    output = np.empty((offset, 2, H // 2), np.float32)
    print(f"Running {ck['name']} on {offset} tiles with {a.threads} threads")
    start = time.monotonic()
    buf = []

    def batches():
        for data in arrays:
            for patch in data:
                buf.append(patch)
                if len(buf) == a.batch:
                    yield np.stack(buf)
                    buf.clear()
        if buf:
            yield np.stack(buf)

    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        n = 0
        for batch in batches():
            x = torch.from_numpy(batch).float()
            x[:, :, :, :3].div_(255)
            x = x.permute(0, 3, 1, 2)
            z = model(x)
            if a.tta:
                z = (z + model(x.flip(3)).flip(1)) * 0.5
            output[n : n + len(batch)] = torch.sigmoid(z.float()).numpy()
            n += len(batch)
            if n // 500 != (n - len(batch)) // 500 or n == a.batch * 5 or n == offset:
                print(f"{n}/{offset} in {time.monotonic() - start:.1f}s")
    vals = {}
    for j, (side, col) in enumerate([("L", "left"), ("R", "right")]):
        v = values(output[index, j], m[col].to_numpy())
        for i, k in enumerate(("", "mass", "shift", "center", "outside")):
            vals[f"fresh{side}{k}"] = v[:, i]
    t = pd.DataFrame(vals)
    t["fresh"] = np.sqrt(t.freshL * t.freshR)
    t["freshcenter"] = np.sqrt(t.freshLcenter * t.freshRcenter)
    t["event"] = m.event
    t.to_parquet(a.out, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="task", required=True)
    g = s.add_parser("patches")
    i = s.add_parser("infer")
    for key in ("source", "detail", "edge", "folder"):
        g.add_argument(key, type=Path)
    for key in ("checkpoint", "folder", "out"):
        i.add_argument(key, type=Path)
    g.add_argument("--test", action="store_true")
    g.add_argument("--jobs", type=int, default=18)
    i.add_argument("--threads", type=int, default=20)
    i.add_argument("--tta", action="store_true")
    i.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    start = time.monotonic()
    (generate if a.task == "patches" else infer)(a)
    print(f"{time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
