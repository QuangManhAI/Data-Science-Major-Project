"""USDZ (Object Capture) ➔ OBJ + texture, kèm ảnh render kiểm tra 4 góc.

    python usdz_to_obj.py <in.usdz> <thư_mục_ra>   ➔ mesh.obj, mesh.mtl, tex.png, views.png
"""
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from pxr import Usd, UsdGeom


def load_usdz(path: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(work)
    usdc = next(work.glob("*.usdc"))
    stage = Usd.Stage.Open(str(usdc))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
            pts = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]          # USD: hàng-vector
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
            idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
            assert (counts == 3).all(), "mesh không phải toàn tam giác"
            pv = UsdGeom.PrimvarsAPI(prim)
            st = next(p for p in pv.GetPrimvars() if p.GetTypeName().role == "TextureCoordinate")
            uv = np.array(st.Get(), dtype=np.float64)
            if st.GetInterpolation() == "faceVarying":
                uvi = np.array(st.GetIndices()) if st.IsIndexed() else np.arange(len(idx))
            else:
                uvi = idx
            tex = next(work.glob("**/*_tex0.png"))
            return pts, idx.reshape(-1, 3), uv, uvi.reshape(-1, 3), tex
    raise RuntimeError("không thấy mesh")


def write_obj(out: Path, v, f, vt, ft, tex: Path):
    img = cv2.imread(str(tex))
    cv2.imwrite(str(out / "tex.png"), img)
    (out / "mesh.mtl").write_text("newmtl m\nmap_Kd tex.png\n")
    with open(out / "mesh.obj", "w") as fh:
        fh.write("mtllib mesh.mtl\nusemtl m\n")
        fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        fh.writelines(f"vt {a:.6f} {b:.6f}\n" for a, b in vt)
        for (a, b, c), (x, y, z) in zip(f + 1, ft + 1):
            fh.write(f"f {a}/{x} {b}/{y} {c}/{z}\n")
    return img


def render(v, f, vt, ft, tex, yaw_deg, size=512):
    """Chiếu trực giao, z-buffer, tô theo texture (lấy màu UV tại trọng tâm điểm ảnh, đủ để xem)."""
    a = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = (v - v.mean(0)) @ R.T
    s = 0.9 * size / (p[:, :2].max(0) - p[:, :2].min(0)).max()
    xy = np.c_[p[:, 0] * s + size / 2, -p[:, 1] * s + size / 2]
    z = p[:, 2]
    img = np.full((size, size, 3), 40, np.uint8)
    zb = np.full((size, size), -np.inf)
    th, tw = tex.shape[:2]
    P = xy[f]
    d = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    for t in np.nonzero(np.abs(d) > 1e-9)[0]:
        tri = P[t]
        x0, y0 = np.floor(tri.min(0)).astype(int)
        x1, y1 = np.ceil(tri.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w1 = ((gx - tri[0, 0]) * (tri[2, 1] - tri[0, 1]) - (tri[2, 0] - tri[0, 0]) * (gy - tri[0, 1])) / d[t]
        w2 = ((tri[1, 0] - tri[0, 0]) * (gy - tri[0, 1]) - (gx - tri[0, 0]) * (tri[1, 1] - tri[0, 1])) / d[t]
        w0 = 1 - w1 - w2
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        zz = w0 * z[f[t, 0]] + w1 * z[f[t, 1]] + w2 * z[f[t, 2]]
        yy, xx = (gy[m] - 0.5).astype(int), (gx[m] - 0.5).astype(int)
        upd = zz[m] > zb[yy, xx]
        if not upd.any():
            continue
        uvp = w0[m][upd, None] * vt[ft[t, 0]] + w1[m][upd, None] * vt[ft[t, 1]] + w2[m][upd, None] * vt[ft[t, 2]]
        tx = np.clip((uvp[:, 0] * (tw - 1)).astype(int), 0, tw - 1)
        ty = np.clip(((1 - uvp[:, 1]) * (th - 1)).astype(int), 0, th - 1)
        zb[yy[upd], xx[upd]] = zz[m][upd]
        img[yy[upd], xx[upd]] = tex[ty, tx]
    return img


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    v, f, vt, ft, tex = load_usdz(src, out / "_usdz")
    img = write_obj(out, v, f, vt, ft, tex)
    ext = v.max(0) - v.min(0)
    print(f"{len(v)} đỉnh, {len(f)} tam giác, kích thước {ext.round(3)} (đơn vị USD = m), tex {img.shape}")
    views = [render(v, f, vt, ft, img, a) for a in (0, 90, 180, 270)]
    cv2.imwrite(str(out / "views.png"), np.hstack(views))
    print("➔", out)


if __name__ == "__main__":
    main()
