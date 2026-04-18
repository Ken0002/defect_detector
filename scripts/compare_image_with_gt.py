# compare_image_with_gt.py
import argparse
import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import torch
import lpips


# ----------------------------
# Utilities
# ----------------------------
def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)

    # alpha -> composite on black
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.zeros_like(bgr, dtype=np.float32)
        img = (bgr * a + bg * (1.0 - a)).astype(np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def center_crop_to_common(a: np.ndarray, b: np.ndarray):
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    h = min(ha, hb)
    w = min(wa, wb)

    def crop(img):
        hh, ww = img.shape[:2]
        y0 = (hh - h) // 2
        x0 = (ww - w) // 2
        return img[y0:y0 + h, x0:x0 + w]

    return crop(a), crop(b)


def grad_mag(gray_u8: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def chroma_diff_lab(a_bgr: np.ndarray, b_bgr: np.ndarray) -> np.ndarray:
    lab1 = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    da = lab1[:, :, 1] - lab2[:, :, 1]
    db = lab1[:, :, 2] - lab2[:, :, 2]
    return np.sqrt(da * da + db * db)


def robust_norm01(x: np.ndarray, hi_q: float = 99.99, eps: float = 1e-6) -> np.ndarray:
    """
    Robust normalization that still works when differences are extremely sparse
    (e.g., a thin red line < 0.5% pixels).

    Strategy:
      - low = 0 (do NOT cut off sparse defects)
      - high = percentile(hi_q); if high is ~0, fall back to max
    """
    x = x.astype(np.float32)
    lo = 0.0
    hi = float(np.percentile(x, hi_q))
    mx = float(x.max())
    if hi < eps:
        hi = mx
    if hi < eps:
        return np.zeros_like(x, dtype=np.float32)
    x = np.clip(x, lo, hi)
    return x / (hi + eps)



def compute_psnr(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    a = a_bgr.astype(np.float32)
    b = b_bgr.astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0:
        return float("inf")
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def compute_ssim_gray(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    g1 = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
    return float(ssim(g1, g2, data_range=255))


# ----------------------------
# LPIPS (needs same size)
# We'll compute LPIPS on the common-cropped images (no resizing, only crop).
# ----------------------------
class LPIPSEngine:
    def __init__(self, net: str = "alex"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = lpips.LPIPS(net=net).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def distance(self, a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
        a = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        b = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        a = a * 2.0 - 1.0
        b = b * 2.0 - 1.0
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return float(self.model(ta, tb).item())


# ----------------------------
# Sliding window defect scoring
# ----------------------------
def sliding_scores(heat01: np.ndarray, win: int, stride: int, patch_q: float = 99.5):
    """
    Return:
      - max_patch_score
      - p99_patch_score
    Patch score uses high-percentile inside patch (NOT mean),
    so thin lines won't be diluted.
    """
    H, W = heat01.shape[:2]
    scores = []

    for y in range(0, max(1, H - win + 1), stride):
        for x in range(0, max(1, W - win + 1), stride):
            patch = heat01[y:y + win, x:x + win]
            if patch.shape[0] != win or patch.shape[1] != win:
                continue
            scores.append(float(np.percentile(patch, patch_q)))

    if not scores:
        v = float(np.percentile(heat01, patch_q))
        return v, v

    scores = np.array(scores, dtype=np.float32)
    return float(scores.max()), float(np.percentile(scores, 99.0))



def build_heatmap(a_bgr: np.ndarray, b_bgr: np.ndarray):
    """
    Combined defect heatmap in [0,1]:
      - chroma diff (Lab a/b): catches red line
      - gradient diff: catches scratches/extra lines
      - luma diff: catches blocks
    """
    g1 = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)

    lum = np.abs(g1.astype(np.float32) - g2.astype(np.float32))
    gd = np.abs(grad_mag(g1) - grad_mag(g2))
    cd = chroma_diff_lab(a_bgr, b_bgr)

    lum01 = robust_norm01(lum, hi_q=99.99)
    gd01  = robust_norm01(gd,  hi_q=99.99)
    cd01  = robust_norm01(cd,  hi_q=99.99)

    # Slightly favor chroma for your "red thin line" case
    heat01 = 0.55 * cd01 + 0.35 * gd01 + 0.10 * lum01
    heat01 = np.clip(heat01, 0.0, 1.0)

    return heat01, {
        "lum_p999": float(np.percentile(lum, 99.9)),
        "grad_p999": float(np.percentile(gd, 99.9)),
        "chroma_p999": float(np.percentile(cd, 99.9)),
        "heat_p999": float(np.percentile(heat01, 99.9)),
    }



def estimate_color_shift_simple(ref_bgr: np.ndarray, cand_bgr: np.ndarray):
    """
    Simple global color shift score: mean absolute difference in Lab chroma on low-gradient background.
    This is NOT calibration; it's just a 'how much color shifted' indicator.
    """
    g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    gm = grad_mag(g)
    bg = (gm < 8.0).astype(np.uint8)

    lab_r = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_c = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    da = np.abs(lab_r[:, :, 1] - lab_c[:, :, 1])
    db = np.abs(lab_r[:, :, 2] - lab_c[:, :, 2])

    m = bg.astype(bool)
    if m.sum() < 100:
        return float(np.mean(da + db) / 255.0)

    return float(np.mean((da[m] + db[m]) / 255.0))


def decide(ver_patch_max: float, ver_patch_p99: float, color_shift: float,
           defect_max_th: float, defect_p99_th: float, color_th: float):
    """
    3-class decision:
      - DEFECT if localized anomaly is strong (max / p99 patch mean)
      - else COLOR_SHIFT if global color shift is large
      - else OK
    """
    if (ver_patch_max >= defect_max_th) or (ver_patch_p99 >= defect_p99_th):
        return "DEFECT"
    if color_shift >= color_th:
        return "COLOR_SHIFT"
    return "OK"


def save_heatmap(heat01: np.ndarray, out_path: str):
    heat_u8 = (heat01 * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    cv2.imwrite(out_path, heat_bgr)
    return heat_bgr


def save_overlay(cand_bgr: np.ndarray, heat_bgr: np.ndarray, out_path: str, alpha: float = 0.45):
    cand = cand_bgr.astype(np.float32)
    heat = heat_bgr.astype(np.float32)
    out = np.clip(cand * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--lpips_net", choices=["alex", "vgg"], default="alex")

    # sliding window params (defaults tuned for UI screenshots)
    ap.add_argument("--win", type=int, default=96, help="window size in pixels")
    ap.add_argument("--stride", type=int, default=48, help="stride (overlap if stride < win)")

    # thresholds (defaults aimed to: catch small localized defects; keep tv as COLOR_SHIFT)
    ap.add_argument("--defect_max_th", type=float, default=0.30, help="max patch mean threshold")
    ap.add_argument("--defect_p99_th", type=float, default=0.18, help="p99 patch mean threshold")
    ap.add_argument("--color_th", type=float, default=0.003, help="global color shift threshold")

    ap.add_argument("--out_heat", default=None, help="save heatmap (colormap) png")
    ap.add_argument("--out_overlay", default=None, help="save overlay png")
    ap.add_argument("--overlay_alpha", type=float, default=0.45)
    args = ap.parse_args()

    ref0 = load_bgr(args.ref)
    cand0 = load_bgr(args.cand)

    # no resize; crop to common center area if needed
    ref, cand = center_crop_to_common(ref0, cand0)

    # metrics
    ssim_g = compute_ssim_gray(ref, cand)
    psnr = compute_psnr(ref, cand)

    lp_engine = LPIPSEngine(net=args.lpips_net)
    lp = lp_engine.distance(ref, cand)

    # heatmap + patch scoring
    heat01, stats = build_heatmap(ref, cand)
    patch_max, patch_p99 = sliding_scores(heat01, win=args.win, stride=args.stride)

    color_shift = estimate_color_shift_simple(ref, cand)

    v = decide(
        ver_patch_max=patch_max,
        ver_patch_p99=patch_p99,
        color_shift=color_shift,
        defect_max_th=args.defect_max_th,
        defect_p99_th=args.defect_p99_th,
        color_th=args.color_th,
    )

    # output paths
    if args.out_heat is None:
        base = os.path.splitext(os.path.basename(args.cand))[0]
        args.out_heat = f"{base}.heat.png"
    if args.out_overlay is None:
        base = os.path.splitext(os.path.basename(args.cand))[0]
        args.out_overlay = f"{base}.overlay.png"

    heat_bgr = save_heatmap(heat01, args.out_heat)
    save_overlay(cand, heat_bgr, args.out_overlay, alpha=args.overlay_alpha)

    # print
    psnr_str = "inf" if np.isinf(psnr) else f"{psnr:.3f}"
    print(f"Verdict: {v}")
    print(f"SSIM(gray): {ssim_g:.6f}")
    print(f"LPIPS({args.lpips_net}): {lp:.6f}")
    print(f"PSNR: {psnr_str} dB")
    print(f"ColorShift: {color_shift:.6f}")
    print(f"Heat_p99.9: {stats['heat_p999']:.6f}")
    print(f"PatchMean max: {patch_max:.6f}")
    print(f"PatchMean p99: {patch_p99:.6f}")
    print(f"Grad_p99.9: {stats['grad_p999']:.3f} | Chroma_p99.9: {stats['chroma_p999']:.3f} | Luma_p99.9: {stats['lum_p999']:.3f}")
    print(f"Saved heatmap: {args.out_heat}")
    print(f"Saved overlay: {args.out_overlay}")


if __name__ == "__main__":
    main()
