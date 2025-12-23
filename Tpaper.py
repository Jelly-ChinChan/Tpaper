import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ---------- 工具：Otsu 閾值 ----------
def otsu_threshold(gray_arr: np.ndarray) -> int:
    """
    gray_arr: uint8 0~255
    return: otsu threshold (0~255)
    """
    hist = np.bincount(gray_arr.ravel(), minlength=256).astype(np.float64)
    total = gray_arr.size
    if total == 0:
        return 128

    sum_total = np.dot(np.arange(256), hist)
    sumB = 0.0
    wB = 0.0
    maximum = -1.0
    threshold = 128

    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break

        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF

        between = wB * wF * (mB - mF) ** 2
        if between > maximum:
            maximum = between
            threshold = t
    return int(threshold)

# ---------- 工具：自動抓試紙 ROI（用「非白色像素」找外接框） ----------
def auto_find_roi(img_rgb: Image.Image, white_thr=245, search_top_ratio=0.55):
    """
    white_thr: 視為背景的亮度門檻（越大越嚴格）
    search_top_ratio: 只在影像上方比例範圍內找試紙（避免把下方儀器算進來）
    return: (x0, y0, x1, y1)
    """
    gray = np.array(img_rgb.convert("L"))
    h, w = gray.shape

    y_limit = int(h * search_top_ratio)
    region = gray[:y_limit, :]

    # 非白色像素（可能是試紙/尺/其他物）
    mask = region < white_thr
    ys, xs = np.where(mask)

    if len(xs) < 50:  # 找不到就回傳上半部
        return (0, 0, w, y_limit)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    # 稍微擴張邊界
    pad = int(min(h, w) * 0.01)  # 1% padding
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)

    return (x0, y0, x1, y1)

# ---------- 工具：在 ROI 內計算暗/淺比例 ----------
def dark_light_ratio(img_rgb: Image.Image, roi, use_strip_mask=True, strip_white_thr=245):
    """
    use_strip_mask: True 時，先用「非白色」把 ROI 內背景剔除，再做暗/淺二分
    strip_white_thr: 試紙/物體像素判定門檻（越大越會把淺色也當成背景）
    """
    x0, y0, x1, y1 = roi
    crop = img_rgb.crop((x0, y0, x1, y1))
    gray = np.array(crop.convert("L")).astype(np.uint8)

    if use_strip_mask:
        strip_mask = gray < strip_white_thr  # 只保留非白色（較可能是試紙/尺等）
        valid = gray[strip_mask]
        if valid.size < 100:
            # 退而求其次：整個ROI都算
            strip_mask = np.ones_like(gray, dtype=bool)
            valid = gray.ravel()
    else:
        strip_mask = np.ones_like(gray, dtype=bool)
        valid = gray.ravel()

    t = otsu_threshold(valid.astype(np.uint8))
    dark = (gray <= t) & strip_mask
    light = (gray > t) & strip_mask

    dark_count = int(dark.sum())
    light_count = int(light.sum())
    total = dark_count + light_count

    dark_ratio = dark_count / total if total else 0.0
    light_ratio = light_count / total if total else 0.0

    return {
        "crop_rgb": crop,
        "gray": gray,
        "strip_mask": strip_mask,
        "threshold": t,
        "dark_mask": dark,
        "light_mask": light,
        "dark_count": dark_count,
        "light_count": light_count,
        "dark_ratio": dark_ratio,
        "light_ratio": light_ratio,
    }

# ================= Streamlit UI =================
st.title("🧪試紙暗色/淺色比例分析")
st.write("上傳照片 → 自動抓試紙區域（可滑桿微調）→ 在試紙內計算暗色/淺色像素比例，並顯示分割結果與灰階分布。")

uploaded_file = st.file_uploader("請選擇一張圖片...", type=["jpg", "jpeg", "png", "bmp"])
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="上傳的圖片", use_container_width=True)

    # --- 先自動找 ROI ---
    auto_roi = auto_find_roi(img, white_thr=245, search_top_ratio=0.55)
    x0a, y0a, x1a, y1a = auto_roi
    w, h = img.size

    st.subheader("1) 試紙區域（ROI）設定")
    st.caption("建議先用自動ROI，再用滑桿微調，避免把尺或儀器算進去。")

    col1, col2 = st.columns(2)
    with col1:
        x0 = st.slider("x0", 0, w-1, int(x0a))
        x1 = st.slider("x1", 1, w, int(x1a))
    with col2:
        y0 = st.slider("y0", 0, h-1, int(y0a))
        y1 = st.slider("y1", 1, h, int(y1a))

    if x1 <= x0 + 5 or y1 <= y0 + 5:
        st.error("ROI 太小或設定錯誤，請調整 x/y 範圍。")
        st.stop()

    roi = (x0, y0, x1, y1)
    roi_preview = img.crop(roi)
    st.image(roi_preview, caption="ROI 預覽", use_container_width=True)

    st.subheader("2) 分割參數")
    use_strip_mask = st.checkbox("先把 ROI 內的白色背景剔除（建議打勾）", value=True)
    strip_white_thr = st.slider("背景白色門檻（越高越嚴格剔除白色）", 220, 255, 245)

    result = dark_light_ratio(
        img_rgb=img,
        roi=roi,
        use_strip_mask=use_strip_mask,
        strip_white_thr=strip_white_thr
    )

    st.success(
        f"✅ 暗色比例：**{result['dark_ratio']:.2%}**  |  淺色比例：**{result['light_ratio']:.2%}**  "
        f"(Otsu 閾值 = {result['threshold']})"
    )

    # --- 視覺化：灰階直方圖 + 分割結果 ---
    st.subheader("3) 視覺化結果")

    gray = result["gray"]
    strip_mask = result["strip_mask"]
    valid_pixels = gray[strip_mask]

    fig1, ax1 = plt.subplots(figsize=(8, 3.5))
    ax1.hist(valid_pixels.ravel(), bins=40, edgecolor="black")
    ax1.axvline(result["threshold"], linestyle="--")
    ax1.set_xlabel("Grayscale (0=black, 255=white)")
    ax1.set_ylabel("Count")
    ax1.set_title("Grayscale Histogram (within strip area)")
    st.pyplot(fig1)

    # 分割疊圖：暗色(紅)、淺色(青)
    overlay = np.array(result["crop_rgb"]).copy()
    dark = result["dark_mask"]
    light = result["light_mask"]

    # 直接用顏色覆蓋（不指定透明度會太兇，做半透明混合）
    overlay_dark = overlay.copy()
    overlay_dark[dark] = (255, 0, 0)
    overlay_light = overlay.copy()
    overlay_light[light] = (0, 255, 255)

    alpha = 0.35
    overlay_mix = overlay.astype(np.float32)
    overlay_mix[dark] = (1 - alpha) * overlay_mix[dark] + alpha * np.array([255, 0, 0])
    overlay_mix[light] = (1 - alpha) * overlay_mix[light] + alpha * np.array([0, 255, 255])
    overlay_mix = overlay_mix.clip(0, 255).astype(np.uint8)

    st.image(Image.fromarray(overlay_mix), caption="分割疊圖：暗色=紅，淺色=青（只計入試紙/非白背景）", use_container_width=True)

    # --- 數值摘要 ---
    st.subheader("4) 數值摘要")
    st.write(
        f"- Dark pixels: {result['dark_count']}\n"
        f"- Light pixels: {result['light_count']}\n"
        f"- Total counted: {result['dark_count'] + result['light_count']}"
    )
