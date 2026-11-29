import os
import sys
import streamlit as st
import cv2
import time
import threading
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🎯",
    layout="wide"
)

ten_tieng_viet = {
    0: "Con Nguoi", 1: "Xe dap", 2: "O to", 3: "Xe may", 4: "May bay",
    5: "Xe buyt", 6: "Tau hoa", 7: "Xe tai", 8: "Thuyen", 9: "Den giao thong",
    10: "Tru cuu hoa", 11: "Bien bao dung", 12: "May tinh tien do xe", 13: "Ghe bang",
    14: "Chim", 15: "Meo", 16: "Cho", 17: "Ngua", 18: "Cuu", 19: "Bo",
    20: "Voi", 21: "Gau", 22: "Ngua van", 23: "Huou cao co", 24: "Ba lo",
    25: "O / Du", 26: "Tui xach", 27: "Ca vat", 28: "Va li", 29: "Dia nem",
    30: "Van truot tuyet", 31: "Van truot tuyet dia hinh", 32: "Bong the thao",
    33: "Dieu", 34: "Gay bong chay", 35: "Gang tay bong chay", 36: "Van truot",
    37: "Van luot song", 38: "Vot tennis", 39: "Chai", 40: "Ly ruou vang",
    41: "Coc", 42: "Nia", 43: "Dao", 44: "Muong", 45: "Bat", 46: "Chuoi",
    47: "Tao", 48: "Banh sandwich", 49: "Cam", 50: "Bong cai xanh", 51: "Ca rot",
    52: "Banh mi xuc xich", 53: "Banh pizza", 54: "Banh donut", 55: "Banh kem",
    56: "Ghe", 57: "Ghe sofa", 58: "Cay trong trong chau", 59: "Giuong",
    60: "Ban an", 61: "Bon cau", 62: "Tivi", 63: "May tinh xach tay",
    64: "Chuot may tinh", 65: "Dieu khien tu xa", 66: "Ban phim", 67: "Dien thoai",
    68: "Lo vi song", 69: "Lo nuong", 70: "May nuong banh mi", 71: "Bon rua",
    72: "Tu lanh", 73: "Sach", 74: "Dong ho", 75: "Binh hoa", 76: "Keo",
    77: "Gau bong", 78: "May say toc", 79: "Ban chai danh rang"
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_model(ten_model):
    return YOLO(ten_model)


@st.cache_resource
def load_moge_cached(ten_moge):
    # Nếu trước đó đã cài moge vào thư mục .venv thì tự động nạp thêm đường dẫn này
    thu_muc_goc = os.path.dirname(os.path.abspath(__file__))
    venv_site = os.path.join(thu_muc_goc, ".venv", "Lib", "site-packages")
    if os.path.isdir(venv_site) and venv_site not in sys.path:
        sys.path.append(venv_site)

    from moge.model.v2 import MoGeModel
    return MoGeModel.from_pretrained(ten_moge).to(DEVICE).eval()


def trich_xuat_boxes(ket_qua, model_names, depth_map=None):
    """Tách dữ liệu box; nếu có depth_map (chế độ camera) thì tính thêm khoảng cách (m)"""
    danh_sach = []
    if depth_map is not None:
        h, w = depth_map.shape

    for box in ket_qua.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        do_tin_cay = float(box.conf[0])
        ten = ten_tieng_viet.get(class_id, model_names[class_id])

        if depth_map is not None:
            cx = int(np.clip((x1 + x2) // 2, 0, w - 1))
            cy = int(np.clip((y1 + y2) // 2, 0, h - 1))

            vung_tam = depth_map[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]
            vung_hop_le = vung_tam[np.isfinite(vung_tam)]

            if vung_hop_le.size > 0:
                khoang_cach_m = float(np.median(vung_hop_le))
                nhan = f"{ten} ({do_tin_cay:.0%}) - {khoang_cach_m:.2f}m"
            else:
                nhan = f"{ten} ({do_tin_cay:.0%})"
        else:
            nhan = f"{ten} {do_tin_cay:.0%}"

        danh_sach.append((x1, y1, x2, y2, nhan))
    return danh_sach


def ve_ket_qua_nhanh(frame_bgr, danh_sach_boxes):
    chieu_rong_anh = frame_bgr.shape[1]

    for x1, y1, x2, y2, nhan in danh_sach_boxes:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

        (w, h), _ = cv2.getTextSize(nhan, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        vi_tri_y = max(h + 6, y1)
        # Giữ nhãn nằm gọn trong khung hình, tránh bị cắt mất số mét ở mép phải
        vi_tri_x = max(0, min(x1, chieu_rong_anh - w - 6))

        cv2.rectangle(
            frame_bgr,
            (vi_tri_x, vi_tri_y - h - 6),
            (vi_tri_x + w + 6, vi_tri_y),
            (0, 255, 0),
            -1
        )
        cv2.putText(
            frame_bgr,
            nhan,
            (vi_tri_x + 3, vi_tri_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
    return frame_bgr


st.title("YOLO Object Detection")
st.caption(f"Thiết bị đang chạy: **{DEVICE.upper()}**")

st.sidebar.header("Cấu hình nhận diện")

che_do = st.sidebar.selectbox(
    "Chọn chế độ",
    ["Nhận diện camera", "Nhận diện hình ảnh"]
)

ten_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolov8m.pt")
st.sidebar.write("Mô hình nhận diện: **YOLOv8m**")

model = load_model(ten_model)

conf = st.sidebar.slider("Độ tin cậy", 0.1, 1.0, 0.35, 0.05)

imgsz = st.sidebar.selectbox(
    "Kích thước ảnh đầu vào AI",
    [320, 416, 640],
    index=0
)

# ==========================================
# NHÁNH 1: NHẬN DIỆN HÌNH ẢNH (GIỮ NGUYÊN)
# ==========================================
if che_do == "Nhận diện hình ảnh":
    st.subheader("Nhận diện hình ảnh")
    tep = st.file_uploader("Tải hình ảnh lên", type=["jpg", "jpeg", "png"])

    if tep is not None:
        anh = Image.open(tep).convert("RGB")
        cot1, cot2 = st.columns(2)

        with cot1:
            st.image(anh, caption="Hình ảnh gốc", use_container_width=True)

        if st.button("Bắt đầu nhận diện"):
            with st.spinner("Đang nhận diện..."):
                ket_qua = model.predict(
                    source=anh,
                    conf=conf,
                    imgsz=imgsz,
                    device=DEVICE,
                    verbose=False
                )
                anh_bgr = cv2.cvtColor(np.array(anh), cv2.COLOR_RGB2BGR)
                boxes = trich_xuat_boxes(ket_qua[0], model.names)
                anh_ket_qua_bgr = ve_ket_qua_nhanh(anh_bgr, boxes)
                anh_ket_qua_rgb = cv2.cvtColor(anh_ket_qua_bgr, cv2.COLOR_BGR2RGB)

            with cot2:
                st.image(anh_ket_qua_rgb, caption="Kết quả nhận diện", use_container_width=True)

            st.subheader("Các đối tượng phát hiện được")
            if len(ket_qua[0].boxes) > 0:
                for box in ket_qua[0].boxes:
                    class_id = int(box.cls[0])
                    ten = ten_tieng_viet.get(class_id, model.names[class_id])
                    do_tin_cay = float(box.conf[0])
                    st.write(f"- {ten}: {do_tin_cay:.2%}")
            else:
                st.info("Không phát hiện đối tượng.")

# ==========================================
# NHÁNH 2: NHẬN DIỆN CAMERA + MOGE-2 (ĐA LUỒNG)
# ==========================================
elif che_do == "Nhận diện camera":
    st.subheader("Nhận diện & Đo khoảng cách bằng camera")

    ten_moge = "Ruicheng/moge-2-vitb-normal"
    st.sidebar.write("Mô hình đo khoảng cách: **MoGe-2 (vitb)**")

    huong_camera = {"Hướng gốc": None, "Lật trái–phải": 1, "Xoay 180°": -1}
    lua_chon_huong = st.selectbox("Hướng hình camera", list(huong_camera))
    ma_lat = huong_camera[lua_chon_huong]
    bat_camera = st.checkbox("Bật camera")
    khung_hinh = st.empty()
    thong_tin = st.empty()
    danh_sach_hien_thi = st.empty()

    if bat_camera:
        moge_model = None
        try:
            with st.spinner(f"Đang nạp mô hình {ten_moge}..."):
                moge_model = load_moge_cached(ten_moge)
        except Exception as e:
            st.warning(
                f"Chưa kích hoạt được MoGe-2 ({e}). "
                f"Hãy mở terminal chạy: `\"{sys.executable}\" -m pip install --no-deps https://github.com/EasternJournalist/utils3d/archive/refs/heads/main.zip https://github.com/microsoft/MoGe/archive/refs/heads/main.zip` "
                f"và `\"{sys.executable}\" -m pip install huggingface_hub scipy`"
            )

        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not camera.isOpened():
            st.error("Không thể mở camera.")
        else:
            stop_event = threading.Event()
            lock = threading.Lock()
            trang_thai = {
                "frame": None,
                "boxes": [],
                "ai_san_sang": False,
                "thoi_gian_ai": 0.0,
                "loi_ai": None
            }

            def luong_chay_ai():
                while not stop_event.is_set():
                    with lock:
                        frame_tam = None if trang_thai["frame"] is None else trang_thai["frame"].copy()

                    if frame_tam is None:
                        time.sleep(0.02)
                        continue

                    try:
                        t0 = time.time()
                        # 1. Chạy YOLOv8m
                        ket_qua = model.predict(
                            source=frame_tam,
                            conf=conf,
                            imgsz=imgsz,
                            device=DEVICE,
                            half=(DEVICE == "cuda"),
                            verbose=False
                        )[0]

                        # 2. Chạy MoGe-2
                        depth_map = None
                        if moge_model is not None:
                            frame_rgb = cv2.cvtColor(frame_tam, cv2.COLOR_BGR2RGB)
                            frame_nho = cv2.resize(frame_rgb, (320, 240))
                            input_tensor = torch.tensor(
                                frame_nho / 255.0,
                                dtype=torch.float32,
                                device=DEVICE
                            ).permute(2, 0, 1)

                            with torch.inference_mode():
                                output_moge = moge_model.infer(input_tensor)
                                depth_nho = output_moge["depth"].cpu().numpy()
                                depth_map = cv2.resize(
                                    depth_nho,
                                    (frame_tam.shape[1], frame_tam.shape[0]),
                                    interpolation=cv2.INTER_NEAREST
                                )

                        boxes_moi = trich_xuat_boxes(
                            ket_qua,
                            model.names,
                            depth_map=depth_map
                        )
                        dt = time.time() - t0

                        with lock:
                            trang_thai["boxes"] = boxes_moi
                            trang_thai["ai_san_sang"] = True
                            trang_thai["thoi_gian_ai"] = dt
                    except Exception as err:
                        with lock:
                            trang_thai["loi_ai"] = str(err)
                        time.sleep(0.5)

            worker = threading.Thread(target=luong_chay_ai, daemon=True)
            worker.start()

            thoi_gian_truoc = time.time()

            try:
                while bat_camera:
                    thanh_cong, frame = camera.read()
                    if not thanh_cong:
                        st.error("Không đọc được khung hình từ camera.")
                        break

                    if ma_lat is not None:
                        frame = cv2.flip(frame, ma_lat)

                    with lock:
                        trang_thai["frame"] = frame
                        boxes_hien_tai = list(trang_thai["boxes"])
                        ai_san_sang = trang_thai["ai_san_sang"]
                        thoi_gian_ai = trang_thai["thoi_gian_ai"]
                        loi_ai = trang_thai["loi_ai"]

                    frame_da_ve = ve_ket_qua_nhanh(frame, boxes_hien_tai)

                    _, buffer = cv2.imencode(
                        ".jpg",
                        frame_da_ve,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                    )
                    khung_hinh.image(buffer.tobytes())

                    thoi_gian_hien_tai = time.time()
                    fps = 1.0 / max(thoi_gian_hien_tai - thoi_gian_truoc, 0.0001)
                    thoi_gian_truoc = thoi_gian_hien_tai

                    if loi_ai:
                        thong_tin.warning(f"Lỗi luồng AI: {loi_ai}")
                    elif not ai_san_sang:
                        thong_tin.info(f"Camera đã bật ({fps:.0f} FPS) — Đang khởi động AI đo khoảng cách ở lần chạy đầu, vui lòng đợi vài giây...")
                    else:
                        thong_tin.write(
                            f"**FPS camera:** {fps:.1f} | **Tốc độ cập nhật AI:** {thoi_gian_ai:.2f}s/lần | **Thiết bị:** `{DEVICE.upper()}`"
                        )

                    if boxes_hien_tai:
                        noi_dung = " | ".join([b[4] for b in boxes_hien_tai])
                        danh_sach_hien_thi.success(f"**Đang phát hiện:** {noi_dung}")
                    else:
                        danh_sach_hien_thi.empty()

                    time.sleep(0.01)
            finally:
                stop_event.set()
                camera.release()