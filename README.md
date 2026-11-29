# Nhận diện đối tượng bằng YOLOv8

Đồ án Nhóm 12 môn Xử lý ảnh và thị giác máy tính. Ứng dụng Streamlit dùng YOLOv8m để phát hiện đối tượng trong ảnh JPG, JPEG, PNG và khung hình camera. Kết quả gồm khung bao, tên lớp và điểm tin cậy. Camera hỗ trợ chọn hướng gốc, lật trái–phải và xoay 180°. Khi có MoGe-2, ứng dụng hiện thêm độ sâu ước lượng ở vùng tâm khung bao.

## Chạy trên Windows

Clone repo hoặc tải **Code → Download ZIP**, giải nén rồi mở PowerShell trong thư mục chứa `app.py`. Dùng Python 3.12 để tạo môi trường mới. Trọng số `models/yolov8m.pt` đã có trong repo.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Trình duyệt mở ứng dụng tại `http://localhost:8501`. Ứng dụng chọn CUDA khi PyTorch nhận thiết bị, hoặc chạy bằng CPU. Để dùng GPU NVIDIA, cài bản PyTorch tương thích theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/).

Nhánh độ sâu cần thư viện MoGe và trọng số [moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal). Xem [hướng dẫn cài MoGe](https://github.com/microsoft/MoGe). Webcam vẫn nhận diện bằng YOLOv8m nếu ứng dụng không nạp được MoGe.

## Dữ liệu và trọng số

- Dataset tham chiếu: [COCO 2017 Detection](https://docs.ultralytics.com/datasets/detect/coco).
- Mô hình: [YOLOv8m do Ultralytics phát hành](https://github.com/ultralytics/assets/releases/tag/v8.4.0). Repo chứa bản trọng số nguyên gốc tại `models/yolov8m.pt`, với SHA-256 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`.
- Mã nguồn và giấy phép của mô hình: [Ultralytics](https://github.com/ultralytics/ultralytics) và [AGPL-3.0 của Ultralytics](models/LICENSE-Ultralytics.txt).

Nhóm dùng trọng số đã huấn luyện trên COCO để suy luận. Quá trình chạy ứng dụng chỉ cần trọng số và ảnh hoặc khung camera cần nhận diện.
