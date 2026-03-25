# Dự Án Huấn Luyện Và Suy Luận YOLO

Workspace này chứa dữ liệu, model và script để:

- Huấn luyện YOLO trên bộ dữ liệu biển báo
- Đánh giá model bằng tập validation/test
- Chạy suy luận trên ảnh, video, webcam
- Chuyển model từ định dạng `.pt` sang `.onnx`

## Cấu Trúc Chính

- `test_model.py`: Script test model trên dataset, ảnh, video, webcam.
- `chuyendoi.py`: Script chuyển đổi model `.pt` sang `.onnx`.
- `dapyolo11.ipynb`, `kk.ipynb`: Notebook thử nghiệm.
- `best.pt`, `yolo11m.pt`, `yolo26n.pt`: Trọng số model YOLO.
- `best.onnx`: Model ONNX đã xuất.
- `archive/`: Dữ liệu gốc (images, labels, classes).
- `result/`: Dữ liệu đã chia và file cấu hình train.
- `result/data.yaml`: Cấu hình dataset (train/val/test, số lớp, tên lớp).
- `runs/detect/`: Kết quả train/val/predict do Ultralytics tạo.

## Yêu Cầu Môi Trường

- Python 3.9 trở lên
- Gói cần thiết:
  - `ultralytics`
  - `opencv-python`

Cài nhanh:

```bash
pip install ultralytics opencv-python
```

## Huấn Luyện YOLO

### 1) Train bằng lệnh YOLO CLI

Ví dụ train từ model nền `yolo11m.pt` với cấu hình hiện có:

```bash
yolo detect train data=result/data.yaml model=yolo11m.pt epochs=100 imgsz=640 batch=16
```

Nếu máy yếu hoặc thiếu VRAM, giảm `batch` (ví dụ 8 hoặc 4).

### 2) Đánh giá model sau train

```bash
yolo detect val data=result/data.yaml model=runs/detect/train/weights/best.pt
```

### 3) Suy luận nhanh bằng CLI

```bash
yolo detect predict model=runs/detect/train/weights/best.pt source=path/to/image_or_video
```

Kết quả thường nằm trong thư mục `runs/detect/predict*`.

## Test Model Bằng Script

### 1) Validation trên dataset

```bash
python test_model.py --data result/data.yaml
```

### 2) Test trên 1 ảnh

```bash
python test_model.py --image path/to/image.jpg
```

Ảnh kết quả sẽ lưu thành `result.jpg`.

### 3) Test trên video

```bash
python test_model.py --video path/to/video.mp4
```

### 4) Test webcam

```bash
python test_model.py --webcam
```

Nhấn `q` để thoát chế độ webcam.

## Chuyển Đổi PT Sang ONNX

### Mặc định

```bash
python chuyendoi.py
```

Lệnh trên sẽ chuyển từ `best.pt` sang `best.onnx`.

### Tuỳ chỉnh tham số

```bash
python chuyendoi.py --input best.pt --output best.onnx --imgsz 640 --opset 12 --dynamic
```

## Thông Tin Dataset Hiện Tại

- File cấu hình: `result/data.yaml`
- Số lớp (`nc`): 52
- Đường dẫn dữ liệu trong YAML:
  - Train: `train/images`
  - Validation: `valid/images`
  - Test: `test/images`

## Lỗi Thường Gặp Và Cách Khắc Phục

### 1) Lỗi không tìm thấy thư viện `ultralytics`

Triệu chứng:
- `ModuleNotFoundError: No module named 'ultralytics'`

Cách xử lý:

```bash
pip install ultralytics
```

### 2) Lỗi đường dẫn dataset trong `data.yaml`

Triệu chứng:
- YOLO báo không tìm thấy ảnh hoặc nhãn

Cách xử lý:
- Kiểm tra lại `path` trong `result/data.yaml`
- Đảm bảo tồn tại các thư mục `train/images`, `valid/images`, `test/images`
- Đảm bảo nhãn `.txt` khớp tên file ảnh

### 3) Lỗi thiếu bộ nhớ GPU (CUDA out of memory)

Triệu chứng:
- Train dừng với lỗi OOM

Cách xử lý:
- Giảm `batch` (16 -> 8 -> 4)
- Giảm `imgsz` (640 -> 512 hoặc 416)
- Dùng model nhỏ hơn (ví dụ `yolo26n.pt`)

### 4) Kết quả nhận diện kém

Nguyên nhân phổ biến:
- Dữ liệu chưa đủ đa dạng
- Label sai định dạng YOLO
- Số epoch chưa đủ hoặc quá ít dữ liệu

Cách xử lý:
- Soát lại label và class id
- Tăng chất lượng dữ liệu/augmentation
- Train thêm epoch và theo dõi mAP, precision, recall

## Quy Trình Gợi Ý

1. Chuẩn hóa dữ liệu trong `archive/` hoặc `result/`.
2. Kiểm tra nhanh cấu trúc `result/data.yaml`.
3. Train bằng YOLO CLI.
4. Đánh giá bằng `yolo detect val` hoặc `test_model.py --data`.
5. Suy luận thử ảnh/video/webcam.
6. Xuất ONNX bằng `chuyendoi.py` để triển khai.
