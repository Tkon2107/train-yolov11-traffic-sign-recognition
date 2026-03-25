"""
Script để test model YOLO - Kiểm tra độ chính xác
"""
from ultralytics import YOLO
import cv2
import os

def test_model_on_dataset(model_path, data_yaml=None):
    """
    Test model trên dataset validation
    """
    print("Đang load model...")
    model = YOLO(model_path)
    
    # Hiển thị thông tin model
    print(f"\nThông tin model: {model_path}")
    print(f"Classes: {model.names}")
    
    if data_yaml:
        # Test với dataset (cần file data.yaml)
        print("\n--- Đang chạy validation trên dataset ---")
        metrics = model.val(data=data_yaml)
        
        print(f"\nmAP50-95: {metrics.box.map:.4f}")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP75: {metrics.box.map75:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
    else:
        print("\nKhông có data.yaml - Bỏ qua validation test")
    
    return model

def test_on_image(model, image_path):
    """
    Test model trên 1 ảnh
    """
    print(f"\n--- Test trên ảnh: {image_path} ---")
    results = model(image_path)
    
    # In kết quả
    for r in results:
        print(f"\nPhát hiện {len(r.boxes)} objects:")
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"  - {model.names[cls]}: {conf:.2%} confidence")
    
    # Lưu kết quả
    results[0].save("result.jpg")
    print("Đã lưu kết quả vào result.jpg")
    
    return results

def test_on_video(model, video_path):
    """
    Test model trên video
    """
    print(f"\n--- Test trên video: {video_path} ---")
    results = model(video_path, stream=True)
    
    for i, r in enumerate(results):
        if i % 30 == 0:  # Print mỗi 30 frames
            print(f"Frame {i}: Phát hiện {len(r.boxes)} objects")
    
    print("Đã xử lý xong video")

def main():
    model_path = "best.pt"
    
    print("="*60)
    print("CHƯƠNG TRÌNH TEST MODEL YOLO")
    print("="*60)
    
    # Load model
    model = test_model_on_dataset(model_path, data_yaml=None)
    
    print("\n" + "="*60)
    print("HƯỚNG DẪN SỬ DỤNG:")
    print("="*60)
    print("\n1. Test với dataset validation (cần file data.yaml):")
    print("   python test_model.py --data data.yaml")
    print("\n2. Test với ảnh:")
    print("   python test_model.py --image path/to/image.jpg")
    print("\n3. Test với video:")
    print("   python test_model.py --video path/to/video.mp4")
    print("\n4. Test với webcam:")
    print("   python test_model.py --webcam")
    
    # Ví dụ: Uncomment phần code bạn muốn dùng
    
    # # Test trên ảnh (nếu có ảnh test)
    # if os.path.exists("test_image.jpg"):
    #     test_on_image(model, "test_image.jpg")
    
    # # Test trên webcam
    # print("\n--- Test trên webcam (nhấn 'q' để thoát) ---")
    # results = model(0, stream=True)  # 0 = webcam
    # for r in results:
    #     # Hiển thị frame
    #     pass

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test YOLO model')
    parser.add_argument('--data', type=str, help='Path to data.yaml file')
    parser.add_argument('--image', type=str, help='Path to test image')
    parser.add_argument('--video', type=str, help='Path to test video')
    parser.add_argument('--webcam', action='store_true', help='Test on webcam')
    
    args = parser.parse_args()
    
    model_path = "best.pt"
    model = YOLO(model_path)
    
    print(f"Model classes: {model.names}")
    
    if args.data:
        # Validation test
        print("\nRunning validation...")
        metrics = model.val(data=args.data)
        print(f"\nmAP50-95: {metrics.box.map:.4f}")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
    
    elif args.image:
        # Test on image
        results = model(args.image)
        results[0].save("result.jpg")
        print(f"Detected {len(results[0].boxes)} objects. Saved to result.jpg")
    
    elif args.video:
        # Test on video
        results = model(args.video)
        print("Video processing completed")
    
    elif args.webcam:
        # Test on webcam
        results = model(0, stream=True)
        for r in results:
            cv2.imshow('YOLO', r.plot())
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()
    
    else:
        # Just show model info
        print("\nModel loaded successfully!")
        print("Use --help to see usage options")
