import argparse
from ultralytics import YOLO
import cv2

def run_detection(model_name, image_path, output_path):
    model = YOLO(f"{model_name}.pt")
    
    results = model.predict(source=image_path, save=False)

    result_image = results[0].plot()
    cv2.imwrite(output_path, result_image)
    
    print(f"Detection complete! Result saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 detection on an image.")
    parser.add_argument("--model", type=str, default="yolov8n")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--out", type=str, default="result.png")
    args = parser.parse_args()

    run_detection(args.model, args.image, args.out)


