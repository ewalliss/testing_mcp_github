#!/usr/bin/env python3
"""
Simple YOLO Object Detection Script
Uses YOLOv8 for real-time object detection on images, videos, or webcam
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def detect_objects(source, model_name='yolov8n.pt', conf=0.25, save=True):
    """
    Perform object detection using YOLO

    Args:
        source: Path to image/video or 0 for webcam
        model_name: YOLO model to use (yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.)
        conf: Confidence threshold for detections
        save: Whether to save results
    """
    model = YOLO(model_name)

    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        project='runs/detect',
        name='exp'
    )

    for result in results:
        boxes = result.boxes
        print(f"\nDetected {len(boxes)} objects:")
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = result.names[cls]
            print(f"  - {class_name}: {conf:.2f}")

    return results


def main():
    parser = argparse.ArgumentParser(description='YOLO Object Detection')
    parser.add_argument('source', type=str, help='Path to image/video or 0 for webcam')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLO model (default: yolov8n.pt)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save detection results')

    args = parser.parse_args()

    print(f"Running YOLO detection on: {args.source}")
    print(f"Model: {args.model}")
    print(f"Confidence threshold: {args.conf}")

    detect_objects(
        source=args.source,
        model_name=args.model,
        conf=args.conf,
        save=not args.no_save
    )

    print("\nDetection complete!")
    if not args.no_save:
        print("Results saved to: runs/detect/exp/")


if __name__ == '__main__':
    main()
