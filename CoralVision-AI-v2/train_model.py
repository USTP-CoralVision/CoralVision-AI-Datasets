import os
import multiprocessing
import torch
from ultralytics import YOLO


def main() -> None:
    """Entrypoint for training. Required on Windows to avoid multiprocessing spawn errors."""
    # Verify the data.yaml path
    data_yaml_path = 'data.yaml'
    if not os.path.exists(data_yaml_path):
        print(f"Error: data.yaml not found at '{data_yaml_path}'. Ensure the file is in the correct directory.")
        return

    # Load a pretrained YOLOv11 model; Ultralytics will download if not found
    # NOTE: correct filename is 'yolo11n.pt' (no 'v'). A local copy exists in this folder.
    print("Loading YOLO model 'yolo11n.pt'...")
    model = YOLO('yolo11n.pt')

    # Train the model
    print("Starting training...")
    # Select device: use GPU 0 if available, else CPU
    selected_device = '0' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
    print(f"Using device: {selected_device}")

    # On Windows, the DataLoader uses spawn; guard above is required. Optionally reduce workers for stability.
    results = model.train(
        data=data_yaml_path,
        epochs=300,
        imgsz=640,
        device=selected_device,
        workers=2,
    )


if __name__ == '__main__':
    # Required on Windows when using multiprocessing (e.g., PyTorch DataLoader)
    multiprocessing.freeze_support()
    main()
