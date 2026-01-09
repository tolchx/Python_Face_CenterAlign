# OpenCv FaceAlign

This project contains a set of tools to automate the extraction of images from PDF files and process them using AI to align and center faces.

## Features

- **PDF Extraction**: Extracts images linked in a PDF file (e.g., guest lists) and names them according to a specific code column.
- **Smart Cropping (V1)**: Uses YOLOv8 (Object Detection) to detect people and crop the image to a 1:1 square, keeping the person centered.
- **Face-Focused Alignment (V2)**: Uses YOLOv8-Pose (Keypoint Detection) to identify facial features (nose) and precisely center the crop on the face. Includes intelligent zoom to handle various framing compositions.

## Prerequisites

- Python 3.8+
- [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8)
- OpenCV
- pdfplumber

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd OpenCv_FaceAlign
   ```

2. Install dependencies:
   ```bash
   pip install opencv-python ultralytics pdfplumber requests numpy
   ```

## Usage

### 1. Extract Images from PDF

The `extract_images.py` script reads `lista.pdf`, finds image links associated with codes in the first column, and downloads them.

```bash
python extract_images.py
```
- **Input**: `lista.pdf`
- **Output**: `fotos_invitados/` (folder containing downloaded images)

### 2. Auto-Align Images (Person Centered)

The `align_images.py` script uses standard object detection to center the crop on the main person detected in the image.

```bash
python align_images.py
```
- **Input**: `fotos_invitados/`
- **Output**: `fotos_invitados_aligned/`

### 3. Auto-Align Images V2 (Face Focused)

The `align_images_v2.py` script is improved to focus specifically on the face (nose keypoint). It applies a slight zoom (85% crop) to ensure optimal centering for portraits.

```bash
python align_images_v2.py
```
- **Input**: `fotos_invitados/`
- **Output**: `fotos_invitados_aligned_v2/`

## Models
The scripts will automatically download the required YOLOv8 models (`yolov8n.pt` and `yolov8n-pose.pt`) on the first run.

## License
[MIT](LICENSE)
