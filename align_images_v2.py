from ultralytics import YOLO
import cv2
import os
import glob
import numpy as np

# Configuration
INPUT_DIR = "fotos_invitados"
OUTPUT_DIR = "fotos_invitados_aligned_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load Pose model
print("Loading YOLOv8-Pose model...")
model = YOLO('yolov8n-pose.pt') 

def get_crop_coordinates(img_w, img_h, center_x, center_y, crop_size):
    """
    Calculates the top-left (x1, y1) coordinates for a square crop of `crop_size`,
    centered at (center_x, center_y), ensuring it stays within image boundaries.
    """
    half_size = crop_size // 2
    
    # Calculate desired top-left corner
    x1 = center_x - half_size
    y1 = center_y - half_size
    
    # Clamp x1
    if x1 < 0:
        x1 = 0
    elif x1 + crop_size > img_w:
        x1 = img_w - crop_size
        
    # Clamp y1
    if y1 < 0:
        y1 = 0
    elif y1 + crop_size > img_h:
        y1 = img_h - crop_size
        
    x2 = x1 + crop_size
    y2 = y1 + crop_size
    
    return int(x1), int(y1), int(x2), int(y2)

def process_images():
    image_files = glob.glob(os.path.join(INPUT_DIR, "*.*"))
    total_files = len(image_files)
    print(f"Found {total_files} images to process.")
    
    for idx, file_path in enumerate(image_files):
        filename = os.path.basename(file_path)
        basename, ext = os.path.splitext(filename)
        
        # Skip non-image files
        if ext.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            continue
            
        print(f"Processing ({idx+1}/{total_files}): {filename}")
        
        # Read image
        image = cv2.imread(file_path)
        if image is None:
            print(f"Could not read {file_path}")
            continue
        
        h, w = image.shape[:2]
        min_dim = min(w, h)
        
        # Zoom factor: 
        # Using 85% of the shortest side allows us 15% wiggle room
        crop_size = int(min_dim * 0.85)
        
        # Run inference
        results = model(image, classes=[0], verbose=False) # class 0 is person
        
        center_x, center_y = w // 2, h // 2
        
        # Check if any person/pose detected
        if results and len(results[0].keypoints) > 0:
            # Get keypoints (N, 17, 3) or similar
            # .xy gives (N, 17, 2), .conf gives (N, 17)
            # We want the data from the 'main' person.
            
            # Identify main person by box area
            boxes = results[0].boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            best_person_idx = np.argmax(areas)
            
            # Access keypoint data safely
            # Note: ultralytics API changes sometimes. 
            # results[0].keypoints.xy is typically (N, 17, 2)
            # results[0].keypoints.conf is (N, 17) or None within the object
            
            # Using .data which is (N, 17, 3) usually [x, y, conf]
            keypoints_data = results[0].keypoints.data.cpu().numpy()
            
            if len(keypoints_data) > best_person_idx:
                person_kpts = keypoints_data[best_person_idx]
                
                # Index 0 is Nose
                nose_x, nose_y, nose_conf = person_kpts[0]
                
                if nose_conf > 0.5:
                    center_x = int(nose_x)
                    center_y = int(nose_y)
                else:
                    # Fallback to shoulders
                    # 5=left, 6=right
                    lx, ly, lc = person_kpts[5]
                    rx, ry, rc = person_kpts[6]
                    if lc > 0.3 and rc > 0.3:
                        center_x = int((lx + rx) / 2)
                        center_y = int((ly + ry) / 2)
                    else:
                        # Fallback to bbox center
                        bx1, by1, bx2, by2 = boxes[best_person_idx]
                        center_x = int((bx1 + bx2) / 2)
                        center_y = int((by1 + by2) / 2)

        # Calculate Crop logic
        x1, y1, x2, y2 = get_crop_coordinates(w, h, center_x, center_y, crop_size)
        
        cropped_image = image[y1:y2, x1:x2]
        
        # Save
        new_filename = f"{basename}_Center.jpg" # Force jpg
        save_path = os.path.join(OUTPUT_DIR, new_filename)
        cv2.imwrite(save_path, cropped_image)

if __name__ == "__main__":
    try:
        process_images()
    except Exception as e:
        print(f"An error occurred: {e}")
