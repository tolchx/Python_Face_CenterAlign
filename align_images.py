from ultralytics import YOLO
import cv2
import os
import glob
import numpy as np

# Configuration
INPUT_DIR = "fotos_invitados"
OUTPUT_DIR = "fotos_invitados_aligned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')  # will download on first run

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
        
        # Skip non-image files roughly
        if ext.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            continue
            
        print(f"Processing ({idx+1}/{total_files}): {filename}")
        
        # Read image
        image = cv2.imread(file_path)
        if image is None:
            print(f"Could not read {file_path}")
            continue
        
        h, w = image.shape[:2]
        crop_size = min(w, h)
        
        # Run inference
        results = model(image, classes=[0], verbose=False) # class 0 is person
        
        center_x, center_y = w // 2, h // 2
        detection_type = "Image Center"
        
        # Check if any person detected
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            # Find largest person by area
            max_area = 0
            best_box = None
            
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    best_box = xyxy
            
            if best_box is not None:
                detection_type = "Person Detected"
                bx1, by1, bx2, by2 = best_box
                
                # Person center
                p_cx = (bx1 + bx2) / 2
                p_cy = (by1 + by2) / 2
                
                # Handling "Close up" vs "Full Body"
                # If the person box is very tall relative to width ( > 2:1), 
                # and takes up a lot of height, the "center" is the belly button.
                # For a portrait crop, we might prefer slightly higher (chest/face level).
                # But for a general "center the person", the bbox center is the safest default.
                
                # Refinement: If image is tall (portrait) and person fills it, 
                # bias slightly upwards to include face more likely than feet?
                # The user said: "keeping the person in the center".
                center_x = int(p_cx)
                center_y = int(p_cy)
                
                # Experimental Check:
                # If we detect it's a "portrait" (face close up), YOLO box is just the face/shoulders?
                # YOLO usually detects full visible body.
                # If we want to align face specifically if it's a close up:
                # We could run a face detector crop.
                # But let's stick to valid person centering first as it solves 90% cases.
                
        # Calculate Crop logic
        x1, y1, x2, y2 = get_crop_coordinates(w, h, center_x, center_y, crop_size)
        
        cropped_image = image[y1:y2, x1:x2]
        
        # Save
        new_filename = f"{basename}_Center.jpg" # Force jpg
        save_path = os.path.join(OUTPUT_DIR, new_filename)
        cv2.imwrite(save_path, cropped_image)
        # print(f"  -> {detection_type}. Saved.")

if __name__ == "__main__":
    process_images()
