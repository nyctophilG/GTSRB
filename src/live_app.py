import cv2
import torch
import numpy as np
import urllib.request
from torchvision import transforms
from PIL import Image
import torch.nn as nn
from torchvision import models

# 1. The GTSRB Dictionary
gtsrb_classes = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'No passing for vehicles over 3.5 tons',
    3: 'Right-of-way at intersection',
    4: 'Priority road',
    5: 'Yield',
    6: 'Stop',
    7: 'No vehicles',
    8: 'Vehicles over 3.5 tons prohibited',
    9: 'No entry',
    10: 'General caution',
    11: 'Dangerous curve left',
    12: 'Speed limit (50km/h)',
    13: 'Dangerous curve right',
    14: 'Double curve',
    15: 'Bumpy road',
    16: 'Slippery road',
    17: 'Road narrows on the right',
    18: 'Road work',
    19: 'Traffic signals',
    20: 'Pedestrians',
    21: 'Children crossing',
    22: 'Bicycles crossing',
    23: 'Speed limit (60km/h)',
    24: 'Beware of ice/snow',
    25: 'Wild animals crossing',
    26: 'End of all speed and passing limits',
    27: 'Turn right ahead',
    28: 'Turn left ahead',
    29: 'Ahead only',
    30: 'Go straight or right',
    31: 'Go straight or left',
    32: 'Keep right',
    33: 'Keep left',
    34: 'Speed limit (70km/h)',
    35: 'Roundabout mandatory',
    36: 'End of no passing',
    37: 'End of no passing by veh > 3.5 tons',
    38: 'Speed limit (80km/h)',
    39: 'End of speed limit (80km/h)',
    40: 'Speed limit (100km/h)',
    41: 'Speed limit (120km/h)',
    42: 'No passing'
}

def load_model():
    """Initializes ResNet18 and loads our trained weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 43)
    
    # Load the weights we saved earlier!
    model.load_state_dict(torch.load("../saved_models/gtsrb_resnet18_84acc.pth", map_location=device))
    model = model.to(device)
    model.eval() # Set to evaluation mode
    return model, device

def main():
    print("Loading AI Model...")
    model, device = load_model()
    
    print("Intercepting Raw Wi-Fi Video Stream...")
    # Make sure this matches your iPhone's IP exactly
    stream_url = 'http://192.168.1.140:4747/video'
    stream = urllib.request.urlopen(stream_url)
    bytes_data = bytes()

    print("Custom Decoder Active! Press 'q' to quit.")

    last_valid_sign = "Waiting for sign..."
    last_valid_confidence = 0.0

    while True:
        # 1. Read the raw byte data from the Wi-Fi stream
        bytes_data += stream.read(4096)
        
        # 2. Hunt for the JPEG "Magic Numbers"
        a = bytes_data.find(b'\xff\xd8') # Start of JPEG
        b = bytes_data.find(b'\xff\xd9') # End of JPEG
        
        if a != -1 and b != -1:
            # 3. Extract the exact JPEG image bytes
            jpg = bytes_data[a:b+2]
            bytes_data = bytes_data[b+2:] # Clear the processed bytes
            
            # 4. Decode the bytes into an OpenCV image array
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            
            if frame is None:
                continue

            # --- FROM HERE DOWN IS YOUR EXACT SAME INFERENCE CODE ---
            h, w, _ = frame.shape
            
            # Define Region of Interest (ROI)
            box_size = 300  
            x1 = int((w - box_size) / 2)
            y1 = int((h - box_size) / 2)
            x2 = x1 + box_size
            y2 = y1 + box_size

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, "Place Sign Inside Box", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            roi = frame[y1:y2, x1:x2]
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

            pil_img = Image.fromarray(rgb_roi)
            input_tensor = preprocess(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                confidence, predicted_idx = torch.max(probabilities, 0)
                
            label_idx = predicted_idx.item()
            confidence_score = confidence.item() * 100
            current_sign_name = gtsrb_classes[label_idx]

            # --- NEW: The Memory Update Logic ---
            # We ONLY overwrite the memory if the model is extremely confident (80%+)
            if confidence_score > 80:
                last_valid_sign = current_sign_name
                last_valid_confidence = confidence_score

            # --- NEW: The Stable Drawing Logic ---
            # Always draw the black background block so the text is highly readable
            cv2.rectangle(frame, (10, 20), (700, 60), (0, 0, 0), -1)

            # We always draw from the memory, completely ignoring single-frame errors
            if last_valid_confidence > 0:
                display_text = f"{last_valid_sign} ({last_valid_confidence:.1f}%)"
                cv2.putText(frame, display_text, (15, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                # This only shows at the very beginning before any sign is detected
                cv2.putText(frame, "Waiting for sign...", (15, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            cv2.imshow('Traffic Sign Recognition App', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()