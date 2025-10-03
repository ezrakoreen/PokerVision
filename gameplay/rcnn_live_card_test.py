import torch
import torchvision
import cv2
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn


# Load your trained model
checkpoint = torch.load('card_fasterrcnn_epoch15_full.pth', map_location=torch.device('cpu'))

model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=53)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Set the device
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# COCO-style labels or your custom labels
CLASS_NAMES = [
    'background',
    '2c', '2d', '2h', '2s',
    '3c', '3d', '3h', '3s',
    '4c', '4d', '4h', '4s',
    '5c', '5d', '5h', '5s',
    '6c', '6d', '6h', '6s',
    '7c', '7d', '7h', '7s',
    '8c', '8d', '8h', '8s',
    '9c', '9d', '9h', '9s',
    'Tc', 'Td', 'Th', 'Ts',
    'Jc', 'Jd', 'Jh', 'Js',
    'Qc', 'Qd', 'Qh', 'Qs',
    'Kc', 'Kd', 'Kh', 'Ks',
    'Ac', 'Ad', 'Ah', 'As'
]

# Open webcam
cap = cv2.VideoCapture(0)  # Use 0 for webcam or 'video.mp4' for a file

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 10 != 0:  # Skip 2 out of every 3 frames
        continue

    # Convert to tensor and normalize
    frame = cv2.resize(frame, (640, 480))
    #frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    # Draw boxes and labels
    for box, score, label in zip(prediction['boxes'], prediction['scores'], prediction['labels']):
        if score > 0.7:  # adjust threshold as needed
            box = box.int().cpu().numpy()
            label_name = CLASS_NAMES[label]
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(frame, f"{label_name}: {score:.2f}", (box[0], box[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    cv2.imshow('Playing Card Detection', frame)

    # Exit with ESC
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
