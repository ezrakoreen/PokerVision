import os
import xml.etree.ElementTree as ET
from PIL import Image

# === CONFIG ===
BASE_DIR = "card-and-chip-dataset"
SUBSETS = ['train', 'val']

CLASSES = [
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
    'Ac', 'Ad', 'Ah', 'As',
    'white', 'red', 'green', 'blue', 'black'
]
class_to_idx = {name: i for i, name in enumerate(CLASSES)}

def convert_bbox(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[2]) / 2.0 * dw
    y = (box[1] + box[3]) / 2.0 * dh
    w = (box[2] - box[0]) * dw
    h = (box[3] - box[1]) * dh
    return x, y, w, h

for subset in SUBSETS:
    img_dir = os.path.join(BASE_DIR, subset, 'images')
    xml_dir = os.path.join(BASE_DIR, subset, 'labels')
    yolo_dir = os.path.join(BASE_DIR, subset, 'yolo-labels')
    os.makedirs(yolo_dir, exist_ok=True)

    for xml_file in os.listdir(xml_dir):
        if not xml_file.endswith('.xml'):
            continue

        xml_path = os.path.join(xml_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        img_filename = root.find("filename").text
        img_path = os.path.join(img_dir, img_filename)
        if not os.path.exists(img_path):
            print(f"⚠️ Image not found: {img_path}")
            continue

        im = Image.open(img_path)
        w, h = im.size

        label_lines = []
        for obj in root.findall("object"):
            cls = obj.find("name").text
            if cls not in class_to_idx:
                continue
            xmlbox = obj.find("bndbox")
            b = [
                int(xmlbox.find("xmin").text),
                int(xmlbox.find("ymin").text),
                int(xmlbox.find("xmax").text),
                int(xmlbox.find("ymax").text),
            ]
            bb = convert_bbox((w, h), b)
            label_line = f"{class_to_idx[cls]} {' '.join(f'{a:.6f}' for a in bb)}"
            label_lines.append(label_line)

        # Save YOLO .txt
        out_name = os.path.splitext(img_filename)[0] + '.txt'
        out_path = os.path.join(yolo_dir, out_name)
        with open(out_path, 'w') as f:
            f.write('\n'.join(label_lines))