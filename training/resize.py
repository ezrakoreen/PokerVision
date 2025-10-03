import os
import xml.etree.ElementTree as ET
from PIL import Image

# INPUTS
input_img_dir = 'images'
input_ann_dir = 'labels'
output_img_dir = 'images1'
output_ann_dir = 'labels1'
target_size = (480, 640)  # (width, height)

os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_ann_dir, exist_ok=True)

def resize_image_and_annotation(img_path, ann_path, output_img_path, output_ann_path):
    with Image.open(img_path) as img:
        original_width, original_height = img.size
        resized_img = img.resize(target_size, Image.ANTIALIAS)
        resized_img.save(output_img_path)

    scale_x = target_size[0] / original_width
    scale_y = target_size[1] / original_height

    tree = ET.parse(ann_path)
    root = tree.getroot()

    # Update size tag
    size = root.find('size')
    size.find('width').text = str(target_size[0])
    size.find('height').text = str(target_size[1])

    # Update bounding boxes
    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        xmin = int(int(bbox.find('xmin').text) * scale_x)
        ymin = int(int(bbox.find('ymin').text) * scale_y)
        xmax = int(int(bbox.find('xmax').text) * scale_x)
        ymax = int(int(bbox.find('ymax').text) * scale_y)

        bbox.find('xmin').text = str(xmin)
        bbox.find('ymin').text = str(ymin)
        bbox.find('xmax').text = str(xmax)
        bbox.find('ymax').text = str(ymax)

    tree.write(output_ann_path)

# Process all images
for filename in os.listdir(input_img_dir):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        name_wo_ext = os.path.splitext(filename)[0]
        img_path = os.path.join(input_img_dir, filename)
        ann_path = os.path.join(input_ann_dir, name_wo_ext + '.xml')

        output_img_path = os.path.join(output_img_dir, filename)
        output_ann_path = os.path.join(output_ann_dir, name_wo_ext + '.xml')

        if os.path.exists(ann_path):
            resize_image_and_annotation(img_path, ann_path, output_img_path, output_ann_path)
            print(f"Resized: {filename}")
        else:
            print(f"Warning: No annotation found for {filename}")
