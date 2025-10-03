import os
import cv2
import shutil
import xmltodict
import albumentations as A
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import train_test_split
import random
from datetime import datetime, timedelta


# === CONFIG ===
IMAGE_DIR = "images"
ANNOTATION_DIR = "labels"
N_AUGS = 15
VAL_SPLIT = 0.1

AUGMENTED_IMAGE_DIR = "augmented/images"
AUGMENTED_LABEL_DIR = "augmented/labels"
FINAL_OUTPUT_DIR = "card-and-chip-dataset"

# === AUGMENTATION PIPELINE (Realistic Only) ===
transform = A.Compose([
    A.RandomBrightnessContrast(p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.1,
        rotate_limit=15,
        p=0.5
    ),
    A.Affine(shear={"x": (-10, 10), "y": (-10, 10)}, p=0.5),
    A.MotionBlur(p=0.1),
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['category_ids']))

os.makedirs(AUGMENTED_IMAGE_DIR, exist_ok=True)
os.makedirs(AUGMENTED_LABEL_DIR, exist_ok=True)

def load_annotation(xml_path):
    with open(xml_path) as f:
        xml = xmltodict.parse(f.read())
    img_file = xml['annotation']['filename']
    size = xml['annotation']['size']
    objs = xml['annotation'].get('object', [])
    if not isinstance(objs, list):
        objs = [objs]
    bboxes = []
    labels = []
    for obj in objs:
        bbox = obj['bndbox']
        bboxes.append([int(bbox['xmin']), int(bbox['ymin']),
                       int(bbox['xmax']), int(bbox['ymax'])])
        labels.append(obj['name'])
    return img_file, bboxes, labels, xml

def save_pascal_voc(xml_dict, image_name, new_bboxes, new_labels, save_dir):
    annotation = xml_dict.copy()
    annotation['annotation']['filename'] = image_name
    annotation['annotation']['object'] = []
    for label, box in zip(new_labels, new_bboxes):
        obj = {
            'name': label,
            'pose': 'Unspecified',
            'truncated': '0',
            'difficult': '0',
            'bndbox': {
                'xmin': str(int(box[0])),
                'ymin': str(int(box[1])),
                'xmax': str(int(box[2])),
                'ymax': str(int(box[3])),
            }
        }
        annotation['annotation']['object'].append(obj)
    xml_str = xmltodict.unparse(annotation, pretty=True)
    with open(os.path.join(save_dir, image_name.replace(".jpg", ".xml")), 'w') as f:
        f.write(xml_str)

def augment_all_images():
    xml_files = [f for f in os.listdir(ANNOTATION_DIR) if f.endswith('.xml')]
    for xml_file in tqdm(xml_files, desc="Augmenting all images"):
        img_name, bboxes, labels, xml_dict = load_annotation(os.path.join(ANNOTATION_DIR, xml_file))
        image_path = os.path.join(IMAGE_DIR, img_name)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Skipping {img_name}: cannot read image.")
            continue

        # Save original image and label
        orig_name = xml_file.replace('.xml', '_orig.jpg')
        cv2.imwrite(os.path.join(AUGMENTED_IMAGE_DIR, orig_name), image)
        save_pascal_voc(xml_dict, orig_name, bboxes, labels, AUGMENTED_LABEL_DIR)

        for i in range(N_AUGS):
            try:
                transformed = transform(image=image, bboxes=bboxes, category_ids=labels)
                aug_img = transformed['image']
                aug_boxes = transformed['bboxes']
                aug_labels = transformed['category_ids']

                if len(aug_boxes) == 0:
                    continue

                new_name = xml_file.replace('.xml', f'_aug{i}.jpg')
                cv2.imwrite(os.path.join(AUGMENTED_IMAGE_DIR, new_name), aug_img)
                save_pascal_voc(xml_dict, new_name, aug_boxes, aug_labels, AUGMENTED_LABEL_DIR)
            except Exception as e:
                print(f"Error augmenting {xml_file}: {e}")

def split_augmented_set():
    all_aug_images = glob(os.path.join(AUGMENTED_IMAGE_DIR, "*.jpg"))
    random.shuffle(all_aug_images)

    split_index = int(len(all_aug_images) * (1 - VAL_SPLIT))
    train_imgs = all_aug_images[:split_index]
    val_imgs = all_aug_images[split_index:]

    for split, image_list in zip(['train', 'val'], [train_imgs, val_imgs]):
        img_out = os.path.join(FINAL_OUTPUT_DIR, split, "images")
        xml_out = os.path.join(FINAL_OUTPUT_DIR, split, "labels")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(xml_out, exist_ok=True)

        for img_path in image_list:
            xml_path = os.path.join(AUGMENTED_LABEL_DIR, os.path.basename(img_path).replace(".jpg", ".xml"))
            shutil.copy(img_path, os.path.join(img_out, os.path.basename(img_path)))
            shutil.copy(xml_path, os.path.join(xml_out, os.path.basename(xml_path)))

# === RUN ALL ===
augment_all_images()
split_augmented_set()