import os
import xml.etree.ElementTree as ET
from collections import Counter

# Set this to your annotation directory
ANNOTATIONS_DIR = "dataset/train/labels"  # e.g., "data/Annotations"

# Counter for class occurrences
class_counts = Counter()

# Loop through all XML files
for filename in os.listdir(ANNOTATIONS_DIR):
    if not filename.endswith(".xml"):
        continue
    filepath = os.path.join(ANNOTATIONS_DIR, filename)
    tree = ET.parse(filepath)
    root = tree.getroot()

    for obj in root.findall('object'):
        class_name = obj.find('name').text
        class_counts[class_name] += 1

# Print results
print("Class Occurrence Counts:")
for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
    print(f"{cls}: {count}")
