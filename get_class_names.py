"""
Utility script to extract class names from the dataset structure.
Run this to get the correct class order for the model.
"""
import os
from pathlib import Path

def get_class_names_from_dataset(train_dir='Data/train'):
    """Extract class names from dataset directory structure"""
    train_path = Path(train_dir)
    if not train_path.exists():
        print(f"Error: {train_dir} not found")
        return []
    
    class_names = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
    return class_names

if __name__ == '__main__':
    classes = get_class_names_from_dataset()
    print(f"Found {len(classes)} classes:")
    print("\nCLASS_NAMES = [")
    for i, cls in enumerate(classes):
        comma = "," if i < len(classes) - 1 else ""
        print(f"    '{cls}'{comma}")
    print("]")

