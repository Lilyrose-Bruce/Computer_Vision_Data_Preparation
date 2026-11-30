import os
import shutil
from sklearn.model_selection import train_test_split

def split_dataset(raw_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    for disease_class in sorted(os.listdir(raw_dir)):
        class_path = os.path.join(raw_dir, disease_class)
        if not os.path.isdir(class_path):
            continue

        images = [f for f in os.listdir(class_path)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not images:
            continue

        train_val, test = train_test_split(
            images, test_size=test_ratio, random_state=42)
        train, val = train_test_split(
            train_val,
            test_size=val_ratio / (train_ratio + val_ratio),
            random_state=42,
        )

        for split_name, split_images in [
            ('train', train), ('val', val), ('test', test)
        ]:
            split_class_dir = os.path.join(
                output_dir, 'images', split_name, disease_class)
            os.makedirs(split_class_dir, exist_ok=True)
            for img in split_images:
                src = os.path.join(class_path, img)
                dst = os.path.join(split_class_dir, img)   # ← FIXED
                shutil.copy2(src, dst)

        print(f"{disease_class}: {len(train)} train, "
              f"{len(val)} val, {len(test)} test")
    print("Dataset split complete!")

    
"""
if __name__ == "__main__":
    split_dataset(
        raw_dir='C:/Users/ADMIN/Projects/Data_Farm/pest_and_disease/data/standardized',
        output_dir='C:/Users/ADMIN/Projects/Data_Farm/pest_and_disease/data/annotated',
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )       
"""