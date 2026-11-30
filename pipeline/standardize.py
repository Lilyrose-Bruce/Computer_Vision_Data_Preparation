import os
import shutil
import pandas as pd
from pathlib import Path
import hashlib
from datetime import datetime
import re
import csv

def filename_contains_class(filename, class_name):
    # remove extension
    name = os.path.splitext(filename)[0]

    name_norm = re.sub(r'[^a-z0-9]', '', name.lower())
    class_norm = re.sub(r'[^a-z0-9]', '', class_name.lower())

    return class_norm in name_norm

def detect_naming_pattern(filename):
    # Remove extension
    name = os.path.splitext(filename)[0]
    
    patterns = {
        'numbers_only': r'^\d+$',
        'classname_number': r'^[a-zA-Z]+_\d+$',
        'random_string': r'^[a-f0-9]{10,}$',  
        'date_format': r'\d{4}-\d{2}-\d{2}',  
        'camera_upload': r'^(IMG|DSC|PIC)_?\d+',  
        "text_number": r"^[a-zA-Z]+\d+$",
        "text_parenthesis_number": r"^[a-zA-Z]+\(\d+\)$",
    }

    for pattern_name, pattern_regex in patterns.items():
        if re.search(pattern_regex, name, re.IGNORECASE):
            return pattern_name
    
    return 'other'

def standardize_dataset(raw_dir, output_dir, log_callback=None):
    """
    Standardize filenames in raw_dir into output_dir.

    log_callback: optional callable(str). Called with each log line.
                  Falls back to print() when None.
    """
    def log(msg):
        if log_callback:
            log_callback(msg)
        else:
            print(msg)

    os.makedirs(output_dir, exist_ok=True)

    stats = {
        'total_images': 0,
        'renamed': 0,
        'skipped': 0,
        'classes': {},
        'mappings': []
    }

    log("=" * 60)
    log(f"STANDARDIZING: {raw_dir}")
    log(f"OUTPUT       : {output_dir}")
    log("=" * 60)

    for class_name in sorted(os.listdir(raw_dir)):
        class_path = os.path.join(raw_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        log(f"\n[CLASS] {class_name}")

        class_output_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_output_dir, exist_ok=True)

        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            images.extend(Path(class_path).glob(ext))
        images = sorted(images)

        stats['classes'][class_name] = {
            'total': len(images),
            'renamed': 0,
            'patterns': {}
        }

        log(f"  Found {len(images)} image(s)")

        for idx, img_path in enumerate(images, 1):
            original_name = img_path.name

            if filename_contains_class(original_name, class_name):
                pattern = "contains_classname"
            else:
                pattern = detect_naming_pattern(original_name)

            stats['classes'][class_name]['patterns'][pattern] = \
                stats['classes'][class_name]['patterns'].get(pattern, 0) + 1

            extension = img_path.suffix.lower()
            new_filename = f"{class_name}_{idx:04d}{extension}"
            dest_path = os.path.join(class_output_dir, new_filename)

            if not os.path.exists(dest_path):
                shutil.copy2(img_path, dest_path)

            stats['mappings'].append({
                "class": class_name,
                "original": original_name,
                "new": new_filename
            })
            stats['classes'][class_name]['renamed'] += 1
            stats['total_images'] += 1
            stats['renamed'] += 1

            # Log every image — the callback throttles in the UI if needed
            log(f"  [{idx:>4}/{len(images)}] {original_name:30} → {new_filename}")

        log(f"  ✓ {stats['classes'][class_name]['renamed']} images standardized")

    # ---- Summary ----
    log("\n" + "=" * 60)
    log("STANDARDIZATION SUMMARY")
    log("=" * 60)
    log(f"Total classes processed: {len(stats['classes'])}")
    log(f"Total images           : {stats['total_images']}")
    for class_name, cs in stats['classes'].items():
        log(f"\n  {class_name}: {cs['total']} images")
        for pattern, count in cs['patterns'].items():
            log(f"    • {pattern}: {count}")

    mapping_file = save_mapping_file(stats, output_dir)
    log(f"\nMapping file saved to: {mapping_file}")

    return stats

def save_mapping_file(stats, output_dir):
    mapping_file = os.path.join(output_dir, f"filename_mapping_{datetime.now().strftime('%Y%m%d')}.csv")
    
    with open(mapping_file, 'w', newline='', encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(['class', 'original_filename', 'new_filename'])
        
        for item in stats['mappings']:
            writer.writerow([
                item['class'],
                item['original'],
                item['new']
            ])
    return mapping_file

def preview_changes(raw_dir, num_examples=5):
    print("\nPREVIEW OF CHANGES (first few images per class)")
    
    
    for class_name in sorted(os.listdir(raw_dir))[:3]:  # Show first 3 classes
        class_path = os.path.join(raw_dir, class_name)
        if not os.path.isdir(class_path):
            continue
            
        print(f"\nClass: {class_name}")
        
        # Get first few images
        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            images.extend(Path(class_path).glob(ext))
        
        for idx, img_path in enumerate(sorted(images)[:num_examples], 1):
            original = img_path.name
            new = f"{class_name}_{idx:04d}{img_path.suffix.lower()}"
            
            if filename_contains_class(original, class_name):
                pattern = "contains_classname"
            else:
                pattern = detect_naming_pattern(original)
            
            print(f"  {original:40} → {new:30} (pattern: {pattern})")

if __name__ == "__main__":
    # Configuration
    RAW_DIR = "C:/Users/ADMIN/Projects/Data_Farm/pest_and_disease/data/raw"         
    STD_DIR = "C:/Users/ADMIN/Projects/Data_Farm/pest_and_disease/data/standardized"   
    
    print("STANDARDIZING RAW DATA")
    
    # Preview first
    preview_changes(RAW_DIR)
    
    # Ask for confirmation
    response = input("\nProceed with standardization? (yes/no): ")
    
    if response.strip().lower() in ['yes','y']:
        # Run standardization
        stats = standardize_dataset(RAW_DIR, STD_DIR)
        
        print("STANDARDIZATION COMPLETE!")
        print(f"Your standardized data is ready at: {STD_DIR}")
    else:
        print("Standardization cancelled")