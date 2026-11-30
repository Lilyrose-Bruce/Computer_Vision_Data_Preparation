import os
import cv2
import albumentations as A
from tqdm import tqdm

class Augmentor:
    def __init__(self, target_count):
        self.target_count = target_count

        self.aug_pipeline = A.Compose([
            A.RandomRotate90(p=0.3),
            A.HorizontalFlip(p=0.3),

            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30,val_shift_limit=20),
                A.RandomGamma(gamma_limit=(80, 120)),
                A.RandomToneCurve(scale=0.3)
            ], p=0.5),
            
            A.OneOf([
                A.GaussianBlur(blur_limit=(3,7)),
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1,0.3))
            ], p=0.4),
        
            A.OneOf([
                A.RandomFog(),
                A.RandomShadow(),
                A.RandomSunFlare()
            ], p=0.4),
            
            A.CoarseDropout(max_holes=8,max_height=32,max_width=32,p=0.3)
        ])

    def augment_image(self, img_path, output_path, num_augmentations):
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        augmented_images = []

        for i in range(num_augmentations):
            augmented = self.aug_pipeline(image=image)
            aug_img = augmented["image"]

            aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

            base_name = os.path.basename(img_path)
            name_without_ext = os.path.splitext(base_name)[0]
            ext = os.path.splitext(base_name)[1]
            
            aug_filename = f"{name_without_ext}_aug{i+1}{ext}"
            aug_path = os.path.join(output_path, aug_filename)
            
            cv2.imwrite(aug_path, aug_img_bgr)
            augmented_images.append(aug_path)

        return augmented_images


def balance_dataset(data_dir, target_count):
    class_counts = {}
    class_paths = {}

    augmentor = Augmentor(target_count=target_count)
    augmentation_stats = {}

    for class_name in os.listdir(data_dir):
        class_path_dir = os.path.join(data_dir, class_name)

        if not os.path.isdir(class_path_dir):
            continue

        images = [f for f in os.listdir(class_path_dir)
                  if f.lower().endswith(('.jpg','.jpeg','.png'))]
            
        class_counts[class_name] = len(images)
        class_paths[class_name] = class_path_dir

    print(" Current class distribution:")
    for class_name, count in sorted(class_counts.items(), key=lambda x:x[1]):
        print(f"{class_name}: {count} images")

    print(f"Target: {target_count} images per class")

            

    for class_name, current_count in class_counts.items():
        if current_count >= target_count:
            print(f"{class_name}: Meets target, has {current_count} images")

            augmentation_stats[class_name] = {"original": current_count, "augmented": 0, "final": current_count}
            continue

        needed = target_count - current_count


        augmentations_per_images = (needed//current_count) + 1

        print(f"{class_name}: {current_count} -> {target_count} (needs {needed} more)")

        class_path = class_paths[class_name]
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        augmented_count = 0

        pbar = tqdm(images, desc = f"Augmenting {class_name}")

        for img_file in pbar:
            img_path = os.path.join(class_path, img_file)

            augs_for_this = max(1, (needed - augmented_count)// (len(images) - images.index(img_file)))
            augs_for_this = min(augs_for_this, augmentations_per_images)

            if augs_for_this > 0:
                augmented = augmentor.augment_image(img_path, class_path, num_augmentations=augs_for_this)
                augmented_count += len(augmented)
                pbar.set_postfix({"augmented": augmented_count, "needed":needed})

            if augmented_count >= needed:
                break
            
        final_count = current_count + augmented_count
        augmentation_stats[class_name] = {
            'original': current_count,
            'augmented': augmented_count,
            'final': final_count
        }
        
        print(f"Added {augmented_count} images, final count: {final_count}")

    # Print summary
    print("📊 AUGMENTATION SUMMARY")
    
    total_original = 0
    total_final = 0
    
    for class_name, stats in augmentation_stats.items():
        print(f"\n{class_name}:")
        print(f"  Original: {stats['original']:4d} images")
        print(f"  Augmented: {stats['augmented']:4d} images")
        print(f"  Final: {stats['final']:4d} images")
        
        total_original += stats['original']
        total_final += stats['final']
    
   
    print(f"TOTAL ORIGINAL: {total_original} images")
    print(f"TOTAL FINAL: {total_final} images")
    print(f"TOTAL AUGMENTED: {total_final - total_original} images")
    
    return augmentation_stats

if __name__ == "__main__":
    # Configuration
    STD_DIR = "C:/Users/ADMIN/Projects/Data_Farm/pest_and_disease/data/standardized"
    TARGET_COUNT = 1000  # Target images per class
    
    print("🔄 BALANCING DATASET WITH AUGMENTATION")
    print("="*60)
    print(f"Target: {TARGET_COUNT} images per class")
    
    # Preview what will happen
    print("\n🔍 Analyzing current distribution...")
    current_counts = {}
    for class_name in os.listdir(STD_DIR):
        class_path = os.path.join(STD_DIR, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            current_counts[class_name] = count
    
    print("\nClasses needing augmentation:")
    for class_name, count in sorted(current_counts.items()):
        if count < TARGET_COUNT:
            needed = TARGET_COUNT - count
            print(f"  {class_name}: {count} → {TARGET_COUNT} (needs {needed})")
    
    # Ask for confirmation
    response = input("\n✅ Proceed with augmentation? (yes/no): ")
    
    if response.lower() == 'yes':
        stats = balance_dataset(STD_DIR, TARGET_COUNT)
        
        print("\n" + "="*60)
        print("✨ DATASET BALANCING COMPLETE!")
        print("Your data is now ready for annotation with balanced classes")
    else:
        print("❌ Augmentation cancelled")