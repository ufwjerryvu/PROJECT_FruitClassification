import os
import shutil
from pathlib import Path
import random

def split_dataset(source_dir='../train', output_train='../train_split', 
                 output_val='../validation', train_ratio=0.8, seed=42):
    """
    Split dataset into train and validation maintaining class distribution
    """
    random.seed(seed)
    
    source_path = Path(source_dir)
    train_path = Path(output_train)
    val_path = Path(output_val)
    
    train_path.mkdir(parents=True, exist_ok=True)
    val_path.mkdir(parents=True, exist_ok=True)
    
    class_folders = sorted([f for f in source_path.iterdir() if f.is_dir()])
    
    print("="*70)
    print("SPLITTING DATASET")
    print("="*70)
    print(f"Source: {source_path}")
    print(f"Train output: {train_path}")
    print(f"Val output: {val_path}")
    print(f"Split ratio: {train_ratio:.0%} train, {1-train_ratio:.0%} validation")
    print(f"\nFound {len(class_folders)} classes\n")
    
    total_train = 0
    total_val = 0
    
    for class_folder in class_folders:
        class_name = class_folder.name
        
        (train_path / class_name).mkdir(exist_ok=True)
        (val_path / class_name).mkdir(exist_ok=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        images = [f for f in class_folder.iterdir() 
                 if f.is_file() and f.suffix in image_extensions]
        
        random.shuffle(images)
        
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        print(f"{class_name:.<25} Total: {len(images):>3} | Train: {len(train_images):>3} | Val: {len(val_images):>3}")
        
        for img in train_images:
            shutil.copy2(img, train_path / class_name / img.name)
        
        for img in val_images:
            shutil.copy2(img, val_path / class_name / img.name)
        
        total_train += len(train_images)
        total_val += len(val_images)
    
    print("\n" + "="*70)
    print("SPLIT COMPLETE!")
    print("="*70)
    print(f"Total training images: {total_train}")
    print(f"Total validation images: {total_val}")
    print(f"Total images: {total_train + total_val}")
    print(f"\nActual split: {total_train/(total_train+total_val):.1%} train, {total_val/(total_train+total_val):.1%} val")
    print("\nNext steps:")
    print("1. Rename folders:")
    print(f"   mv {output_train} ../train")
    print(f"   (validation folder already named correctly)")
    print("2. Run training: python train.py --cuda")

if __name__ == "__main__":
    print("\nThis will create NEW folders for train/validation split")
    print("The original ../train folder will NOT be modified. Need to rename.")
    response = input("\nProceed? (yes/no): ")
    
    if response.lower() in ['yes', 'y']:
        split_dataset()
    else:
        print("Cancelled.")