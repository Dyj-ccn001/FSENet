import os
import subprocess


dataset_folder = 'test_dataset'
output_folder = 'metadata' 

os.makedirs(output_folder, exist_ok=True)

for root, dirs, files in os.walk(dataset_folder):
    if 'blur_raw' in dirs:
        blur_raw_folder = os.path.join(root, 'blur_raw')

        
        dng_files = [f for f in os.listdir(blur_raw_folder) if f.lower().endswith('.dng')]

        for dng_file in dng_files:
            dng_path = os.path.join(blur_raw_folder, dng_file)

            
            relative_path = os.path.relpath(root, dataset_folder)  
            metadata_folder = os.path.join(output_folder, relative_path)
            os.makedirs(metadata_folder, exist_ok=True)  

            output_file = os.path.join(metadata_folder, f"{os.path.splitext(dng_file)[0]}_original.txt")

            with open(output_file, 'w') as f:
                subprocess.run(['exiftool', dng_path], stdout=f)

            print(f"Metadata for {dng_file} saved to {output_file}")
