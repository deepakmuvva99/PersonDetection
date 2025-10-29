import os
import zipfile
import urllib.request
from tqdm import tqdm

# Directory setup
BASE_DIR = "data/coco2017"
os.makedirs(BASE_DIR, exist_ok=True)

# URLs for COCO 2017 Keypoints dataset
urls = {
    "train_images": "http://images.cocodataset.org/zips/train2017.zip",
    "val_images": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
}

def download_file(url, dest):
    """Download file with progress bar."""
    if os.path.exists(dest):
        print(f"✅ {dest} already exists, skipping download.")
        return
    print(f"⬇️  Downloading {url.split('/')[-1]} ...")
    with urllib.request.urlopen(url) as response, open(dest, 'wb') as out_file:
        file_size = int(response.getheader('Content-Length'))
        block_size = 8192
        with tqdm(total=file_size, unit='B', unit_scale=True, desc=dest) as pbar:
            while True:
                data = response.read(block_size)
                if not data:
                    break
                out_file.write(data)
                pbar.update(len(data))

def extract_zip(zip_path, extract_to):
    """Extract ZIP file."""
    print(f"📦 Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"✅ Extracted to {extract_to}")

def prepare_coco():
    # Step 1: Download all files
    for name, url in urls.items():
        dest = os.path.join(BASE_DIR, url.split('/')[-1])
        download_file(url, dest)

    # Step 2: Extract
    extract_zip(os.path.join(BASE_DIR, "train2017.zip"), BASE_DIR)
    extract_zip(os.path.join(BASE_DIR, "val2017.zip"), BASE_DIR)
    extract_zip(os.path.join(BASE_DIR, "annotations_trainval2017.zip"), BASE_DIR)

    print("\n✅ COCO 2017 dataset is ready at:", os.path.abspath(BASE_DIR))
    print("📁 Structure:")
    print("""
    data/coco2017/
    ├── train2017/        # training images
    ├── val2017/          # validation images
    └── annotations/
        ├── person_keypoints_train2017.json
        └── person_keypoints_val2017.json
    """)

if __name__ == "__main__":
    prepare_coco()
