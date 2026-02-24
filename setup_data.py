"""
Setup script for COCO val2017 dataset.

Steps:
1. Download val2017.zip
2. Extract to val2017/
3. Remove zip file
"""
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


DATA_URL = "http://images.cocodataset.org/zips/val2017.zip"
ZIP_PATH = Path("val2017.zip")
EXTRACT_DIR = Path("val2017")


def download_dataset() -> None:
    if ZIP_PATH.exists():
        print("Zip file already exists, skipping download.")
        return

    print("Downloading val2017...")
    urlretrieve(DATA_URL, ZIP_PATH)
    print("Download completed.")


def extract_dataset() -> None:
    if EXTRACT_DIR.exists():
        print("val2017 directory already exists, skipping extraction.")
        return

    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(".")
    print("Extraction completed.")


def cleanup() -> None:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print("Removed zip file.")


def main() -> None:
    download_dataset()
    extract_dataset()
    cleanup()
    print("Dataset setup completed.")


if __name__ == "__main__":
    main()
