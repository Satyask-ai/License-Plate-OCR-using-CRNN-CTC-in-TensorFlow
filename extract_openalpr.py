import zipfile
import os

# Path to the zip file (located in SAME folder)
zip_path = "openalpr.zip"

# Folder to extract contents into
extract_folder = "openalpr_extracted"

# Create the folder if not exists
os.makedirs(extract_folder, exist_ok=True)

# Extract ZIP
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_folder)

print("Extraction completed! Files are in:", extract_folder)
