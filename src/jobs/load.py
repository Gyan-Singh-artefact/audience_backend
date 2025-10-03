from dotenv import load_dotenv

load_dotenv()

import os
from tqdm import tqdm
from google.cloud import storage
from src.constants import BUCKET_NAME_TRAINIG_DATA, BASE_PATH
from src.helpers.logging import get_logger

# Instantiate logger
logger = get_logger()

try:
    # Initialize the storage client
    client = storage.Client()

    # Get the bucket
    bucket = client.bucket(BUCKET_NAME_TRAINIG_DATA)

    # Get all files in the folder
    blobs = bucket.list_blobs()
    blobs = [blob for blob in blobs]

    # Get the local path (the first blob is the folder itself)
    local_path = os.path.join(BASE_PATH, "data")

    # Create local directories if they don't exist
    os.makedirs(local_path, exist_ok=True)

    # Download all files
    # - we skip the first blob as it is the folder itself
    for blob in tqdm(blobs):
        # Construct the full local file path
        rel_path = blob.name
        local_file_path = os.path.join(local_path, rel_path)

        # Download file
        blob.download_to_filename(local_file_path)
        logger.info(f"Downloaded {blob.name} to {local_file_path}")
    logger.info("All files downloaded successfully.")

except Exception as e:
    logger.error("Failed to download files. Exception: %s", e, exc_info=True)
