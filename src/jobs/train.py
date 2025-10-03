from dotenv import load_dotenv

load_dotenv()

import os
from tqdm import tqdm
from datetime import datetime
from src.core.rag import RAG
from src.helpers.utils import load_file
from src.helpers.logging import get_logger
from src.constants import GENIUS_CONFIG_PATH


# Instantiate logger
logger = get_logger()

# Load the configuration file
config = load_file(GENIUS_CONFIG_PATH).get("text2sql").get("params").get("config")
config["vector_store"] = f"theline_chatbot_vector_store_{datetime.now().strftime("%Y_%m_%d_%H_%M_%S")}"

assert (
    config is not None
), "RAG configuration is missing. Added it under 'text2sql' key in the configuration file."

try:
    # Initialize the RAG model
    text2sql = RAG(config)

    logger.info("RAG model initialized successfully.")

    # Train the model
    data_path = config["training"]["data_path"]
    for data_source in tqdm(os.listdir(data_path), desc="Training RAG model:"):
        path = os.path.join(data_path, data_source)
        text2sql.train(path)
    logger.info("RAG model trained successfully.")
except Exception as e:
    logger.error("Failed to train RAG model. Exception: %s", e, exc_info=True)
