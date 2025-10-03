import os

# Get the directory of the current file
current_file_path = os.path.abspath(__file__)

# Get the parent directory of the current file
# - this way it will stay the same directory no matter from where we are importing
BASE_PATH = os.path.dirname(os.path.dirname(current_file_path))

# Log files path
LOG_FILES = os.path.join(BASE_PATH, "logs")

# Agent configurations path
GENIUS_CONFIG_PATH = os.path.join(BASE_PATH, "configs", "genius.yml")

# Database configurations path
DATABASE_CONFIG_PATH = os.path.join(BASE_PATH, "configs", "db.yml")

# File containing prompts for each agent
PROMPTS = os.path.join(BASE_PATH, "configs", "prompts.yml")

# Project ID
PROJECT_ID = os.getenv("PROJECT_ID")
POSTGRES_HOST = os.getenv("POSTGRES_HOST")
POSTGRES_PORT = os.getenv("POSTGRES_PORT")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_CORE_DB = os.getenv("POSTGRES_CORE_DB")
POSTGRES_KNOWLEDGE_BASE_DB = os.getenv("POSTGRES_KNOWLEDGE_BASE_DB")


# Data path
DATA_PATH = os.path.join(BASE_PATH, "data")

# Bucket names containing artifacts
## Training data bucket
BUCKET_NAME_TRAINIG_DATA = "theline_insights_generator_training_data"

## Models bucket
BUCKET_NAME_MODELS = "theline_insights_generator_models"

# Chat history source
CHAT_HISTORY_SOURCE = os.getenv("CHAT_HISTORY_SOURCE", "insights")

DEFAULT_LLM_CONFIG = {
    "type": "openai",
    "params": {
        "model": "gpt-4o",
        "temperature": 0,
    },
}
