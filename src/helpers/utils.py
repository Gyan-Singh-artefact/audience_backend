from typing import Text, Dict, Union, Any, List, Tuple, Type
from src.constants import PROMPTS
from src.helpers.factory import get_llm_model, get_output_parser
from langchain_core.runnables import Runnable
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers.base import BaseOutputParser
from pandas import DataFrame
from envyaml import EnvYAML
from pydantic import BaseModel, Field, create_model
from importlib import import_module
import hashlib
import sqlparse
import json
import datetime
import random
import uuid
import decimal


def load_file(file_path: Text) -> Dict[Text, Any]:
    """
    Loads and returns the contents of a file based on its extension.

    Args:
        file_path (Text): The path to the file to be loaded. Supported formats are .yaml, .yml, .json, and .txt.

    Returns:
        Dict: The contents of the file if it is a YAML or JSON file.
        str: The contents of the file if it is a text file.

    Raises:
        ValueError: If the file format is not supported.

    Notes:
        - For .yaml and .yml files, the function uses `envyaml.EnvYAML` to load the contents.
        - For .json files, the function uses the `json` module to load the contents.
        - For .txt files, the function reads and returns the contents as a string.
    """
    if file_path.endswith(".yaml") or file_path.endswith(".yml"):
        return EnvYAML(file_path, strict=False)
    elif file_path.endswith(".json"):
        with open(file_path, encoding="utf-8") as f:
            file = json.load(f)
        return file
    else:
        raise ValueError("Invalid config file format. Must be a YAML or JSON file.")


def is_valid_sql(sql: Text) -> bool:
    """
    Check if the given SQL statement is a valid SELECT statement.

    Parameters:
    sql (Text): The SQL statement to be validated.

    Returns:
    bool: True if the SQL statement is a valid SELECT statement, False otherwise.
    """
    parsed = sqlparse.parse(sql)

    for statement in parsed:
        if statement.get_type() == "SELECT":
            return True

    return False


def load_llm_from_config(config: Dict[Text, Any]) -> Union[BaseChatModel, Runnable]:
    """
    This function loads a language model (LLM) from a given configuration dictionary.
    It uses the LLMModelFactory to create an LLM instance based on the provided configuration.
    If the configuration contains 'structured_output' details, it dynamically imports the specified module and class,
    and applies the structured output to the LLM instance.

    Parameters:
    config (Dict[Text, Any]): A dictionary containing the configuration details for the LLM.
        The dictionary should contain keys such as 'model_name', 'model_kwargs', and optionally 'structured_output'.
        The 'structured_output' key should contain another dictionary with 'module' and 'class' keys.

    Returns:
    Union[BaseChatModel, Runnable]: The loaded LLM instance, either as a BaseChatModel or Runnable.
        If 'structured_output' is provided in the configuration, the returned LLM instance will have the structured output applied.
    """
    llm = get_llm_model(config)
    if config.get("structured_output", None):
        module_name = config["structured_output"].get("module", "src.schemas")
        module = import_module(module_name)
        cls = getattr(module, config["structured_output"]["class"])
        llm = llm.with_structured_output(cls)
    return llm


def load_output_parser_from_config(config: Dict[Text, Any]) -> BaseOutputParser:
    """
    Loads an output parser from a given configuration dictionary.

    Parameters:
    config (Dict[Text, Any]): A dictionary containing the configuration details for the output parser.
        The dictionary should contain keys relevant to the output parser configuration.

    Returns:
    BaseOutputParser: The loaded output parser instance.
    """
    return get_output_parser(config)


def parse_dataframe_to_string(df: DataFrame) -> str:
    """
    Parses a DataFrame into a formatted string of key-value pairs.

    Args:
        df (DataFrame): Input DataFrame with two columns.

    Returns:
        str: Formatted string representation of the DataFrame.
    """

    # Handle the (1, 1) case
    if df.shape == (1, 1):
        key, value = df.columns[0], df.iloc[0, 0]
        return f"- {key}: {value}"

    # General case for two-column DataFrame
    result = []
    for _, row in df.iterrows():
        key, value = row.iloc[0], row.iloc[1]  # Use .iloc for position-based indexing
        result.append(f"- {key}: {value}")
    return "\n".join(result)


def get_dataframe_summary(dataframe: DataFrame) -> Text:
    """
    Generates an XML summary of a DataFrame, detailing the unique values and data types of each column.

    Parameters:
    dataframe (DataFrame): The input DataFrame for which the summary is to be generated.

    Returns:
    Text: An XML string representing the summary of the DataFrame, including unique values and data types for each column.
    """
    dataframe = DataFrame(
        {"unique_values": dataframe.nunique(), "data_type": dataframe.dtypes}
    ).reset_index(names="Column", drop=False)

    xml_str = dataframe.to_xml(root_name="Summary", row_name="Column", index=False)
    xml_str = xml_str.split("?>", 1)[-1].strip()
    return xml_str


def lists_to_tuples(input_list: List[List[Text]]) -> List[Tuple[Text]]:
    """
    Convert a list of lists of strings into a list of tuples.
    Each tuple contains only strings.

    Args:
        input_list (list): A list of lists where each inner list contains strings.

    Returns:
        list: A list of tuples containing strings.
    """
    if not all(isinstance(sublist, list) for sublist in input_list):
        raise ValueError("Input must be a list of lists.")

    return [tuple(map(str, sublist)) for sublist in input_list]


def get_shape(data: List[Dict[Text, Any]]) -> Tuple[int, int]:
    """
    Returns the shape (number of rows and columns) of a list of dictionaries.

    Args:
        list_of_dicts (List[Dict[Text, Any]]): A list where each element is a dictionary.

    Returns:
        Tuple[int, int]: A tuple containing two integers:
            - The number of rows (length of the list).
            - The number of columns (number of keys in the first dictionary).
            If the list is empty, returns (0, 0).
    """
    # Check if the list is empty
    if not data:
        return (0, 0)
    # Number of rows is the length of the list
    num_rows = len(data)
    # Number of columns is the length of the keys in the first dictionary
    num_columns = len(data[0]) if data else 0
    return (num_rows, num_columns)


def init_vertexai() -> None:
    """
    Initialize the Vertex AI SDK with the service account credentials.
    """
    import vertexai
    import os

    # Initialize Vertex AI SDK for Python
    vertexai.init(
        project=os.getenv("PROJECT_ID"),
        location=os.getenv("LOCATION"),
    )


def parse_numeric(value):
    """
    Parses a numeric value from a string, converting it to an integer or float.

    Args:
        value (str or any): The value to be parsed. If the value is a string, it will attempt to convert it to a numeric type.
                            If the value is not a string, it will be returned as-is.

    Returns:
        int, float, or any: The parsed numeric value as an integer or float if the conversion is successful.
                            If the conversion fails or the value is not a string, the original value is returned.
    """
    # Check if the value is a string; process only if it is
    if isinstance(value, str):
        try:
            return (
                float(value.replace(",", ""))
                if "." in value
                else int(value.replace(",", ""))
            )
        except ValueError:
            return value  # Return as-is if parsing fails
    return value  # Return as-is for non-string values


def snake_to_pascal(snake_str: str) -> str:
    """
    Convert a snake_case string to PascalCase.

    Args:
        snake_str (str): The snake_case string to convert.

    Returns:
        str: The converted PascalCase string.
    """
    return "".join(word.capitalize() for word in snake_str.split("_"))


def load_prompt(prompt_name: Text) -> List[List[Text]]:
    prompt = load_file(PROMPTS).get(prompt_name)
    return lists_to_tuples(prompt)


def create_hash(text: Text) -> Text:
    """
    Generate a SHA-256 hash for the given text.
    Args:
        text (Text): The input text to be hashed.
    Returns:
        Text: The hexadecimal representation of the SHA-256 hash of the input text.
    """
    # Encode the text to bytes, then compute the SHA-256 hash
    hash_object = hashlib.sha256(text.encode("utf-8"))

    # Convert the hash to a hexadecimal string
    return hash_object.hexdigest()


def generate_greeting(user_id: Text) -> Dict[Text, Text]:
    name = user_id.split(".")[0].capitalize()

    # 5 short time-based greeting variations per bracket
    greetings = {
        "early_morning": [
            f"Good morning, {name}! You're up early.",
            f"Rise and shine, {name}!",
            f"Bright and early, {name}.",
            f"Morning, {name}. The day is young!",
            f"Hello, {name}! Ready to start?",
        ],
        "morning": [
            f"Good morning, {name}!",
            f"Morning, {name}—let's make it great!",
            f"Hi, {name}, how's your morning?",
            f"Rise and shine, {name}!",
            f"Hello, {name}! A new day awaits.",
        ],
        "early_afternoon": [
            f"Good afternoon, {name}.",
            f"Hello, {name}. How's your day?",
            f"Midday check-in, {name}!",
            f"Hey, {name}, hope it's going well.",
            f"Afternoon, {name}. All good?",
        ],
        "late_afternoon": [
            f"Good afternoon, {name}.",
            f"Hello, {name}, almost day's end!",
            f"Late afternoon, {name}! Hang in there.",
            f"Hey, {name}, how's it going?",
            f"You're nearly there, {name}.",
        ],
        "evening": [
            f"Good evening, {name}.",
            f"Evening, {name}! How was your day?",
            f"Hey, {name}, winding down?",
            f"Hello, {name}, hope you're relaxed.",
            f"Hi, {name}, how's your evening?",
        ],
        "night": [
            f"Good night, {name}.",
            f"It's late, {name}. Need anything?",
            f"Nighttime, {name}. Ready for rest?",
            f"Hello, {name}, hope you're winding down.",
            f"Almost bedtime, {name}. All set?",
        ],
    }

    # 5 follow-up variations
    followups = [
        "How can I assist you today?",
        "What can I do for you?",
        "What's on your mind?",
        "How can I help you?",
        "Let me know how I can be of service.",
    ]

    # Determine the current hour to select the appropriate time-based greeting
    current_hour = datetime.datetime.now().hour
    if 0 <= current_hour < 7:
        time_of_day = "early_morning"
    elif 7 <= current_hour < 12:
        time_of_day = "morning"
    elif 12 <= current_hour < 15:
        time_of_day = "early_afternoon"
    elif 15 <= current_hour < 18:
        time_of_day = "late_afternoon"
    elif 18 <= current_hour < 21:
        time_of_day = "evening"
    else:
        time_of_day = "night"

    # Randomly pick a greeting for the time of day
    greeting_message = random.choice(greetings[time_of_day])
    # Randomly pick a follow-up message
    followup_message = random.choice(followups)

    return {"greeting_message": greeting_message, "followup_message": followup_message}


def json_serializable_dict_row(row: Dict[Text, Any]) -> Dict[Text, Any]:
    """Recursively process a row from PostgreSQL to make it JSON serializable."""
    if isinstance(row, dict):
        return {
            k: json_serializable_dict_row(v) for k, v in row.items()
        }  # Recursively process dictionary values
    elif isinstance(row, list):
        return [json_serializable_dict_row(v) for v in row]  # Recursively process lists
    elif isinstance(row, tuple):
        return tuple(
            json_serializable_dict_row(v) for v in row
        )  # Recursively process tuples
    elif isinstance(row, decimal.Decimal):
        return float(row)  # Convert Decimal to float
    elif isinstance(row, (datetime.datetime, datetime.date)):
        return row.isoformat()  # Convert datetime to ISO 8601 string
    elif isinstance(row, datetime.time):
        return row.strftime("%H:%M:%S")  # Convert time to HH:MM:SS format
    elif isinstance(row, uuid.UUID):
        return str(row)  # Convert UUID to string
    elif isinstance(row, bytes):
        return row.hex()  # Convert binary data to hex string
    return row  # Return as-is if already serializable


def create_dynamic_models(config: Dict[Text, Text | Dict]) -> Type[BaseModel]:
    """
    Dynamically creates a Pydantic model based on the provided configuration.

    Args:
        config (Dict[Text, Text | Dict]): A dictionary containing the model configuration.
            - "name" (Text): The name of the model to be created.
            - "fields" (List[Dict]): A list of dictionaries, each representing a field in the model.
                Each field dictionary should contain:
                - "name" (Text): The name of the field.
                - "type" (Type): The data type of the field.
                - "params" (Dict): Additional parameters for the field, passed to Pydantic's Field.

    Returns:
        Type[BaseModel]: A dynamically created Pydantic model class with the specified fields.
    """

    # Get the model name and fields
    model_name = config["name"]
    fields = config["fields"]

    # Define Schema
    schema = {}

    # Create Schema
    for field in fields:
        # Get the field name, type and params
        field_name = field["name"]
        field_type = field["type"]
        field_params = field["params"]

        # Add field to schema
        schema[field_name] = (field_type, Field(**field_params))

    # Create dynamic model
    DynamicModel = create_model(f"{model_name}", **schema)

    return DynamicModel
