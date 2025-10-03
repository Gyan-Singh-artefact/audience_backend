from typing import Text, Optional, Dict, Literal, Any, List, Annotated
from pydantic import BaseModel, ConfigDict, Field
from datetime import datetime
from json import dumps
from src.constants import CHAT_HISTORY_SOURCE
from langgraph.graph import MessagesState

# Database schemas


## Chat history row
class ChatHistoryRow(BaseModel):
    user_id: Text
    message_id: Text
    role: Literal["user", "ai"]
    sql_query: Optional[Text] = None
    content: Text

    def model_dump(self, **kwargs):
        """Override model_dump to update date_time before serialization."""
        object_dict = super().model_dump(**kwargs)

        # Cast prompt to string to fit the JSONB column type
        object_dict["source"] = CHAT_HISTORY_SOURCE
        return object_dict


# Audience report id row
class AudienceReportIdRow(BaseModel):
    report_id: Text


## Audience report row
class AudienceReportRow(BaseModel):
    user_id: Text
    report_id: Text
    prompt_id: Text
    report: List[Dict[Text, Dict[Text, Any]]]

    def model_dump(self, **kwargs):
        """Override model_dump to update date_time before serialization."""
        object_dict = super().model_dump(**kwargs)

        # Cast prompt to string to fit the JSONB column type
        object_dict["report"] = dumps(object_dict["report"])
        return object_dict


## User prompt row
class UserPromptRow(BaseModel):
    user_id: Text
    prompt_id: Text
    prompt: List[Dict[Text, Any]]

    def model_dump(self, **kwargs):
        """Override model_dump to update date_time before serialization."""
        object_dict = super().model_dump(**kwargs)

        # Cast prompt to string to fit the JSONB column type
        object_dict["prompt"] = dumps(object_dict["prompt"])
        return object_dict


## Message rating row
class MessageRatingRow(BaseModel):
    rating: Literal["good", "bad"]


## Message feedback row
class MessageFeedbackRow(BaseModel):
    feedback_message: Text


## Token usage row
class TokenUsageRow(BaseModel):
    input_tokens: int
    output_tokens: int
    model_name: Text
    query_type: Literal["completion", "embeddings"]
    model_config = ConfigDict(protected_namespaces=())


def append_thoughts(new_thoughts: Text, old_thoughts: Optional[Text] = None) -> Text:
    """Append new thoughts to the old ones, separated by a newline."""
    if old_thoughts:
        return f"{old_thoughts}\n{new_thoughts}"
    return new_thoughts


class State(MessagesState):
    chat_history: Text
    user_input: Text
    thoughts: Optional[Annotated[Text, append_thoughts]] = None
    report: Optional[Text] = None
    ai_output: Optional[Any] = None
    date_time: Optional[Text] = None
    segment_buttons: Optional[List[Text]] = None
    type_buttons: Optional[List[Text]] = None
    with_segment: bool = False

    def model_dump(self, **kwargs):
        """Override model_dump to update date_time before serialization."""
        object_dict = super().model_dump(**kwargs)
        object_dict["date_time"] = datetime.now().strftime("%A, %B %d, %Y - %H:%M:%S")
        return object_dict


class Query(BaseModel):
    query: List[str] = Field(
        description="Conversation aware query(s) to use to retrieve extra segment context."
    )
