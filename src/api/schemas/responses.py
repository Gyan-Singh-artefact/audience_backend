from typing import Optional, Text, List, Dict, Any
from pydantic import BaseModel, Field


class BaseResponse(BaseModel):
    status_code: int = Field(
        ..., description="The status code of the outcome of the request"
    )
    message: Text = Field(..., description="Status message description.")


class ChatHistoryResponse(BaseModel):
    chat_history: List[Dict[Text, Any]]


class PlotResponse(BaseModel):
    type: Text = "plotly_figure"
    fig: Text = Field(..., description="A JSON object describing the figure requested.")


class ChatResponse(BaseModel):
    message_id: Text = Field(
        ..., description="The generated unique message identifier."
    )
    question: Text = Field(..., description="The user input question")
    response: Text = Field(..., description="The chatbot's response to the user input.")
    dataframe: Optional[Text] = Field(
        default=None,
        description="GCP storage path to the generated data in JSON format. \
                                      When this is null it means that the user's input is not related to an SQL query \
                                      OR the dataframe corresponding to the SQL query was not generated successfully.",
    )
    sql_query: Optional[Text] = Field(
        default=None,
        description="The SQL query generated for the user input. \
                                      If the user input is not associated with any sql query this field will be null.",
    )
    fig: Optional[Text] = Field(default="", description="Figure")
