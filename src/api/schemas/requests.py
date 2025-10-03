from typing import Optional, Text, List, Dict, Literal
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    user_id: Text = Field(..., description="The user id to login with.")


class DownloadPdfRequest(BaseModel):
    report_id: Text = Field(..., description="The unique identifier of the report.")
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )
    segment_name: Optional[Text] = Field(
        description="The name of the segment to be downloaded as a PDF.", default=None
    )


class DeleteReportRequest(BaseModel):
    report_id: Text = Field(..., description="The unique identifier of the report.")
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )


class ReportInfoRequest(BaseModel):
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )
    report_id: Text = Field(..., description="The unique identifier of the report.")


class GetPromptRequest(BaseModel):
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )
    prompt_id: Text = Field(..., description="The unique identifier of the prompt.")


class SubmitPromptRequest(BaseModel):
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )
    prompt: List[Dict] = Field(..., description="The prompt to be submitted.")


class ReportHistoryRequest(BaseModel):
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve chat history."
    )
    limit: Optional[int] = Field(
        default=None, description="The maximum number of chat history rows to retrieve."
    )


class ChatRequest(BaseModel):
    user_input: Text = Field(
        ..., description="The user input that will be passed to the chatbot."
    )
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve chat history."
    )
    prompt_id: Text = Field(..., description="The unique identifier of the prompt.")
    report_id: Text = Field(..., description="The unique identifier of the report.")
    audience_type: Optional[Literal["Unidentified", "Identified"]] = Field(
        description="The type of the audience.", default=None
    )


class ValidateReportIdRequest(BaseModel):
    report_id: Text = Field(..., description="The unique identifier of the report.")
    user_id: Text = Field(
        ..., description="The unique user identifier used to retrieve report."
    )
