from langchain_core.messages import AIMessage
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from typing import Any
from src.db.registry import TableRegistry
from src.db.tables import TokenUsage


class TokenUsageCallback(BaseCallbackHandler):

    @property
    def token_usage_table(self) -> TokenUsage:
        return TableRegistry.get_table("token_usage")

    def get_message_metadata(self, response: LLMResult) -> AIMessage:
        """
        Extract the message metadata from the LLM response.

        Args:
            response (LLMResult): The LLM response from which to extract the message metadata.

        Returns:
            AIMessage: The message metadata extracted from the LLM response.
        """
        return response.generations[0][0].to_json().get("kwargs").get("message")

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        """
        Run when LLM ends running.

        Logs the token usage, tenant, and model used in the LLM response to MongoDB.

        Args:
            response (LLMResult): The LLM response from which to extract the message metadata.
            kwargs (Any): Additional keyword arguments.

        Returns:
            Any: None
        """
        # Get the AI response
        message = self.get_message_metadata(response)

        # Extract usage metadata
        usage_metadata, model_name = (
            message.usage_metadata,
            message.response_metadata.get("model_name", "default"),
        )

        # Upload to appropriate collection
        await self.token_usage_table.add_completion_token_usage(
            input_tokens=usage_metadata.get("input_tokens"),
            output_tokens=usage_metadata.get("output_tokens"),
            model_name=model_name,
        )
