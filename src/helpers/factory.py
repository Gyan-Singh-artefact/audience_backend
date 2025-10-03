from typing import Dict, Literal, Text, Any, Union
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import BaseOutputParser
from pydantic import BaseModel
from vanna.base import VannaBase
from functools import partial


def get_llm_model(
    config: Dict[Text, Any], kind: Literal["langchain", "vanna"] = "langchain"
) -> Union[BaseChatModel, VannaBase]:
    """Get a language model based on the configuration as a langchain BaseChatModel.

    Args:
        config (Dict): A dictionary containing the configuration for the language model.

    Raises:
        NotImplementedError: If the language model type is not supported.

    Returns:
        BaseChatModel: A language model as a langchain BaseChatModel.
    """

    # Check if the configuration is provided
    if config is None:
        assert (
            kind != "langchain"
        ), f"Only Vanna LLMs are supported without configuration, not `{kind}`."

    # Get the type of LLM to use
    _type, _params = config.get("type"), config.get("params")

    # Load the LLM based on the type
    match _type:
        case "groq":
            if kind == "langchain":
                from langchain_groq import ChatGroq
                return ChatGroq(**_params)
            
        case "openai":
            if kind == "langchain":
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(**_params)

            elif kind == "vanna":
                from vanna.openai import OpenAI_Chat

                return OpenAI_Chat

            else:
                raise NotImplementedError(
                    f"Unsupported conversion to type: {kind}."
                    + " Please choose one of `langchain` or `vanna`."
                )

        case "vertexai":
            from src.helpers.utils import init_vertexai

            # Initialize Vertex AI
            init_vertexai()

            if kind == "langchain":
                from langchain_google_vertexai import ChatVertexAI

                return ChatVertexAI(**_params)
            elif kind == "vanna":
                from vanna.google import GoogleGeminiChat

                return GoogleGeminiChat
            else:
                raise NotImplementedError(
                    f"Unsupported conversion to type: {kind}."
                    + " Please choose one of `langchain` or `vanna`."
                )
        case _:
            raise NotImplementedError(
                f"Unsupported llm type: {_type}."
                + " Please choose one of `openai` or `google_genai`."
            )


def get_output_parser(config: Dict) -> BaseOutputParser:

    # Get the type and params of output parser
    _type, _params = config.get("type"), config.get("params", {})

    # Load the output parser based on the type

    # String output parser
    if _type == "str":
        from langchain_core.output_parsers import StrOutputParser

        return StrOutputParser(**_params)

    # JSON output parser
    elif _type == "json":
        from langchain_core.output_parsers import JsonOutputParser

        return JsonOutputParser(**_params)

    # OpenAI output parser
    elif _type == "tool":
        from langchain.agents.output_parsers import ToolsAgentOutputParser

        return ToolsAgentOutputParser(**_params)

    # Custom output parser
    elif _type == "agent_router":
        from src.schemas import IsComputationAgent

        def router_output_parser(output: IsComputationAgent) -> bool:
            """
            Parses the output to determine if it is a computation agent.

            Parameters:
            output (IsComputationAgent): The output object to be parsed, which contains information about whether it is a computation agent.

            Returns:
            bool: True if the output is a computation agent, False otherwise.
            """
            return output.is_computation_agent

        return partial(router_output_parser, **_params)

    elif _type == "pydantic":

        def pydantic_parser(pydantic_model: BaseModel):
            return pydantic_model.model_dump()

        return partial(pydantic_parser)

    # Add more loader types as needed
    else:
        raise NotImplementedError(
            f"Unsupported output parser type: {_type}. "
            + "At the moment we only provide support for `string`, `json` and `openai`."
        )
