from typing import Dict, Any, Text, Union, Optional
from abc import ABC, abstractmethod
from pandas import DataFrame
from src.core.rag import RAG
from src.core.agent import Agent
from src.helpers.logging import get_logger
from src.helpers.utils import get_shape
from src.schemas import State
import sqlparse


logger = get_logger()


class BaseNode(ABC):
    @abstractmethod
    def execute(self, state: State) -> Union[Dict[Text, Any], State]:
        raise NotImplementedError(
            "Execute method must be implemented in the child class."
        )


class AgentNode(BaseNode):
    def __init__(self, agent: Agent, state_var: Optional[Text] = None):
        self.state_var = state_var
        self.agent = agent

    async def execute(self, state: State) -> Dict[Text, Any]:
        """
        Updates the state based on the node type and agent output.

        Parameters:
        state (State): The current state containing information such as chat history and user input.

        Returns:
        Dict: A dictionary containing the updated state variable and, if the node type is 'start', the updated chat history.
        """

        # Get the agent output
        input_mapping = state.model_dump()
        return {self.agent.state_var: await self.agent.invoke(input=input_mapping)}


class SQLGeneratorNode(BaseNode):
    def __init__(self, text2sql: RAG) -> None:
        self.text2sql = text2sql

    async def execute(self, state: State) -> Dict[Text, Text]:
        """
        Generates an SQL query based on the provided natural language question using the Vanna framework.

        Parameters:
        state (State): The current state containing the natural language question.

        Returns:
        Dict[Text, Text]: A dictionary containing the generated SQL query as a string.
        """

        return {
            "sql_query": await self.text2sql.generate_sql(state.normalized_question),
        }


class SQLExecutorNode(BaseNode):
    def __init__(self, text2sql: RAG) -> None:
        self.text2sql = text2sql

    def postprocess_dataframe(self, dataframe: DataFrame) -> Dict[Text, Any]:
        """
        Post-processes the given DataFrame by performing the following operations:
        1. Humanizes numerical values by adding commas to large numbers and rounding small numbers.
        2. Renames the 'channel_parsed' column to 'channel' if it exists.
        3. Cleans the DataFrame by filling NaN values with empty strings and converting it to a list of dictionaries.
        Args:
            dataframe (pd.DataFrame): The input DataFrame to be processed.
        Returns:
            Dict[Text, Any]: The processed DataFrame as a list of dictionaries.
        """

        # Clean up column names
        dataframe.columns = [elem.replace("_", " ") for elem in dataframe.columns]

        # Fill na
        dataframe = dataframe.fillna(0)

        # Convert JSON unserializable objects to
        dataframe[dataframe.select_dtypes(include=["datetime64"]).columns] = (
            dataframe.select_dtypes(include=["datetime64"]).astype(str)
        )

        return dataframe.to_dict(orient="records")

    async def execute(self, state: State) -> Dict[Text, Any]:
        try:
            # Get dataframe
            dataframe = await self.text2sql.run_sql(state.sql_query)

            # Post-process dataframe
            dataframe = self.postprocess_dataframe(DataFrame(dataframe))

        except Exception as e:
            logger.error(f"Error running SQL: {str(e)}")
            dataframe = None

        return {
            "dataframe": dataframe,
        }


class SQLValidatorNode(BaseNode):

    def __init__(self):
        super().__init__()

    def execute(self, state: State) -> Dict[Text, Any]:
        """
        Check if the given SQL statement is a valid SELECT statement.

        Parameters:
        sql (Text): The SQL statement to be validated.

        Returns:
        bool: True if the SQL statement is a valid SELECT statement, False otherwise.
        """
        sql = state.sql_query
        parsed = sqlparse.parse(sql)

        for statement in parsed:
            if statement.get_type() == "SELECT":
                return {"is_valid_sql": True}

        return {"is_valid_sql": False}


class ResultProcessorNode(BaseNode):
    def __init__(self):
        super().__init__()

    def execute(self, state: State) -> Dict:
        """
        Processes the result based on the state of the dataframe.

        Parameters:
        state (State): The state object containing the dataframe and other relevant information.

        Returns:
        Dict: A dictionary containing a 'response_modifier' key with a message or the processed dataframe string.
            If the dataframe is None, returns an error message.
            If the dataframe is too large, returns a message indicating the data is too large to display.
            Otherwise, returns the dataframe as a string.
        """

        if (state.dataframe is None) or (state.dataframe == []):
            return {
                "response_modifier": "It looks like the requested data is not available at the moment or there was an issue retrieving it. \
                    Please double-check your question or try asking in a different way. \
                        If the problem persists, feel free to reach out for further assistance.",
            }

        shape = get_shape(state.dataframe)

        if shape[0] <= 5 and shape[1] <= 2:
            return {
                "response_modifier": f"The results are:\n{state.dataframe}.",
            }

        else:
            return {
                "response_modifier": "You can view the data in the table below. Additionally, you have the option to \
                click 'Generate Chart' to visualize the data or 'Download Data' to save it for later use. \
                If you need any further assistance, please let me know!",
            }


class FallbackResponseNode(BaseNode):
    def __init__(self):
        super().__init__()

    def execute(self, state: State) -> Dict[Text, Any]:
        """
        Provides a fallback response when the SQL query cannot be processed.

        Parameters:
        state (State): The state object containing the SQL query and other relevant information.

        Returns:
        Dict[Text, Any]: A dictionary with a 'response_modifier' key containing the original SQL query,
                        and a 'sql_query' key set to None, indicating that the query could not be processed.
        """
        return {
            "response_modifier": state.sql_query,
            "sql_query": None,
        }
