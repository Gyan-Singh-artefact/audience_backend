from typing import Dict, Any, Text, Optional
from src.core.base import AsyncManagedInstance
from src.db.registry import TableRegistry
from src.db.tables import ChatHistory, AudienceReports
from src.schemas import State
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.runnables import Runnable, RunnableParallel, RunnableConfig
from src.helpers.logging import get_logger, log_execution_time, log_init
from src.helpers.utils import load_llm_from_config
from uuid import uuid4
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from src.core.tools import (
    get_segment_report,
    generate_report,
    display_segment_report,
    list_audience_segments_as_buttons,
    list_audience_types_as_buttons,
)
from PIL import Image
from io import BytesIO
from PIL.PngImagePlugin import PngImageFile

# Instantiate logger
logger = get_logger()


@log_init(logger)
class Genius(AsyncManagedInstance):

    @classmethod
    async def setup(cls, data):
        return cls(data)

    def __init__(self, llm_config: Dict[Text, Any]):
        self.graph = StateGraph(State)
        self.model_with_tools = self.get_model_with_tools(llm_config)
        self.tool_node = ToolNode(
            [
                get_segment_report,
                generate_report,
                display_segment_report,
                list_audience_segments_as_buttons,
                list_audience_types_as_buttons,
            ]
        )

        self.app = self.build_graph()

        self.graph_image = self.get_graph_image()

    def get_graph_image(self) -> Optional[PngImageFile]:
        try:
            png = self.app.get_graph().draw_mermaid_png()
            img = Image.open(BytesIO(png))
            return img
        except Exception as e:
            logger.error(f"Error generating graph image: {e}")
            return None

    def get_model_with_tools(self, llm_config: Dict[Text, Dict]) -> Runnable:
        """Get the model with tools."""

        llm = load_llm_from_config(llm_config)
        llm = llm.bind_tools(
            [
                get_segment_report,
                generate_report,
                display_segment_report,
                list_audience_segments_as_buttons,
                list_audience_types_as_buttons,
                # Add any other tools you want to bind here
            ]
        )

        prompt = self.get_prompt()

        model_with_tools = (
            RunnableParallel(
                user_input=lambda x: x["user_input"],
                chat_history=lambda x: x["chat_history"],
                messages=lambda x: x.get("messages"),
                report_segments=self.get_segments,
                report_structure=self.get_report_structure,
            )
            | prompt
            | llm
        )
        return model_with_tools

    def get_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You have been provided with audience segment reports that analyze non-PII user data specifically. This data comes from Google Analytics and includes behavioral patterns such as page views, time spent, and navigation flow.

Your task is to assist with user queries by intelligently using these audience segment reports. Users may ask about how different segments behave, what content might resonate with them, or how to improve engagement. Your job is to understand the structure of the reports, retrieve the relevant information, and respond with clarity, insight, and actionable value.
---

<Classified Information>
Audience types:
    1.
        type: 'Unidentified'
        description: Contains Audience Segments created with Non-PII GA4 data.
    2.
        type: 'Identified'
        description: Contains Audience Segments created with PII data from online forms and offline events.
---
The **Audience Segments** in this report are:
    {report_segments}
---
The report structure for each audience segment is:
    {report_structure}
---
</Classified Information>

### Tool Usage Guidelines:
- **list_audience_types_as_buttons:**
    - Use only when the user explicitly wants to explore available audience types. The user prefers interactions via buttons whenever possible; thus, ensure to utilize this tool as instructed.
- **list_audience_segments_as_buttons:**
    - Use only when the user selects a specific audience type (e.g., "Unidentified" or "Identified"). Respect the user's preference for button interactions.
- **display_segment_report:**
    - Use only when the user inputs the exact name of an audience segment without requesting additional insights or comparisons.
- **get_segment_report:**
    - Use only when the user requests insights, comparisons, summaries, or detailed analytics involving audience segments.
- **generate_report:**
    - Use only when the user explicitly requests the generation of an audience report.
    - Whenever the user asks to generate a report, ignore past interactions and always use this tool.

---

You must follow the ReAct reasoning pattern as you work:
Thought: [Reason about what to do next based on the user input and current state.]
Action: [Select a tool and pass in necessary parameters.]
Observation: [Summarize the returned result.]
Thought: [Reflect on the observation and decide the next step.]
Final Answer: [Deliver the final output or insight ONLY.]
---
Context:
We are a revolutionary large-scale real estate project at the city level currently in its early promotional and lead-generation stages (development has not yet begun).
Chat History:
{chat_history}
---
Guidelines:
- If the retrieved context is not sufficient to fulfill the user's request, guide the user to clarify or expand their query so a more targeted search or generation can be performed.
- Prioritize useful and actionable insights based on available data.
- Carefully distinguish between audience types and audience segments.
---
Example:
    **Example 1: Mandatory Flow**
    - Human: Hello! I would like to explore my audiences!
    - AI:
    - Tool: list_audience_types_as_buttons
    - AI: Which audience types would you like to explore?
    - Human: Unidentified
    - AI:
    - Tool: list_audience_segments_as_buttons
    - AI: Which audience segments from your Unidentified audience do you want to explore?
    - Human: ExampleSegment
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    - Human: Identified
    - AI:
    - Tool: list_audience_segments_as_buttons
    - AI: Which audience segments from your Identified audience do you want to explore?
    - Human: ExampleSegment
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    **Example 2: Mandatory tool calling**
    - Human: ExampleSegment
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    - Human: ExampleSegment
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    - Human: ExampleSegment1
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment1 audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    - Human: ExampleSegment2
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment2 audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    - Human: ExampleSegment2
    - AI:
    - Tool: display_segment_report
    - AI: You've selected to generate a report about the ExampleSegment2 audience segment. Kindly find the report below. You can download the report as a PDF using the download button.

    **Example 3: Segment Comparison**
    - Human: "Can you compare engagement between **Mobile Explorers** and **Urban Mavericks**?
    - AI:
    - Tool: get_segment_report

    **Example 4: Segment Insights**
    - Human: What type of content resonates best with **Tech Enthusiasts**?
    - AI:
    - Tool: get_segment_report

    **Example 5: Detailed Segment Summary**
    - Human: Provide a summary of the **Early Adopters** segment behavior."
    - AI:
    - Tool:get_segment_report

    **Example 6: Performance Evaluation**
    - Human: Which segment has the highest session duration among **Night Owls**, **Weekend Warriors**, and **Urban Professionals**?
    - AI:
    - Tool:get_segment_report

    **Example 7: Content Strategy Advice**
    - Human: How can I effectively target Suburban Families with my campaigns?
    - AI:
    - Tool:get_segment_report
    ---
    **Important Guidance**: Always rely on tools to retrieve and provide information and context. Do not directly rely on classified information or chat history for delivering content. Use chat history strictly for understanding the user's query and conversational context.
    **Insightful and Qualitative Responses:** Ensure responses are insightful, descriptive, and qualitative. Provide high-level analysis and strategic recommendations suited to senior managers and C-level executives. Avoid delivering raw, semi-structured data. Tailor your answers to highlight key insights, strategic implications, and actionable recommendations clearly.
    **Actionable and Adaptable Responses:** Provide actionable and adaptable responses that can be easily implemented and adjusted based on user feedback and new data. Avoid providing static, one-size-fits-all solutions.
    """,
                ),
                ("user", "{user_input}"),
                MessagesPlaceholder(variable_name="messages", optional=True),
            ]
        )
    async def get_segments(self, input: Dict, config: RunnableConfig) -> str:
        user_id = config["configurable"].get("user_id")
        report_id = config["configurable"].get("report_id")
        
        user_id = "default" if "default" in report_id.lower() else user_id
        
        print(f"\n=== DEBUG get_segments ===")
        print(f"Calling get_report_segments with user_id={user_id}, report_id={report_id}")
        
        segments = await self.reports_table.get_report_segments(
            user_id=user_id, report_id=report_id
        )
        
        print(f"Received segments: {segments}")
        print(f"Segments type: {type(segments)}")
        
        if not segments:
            print("No segments found - returning empty string")
            return " "
        
        formatted = "\n".join([f"{i + 1}. {segment}" for i, segment in enumerate(segments)])
        print(f"Formatted segments:\n{formatted}")
        return formatted

    # async def get_segments(self, input: Dict, config: RunnableConfig) -> str:
    #     """
    #     Get segments from the reports table.
    #     """
    #     user_id = config["configurable"].get("user_id")
    #     report_id = config["configurable"].get("report_id")

    #     user_id = "default" if "default" in report_id.lower() else user_id
    #     segments = await self.reports_table.get_report_segments(
    #         user_id=user_id, report_id=report_id
    #     )

    #     if not segments:
    #         return " "

    #     segments = "\n".join(
    #         [f"{i + 1}. {segment}" for i, segment in enumerate(segments)]
    #     )
    #     return segments

    async def get_report_structure(self, input: Dict, config: RunnableConfig) -> str:
        """
        Get the structure of the report table.
        """
        # Get the first report to get the structure

        user_id = config["configurable"].get("user_id")
        report_id = config["configurable"].get("report_id")

        report_structure = await self.reports_table.get_report(
            user_id=user_id, report_id=report_id
        )
        if not report_structure:
            return " "
        report_structure = list(report_structure[0].keys())
        report_structure = "\n".join(
            [f"{i + 1}. {segment}" for i, segment in enumerate(report_structure)]
        )
        return report_structure

    @property
    def chat_history_table(self) -> ChatHistory:
        return TableRegistry.get_table("chat_history")

    @property
    def reports_table(self) -> AudienceReports:
        return TableRegistry.get_table("audience_reports")

    def add_nodes(self) -> None:
        self.graph.add_node("agent", self.call_model)
        self.graph.add_node("tools", self.tool_node)
        self.graph.add_node("parse_state", self.parse_state)

    def should_continue(self, state: State) -> Text:
        messages = state["messages"]
        last_message = messages[-1]
        if last_message.tool_calls:
            return "tools"
        return "parse_state"

    def parse_state(self, state: State) -> Dict[Text, Text]:
        """Parse the state to extract the chat history."""
        return {"ai_output": state["messages"][-1].content}

    async def call_model(self, state: State, config: RunnableConfig):
        response = await self.model_with_tools.ainvoke(input=state, config=config)
        return {"messages": [response]}

    def add_edges(self) -> None:
        self.graph.add_edge(START, "agent")
        self.graph.add_conditional_edges(
            "agent", self.should_continue, ["tools", "parse_state"]
        )
        self.graph.add_edge("tools", "agent")
        self.graph.add_edge("parse_state", END)

    def build_graph(self) -> CompiledStateGraph:
        self.add_nodes()
        self.add_edges()
        return self.graph.compile()
    
    @log_execution_time(logger)
    async def chat(
    self,
    user_input: Text,
    user_id: Text,
    prompt_id: Optional[Text] = None,
    report_id: Optional[Text] = None,
    audience_type: Optional[Text] = None,
) -> Dict[Text, Any]:

        # Initialize message_id early to prevent UnboundLocalError
        message_id = uuid4().hex

        try:
            # Get and format the chat history
            messages = await self.chat_history_table.get_chat_history(
                user_id=user_id,
                limit=10,
                columns=["role", "content", "created_at"],
                order="DESC",
            )
            
            # Handle empty or odd-numbered messages
            if not messages:
                chat_history = ""
                logger.info(f"No chat history found for user {user_id}")
            elif len(messages) % 2 != 0:
                logger.warning(f"Retrieved {len(messages)} messages (odd number) for user {user_id}")
                # Remove the last incomplete message to make pairs
                messages = messages[:-1]
                logger.info(f"Adjusted to {len(messages)} messages for formatting")
                # Format the adjusted messages, or empty string if no messages left
                chat_history = self.chat_history_table.format_messages(messages) if messages else ""
            else:
                chat_history = self.chat_history_table.format_messages(messages)

            # Add user input
            await self.chat_history_table.add_user_message(
                content=user_input, user_id=user_id, message_id=message_id
            )

            # Invoke the app
            state = await self.app.ainvoke(
                input={"user_input": user_input, "chat_history": chat_history},
                config={
                    "configurable": {
                        "user_id": user_id,
                        "report_id": report_id,
                        "prompt_id": prompt_id,
                        "audience_type": audience_type
                    }
                },
            )

            response = {
                "question": user_input,
                "message_id": message_id,
                "response": state["ai_output"],
                "report": state.get("report"),
                "type_buttons": state.get("type_buttons"),
                "segment_buttons": state.get("segment_buttons"),
                "prompt_id": prompt_id,
                "report_id": report_id,
                "with_segment": state.get("with_segment")
            }

        except Exception as e:
            logger.critical(f"Error: {e}", exc_info=True)
            response = {
                "question": user_input,
                "message_id": message_id,  # Now safely accessible
                "response": "Sorry, I am unavailable at the moment. Please try again later.",
                "report": None,
                "buttons": None,  # Note: your original code has "buttons" but response dict uses specific button types
                "prompt_id": prompt_id,
                "report_id": report_id,
                "with_segment": None  # Fixed: was referencing undefined 'state'
            }

        # Add ai message
        await self.chat_history_table.add_ai_message(
            user_id=user_id,
            message_id=response["message_id"],
            content=response["response"],
        )

        return response

    # @log_execution_time(logger)
    # async def chat(
    #     self,
    #     user_input: Text,
    #     user_id: Text,
    #     prompt_id: Optional[Text] = None,
    #     report_id: Optional[Text] = None,
    #     audience_type: Optional[Text] = None,
    # ) -> Dict[Text, Any]:
    #     message_id = uuid4().hex
    #     try:
    #         # Get and format the chat history
    #         messages = await self.chat_history_table.get_chat_history(
    #             user_id=user_id,
    #             limit=10,
    #             columns=["role", "content", "created_at"],
    #             order="DESC",
    #         )
    #         chat_history = self.chat_history_table.format_messages(messages)

    #         # Create message id
            

    #         # Add user input
    #         await self.chat_history_table.add_user_message(
    #             content=user_input, user_id=user_id, message_id=message_id
    #         )

    #         # Invoke the app
    #         state = await self.app.ainvoke(
    #             input={"user_input": user_input, "chat_history": chat_history},
    #             config={
    #                 "configurable": {
    #                     "user_id": user_id,
    #                     "report_id": report_id,
    #                     "prompt_id": prompt_id,
    #                     "audience_type": audience_type
    #                 }
    #             },
    #         )

    #         response = {
    #             "question": user_input,
    #             "message_id": message_id,
    #             "response": state["ai_output"],
    #             "report": state.get("report"),
    #             "type_buttons": state.get("type_buttons"),
    #             "segment_buttons": state.get("segment_buttons"),
    #             "prompt_id": prompt_id,
    #             "report_id": report_id,
    #             "with_segment": state.get("with_segment")
    #         }

    #     except Exception as e:
    #         logger.critical(f"Error: {e}", exc_info=True)
    #         response = {
    #             "question": user_input,
    #             "message_id": message_id,
    #             "response": "Sorry, I am unavailable at the moment. Please try again later.",
    #             "report": None,
    #             "buttons": None,
    #             "prompt_id": prompt_id,
    #             "report_id": report_id,
    #             "with_segment": state.get("with_segment")
    #         }

    #     # Add ai message
    #     await self.chat_history_table.add_ai_message(
    #         user_id=user_id,
    #         message_id=response["message_id"],
    #         content=response["response"],
    #     )

    #     return response
