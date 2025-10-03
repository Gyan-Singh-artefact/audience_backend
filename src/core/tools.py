from typing import Text, List, Annotated, Literal
from src.report_engine.report_generator import ReportGenerator
from src.db.registry import TableRegistry
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.types import Command
from langchain_core.messages import ToolMessage
from src.helpers.logging import get_logger

logger = get_logger()

report_generator = ReportGenerator()


@tool
async def generate_report(
    tool_call_id: Annotated[Text, InjectedToolCallId], config: RunnableConfig
) -> Text:
    """
    Creates a structured business report summarizing key metrics, insights, and recommendations based on the provided business data.
    Only use this tool when a user wants to generate a report.
    """
    # Collect the user id, prompt id and report id from the config
    prompt_id = config["configurable"].get("prompt_id", "default")
    report_id = config["configurable"]["report_id"]
    user_id = config["configurable"]["user_id"]
    audience_type = config["configurable"]["audience_type"]

    if audience_type == "Unidentified":
        cluster_data = open("./data/cluster_metrics_non_pii_v2.txt", "r").read()
    elif audience_type == "Identified":
        cluster_data = open("./data/cluster_metrics_pii.txt", "r").read()
    else:
        thoughts = f"""
            Thought: I need to generate a full report for the {audience_type}.
            Observation: The report data for the {audience_type} audience is currently unavailable.
            """
        report_txt = None
        segments = None

        return Command(
            update={
                "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
                "report": report_txt,
                "segment_buttons": segments,
            }
        )

    logger.info(
        f"Collected user_id: {user_id}, prompt_id: {prompt_id}, report_id: {report_id}, audience type: {audience_type}."
    )

    # Generate report
    logger.info("Generating report...")
    try:
        report = await report_generator.generate_report(
            user_id=user_id,
            prompt_id=prompt_id,
            report_id=report_id,
            cluster_data=cluster_data,
        )
        logger.info("Generated report.")

        thoughts = f"""
            Thought: I need to generate a full report for the {audience_type} audience.
            Observation: I have generated a report for the {audience_type} called `{report_id}` and i am ready to discuss it with the user. \
                The user can also find the report under the name `{report_id}` when clicking the report history button on the left tab of the screen. \
            """

        report_txt = ReportGenerator.report_to_text(report)
        reports_table = TableRegistry.get_table("audience_reports")
        segments = await reports_table.get_report_segments(
            user_id=user_id, report_id=report_id
        )
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        thoughts = f"""
            Thought: I need to generate a full report for the {audience_type}.
            Observation: The report data for the {audience_type} audience is currently unavailable.
            """
        report_txt = None
        segments = None

    return Command(
        update={
            "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
            "report": report_txt,
            "segment_buttons": segments,
        }
    )


@tool
async def list_audience_types_as_buttons(
    tool_call_id: Annotated[Text, InjectedToolCallId],
):
    """
    This tool that lists the **audience types** as buttons, \
        to be used when the user is inquiring about the **audience types**.
    Only use this tool when the user want to explore the audience types.
    """

    thoughts = """
        Thought: I need to fetch the report audience types.
        Observation: I have retrieved the audience types and will display them as buttons. \
            I need to ask the user something like: 'Which audience type do you want to explore?'. \
            I will NOT mention the audience types in my final answer as they are already displayed with button.
        """

    return Command(
        update={
            "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
            "type_buttons": ["Unidentified", "Identified"],
        }
    )


@tool
async def list_audience_segments_as_buttons(
    tool_call_id: Annotated[Text, InjectedToolCallId],
    audience_type: Literal["Unidentified", "Identified"],
    config: RunnableConfig,
):
    """
    This tool lists the **audience segments** of the selected **audience type** as buttons, \
        only to be used when the user inputs an **audience type:** "Unidentified" or "Identified".
    Only use this tool when the user inputs a specific audience type ("Unidentified", "Identified").
    """

    reports_table = TableRegistry.get_table("audience_reports")

    report_id = config["configurable"]["report_id"]

    user_id = (
        "default"
        if "default" in report_id.lower()
        else config["configurable"].get("user_id", "default")
    )

    segments = await reports_table.get_report_segments(
        user_id=user_id, report_id=report_id
    )

    thoughts = f"""
        Thought: I need to fetch the report audience segments for **{audience_type}** audience type.
        Observation: I have retrieved the audience segments for **{audience_type}** audience type and will display them as buttons. \
            I need to ask the user something like: 'Which audience segments from your {audience_type} audience do you want to explore?'. \
            I will NOT mention the audience segments in my final answer as they are already displayed with button.
        """

    return Command(
        update={
            "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
            "segment_buttons": segments,
        }
    )


@tool
async def display_segment_report(
    tool_call_id: Annotated[Text, InjectedToolCallId],
    segment_name: Text,
    config: RunnableConfig,
):
    """
    Get the report of the selected **audience segment**. \
        This tool is only to be used when the user inputs an **audience segment**.
    Only use this tool when the user inputs an audience segment name.
    """
    report_id = config["configurable"].get("report_id", "default")

    user_id = (
        "default"
        if "default" in report_id.lower()
        else config["configurable"].get("user_id", "default")
    )

    reports_table = TableRegistry.get_table("audience_reports")
    report = await reports_table.get_segment_report(
        user_id=user_id, report_id=report_id, title=segment_name
    )

    summary = report["summary"]["content"]

    report_txt = ReportGenerator.report_to_text([report])

    thoughts = f"""
        Thought: I need to fetch the report of the segment `{segment_name}`.
        Observation: I have retrieved a the report for the `{report_id}` segment successfully and will provide the user a button to explore his report. \
            - I need say exactly the below:
            ""
            You've selected to generate a report about the `{segment_name}` audience. Kindly find the report below. You can download the report as a PDF using the the download button or you can click on the display report button to read it here.
            ### {segment_name}
            {summary}.
            ""
        """

    return Command(
        update={
            "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
            "report": report_txt,
            "with_segment": True,
        }
    )


@tool
async def get_segment_report(
    tool_call_id: Annotated[Text, InjectedToolCallId],
    segment_names: List[Text],
    config: RunnableConfig,
):
    """
    Fetches the full analytical report for one or more audience-segment names so \
        the assistant can answer questions that require authoritative facts, comparisons, \
            or summaries about those segments. Call this tool whenever the user asks for insight, statistics, or a comparison involving specific segment names.
    """
    report_id = config["configurable"].get("report_id", "default")

    user_id = (
        "default"
        if "default" in report_id.lower()
        else config["configurable"].get("user_id", "default")
    )

    reports_table = TableRegistry.get_table("audience_reports")

    reports = []
    for segment_name in segment_names:

        report = await reports_table.get_segment_report(
            user_id=user_id, report_id=report_id, title=segment_name
        )

        reports.append(report)

    reports_txt = ReportGenerator.report_to_text(reports)

    thoughts = f"""
        Thought: I need to fetch the reports for the following segments {", ".join(segment_names)}.
        Observation: I have retrieved a the below reports and I can use them for context:
        ---
        {reports_txt}
        ---
        I should use this information to answer the user's question.
        """

    return Command(
        update={
            "messages": [ToolMessage(thoughts, tool_call_id=tool_call_id)],
        }
    )
