from typing import Dict, Text, List, Any
from src.helpers.utils import snake_to_pascal, load_llm_from_config
from pydantic import BaseModel, Field, create_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, Runnable
from src.constants import DEFAULT_LLM_CONFIG
from src.helpers.logging import get_logger, log_execution_time, log_init
from src.report_engine.markdown_cleaner import MarkdownReportBuilder
from src.db.registry import TableRegistry
from src.db.tables import AudienceReports, UserPrompts
import time

# Instantiate Logger
logger = get_logger()


# Define ReportGenerator class
@log_init(logger)
class ReportGenerator:
    def __init__(self):
        self.common_sections = {
            "context": """We are a revolutionary large-scale real estate project at the city level currently in its early promotional and lead-generation stages (development has not yet begun).""",
            "reminders": """- Generate this section for ALL CLUSTERS.\n- Do NOT mention the "cluster" or cluster number anywhere in any section.""",
        }

        # Markdown Report Builder
        self.report_builder = MarkdownReportBuilder()

        # Initialize empty attributes that will be set during report generation
        self.report_sections = []

    @property
    def prompt_table(self) -> UserPrompts:
        """
        Returns the UserPrompts table instance.
        """
        return TableRegistry.get_table("user_prompts")

    @property
    def reports_table(self) -> AudienceReports:
        """
        Returns the AudienceReports table instance.
        """
        return TableRegistry.get_table("audience_reports")

    def append_prompt(
        self,
        report_prompts: Dict[Text, Dict],
    ) -> Dict[Text, Text]:
        """
        Append common sections and goal to each prompt section.

        This method takes the formatted prompts and adds goal, context, and reminders
        to create complete prompts for each section.

        Returns:
            Dict[Text, Text]: A dictionary with section titles as keys and complete prompts as values
        """
        formatted_report = {}
        goal = report_prompts.get("goal", {}).get("prompt", "")

        for section_title in self.report_sections:
            formatted_section_title = section_title.replace("_", " ").title()
            section_prompt = report_prompts[section_title]["prompt"]

            full_prompt = f"""
            [Goal]
            {goal}\n
            [Context]
            {self.common_sections['context']}\n
            [{formatted_section_title}]
            {section_prompt}
            [Reminders]
            {self.common_sections['reminders']}
            """

            formatted_report[section_title] = full_prompt

        return formatted_report

    @staticmethod
    def format_prompt(prompt: List[Dict]) -> Dict[Text, Dict]:
        """
        Format the prompt to a dictionary with title, description, and prompt.

        Args:
            prompt (List[Dict]): A list of dictionaries containing prompt information

        Returns:
            Dict[Text, Dict]: A dictionary with titles as keys and prompt details as values
        """
        formatted_prompt = {}

        for item in prompt:
            title = item.get("title")
            description = item.get("description")
            prompt_text = item.get("prompt")
            llm_config = item.get("llm_config")

            formatted_prompt[title] = {
                "description": description,
                "prompt": prompt_text,
                "llm_config": llm_config,
            }

        return formatted_prompt

    @log_execution_time(logger)
    async def generate_report(
        self, user_id: Text, report_id: Text, prompt_id: Text, cluster_data: Text
    ) -> List[Dict[Text, Dict[Text, Any]]]:
        """
        Generate a report based on the provided data.

        Args:
            user_id: The user ID
            report_id: The report ID
            prompt_id: The prompt ID
            cluster_data: The cluster data to analyze

        Returns:
            List[Dict[Text, Dict[Text, Any]]]: The generated report
        """
        # Store original user_id
        original_user_id = user_id

        # Normalize user_id for prompt fetching only if prompt_id is "default"
        prompt_user_id = "default" if prompt_id == "default" else user_id

        # Fetch prompt using potentially normalized user_id
        report_prompts = await self.prompt_table.get_prompt(
            user_id=prompt_user_id, prompt_id=prompt_id
        )

        # Get title order mapping
        self.title_order = await self.prompt_table.get_prompt_title_order(
            user_id=prompt_user_id, prompt_id=prompt_id
        )

        # Get report sections
        self.report_sections = [
            elem["title"] for elem in report_prompts if elem["title"] != "goal"
        ]

        # Sort report sections by their order if order mapping exists
        if self.title_order:
            self.report_sections.sort(
                key=lambda x: self.title_order.get(x, float("inf"))
            )

        # First format the prompt
        formatted_prompts = self.format_prompt(report_prompts)

        # Then append additional context to each prompt
        appended_formatted_prompts = self.append_prompt(
            report_prompts=formatted_prompts,
        )
        report_generator = self.load_report_generator(
            report_prompts=formatted_prompts,
            formatted_report=appended_formatted_prompts,
        )

        full_final_report = await report_generator.ainvoke(cluster_data)

        # Save the report to the database using the original user_id
        await self.reports_table.add_report(
            user_id=original_user_id,
            report_id=report_id,
            prompt_id=prompt_id,
            report=full_final_report,
        )

        time.sleep(30)  # Simulate long-running process
        logger.info(
            f"Generated report for user {original_user_id} and prompt {prompt_id}."
        )

        return full_final_report

    def load_report_generator(
        self,
        report_prompts: Dict[Text, Dict[Text, Any]],
        formatted_report: Dict[Text, Text],
    ) -> Runnable:
        agents = {}
        report_schema = self.create_dynamic_models()

        for section in self.report_sections:
            prompt = self.create_prompt(formatted_report[section])

            llm_config = report_prompts[section].get("llm_config") or DEFAULT_LLM_CONFIG
            llm = load_llm_from_config(llm_config)
            llm = llm.with_structured_output(report_schema[section])
            agents[section] = prompt | llm | (lambda output: output.model_dump())

        report_generator = RunnableParallel(**agents) | self.assemble_report

        return report_generator

    def assemble_report(self, report: Dict[Text, Dict]) -> List[Dict[Text, Text]]:
        """
        Assemble the report by organizing sections by cluster and maintaining section order.

        Args:
            report (Dict[Text, Dict]): The raw report data with sections as keys

        Returns:
            List[Dict[Text, Text]]: A list of dictionaries, each representing a cluster's report
                                   with sections in the predefined order
        """
        # Step 1: Organize data by cluster
        report_by_cluster = self._organize_by_cluster(report)

        # Step 2: Create ordered reports for each cluster
        final_report = self._create_ordered_reports(report_by_cluster)

        return final_report

    def _organize_by_cluster(
        self, report: Dict[Text, Dict]
    ) -> Dict[int, Dict[Text, Text]]:
        """
        Organize report data by cluster number.

        Args:
            report (Dict[Text, Dict]): The raw report data

        Returns:
            Dict[int, Dict[Text, Text]]: Data organized by cluster number
        """
        report_by_cluster = {}

        for section, section_data_container in report.items():
            section_data = section_data_container.get("report", [])

            for item in section_data:
                cluster_number = item["cluster_number"]

                # Initialize cluster entry if needed
                if cluster_number not in report_by_cluster:
                    report_by_cluster[cluster_number] = {}

                # Extract section content
                section_content = item.get(section, "")
                report_by_cluster[cluster_number][section] = section_content

        return report_by_cluster

    def _create_ordered_reports(
        self, report_by_cluster: Dict[int, Dict[Text, Text]]
    ) -> List[Dict[Text, Text]]:
        """
        Create ordered reports for each cluster.

        Args:
            report_by_cluster (Dict[int, Dict[Text, Text]]): Data organized by cluster

        Returns:
            List[Dict[Text, Text]]: Ordered reports for each cluster
        """
        final_report = []

        # Process clusters in sorted order
        for cluster_number in sorted(report_by_cluster.keys()):
            cluster_data = report_by_cluster[cluster_number]
            cluster_entry = self._create_ordered_cluster_entry(cluster_data)
            final_report.append(cluster_entry)

        return final_report

    def _create_ordered_cluster_entry(
        self, cluster_data: Dict[Text, Text]
    ) -> Dict[Text, Dict[Text, Any]]:
        """
        Create an ordered entry for a single cluster.

        Args:
            cluster_data (Dict[Text, Text]): Data for a single cluster

        Returns:
            Dict[Text, Dict[Text, Any]]: Ordered entry for the cluster with order and content
        """
        cluster_entry = {}

        # Add sections in the order defined by title_order
        for section in self.report_sections:
            if section in cluster_data:
                cluster_entry[section] = {
                    "order": self.title_order.get(
                        section, 999
                    ),  # Use order from prompt
                    "content": cluster_data.get(section, ""),
                }

        return cluster_entry

    @staticmethod
    def report_to_text(assembled_report: List[Dict[Text, Dict[Text, Any]]]) -> Text:
        """
        Convert the assembled report to a formatted text representation.

        Args:
            assembled_report: List of dictionaries containing report sections with order and content

        Returns:
            Text: Formatted report text
        """
        formatted_reports = []

        for report_section in assembled_report:
            # Convert to format expected by MarkdownReportBuilder
            formatted_section = {}

            # Sort sections by order
            sorted_sections = sorted(
                [
                    (k, v)
                    for k, v in report_section.items()
                    if isinstance(v, dict) and "order" in v
                ],
                key=lambda x: x[1]["order"],
            )

            for section_name, section_data in sorted_sections:
                formatted_section[section_name] = section_data["content"]

            formatted_reports.append(
                MarkdownReportBuilder.format_report(formatted_section)
            )

        return "\n\n\n".join(formatted_reports).strip()

    def create_dynamic_models(self) -> Dict[Text, BaseModel]:
        models = {}
        for field_name in self.report_sections:
            report_schema = {}
            report_schema[field_name] = (Text, Field(...))
            report_schema["cluster_number"] = (int, Field(...))

            camel_field_name = snake_to_pascal(field_name)

            DynamicModel = create_model(f"{camel_field_name}Section", **report_schema)

            models[field_name] = create_model(
                f"{camel_field_name}Sections",
                **{"report": (List[DynamicModel], Field(...))},
            )

        return models

    def create_prompt(self, prompt: str) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [("system", prompt), ("user", """{cluster_data}""")]
        )
