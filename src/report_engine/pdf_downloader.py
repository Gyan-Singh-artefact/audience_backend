import os
from uuid import uuid4
from src.helpers.logging import get_logger
from src.report_engine.report_generator import ReportGenerator
from markdown_pdf import MarkdownPdf, Section
from src.db.registry import TableRegistry
from src.db.tables import AudienceReports
from src.constants import BASE_PATH
from typing import Text, Tuple, List, Dict, Optional, Any

logger = get_logger("pdf_downloader")


class PdfDownloader:
    """
    Class responsible for handling PDF report downloads.
    Encapsulates all functionality related to fetching report content,
    generating PDFs, and creating appropriate responses.

    This class is framework-agnostic and can be used in any context.
    """

    @classmethod
    def get_reports_table(cls) -> AudienceReports:
        """Get the audience reports table from the registry."""
        return TableRegistry.get_table("audience_reports")

    @classmethod
    def normalize_user_report_ids(
        cls, report_id: Text, user_id: Text
    ) -> Tuple[Text, Text]:
        """
        Normalize user and report IDs, handling default case.

        Args:
            report_id: The report ID
            user_id: The user ID

        Returns:
            tuple: Normalized (user_id, report_id)
        """
        if "default" in report_id.lower():
            return "default", report_id
        return user_id, report_id

    @classmethod
    async def fetch_report_content(
        cls, user_id: Text, report_id: Text, segment_name: Optional[Text] = None
    ) -> List[Dict[Text, Text]]:
        """
        Fetch report content from database based on parameters.

        Args:
            user_id: The user ID
            report_id: The report ID
            segment_name: Optional segment name to filter by

        Returns:
            list: Report content

        Raises:
            ValueError: If report or segment not found
        """
        reports_table = cls.get_reports_table()

        if segment_name:
            logger.info(
                f"Fetching segment report: {segment_name} for user: {user_id}, report: {report_id}"
            )
            report = await reports_table.get_segment_report(
                user_id=user_id,
                report_id=report_id,
                title=segment_name,
            )

            if not report:
                logger.warning(
                    f"Segment not found: {segment_name} for user: {user_id}, report: {report_id}"
                )
                raise ValueError(
                    f"Segment '{segment_name}' not found in report '{report_id}'"
                )

            return [report]
        else:
            logger.info(
                f"Fetching full report for user: {user_id}, report: {report_id}"
            )
            report = await reports_table.get_report(
                user_id=user_id,
                report_id=report_id,
            )

            if not report or len(report) == 0:
                logger.warning(f"Report not found: {report_id} for user: {user_id}")
                raise ValueError(f"Report '{report_id}' not found for user '{user_id}'")

            return report

    @staticmethod
    def convert_and_validate_report(report_content: List[Dict[Text, Dict[Text, Any]]]) -> Text:
        """
        Convert report content to text and validate it.

        Args:
            report_content: The report content to convert

        Returns:
            str: The report as text

        Raises:
            ValueError: If the report is empty or invalid
        """
        # Convert report to text
        report_txt = ReportGenerator.report_to_text(report_content)

        # Validate report
        if not report_txt or len(report_txt.strip()) < 10:
            logger.error(f"Report content is empty or too short: {report_txt}")
            raise ValueError("Report content is empty or invalid")

        return report_txt

    @classmethod
    def remove_file(cls, path: Text) -> None:
        """
        Removes a file from the filesystem at the specified path.

        Args:
            path (Text): The file path to be removed.

        Returns:
            None: This function does not return any value.
        """
        if os.path.exists(path):
            try:
                os.unlink(path)
                logger.info(f"Successfully deleted file: {path}")
            except Exception as e:
                logger.warning(f"Failed to delete file {path}: {e}")

    @classmethod
    def generate_temp_filename(cls) -> Text:
        """
        Generate a unique temporary filename for the PDF.

        Returns:
            str: The temporary filename
        """
        return os.path.join(BASE_PATH, f"{uuid4().hex}.pdf")

    @classmethod
    def save_pdf(cls, text: Text, filename: Text) -> None:
        """
        Save text content as a PDF file.

        Args:
            text: The text content to save
            filename: The filename to save to
        """
        if not filename.endswith(".pdf"):
            filename += ".pdf"

        try:
            # Create a MarkdownPdf object and add the text as a section
            pdf = MarkdownPdf()
            pdf.add_section(Section(text, toc=False))
            pdf.save(filename)

            # Verify the PDF file was created and is not empty
            if not os.path.exists(filename):
                logger.error(f"PDF file was not created at {filename}")
                raise ValueError("Failed to generate PDF file")

            if os.path.getsize(filename) == 0:
                logger.error(f"Generated PDF file is empty: {filename}")
                cls.remove_file(filename)  # Clean up empty file
                raise ValueError("Generated PDF file is empty")

            logger.info(f"Saved report as PDF: {filename}")
        except Exception as e:
            logger.error(f"Error saving PDF: {e}", exc_info=True, stack_info=True)
            raise ValueError(f"Failed to save PDF: {str(e)}")

    @classmethod
    async def download_report(
        cls, user_id: Text, report_id: Text, segment_name: Optional[Text] = None
    ) -> Tuple[Text, Text, Optional[Text]]:
        """
        Main entry point: Generate a PDF file for a report or segment.

        This method handles the entire process from fetching report data to generating
        the PDF file, with proper error handling and cleanup.

        Args:
            user_id: The user ID
            report_id: The report ID
            segment_name: Optional segment name to filter by

        Returns:
            tuple: (temp_filename, report_id, segment_name)

        Raises:
            ValueError: If any step in the process fails
        """
        # Normalize user and report IDs, handling default case if necessary
        user_id, report_id = cls.normalize_user_report_ids(
            report_id=report_id, user_id=user_id
        )

        # Generate a unique temporary filename for the PDF
        temp_filename = cls.generate_temp_filename()

        try:
            # Fetch report content
            report_content = await cls.fetch_report_content(
                user_id, report_id, segment_name
            )

            # Convert report to text and validate
            report_txt = cls.convert_and_validate_report(report_content)

            # Generate PDF file
            cls.save_pdf(text=report_txt, filename=temp_filename)

            return temp_filename, report_id, segment_name

        except Exception as e:
            cls.remove_file(temp_filename)
            logger.error(
                f"Error in PDF generation process: {e}", stack_info=True, exc_info=True
            )
            raise ValueError(f"An error occurred while generating the PDF: {str(e)}")
