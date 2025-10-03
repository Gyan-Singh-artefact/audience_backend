import re
from typing import Dict, Text, Optional


class MarkdownReportBuilder:
    """
    A class for building and formatting Markdown reports.

    This class provides methods to create well-formatted Markdown reports
    from dictionaries, fix heading hierarchies, and clean up Markdown content.
    """

    def __init__(self, default_heading_level: int = 3):
        """
        Initialize the MarkdownReportBuilder.

        Args:
            default_heading_level (int, optional): The default heading level to use for section titles
                                                  (default is 3 for '###')
        """
        self.default_heading_level = default_heading_level

    def build_report(
        self, report_dict: Dict[Text, Text], start_level: Optional[int] = None
    ) -> Text:
        """
        Build a properly formatted Markdown report from a dictionary.

        This method takes a dictionary where keys become section titles and values become
        the content, ensuring proper Markdown formatting throughout.

        Args:
            report_dict (Dict[Text, Text]): Dictionary with keys as section titles and values as content
            start_level (int, optional): The heading level to use for section titles
                                        (defaults to self.default_heading_level)

        Returns:
            Text: A properly formatted Markdown report
        """
        if not report_dict:
            return ""

        level = start_level if start_level is not None else self.default_heading_level

        # Initialize the report
        report_sections = []

        # Process each section
        for title, content in report_dict.items():
            # Format the title
            formatted_title = f"{'#' * level} {title.title().replace("_", " ")}"

            # Clean and format the content
            # formatted_content = self._clean_markdown_content(content)

            # Fix heading hierarchy in the content
            formatted_content = self.fix_heading_hierarchy(content, level + 1)

            # Add the section to the report
            report_sections.append(f"{formatted_title}\n\n{formatted_content}")

        # Join all sections with proper spacing
        return "\n\n".join(report_sections)

    def fix_heading_hierarchy(self, text: Text, start_level: int = None) -> Text:
        """
        Fix the title hierarchy in a Markdown text to ensure it starts with a specific heading level.

        This method adjusts all headings in the text to maintain proper hierarchy, starting from
        the specified level.

        Args:
            text (Text): The Markdown text to process
            start_level (int, optional): The starting heading level
                                        (defaults to self.default_heading_level)

        Returns:
            Text: The processed Markdown text with corrected heading hierarchy
        """
        if not text:
            return text

        level = start_level if start_level is not None else self.default_heading_level

        # Find all headings in the text
        heading_pattern = re.compile(r"^(#{1,6})\s+(.*?)$", re.MULTILINE)

        # Find the minimum heading level in the original text
        headings = heading_pattern.findall(text)
        if not headings:
            return text  # No headings found

        min_level = min(len(h[0]) for h in headings)

        # Calculate the level adjustment needed
        level_adjustment = level - min_level

        # Function to adjust a single heading match
        def adjust_heading(match):
            hashes = match.group(1)
            content = match.group(2)
            new_level = len(hashes) + level_adjustment

            # Ensure we don't exceed 6 levels (Markdown standard)
            new_level = min(new_level, 6)

            return "#" * new_level + " " + content

        # Replace all headings with adjusted levels
        return heading_pattern.sub(adjust_heading, text)

    @classmethod
    def format_report(
        cls, report_dict: Dict[Text, Text], heading_level: int = 3
    ) -> Text:
        """
        Class method for quick formatting of a report without instantiating the class.

        Args:
            report_dict (Dict[Text, Text]): Dictionary with keys as section titles and values as content
            heading_level (int, optional): The heading level to use for section titles (default is 3)

        Returns:
            Text: A properly formatted Markdown report
        """
        builder = cls(default_heading_level=heading_level)
        return builder.build_report(report_dict)
