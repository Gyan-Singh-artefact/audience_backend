from typing import Text, List, Optional, Literal, Dict, Any
from src.schemas import (
    ChatHistoryRow,
    AudienceReportRow,
    MessageFeedbackRow,
    MessageRatingRow,
    UserPromptRow,
    AudienceReportIdRow,
    TokenUsageRow,
)
from src.db.connection import PostgresTable, PostgresClient
from uuid import uuid4
from src.constants import CHAT_HISTORY_SOURCE


## Chat history table
class ChatHistory(PostgresTable):
    async def add_user_message(
        self, content: Text, message_id: Text, user_id: Text
    ) -> None:
        # Create a row object
        row = ChatHistoryRow(
            user_id=user_id, message_id=message_id, role="user", content=content
        )

        # Add user message to db
        await self.insert_row(data=row)

    async def add_ai_message(
        self,
        user_id: Text,
        message_id: Text,
        content: Text,
        sql_query: Optional[Text] = None,
    ) -> None:

        # Create a row object
        row = ChatHistoryRow(
            user_id=user_id,
            message_id=message_id,
            role="ai",
            content=content,
            sql_query=sql_query,
        )

        # Add ai message to db
        await self.insert_row(data=row)

    async def add_message_feedback(
        self,
        message_id: Text,
        feedback_message: Text,
    ) -> None:
        # Create a row object
        row = MessageFeedbackRow(
            feedback_message=feedback_message,
        )

        # Add feedback message to db
        await self.update_row(
            where_clause=f"message_id = '{message_id}' AND role='ai'", data=row
        )

    async def add_message_rating(
        self, message_id: Text, rating: Literal["good", "bad"]
    ) -> None:

        # Create a row object
        row = MessageRatingRow(rating=rating)

        # Add rating message to db
        await self.update_row(
            where_clause=f"message_id = '{message_id}' AND role='ai'", data=row
        )

    async def get_chat_history(
        self,
        user_id: Text,
        columns: List[Text],
        message_id: Optional[Text] = None,
        from_timestamp: Optional[int] = None,
        to_timestamp: Optional[int] = None,
        limit: Optional[int] = None,
        order: Optional[Literal["DESC", "ASC"]] = "ASC",
        order_by: Optional[Text] = "created_at",
    ) -> List[Dict[Text, Any]]:
        columns = ", ".join(columns)

        _filter = f"user_id='{user_id}'"

        if message_id:
            _filter += f" AND message_id='{message_id}'"

        if from_timestamp:
            _filter += f" AND created_at>='{from_timestamp}'"

        if to_timestamp:
            _filter += f" AND created_at<='{to_timestamp}'"

        query = f"""
        SELECT {columns}
        FROM {self.table}
        WHERE source='{CHAT_HISTORY_SOURCE}' AND {_filter}
        """
        if order or order_by:
            assert order and order_by, "Must specify order and order_by."
            query += f"\nORDER BY {order_by} {order}"

        if limit:
            query += f"\nLIMIT {limit}"
        result = await self.fetch_all(query)

        return result

    def format_messages(self, messages: List[Dict[Text, Any]]) -> Text:
        """
        Formats a list of message dictionaries into a single string.

        Parameters:
        messages (List[Dict[Text, Text]]): A list of dictionaries, each containing 'user' and 'assistant' keys
                                        representing the conversation between a human and an AI.

        Returns:
        Text: A formatted string where each message is represented with 'Human' and 'AI' labels.
        """

        # Assert user-ai couple
        assert (
            len(messages) % 2 == 0
        ), "Chat history must be a list of user-ai message pairs. \
            Found an odd number of chat history."

        # Sort messages
        reshaped_messages = [messages[i : i + 2] for i in range(0, len(messages), 2)]
        reshaped_messages.reverse()

        parsed_messages = []
        for elem in reshaped_messages:
            s = {}
            s["ai"] = elem[0]["content"]
            s["user"] = elem[1]["content"]
            parsed_messages.append(s)

        formatted_output = "\n".join(
            [f"Human: {elem['user']}\nAI: {elem['ai']}" for elem in parsed_messages]
        )
        return formatted_output

    def transform_messages(
        self, messages: List[Dict[Text, Any]]
    ) -> List[Dict[Text, Any]]:
        """
        Transforms a list of message dictionaries into a structured format.

        This function groups messages by their message_id and organizes them into a format
        that includes the user's question, the AI's response, and any associated SQL query.

        Parameters:
        messages (List[Dict[Text, Any]]): A list of dictionaries.

        Returns:
        List[Dict[Text, Any]]: A list of dictionaries.
        """
        # Group messages by message_id
        grouped = {}
        for msg in messages:
            message_id = msg["message_id"]
            if message_id not in grouped:
                grouped[message_id] = {"user": None, "ai": None}
            grouped[message_id][msg["role"]] = msg

        # Transform the grouped messages into the desired format
        result = []
        for message_id, roles in grouped.items():
            user_content = roles["user"]["content"] if roles["user"] else ""
            ai_content = roles["ai"]["content"] if roles["ai"] else ""
            ai_sql_query = roles["ai"]["sql_query"] if roles["ai"] else ""

            transformed_message = {
                "message_id": message_id,
                "question": user_content,
                "response": ai_content,
                "dataframe": "",
                "sql_query": ai_sql_query or "",
                "fig": "",
            }
            result.append(transformed_message)

        return result


## User prompt table
class UserPrompts(PostgresTable):
    # Add a new prompt
    async def add_prompt(
        self,
        user_id: Text,
        prompt: List[Dict[Text, Text]],
    ) -> Text:

        # Generate a unique prompt_id
        prompt_id = uuid4().hex

        # Add order to prompt
        for i, elem in enumerate(prompt, start=0):
            elem["order"] = i
            elem["title"] = elem["title"].lower().replace(" ", "_")

        # Construct the row
        row = UserPromptRow(
            user_id=user_id,
            prompt_id=prompt_id,
            prompt=prompt,
        )

        # Add the prompt to the table
        await self.insert_row(data=row)

        return prompt_id

    # Get the prompt of a specific report
    async def get_prompt(
        self, user_id: Text, prompt_id: Text
    ) -> Dict[Text, Text] | None:
        results = await self.client.run_query(
            query=f"SELECT prompt FROM {self.table} WHERE user_id='{user_id}' AND prompt_id='{prompt_id}';",
            _return=True,
        )

        return results[0].get("prompt") if results else None

    # Get a prompt section
    async def get_prompt_section(
        self, user_id: Text, section: Text, prompt_id: Text
    ) -> Dict[Text, Text] | None:

        results = await self.client.run_query(
            query=f"""
        SELECT elem
        FROM {self.table}, jsonb_array_elements(prompt) AS elem
        WHERE elem->>'title' = '{section}' AND user_id='{user_id}' AND prompt_id='{prompt_id}';
        """,
            _return=True,
        )
        return results[0].get("elem") if results else None

    # Get prompt title order
    async def get_prompt_title_order(
        self,
        user_id: Text,
        prompt_id: Text,
    ) -> Dict[Text, int]:
        """
        Get the order mapping for prompt titles.

        Args:
            user_id: The user ID
            prompt_id: The prompt ID

        Returns:
            Dict[Text, int]: A dictionary mapping title names to their order values
        """
        results = await self.get_prompt(user_id=user_id, prompt_id=prompt_id)

        if not results:
            return {}

        title_order = {}

        for item in results:
            title = item.get("title")
            order = item.get("order", 999)  # Default high value if order not specified
            if title and title != "goal":
                title_order[title] = order
        return title_order

    # Update a report
    async def update_prompt(
        self,
        user_id: Text,
        prompt_id: Text,
        prompt: Dict[Text, Text],
    ) -> None:

        # Construct the row
        row = UserPromptRow(
            user_id=user_id,
            prompt_id=prompt_id,
            prompt=prompt,
        )

        await self.update_row(
            data=row,
            where_clause=f"user_id='{user_id}' AND prompt_id='{prompt_id}'",
        )

    # Update a prompt section value
    async def update_prompt_section_value(
        self,
        user_id: Text,
        prompt_id: Text,
        section: Text,
        new_section_value: Text,
    ) -> None:

        # Get report
        prompt = await self.get_prompt(
            user_id=user_id,
            prompt_id=prompt_id,
        )

        # Update section in prompt
        prompt[section] = new_section_value

        # Add the new prompt section
        new_row = UserPromptRow(
            user_id=user_id,
            prompt_id=prompt_id,
            prompt=prompt,
        )

        await self.update_row(
            data=new_row,
            where_clause=f"user_id='{user_id}' AND prompt_id='{prompt_id}'",
        )

    # Update a prompt section value
    async def update_prompt_section_name(
        self,
        user_id: Text,
        prompt_id: Text,
        section_name: Text,
        new_section_name: Text,
    ) -> None:

        # Get report
        prompt = await self.get_prompt(
            user_id=user_id,
            prompt_id=prompt_id,
        )

        prompt = prompt.get("prompt")

        # Update section name in prompt
        prompt[new_section_name] = prompt[section_name]
        del prompt[section_name]  # Remove existing section

        # Add the new prompt section
        new_row = UserPromptRow(
            user_id=user_id,
            prompt_id=prompt_id,
            prompt=prompt,
        )

        await self.update_row(
            data=new_row,
            where_clause=f"user_id='{user_id}' AND prompt_id='{prompt_id}'",
        )


## Audience report table
class AudienceReports(PostgresTable):

    @classmethod
    async def create(
        cls,
        client: PostgresClient,
        name: Text,
        columns: List[Text],
        indices: Optional[List[Text]] = None,
    ) -> PostgresTable:
        # Perform the extra operation on the client
        await client.run_query(
            query="""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1
                        FROM information_schema.table_constraints
                        WHERE constraint_name = 'fk_prompt'
                        AND table_name = 'audiencereports'
                    ) THEN
                        ALTER TABLE audiencereports
                        ADD CONSTRAINT fk_prompt FOREIGN KEY (prompt_id) REFERENCES userprompts(prompt_id);
                    END IF;
                END
                $$;
                """,
            _return=False,
        )

        # Call the parent's create method to register the table
        return await super().create(client, name, columns, indices)

    # Add a new report
    async def add_report(
        self,
        user_id: Text,
        report_id: Text,
        prompt_id: Text,
        report: Dict[Text, Dict[Text, Text]],
    ) -> None:

        row = AudienceReportRow(
            user_id=user_id,
            report_id=report_id,
            prompt_id=prompt_id,
            report=report,
        )

        await self.insert_row(data=row)

    # Get a full report
    # async def get_report(
    #     self,
    #     user_id: Text,
    #     report_id: Text,
    # ) -> Dict[Text, Dict[Text, Text]] | None:
    #     results = await self.client.run_query(
    #         query=f"SELECT report FROM {self.table} WHERE user_id='{user_id}' AND report_id='{report_id}';",
    #         _return=True,
    #     )
        

    #     return results[0].get("report") if results else None
    async def get_report(
    self,
    user_id: Text,
    report_id: Text,
) -> Dict[Text, Dict[Text, Text]] | None:
        query = f"SELECT report FROM {self.table} WHERE user_id='{user_id}' AND report_id='{report_id}';"
        
        print(f"\n=== DEBUG get_report ===")
        print(f"Table name: {self.table}")
        print(f"Query: {query}")
        
        results = await self.client.run_query(
            query=query,
            _return=True,
        )
        
        print(f"Results: {results}")
        print(f"Results count: {len(results) if results else 0}")
        
        return results[0].get("report") if results else None

    # Get report by user
    async def get_reports_by_user(
        self, user_id: Text, limit: Optional[int] = None
    ) -> List[Dict[Text, Text]] | None:
        query = (
            f"SELECT report_id, created_at FROM {self.table} WHERE user_id='{user_id}'"
        )
        if limit:
            query += f" LIMIT {limit}"

        results = await self.client.run_query(query=query, _return=True)

        return results if results else None

    # Get a report prompt id
    async def get_report_prompt_id(
        self,
        user_id: Text,
        report_id: Text,
    ) -> Text | None:
        # Get the prompt ID for the report
        prompt_id = await self.client.run_query(
            query=f"SELECT prompt_id FROM {self.table} WHERE user_id='{user_id}' AND report_id='{report_id}';",
            _return=True,
        )
        return prompt_id[0].get("prompt_id") if prompt_id else None

    # Get a report segment
    async def get_segment_report(
        self, user_id: Text, report_id: Text, title: Text
    ) -> Dict[Text, Text] | None:

        results = await self.client.run_query(
            query=f"""
        SELECT elem
        FROM {self.table}, jsonb_array_elements(report) AS elem
        WHERE elem->'title'->>'content' = '{title}' AND user_id='{user_id}' AND report_id='{report_id}';
        """,
            _return=True,
        )
        return results[0].get("elem") if results else None
    async def get_report_segments(self, user_id: Text, report_id: Text) -> List[Text] | None:
        results = await self.get_report(user_id, report_id)
        
        # Add these debug lines
        import json
        print(f"\n=== DEBUG get_report_segments ===")
        print(f"user_id: {user_id}, report_id: {report_id}")
        print(f"results type: {type(results)}")
        print(f"results: {json.dumps(results, indent=2) if results else None}")
        
        if not results:
            print("No results - returning None")
            return None
        
        try:
            segments = [elem.get("title").get("content") for elem in results]
            print(f"Extracted segments: {segments}")
            return segments
        except Exception as e:
            print(f"ERROR extracting segments: {e}")
            return None

    # async def get_report_segments(
    #     self, user_id: Text, report_id: Text
    # ) -> List[Text] | None:
    #     results = await self.get_report(user_id, report_id)
    #     return (
    #         [elem.get("title").get("content") for elem in results] if results else None
    #     )

    # Update a report
    async def update_report(
        self,
        user_id: Text,
        report_id: Text,
        report: List[Dict[Text, Text]],
    ) -> None:

        prompt_id = await self.get_report_prompt_id(user_id, report_id)

        # Construct the row
        row = AudienceReportRow(
            user_id=user_id,
            report_id=report_id,
            prompt_id=prompt_id,
            report=report,
        )

        await self.update_row(
            data=row,
            where_clause=f"user_id='{user_id}' AND report_id='{report_id}'",
        )

    # Update a report id
    async def update_report_id(
        self,
        user_id: Text,
        report_id: Text,
        new_report_id: Text,
    ) -> None:

        # Construct the row
        row = AudienceReportIdRow(
            report_id=new_report_id,
        )

        await self.update_row(
            data=row,
            where_clause=f"user_id='{user_id}' AND report_id='{report_id}'",
        )

    async def delete_report(
        self,
        user_id: Text,
        report_id: Text,
    ):
        await self.delete_row(
            where_clause=f"user_id='{user_id}' AND report_id='{report_id}'",
        )


## Token usage table
class TokenUsage(PostgresTable):

    async def add_completion_token_usage(
        self, input_tokens: int, output_tokens: int, model_name: Text
    ) -> None:
        # Create a row object
        row = TokenUsageRow(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=model_name,
            query_type="completion",
        )

        # Add user message to db
        await self.insert_row(data=row)

    async def add_embeddings_token_usage(
        self, input_tokens: int, output_tokens: int, model_name: Text
    ) -> None:
        # Create a row object
        row = TokenUsageRow(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=model_name,
            query_type="embeddings",
        )

        # Add user message to db
        await self.insert_row(data=row)
