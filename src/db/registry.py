from typing import Dict, Text, Any
from src.core.base import AsyncManagedInstance
from src.db.tables import ChatHistory, AudienceReports, UserPrompts
from src.constants import POSTGRES_CORE_DB
from src.db.connection import PostgresClient, PostgresTable


class TableRegistry(AsyncManagedInstance):
    _tables: Dict[Text, PostgresTable] = {}
    _registered_tables = {}

    @classmethod
    async def get_instance(cls) -> "TableRegistry":
        async with cls._lock:
            return cls._instance

    @classmethod
    async def setup(cls, config: Dict[Text, Dict[Text, Any]]) -> "TableRegistry":
        """
        Register all required tables here during initialization.
        Override this method in subclasses if needed.
        """
        tables = config.get("tables")

        client = await PostgresClient.connect(database=POSTGRES_CORE_DB)

        for name, table_config in tables.items():
            await cls.register_table(
                client=client, name=name, table_config=table_config
            )

        return cls

    @classmethod
    def add_table(cls, name, table):
        cls._tables[name] = table

    @classmethod
    async def register_table(
        cls, client: PostgresClient, name: Text, table_config: Dict[Text, Any]
    ):
        table = cls._tables[name]
        cls._registered_tables[name] = await table.create(
            client=client,
            name=table_config["name"],
            columns=table_config["columns"],
            indices=table_config.get("indices"),
        )

    @classmethod
    def get_table(cls, name):
        return cls._registered_tables.get(name)


# Register the chat_history table
TableRegistry.add_table("chat_history", ChatHistory)
TableRegistry.add_table("audience_reports", AudienceReports)
TableRegistry.add_table("user_prompts", UserPrompts)
