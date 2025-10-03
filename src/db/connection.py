from psycopg import AsyncConnection
from psycopg.rows import dict_row
from typing import Text, List, Optional, Dict, Any
from src.helpers.logging import get_logger, log_execution_time
from src.helpers.utils import json_serializable_dict_row
from pydantic import BaseModel
from src.constants import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_PASSWORD


logger = get_logger()


class PostgresClient:
    def __init__(self, connection: AsyncConnection, database: Text) -> None:
        """Initialize the database client with a connection string."""
        self.database = database
        self.conn = connection
        print(database,connection)

    @classmethod
    async def connect(cls, database: Text) -> "PostgresClient":
        """Async factory method for initializing the client"""
        await cls.create_database_if_not_exists(database)
        conn = await AsyncConnection.connect(
            f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{database}",
            autocommit=True,
            row_factory=dict_row,
        )
        return cls(conn, database)

    @log_execution_time(logger)
    async def disconnect(self):
        """Close the database connection."""
        try:
            if await self.conn is not None:
                await self.conn.close()
                self.conn = None
                logger.info(f"Disconnected from the database: {self.database}.")
        except Exception as e:
            logger.critical(
                f"Failed to disconnect to `{self.database}`. Error: {e}", exc_info=True
            )
            raise ValueError(f"Failed to disconnect to `{self.database}`. Error: {e}")

    @log_execution_time(logger)
    async def run_query(self, query: str, _return: bool = False, params=None):
        """Execute an INSERT, UPDATE, or DELETE query."""
        if self.conn is None:
            raise RuntimeError(
                "Database connection is not established. Call `connect()` first."
            )
        try:
            cur = self.conn.cursor()
            await cur.execute(query, params)
            if _return:
                rows = await cur.fetchall()
                return [json_serializable_dict_row(row) for row in rows]
            logger.debug(f"Ran query: `{query}` successfully.")
        except Exception as e:
            logger.error(
                f"Error running query: `{query}`. Error: {str(e)}",
                stack_info=True,
                exc_info=True,
            )

    @log_execution_time(logger)
    async def create_table(self, table: Text, columns: List[Text]) -> None:
        # Create table if it doesn't exist
        query = f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    {",\n".join(columns)},
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    modified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
        logger.info(f"Creating table with query: {query}")
        await self.run_query(query)

    @log_execution_time(logger)
    async def creat_index(self, index_name: Text, table: Text, on_column: Text):
        query = f"""
                CREATE INDEX IF NOT EXISTS {index_name}
                ON {table}({on_column});
                """
        logger.info(f"Creating index with query: {query}")
        await self.run_query(query)

    @staticmethod
    async def create_database_if_not_exists(db_name: Text):
        conn_str = f"host={POSTGRES_HOST} dbname=postgres user={POSTGRES_USER} password={POSTGRES_PASSWORD} port={POSTGRES_PORT}"
        conn = await AsyncConnection.connect(conn_str, autocommit=True)
        cur = conn.cursor()
        await cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
        if await cur.fetchone():
            logger.info(f"Database '{db_name}' already exists.")
        else:
            await cur.execute(f"CREATE DATABASE {db_name}")
            logger.info(f"Database '{db_name}' created successfully.")
        await cur.close()

    @log_execution_time(logger)
    async def register_table(
        self, table: Text, columns: List[Text], indices: Optional[List[Text]] = None
    ) -> None:
        try:
            logger.info(f"Creating table `{table}`...")
            await self.create_table(table=table, columns=columns)
            logger.info(f"Created table `{table}` successfully.")
        except Exception as e:
            logger.critical(
                f"Failed to create table: `{table}`. Error: {str(e)}", exc_info=True
            )
            raise ValueError(f"Failed to create table: `{table}`. Error: {str(e)}")

        try:
            logger.info(f"Creating indices `{indices}`...")
            if indices:
                for index in indices:
                    await self.creat_index(
                        index_name=f"{self.database}_{table}_{index.replace(", ", "_")}",
                        table=table,
                        on_column=index,
                    )
            logger.info(f"Indices `{indices}` created succefully.")
        except Exception as e:
            logger.critical(
                f"Failed to create indices: `{indices}`. Error: {str(e)}", exc_info=True
            )
            raise ValueError(f"Failed to create indices: `{indices}`. Error: {str(e)}")


class PostgresTable:
    def __init__(
        self,
        client: PostgresClient,
        name: Text,
    ):
        self.client = client
        self.table = name

    @classmethod
    async def create(
        cls,
        client: PostgresClient,
        name: Text,
        columns: List[Text],
        indices: Optional[List[Text]] = None,
    ) -> "PostgresTable":
        """Async factory method to initialize PostgresTable"""
        table_instance = cls(client, name)
        await client.register_table(table=name, columns=columns, indices=indices)
        return table_instance

    @log_execution_time(logger)
    async def fetch_all(self, query: Text, params=None) -> Dict[Text, Any]:
        """Fetch all rows from the database."""
        if self.client.conn is None:
            raise RuntimeError(
                "Database connection is not established. Call `connect()` first."
            )

        results = await self.client.run_query(query=query, _return=True, params=params)
        return results

    @log_execution_time(logger)
    async def insert_row(self, data: BaseModel):
        data = data.model_dump()
        columns = ", ".join(data.keys())
        values = ", ".join(
            (
                f"'{str(value).replace("'", "''")}'"
                if (isinstance(value, str) or isinstance(value, list))
                else "NULL" if value is None else str(value)
            )
            for value in data.values()
        )
        query = f"""INSERT INTO {self.table} ({columns}) VALUES ({values});"""
        await self.client.run_query(query)

    @log_execution_time(logger)
    async def update_row(self, where_clause: Text, data: BaseModel) -> None:
        data = data.model_dump()
        # Build the set clause dynamically
        set_clauses = []
        for col, val in data.items():
            if isinstance(val, str) or isinstance(val, list):
                # Escape single quotes in string values.
                escaped_val = str(val).replace("'", "''")
                clause = f"{col} = '{escaped_val}'"
            elif val is None:
                clause = f"{col} = NULL"
            else:
                clause = f"{col} = {val}"
            set_clauses.append(clause)

        set_clause_str = ", ".join(set_clauses)
        query = f"UPDATE {self.table} SET {set_clause_str}, modified_at = NOW() WHERE {where_clause};"

        await self.client.run_query(query)

    @log_execution_time(logger)
    async def delete_row(self, where_clause: Text) -> None:
        query = f"DELETE FROM {self.table} WHERE {where_clause};"
        await self.client.run_query(query)
