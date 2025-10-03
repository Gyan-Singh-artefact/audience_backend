rate_response_examples = {
    200: {
        "description": "People successfully found",
        "content": {
            "application/json": {
                "example": [{"name": "Alice", "age": 83}, {"name": "Bob", "age": 77}]
            }
        },
    },
    404: {"description": "People not found"},
}


chat_response_examples = {
    "0": {
        "summary": "Non-SQL Response",
        "description": "An example of generating a chart.",
        "value": {
            "message_id": "0602a6f41a6649a7b540e12890294ded",
            "ai_output": "Hello, how are you?",
            "dataframe": None,
            "sql_query": None,
        },
    },
    "1": {
        "summary": "Succeful SQL Response",
        "description": "An example of generating a chart.",
        "value": {
            "message_id": "0602a6f41a6649a7b540e12890294ded",
            "ai_output": "The total number of clicks is 1000",
            "dataframe": "gs://path/to/dataframe.csv",
            "sql_query": "SELECT sum(clicks) FROM my_table",
        },
    },
    "2": {
        "summary": "Failed SQL Query Execution",
        "description": "An example of generating a chart.",
        "value": {
            "message_id": "0602a6f41a6649a7b540e12890294ded",
            "ai_output": "Sorry, something went wrong executing the SQL query.",
            "dataframe": None,
            "sql_query": "SELECT * FROM my_table",
        },
    },
    "3": {
        "summary": "Out of Scope Query",
        "description": "An example of generating a chart.",
        "value": {
            "message_id": "0602a6f41a6649a7b540e12890294ded",
            "ai_output": "Sorry, I don't know how to answer this question.",
            "dataframe": None,
            "sql_query": None,
        },
    },
}
