from dotenv import load_dotenv

load_dotenv()

from pathlib import Path
from src.constants import LOG_FILES, GENIUS_CONFIG_PATH, DATABASE_CONFIG_PATH

# Create the log directory if it doesn't exist
Path(LOG_FILES).mkdir(parents=True, exist_ok=True)

from src.api.docs.request import (
    chat_request_examples,
    report_info_examples,
    submit_prompt_examples,
    report_history_examples,
    prompt_request_examples,
    validate_report_id_request_examples,
)
from fastapi import FastAPI, Body, Depends, HTTPException
from starlette.background import BackgroundTask
from fastapi.responses import (
    RedirectResponse,
    StreamingResponse,
    JSONResponse,
    FileResponse,
)
from fastapi.middleware.cors import CORSMiddleware
from src.core.genius import Genius
from src.db.registry import TableRegistry
from src.api.schemas.requests import (
    ChatRequest,
    DownloadPdfRequest,
    DeleteReportRequest,
    ReportInfoRequest,
    SubmitPromptRequest,
    ReportHistoryRequest,
    GetPromptRequest,
    ValidateReportIdRequest,
)
from src.helpers.utils import load_file
from src.helpers.api import http_response
from src.helpers.logging import get_logger
from io import BytesIO
from contextlib import asynccontextmanager
from src.report_engine.pdf_downloader import PdfDownloader

logger = get_logger("app")

try:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """
        Manages the lifecycle of the FastAPI application.

        This async context manager initializes necessary resources when the application starts
        and provides a clean way to release resources when the application shuts down.

        Args:
            app (FastAPI): The FastAPI application instance that this lifespan function is managing.

        Yields:
            None: Control is yielded back to the FastAPI framework after initialization
                  and before shutdown.
        """
        # Load table registry configuration
        db_config = load_file(DATABASE_CONFIG_PATH)
        await TableRegistry.start_instance(db_config)

        # Load genius configuration
        llm_config = {
            "type": "openai",
            "params": {
                "model": "gpt-4o",
                "temperature": 0,
            },
        }
        await Genius.start_instance(llm_config)

        yield
        # Close connections

    # Instantiate app
    app = FastAPI(
        title="LLM Chatbot",
        version="1.0",
        description="A simple api server using Langchain's Runnable interfaces",
        root_path="/api",
        lifespan=lifespan,
    )

    # Set all CORS enabled origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    # Add API docs
    @app.get("/docs")
    async def redirect_root_to_docs() -> RedirectResponse:
        """
        Redirects the root endpoint to the API documentation page.

        This endpoint handles requests to the root path and redirects users
        to the Swagger UI documentation page for the API.

        Returns:
            RedirectResponse: A redirect response that sends the client to the '/docs' URL,
                             which displays the auto-generated API documentation.
        """
        return RedirectResponse("/docs")

    # Add liveness endpoint
    @app.get("/live")
    async def is_live() -> JSONResponse:
        """
        Health check endpoint to verify if the service is running.

        This endpoint provides a simple way to check if the API is operational.
        It always returns a successful response with a boolean flag indicating
        that the service is live.

        Returns:
            JSONResponse: A JSON response with a status code of 200 and a data payload
                         containing {'is_live': True} to indicate the service is operational.
        """
        response = {"is_live": True}
        return http_response(data=response, status_code=200)

    # Readiness check
    @app.get("/ready")
    async def is_ready() -> JSONResponse:
        """
        Readiness check endpoint to verify if the service and its dependencies are fully operational.

        This endpoint checks if both the Genius LLM service and the TableRegistry database
        connections are successfully initialized and ready to handle requests. It's typically
        used by load balancers, orchestration systems, or monitoring tools to determine
        if the service should receive traffic.

        Returns:
            JSONResponse: A JSON response with:
                - status_code=200 and data={"status": "Ready"} if all systems are operational
                - status_code=503 and data={"status": "Not ready"} if any system is not ready,
                  indicating the service is temporarily unavailable
        """
        is_ready = await Genius.is_success() and await TableRegistry.is_success()
        if is_ready:
            response = {"status": "Ready"}
            status_code = 200
        else:
            response = {"status": "Not ready"}
            status_code = 503
        return http_response(data=response, status_code=status_code)

    # Add graph image endpoint
    @app.get("/graph")
    async def display_image() -> StreamingResponse:
        """
        Endpoint to display an image generated by a function.

        Returns:
            StreamingResponse: The response containing the image.
        """
        # Retrieve the image
        genius = await Genius.get_instance()
        image = genius.graph_image

        # Convert the PIL image to a stream
        image_stream = BytesIO()
        image.save(image_stream, format="JPEG")  # Use the desired format
        image_stream.seek(0)

        # Serve the image
        return StreamingResponse(image_stream, media_type="image/jpeg")

    # Reload endpoint
    @app.get("/reload")
    async def reload_instance() -> JSONResponse:
        """
        Endpoint to reload the Genius instance with a new configuration.

        This function checks if a reload operation is already in progress. If not,
        it loads a new configuration from the specified path and initiates a reload
        of the Genius instance with the new settings.

        Returns:
            JSONResponse: A JSON response containing:
                - If reload is already in progress: A message indicating the conflict
                  with status code 409
                - If reload is initiated: A success message with status code 200
        """
        if await Genius.is_reloading():
            response = {"message": "Reload already in progress."}
            status_code = 409
        else:
            new_config = load_file(GENIUS_CONFIG_PATH)
            await Genius.reload_instance(new_config)
            response = {
                "message": "Reload started with new config.",
            }
            status_code = 200
        return http_response(data=response, status_code=status_code)

    # Download report endpoint
    @app.get("/download_report")
    async def download_pdf(request: DownloadPdfRequest = Depends()) -> FileResponse:
        """
        Endpoint to download a report as a PDF.

        This endpoint allows downloading either a full report or a specific segment report as a PDF file.
        The temporary PDF file is automatically deleted after it's sent to the client.

        Args:
            request: The download request parameters including user_id, report_id, and optional segment_name.

        Returns:
            FileResponse: The PDF file response.

        Raises:
            HTTPException: If the report or segment is not found, or if there's an error generating the PDF.
        """
        try:
            # Generate the PDF file using the new download_report method
            temp_filename, report_id, segment_name = (
                await PdfDownloader.download_report(
                    user_id=request.user_id,
                    report_id=request.report_id,
                    segment_name=request.segment_name,
                )
            )

            # Create a meaningful filename for the downloaded file
            download_filename = f"report_{report_id}"
            if segment_name:
                download_filename += f"_{segment_name}"
            download_filename += ".pdf"

            # Return the file with a background task to delete it after sending
            return FileResponse(
                path=temp_filename,
                filename=download_filename,
                media_type="application/pdf",
                background=BackgroundTask(PdfDownloader.remove_file, temp_filename),
            )

        except ValueError as e:
            logger.error(
                f"Value error in download_pdf endpoint: {e}",
                stack_info=True,
                exc_info=True,
            )
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            logger.error(
                f"Error in download_pdf endpoint: {e}", stack_info=True, exc_info=True
            )
            raise HTTPException(
                status_code=500,
                detail=f"An error occurred while processing the download request: {str(e)}",
            )

    # Delete report endpoint
    @app.delete("/delete_report")
    async def delete_report(request: DeleteReportRequest = Depends()) -> JSONResponse:
        """
        Endpoint to delete a specific report from the database.

        This function removes a report identified by the report_id for a specific user.
        It interacts with the audience_reports table in the database to perform the deletion.

        Args:
            request (DeleteReportRequest): A dependency-injected request object containing:
                - user_id (str): The ID of the user who owns the report
                - report_id (str): The ID of the report to be deleted

        Returns:
            JSONResponse: A response containing:
                - On success: A message confirming successful deletion with 200 status code
                - On failure: An error message with 500 status code
        """
        try:
            # Get the table registry instance
            reports_table = TableRegistry.get_table("audience_reports")
            await reports_table.delete_report(
                user_id=request.user_id, report_id=request.report_id
            )
            response = {"message": "Report deleted successfully."}
            status_code = 200
        except Exception as e:
            response = {"message": f"Error deleting report: {str(e)}"}
            status_code = 500
            logger.error(f"Error in chat endpoint: {e}", stack_info=True, exc_info=True)
        return http_response(data=response, status_code=status_code)

    # Add get report info endpoint
    @app.post("/get_report_info")
    async def get_report_info(
        report_info_request: ReportInfoRequest = Body(
            ..., openapi_examples=report_info_examples
        )
    ) -> JSONResponse:
        """
        Endpoint to get report info.

        Args:
            user_id (str): The ID of the user.
            report_id (str): The ID of the report.

        Returns:
            JSONResponse: The response containing the report info.
        """
        if "default" in report_info_request.report_id.lower():
            user_id = "default"
        else:
            user_id = report_info_request.user_id
        try:
            # Get the table registry instance
            reports_table = TableRegistry.get_table("audience_reports")

            # Get the prompt associated with the report
            prompt_id = await reports_table.get_report_prompt_id(
                user_id=user_id,
                report_id=report_info_request.report_id,
            )

            # Get the report segments
            segments = await reports_table.get_report_segments(
                user_id=user_id,
                report_id=report_info_request.report_id,
            )

            # Get the report info from the database
            response = {
                "prompt_id": prompt_id,
                "segments": segments,
            }
            status_code = 200
        except Exception as e:
            logger.error(
                f"Error in get_report_info endpoint: {e}",
                stack_info=True,
                exc_info=True,
            )
            response = {"error": str(e)}
            status_code = 500
        return http_response(status_code=status_code, data=response)

    # Validate report id
    @app.post("/validate_report_id")
    async def validate_report_id(
        validate_report_id_request: ValidateReportIdRequest = Body(
            ..., openapi_examples=validate_report_id_request_examples
        )
    ) -> JSONResponse:
        repors_table = TableRegistry.get_table("audience_reports")

        try:
            results = await repors_table.get_report(
                user_id=validate_report_id_request.user_id,
                report_id=validate_report_id_request.report_id,
            )

            if not results:
                response = {
                    "message": f"Report ID: `{validate_report_id_request.report_id}` is new for user: `{validate_report_id_request.user_id}`."
                }
                status_code = 200
            else:
                response = {"message": "Invalid report ID."}
                status_code = 404
        except Exception as e:
            logger.error(
                f"Error in validate_report_id endpoint: {e}",
                stack_info=True,
                exc_info=True,
            )
            response = {"error": str(e)}
            status_code = 500

        return http_response(status_code=status_code, data=response)

    # Add get prompt
    @app.post("/get_prompt")
    async def get_prompt(
        prompt_request: GetPromptRequest = Body(
            ..., openapi_examples=prompt_request_examples
        )
    ) -> JSONResponse:
        """
        Endpoint to retrieve a specific prompt from the database.

        This function fetches a prompt identified by prompt_id for a specific user.
        If the prompt_id is 'default', it uses the default user ID regardless of
        what was provided in the request.

        Args:
            prompt_request (GetPromptRequest): A request object containing:
                - user_id (str): The ID of the user who owns the prompt
                - prompt_id (str): The ID of the prompt to retrieve

        Returns:
            JSONResponse: A response containing:
                - On success: A JSON object with the prompt text and 200 status code
                - On failure: An error message with 500 status code
        """
        user_id = (
            "default"
            if prompt_request.prompt_id == "default"
            else prompt_request.user_id
        )

        try:
            prompt_table = TableRegistry.get_table("user_prompts")
            prompt = await prompt_table.get_prompt(
                user_id=user_id, prompt_id=prompt_request.prompt_id
            )
            response = {"prompt": prompt}
            status_code = 200
        except Exception as e:
            logger.error(
                f"Error in get_prompt endpoint: {e}", stack_info=True, exc_info=True
            )
            response = {"error": str(e)}
            status_code = 500
        return http_response(status_code=status_code, data=response)

    # Add submit-prompt endpoint
    @app.post("/submit_prompt")
    async def submit_prompt(
        prompt_request: SubmitPromptRequest = Body(
            ..., openapi_examples=submit_prompt_examples
        )
    ) -> JSONResponse:
        """
        Endpoint to submit a prompt and get a response.

        Args:
            user_id (str): The ID of the user.
            prompt (str): The prompt text.

        Returns:
            JSONResponse: The response from the chatbot.
        """
        try:
            prompt_table = TableRegistry.get_table("user_prompts")

            # Add the prompt to the table
            prompt_id = await prompt_table.add_prompt(
                user_id=prompt_request.user_id, prompt=prompt_request.prompt
            )
            response = {"prompt_id": prompt_id}
            status_code = 200
            logger.info("Successfully submitted prompt.")
        except Exception as e:
            logger.error(
                f"Error in submit-prompt endpoint: {e}", stack_info=True, exc_info=True
            )
            response = {"error": str(e)}
            status_code = 500
        return http_response(status_code=status_code, data=response)

    # Add chat endpoint
    @app.post("/get_report_history")
    async def get_report_history(
        report_history_request: ReportHistoryRequest = Body(
            ..., openapi_examples=report_history_examples
        )
    ) -> JSONResponse:
        """
        Endpoint to retrieve the history of reports for a specific user.

        This function fetches a list of reports that belong to the specified user,
        with an optional limit on the number of reports returned. The reports are
        retrieved from the audience_reports table in the database.

        Args:
            report_history_request (ReportHistoryRequest): A request object containing:
                - user_id (str): The ID of the user whose report history is being requested
                - limit (int, optional): The maximum number of reports to return

        Returns:
            JSONResponse: A response containing:
                - On success: A JSON object with the list of reports and 200 status code
                - On failure: An error message with 500 status code
        """
        try:
            reports_table = TableRegistry.get_table("audience_reports")
            response = await reports_table.get_reports_by_user(
                user_id=report_history_request.user_id,
                limit=report_history_request.limit,
            )
            status_code = 200
        except Exception as e:
            logger.error(f"Error in chat endpoint: {e}", stack_info=True, exc_info=True)
            response = {"error": str(e)}
            status_code = 500
        return http_response(status_code=status_code, data=response)

    # Add chat endpoint
    @app.post("/chat")
    async def chat(
        chat_request: ChatRequest = Body(..., openapi_examples=chat_request_examples)
    ) -> JSONResponse:
        """
        Endpoint to process chat interactions with the AI assistant.

        This function handles incoming chat requests, processes them through the Genius
        instance, and returns the AI's response. It supports contextual conversations
        by associating messages with specific users, reports, and prompts.

        Args:
            chat_request (ChatRequest): A request object containing:
                - user_input (str): The message text from the user
                - user_id (str): Identifier for the user sending the message
                - report_id (str): Identifier for the report context of the conversation
                - prompt_id (str): Identifier for the prompt associated with this conversation

        Returns:
            JSONResponse: A response containing:
                - On success: The AI's response to the user's input with 200 status code
                - On failure: An error message with 500 status code
        """
        try:
            genius = await Genius.get_instance()
            response = await genius.chat(
                user_input=chat_request.user_input,
                user_id=chat_request.user_id,
                report_id=chat_request.report_id,
                prompt_id=chat_request.prompt_id,
                audience_type=chat_request.audience_type,
            )
            status_code = 200
        except Exception as e:
            logger.error(f"Error in chat endpoint: {e}", stack_info=True, exc_info=True)
            response = {"error": str(e)}
            status_code = 500
        return http_response(status_code=status_code, data=response)

except Exception as e:
    logger.critical(
        f"An unexpected error occurred: {e}", stack_info=True, exc_info=True
    )
    logger.info("Shutting Down.")
