from threading import Lock, Thread
from typing import Text, Dict, Any
from src.helpers.logging import get_logger
import traceback
import asyncio

# Instantiate logger
logger = get_logger()


class Singleton:
    _instances = {}

    def __new__(cls, *args, **kwargs):
        class_name = cls.__name__
        if class_name not in cls._instances:
            logger.debug(f"Creating a new instance of {class_name}")
            cls._instances[class_name] = super(Singleton, cls).__new__(cls)
        return cls._instances[class_name]


class ManagedInstance:
    _instance = None
    _lock = Lock()
    _status = "idle"  # Possible statuses: "idle", "reloading", "fail", "success"

    @classmethod
    def get_instance(cls):
        with cls._lock:
            return cls._instance

    @classmethod
    def get_status(cls) -> Text:
        with cls._lock:
            return cls._status

    @classmethod
    def is_idle(cls) -> bool:
        with cls._lock:
            return cls._status == "idle"

    @classmethod
    def is_reloading(cls) -> bool:
        with cls._lock:
            return cls._status == "reloading"

    @classmethod
    def is_success(cls) -> bool:
        with cls._lock:
            return cls._status == "success"

    @classmethod
    def is_fail(cls) -> bool:
        with cls._lock:
            return cls._status == "fail"

    @classmethod
    def reload_instance(cls, *args, **kwargs) -> None:
        """
        Reload the managed instance with the given config.
        Runs the reload process in a separate thread.
        """

        def _reload():
            with cls._lock:
                cls._status = "reloading"
            try:
                instance = cls(*args, **kwargs)
                with cls._lock:
                    cls._instance = instance
                    cls._status = "success"
            except Exception as e:
                with cls._lock:
                    cls._instance = None
                    cls._status = "fail"
                logger.critical(
                    f"Error reloading instance of {cls.__name__}: {e}\n{traceback.format_exc()}"
                )
                raise e

        Thread(target=_reload).start()

    @classmethod
    def start_instance(cls, *args, **kwargs) -> None:
        cls.reload_instance(*args, **kwargs)


class AsyncManagedInstance:
    _instance = None
    _lock = asyncio.Lock()
    _status = "idle"  # Possible statuses: "idle", "reloading", "fail", "success"

    async def setup(self):
        raise NotImplementedError("Setup is not implemented.")

    @classmethod
    async def get_instance(cls):
        async with cls._lock:
            return cls._instance

    @classmethod
    async def get_status(cls) -> Text:
        async with cls._lock:
            return cls._status

    @classmethod
    async def is_idle(cls) -> bool:
        async with cls._lock:
            return cls._status == "idle"

    @classmethod
    async def is_reloading(cls) -> bool:
        async with cls._lock:
            return cls._status == "reloading"

    @classmethod
    async def is_success(cls) -> bool:
        async with cls._lock:
            return cls._status == "success"

    @classmethod
    async def is_fail(cls) -> bool:
        async with cls._lock:
            return cls._status == "fail"

    @classmethod
    async def _reload(cls, config: Dict[Text, Any]) -> None:
        """
        Reload the managed instance asynchronously.
        """
        async with cls._lock:
            cls._status = "reloading"

        try:
            instance = await cls.setup(config)
            async with cls._lock:
                cls._instance = instance
                cls._status = "success"

        except Exception as e:
            async with cls._lock:
                cls._instance = None
                cls._status = "fail"
            logger.critical(
                f"Error reloading instance of {cls.__name__}: {e}",
                stack_info=True,
                exc_info=True,
            )

    @classmethod
    async def reload_instance(cls, config: Dict[Text, Any]) -> None:
        """
        Start the reload process asynchronously using an asyncio task.
        """
        await cls._reload(config)

    @classmethod
    async def start_instance(cls, config: Dict[Text, Any]) -> None:
        await cls.reload_instance(config)
