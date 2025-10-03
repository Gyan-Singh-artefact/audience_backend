from os.path import join, dirname, abspath, exists
from src.helpers.utils import load_file
from functools import wraps
import logging.config
import logging
import inspect
import time
from typing import Any


"""
1. Debug: Debug is the lowest severity level and provides a
    detailed account of the application's state and execution.
2. Info: Info is used to provide general information about the
    application's operation, such as when it starts or stops.
3. Warning: Warning is used to indicate potential issues that
    do not prevent the application from running but may require
    attention. The application can continue to run after a warning.
4. Error: Error is used to indicate that the application has
    encountered a problem that prevents it from operating correctly
    but does not immediately halt the application.
5. Critical: Critical is the highest severity level and is used
    to indicate that the application has encountered a fatal error
    that prevents it from running. The application must stop running
    after a critical error.
"""


def log_init(logger):
    def decorator(cls_or_init):
        # Check if we're decorating a class or an __init__ method
        if inspect.isclass(cls_or_init):
            orig_init = cls_or_init.__init__

            @wraps(orig_init)
            def wrapper(self, *args, **kwargs):
                # Log the class name and arguments
                arg_names = orig_init.__code__.co_varnames[
                    1 : orig_init.__code__.co_argcount
                ]
                arg_dict = {arg: val for arg, val in zip(arg_names, args)}
                arg_dict.update(kwargs)
                logger.debug(
                    f"Initialized {cls_or_init.__name__} object with the args {arg_dict}"
                )
                return orig_init(self, *args, **kwargs)

            cls_or_init.__init__ = wrapper
            return cls_or_init
        else:

            @wraps(cls_or_init)
            def wrapper(self, *args, **kwargs):
                # Log the class name and arguments
                arg_names = cls_or_init.__code__.co_varnames[
                    1 : cls_or_init.__code__.co_argcount
                ]
                arg_dict = {arg: val for arg, val in zip(arg_names, args)}
                arg_dict.update(kwargs)
                logger.debug(
                    f"Initialized {self.__class__.__name__} object with the args {arg_dict}"
                )
                return cls_or_init(self, *args, **kwargs)

            return wrapper

    return decorator


def setup_logging():
    """
    Set up logging configuration.
    Loads the configuration from a YAML file or applies a default configuration if the file is not found.
    """
    base_path = dirname(dirname(dirname(abspath(__file__))))
    logs_cfg_path = join(base_path, "configs", "logging.yml")
    if exists(logs_cfg_path):
        logging_config = load_file(logs_cfg_path)
        logging.config.dictConfig(logging_config)
    else:
        print(
            f"Warning: Logging configuration file not found at {logs_cfg_path}. Using default configuration."
        )


def get_logger(name: str | None = None) -> logging.Logger:
    """
    Returns a logger with the specified name, ensuring that it is configured only once.
    """
    if name is None:
        name = "app"
    if not logging.getLogger(name).hasHandlers():
        setup_logging()  # Load the configuration if it hasn't been applied yet
    return logging.getLogger(name)


def log_execution_time(logger: logging.Logger) -> Any:
    """
    A decorator that logs the execution time of a function using the provided logger.

    Args:
        logger (logging.Logger): The logger object to log the execution time.

    Returns:
        Callable: A wrapped function that logs its execution time.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            elapsed_time = end_time - start_time
            logger.info(
                f"Execution time of {func.__name__}: {elapsed_time:.2f} seconds"
            )
            return result

        return wrapper

    return decorator
