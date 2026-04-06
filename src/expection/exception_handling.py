""" This files contains the exception handling classes"""
from typing import Optional
from src.core.enums import ExceptionMessages

# Unchecked exception class which is used everywhere to through exceptions
class UncheckedException(Exception):
    """

    """

    def __init__(
            self,
            class_name,
            status_code: str,
            exception_code: ExceptionMessages,
            message: Optional[str] = None,
            **kwargs: dict
    ):
        self.className = class_name
        self.status_code = status_code
        self.code = exception_code.name
        if message is not None:
            self.message = message
        else:
            self.message = exception_code.value.format(**kwargs)
        super().__init__(self.message)

    def __str__(self):
        return f"{self.status_code} -> {self.message}"
