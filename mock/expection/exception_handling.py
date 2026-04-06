""" Mock exception handling — mirrors src/expection/exception_handling.py """

from typing import Optional
from mock.core.enums import MockExceptionMessages


class MockUncheckedException(Exception):
    def __init__(
        self,
        class_name,
        status_code: int,
        exception_code: MockExceptionMessages,
        message: Optional[str] = None,
        **kwargs: dict
    ):
        self.className   = class_name
        self.status_code = status_code
        self.code        = exception_code.name
        if message is not None:
            self.message = message
        else:
            self.message = exception_code.value.format(**kwargs)
        super().__init__(self.message)

    def __str__(self):
        return f"{self.status_code} -> {self.message}"
