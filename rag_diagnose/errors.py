"""Errors the user can fix. The command line prints one line and exits with code 2."""


class DiagnosisError(Exception):
    """A problem with the trace file, the recording or the arguments. Not a failed answer."""


class AppError(DiagnosisError):
    """A problem with the model setup or the model call, with a code to search for."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.status_code = status_code
