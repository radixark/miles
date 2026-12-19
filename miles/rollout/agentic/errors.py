class InfraAbort(Exception):
    def __init__(self, exit_status: str, message: str | None = None):
        super().__init__(message or exit_status)
        self.exit_status = exit_status
