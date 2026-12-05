"""Errors raised by strapalchemy."""


class InvalidQuery(ValueError):  # noqa: N818 - mirrors strapgorm ErrMalformedQuery naming
    """Malformed or non-whitelisted query input. Map it to HTTP 400."""

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
