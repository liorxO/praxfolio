class DataSourceError(Exception):
    """Base error for all data-source failures.

    The CLI catches this single type to print friendly messages.
    """


class SymbolNotFoundError(DataSourceError):
    """The provider returned no data for the requested symbol/range."""


class ResolutionLimitError(DataSourceError):
    """The requested range exceeds what the provider offers at this resolution."""
