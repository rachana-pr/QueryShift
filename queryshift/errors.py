"""Typed exceptions so callers (API, dashboard, CLI) can report clear errors."""


class QueryShiftError(Exception):
    """Base class for all project errors."""


class CorpusError(QueryShiftError):
    """Corpus files are missing, malformed or inconsistent."""


class QuerySetError(QueryShiftError):
    """Query/ground-truth file is missing, malformed or references unknown chunks."""


class IndexNotBuiltError(QueryShiftError):
    """A retriever was used before its index was built."""


class UnknownStrategyError(QueryShiftError):
    """Requested retrieval strategy does not exist."""
