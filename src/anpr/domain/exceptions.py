"""Exceptions shared by the domain and its consumers."""


class ANPRError(Exception):
    """Base exception for ANPR domain and application failures."""


class InvalidDomainDataError(ANPRError):
    """An entity was constructed with invalid domain data."""
