"""Tools for reproducing the data-centre water-exposure classification."""

from .core import classify_facilities, summarize_campuses, summarize_facilities, summarize_regions

__all__ = [
    "classify_facilities",
    "summarize_campuses",
    "summarize_facilities",
    "summarize_regions",
]

__version__ = "0.1.0"
