"""StegShield Backend API & Forensic Dashboard package."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dashboard_html import DASHBOARD_HTML
    from .scan_store import ScanStore

__all__ = ["ScanStore", "DASHBOARD_HTML"]


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so standalone imports avoid loading config."""
    if name == "ScanStore":
        from .scan_store import ScanStore

        return ScanStore
    if name == "DASHBOARD_HTML":
        from .dashboard_html import DASHBOARD_HTML

        return DASHBOARD_HTML
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
