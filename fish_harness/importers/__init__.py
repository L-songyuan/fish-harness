"""Optional data importers for migrating legacy chat/memory databases into FishHarness."""

from .maibot import MigrationReport, migrate_from_maibot

__all__ = [
    "MigrationReport",
    "migrate_from_maibot",
]
