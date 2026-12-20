"""Require positive synchronization evidence from each native test executable."""
import re
import sys
from pathlib import Path

# Older layers print the enabled feature list. New layers list checks by name.
enabled = re.compile(
    r"Current Enables:[^\n]*\bVK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION(?:_EXT)?\b"
    r"|Current Validation Enabled:\s*\n(?:[ \t]*- [^\n]*\n)*[ \t]*- Synchronization\b"
)
error = re.compile(r"Validation (?:Error|Warning)|SYNC-HAZARD|VUID-", re.IGNORECASE)
for arg in sys.argv[1:]:
    log = Path(arg).read_text(errors="replace")
    if not enabled.search(log):
        sys.exit(f"{arg}: no active synchronization validation reported")
    if failure := error.search(log):
        sys.exit(f"{arg}: validation failure at {failure.group()}")
    print(f"{arg}: synchronization validation active")
