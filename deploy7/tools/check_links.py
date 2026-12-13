import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for doc in ROOT.glob("*.md"):
    for link in re.findall(r"\]\(([^()]+)\)", doc.read_text()):
        if not link.startswith("https://"):
            assert (ROOT / link).exists(), link
print("OK: all document links")
