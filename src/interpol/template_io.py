from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


SECTION_RE = re.compile(
    r"###Instruction:\s*(?P<instruction>.*?)(?:\n\s*###Input:\s*(?P<input>.*?))?\n\s*###Response:\s*(?P<response>.*)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Template:
    instruction: str
    input_text: str = ""
    response: str = ""

    @property
    def prompt(self) -> str:
        if self.input_text:
            return f"{self.instruction}\n\nInput:\n{self.input_text}".strip()
        return self.instruction.strip()


def parse_template(path: Path) -> Template:
    match = SECTION_RE.search(path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"Unsupported template format: {path}")
    return Template(
        instruction=match.group("instruction").strip(),
        input_text=(match.group("input") or "").strip(),
        response=match.group("response").strip(),
    )


def format_template(item: Template) -> str:
    parts = [f"###Instruction:\n{item.instruction}"]
    if item.input_text:
        parts.append(f"###Input:\n{item.input_text}")
    parts.append(f"###Response:\n{item.response}")
    return "\n".join(parts).rstrip("\n")


def write_template(path: Path, item: Template) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_template(item), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
