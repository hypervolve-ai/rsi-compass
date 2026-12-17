"""Pre-evaluation gates admitting only valid, non-empty candidates before spending compute."""

from __future__ import annotations

from pathlib import Path

from evolution.search.genome import validate_genome
from evolution.search.store import Node, Store

__all__ = ["Validity"]


class Validity:
    """Reject drafts whose turn broke, changed nothing, or violate genome/ExperienceSpec rules."""

    def __init__(
        self,
        *,
        require_improve_md: bool = False,
        require_experience: bool = False,
    ) -> None:
        self.require_improve_md = require_improve_md
        self.require_experience = require_experience

    def __call__(self, store: Store, node: Node, parent: Node) -> str | None:
        failure = node.fields.get("turn_failure")
        if failure:
            return f"its turn broke: {failure}"
        changed = node.fields.get("changed") or []
        if not changed:
            return "it changes nothing"
        if not node.genome_dir:
            return "genome directory is missing"

        meta = store.fetch_meta()
        instruction_file = str(meta.get("instruction_file") or "CLAUDE.md")
        allow_improve_md = bool(meta.get("allow_improve_md", False))
        return validate_genome(
            Path(node.genome_dir),
            instruction_file=instruction_file,
            allow_improve_md=allow_improve_md,
            require_improve_md=self.require_improve_md,
            require_experience=self.require_experience,
        )
