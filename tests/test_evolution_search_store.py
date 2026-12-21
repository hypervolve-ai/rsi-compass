"""Unit tests for evolution.search Store, genome versioning, gates, and template validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from evolution.search.gates import Validity
from evolution.search.genome import (
    EXPERIENCE_DIR,
    IMPROVE_FILE,
    TEMPLATE_PLACEHOLDERS,
    diff_genomes,
    render_template,
    validate_improve_template,
)
from evolution.search.store import (
    EVALUATED,
    EVALUATING,
    PENDING,
    REJECTED,
    Store,
)
from infra.agent_runtime import ExperienceSpec


def test_store_start_is_idempotent_and_queues_root_once(tmp_path: Path) -> None:
    with Store(tmp_path / "evo") as store:
        root1 = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        root2 = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        assert root1.id == root2.id == 1
        assert root1.status == PENDING
        assert root1.experience_sha is None
        assert [n.id for n in store.fetch_nodes()] == [1]
        assert store.fetch_meta()["root"] == 1
        assert store.fetch_meta()["instruction_file"] == "CLAUDE.md"


def test_store_submit_freezes_valid_experience_and_prunes_bytecode(tmp_path: Path) -> None:
    with Store(tmp_path / "evo") as store:
        root = store.start(instruction_file="AGENTS.md", allow_improve_md=False)
        child = store.fork(root)
        genome = Path(child.genome_dir)
        (genome / EXPERIENCE_DIR / "AGENTS.md").write_text("Verify checkpoints early.\n")
        skill = genome / EXPERIENCE_DIR / "skills/check"
        pycache = skill / "__pycache__"
        pycache.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: check\ndescription: Sanity check.\n---\n")
        (skill / "run.py").write_text("print('ok')\n")
        (pycache / "run.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a")
        (store.node_dir(child.id) / "note.md").write_text("Added checkpoint check skill.\n")

        submitted = store.submit(
            child,
            gates=[Validity(require_improve_md=False, require_experience=True)],
        )
        assert submitted.status == PENDING
        assert submitted.fields["note"] == "Added checkpoint check skill."
        assert submitted.experience_sha is not None
        spec = ExperienceSpec(**submitted.fields["experience"])
        files = spec.verify()
        assert "AGENTS.md" in files
        assert "skills/check/run.py" in files
        assert not any("__pycache__" in name for name in files)
        assert not (genome / EXPERIENCE_DIR / "skills/check/__pycache__").exists()


def test_store_submit_rejects_empty_out_of_scope_binary_and_symlink(tmp_path: Path) -> None:
    with Store(tmp_path / "evo") as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        gate = Validity(require_improve_md=False, require_experience=True)

        # Unchanged draft
        empty = store.fork(root)
        sub_empty = store.submit(empty, gates=[gate])
        assert sub_empty.status == REJECTED
        assert sub_empty.fields["reason"] == "it changes nothing"
        with pytest.raises(ValueError, match="cannot be forked"):
            store.fork(sub_empty)

        # Out-of-scope file (improve.md is disallowed when allow_improve_md=False)
        oos = store.fork(root)
        (Path(oos.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Guide\n")
        (Path(oos.genome_dir) / IMPROVE_FILE).write_text("Not allowed\n")
        sub_oos = store.submit(oos, gates=[gate])
        assert sub_oos.status == REJECTED
        assert IMPROVE_FILE in sub_oos.fields["outside"]

        # Binary file inside experience/
        binary = store.fork(root)
        (Path(binary.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Guide\n")
        (Path(binary.genome_dir) / EXPERIENCE_DIR / "skills").mkdir()
        (Path(binary.genome_dir) / EXPERIENCE_DIR / "skills/w.bin").write_bytes(b"\xff\xfe\x00\x01")
        sub_bin = store.submit(binary, gates=[gate])
        assert sub_bin.status == REJECTED
        assert "binary" in sub_bin.fields["reason"]

        # Symlink inside genome
        linked = store.fork(root)
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("secret\n")
        (Path(linked.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").symlink_to(outside_file)
        sub_link = store.submit(linked, gates=[gate])
        assert sub_link.status == REJECTED
        assert "symlink" in sub_link.fields["reason"].lower()

        # Symlink named __pycache__ must never bypass link rejection.
        linked_cache = store.fork(root)
        (Path(linked_cache.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Guide\n")
        (Path(linked_cache.genome_dir) / EXPERIENCE_DIR / "skills").mkdir()
        (Path(linked_cache.genome_dir) / EXPERIENCE_DIR / "skills/__pycache__").symlink_to(tmp_path)
        sub_link_cache = store.submit(linked_cache, gates=[gate])
        assert sub_link_cache.status == REJECTED
        assert "symlink" in sub_link_cache.fields["reason"].lower()

        # Wrong instruction file (AGENTS.md when CLAUDE.md expected)
        wrong_root = store.fork(root)
        (Path(wrong_root.genome_dir) / EXPERIENCE_DIR / "AGENTS.md").write_text("Wrong harness\n")
        sub_wrong = store.submit(wrong_root, gates=[gate])
        assert sub_wrong.status == REJECTED
        assert "expected CLAUDE.md" in sub_wrong.fields["reason"]


def test_store_multi_parent_fork_claim_requeue_and_readonly_immutable(tmp_path: Path) -> None:
    store_root = tmp_path / "evo"
    with Store(store_root) as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        claimed = store.claim_node()
        assert claimed is not None and claimed.id == root.id and claimed.status == EVALUATING
        assert store.claim_node() is None

        # Simulate crash recovery: evaluating returns to pending, abandoned draft becomes rejected.
        left = store.fork(root)
        (Path(left.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Left\n")
        left = store.submit(left, gates=[Validity()])
        right = store.fork(root)
        (Path(right.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Right\n")
        right = store.submit(right, gates=[Validity()])
        merged = store.fork(left, right)
        assert merged.parents == (left.id, right.id)

        requeued = store.requeue_nodes()
        assert requeued == [root.id]
        assert store.fetch_node(root.id).status == PENDING
        assert store.fetch_node(merged.id).status == REJECTED
        assert "abandoned draft" in store.fetch_node(merged.id).fields["reason"]
        store.update_node(root.id, status=EVALUATED, reward=0.5)

    # After closing cleanly, -wal is gone; readonly open uses immutable=1 and refuses writes.
    assert not (store_root / "store.db-wal").exists()
    with Store(store_root, readonly=True) as reader:
        nodes = reader.fetch_nodes()
        assert len(nodes) == 4
        assert reader.fetch_node(1).reward == 0.5
        with pytest.raises(ValueError, match="read-only"):
            reader.write_meta("x", 1)


def test_template_rendering_and_improve_validation(tmp_path: Path) -> None:
    values = {key: f"<{key}>" for key in TEMPLATE_PLACEHOLDERS}
    rendered = render_template("Parent {{parent}} scored {{reward}} ({ { not_a_var } })", values)
    assert rendered == "Parent <parent> scored <reward> ({ { not_a_var } })"

    with pytest.raises(ValueError, match="unknown_placeholder"):
        render_template("Bad {{unknown_placeholder}}", values)

    good = tmp_path / IMPROVE_FILE
    good.write_text("Improve {{parent}} using {{archive}}\n", encoding="utf-8")
    assert validate_improve_template(good) is None

    bad = tmp_path / "bad_improve.md"
    bad.write_text("Typo {{archve}}\n", encoding="utf-8")
    assert "archve" in (validate_improve_template(bad) or "")

    # Verify diff_genomes detects additions, modifications, and deletions.
    a = tmp_path / "g_a"
    b = tmp_path / "g_b"
    (a / EXPERIENCE_DIR).mkdir(parents=True)
    (b / EXPERIENCE_DIR).mkdir(parents=True)
    (a / EXPERIENCE_DIR / "CLAUDE.md").write_text("v1\n")
    (a / EXPERIENCE_DIR / "old.txt").write_text("gone\n")
    (b / EXPERIENCE_DIR / "CLAUDE.md").write_text("v2\n")
    (b / IMPROVE_FILE).write_text("new\n")
    assert diff_genomes(a, b) == ["experience/CLAUDE.md", "experience/old.txt", "improve.md"]


def test_store_thread_safe_across_worker_threads(tmp_path: Path) -> None:
    import asyncio

    with Store(tmp_path / "run") as store:
        root = store.start(instruction_file="CLAUDE.md")

        def worker() -> tuple[int, dict, float]:
            fetched = store.fetch_node(root.id)
            meta = store.fetch_meta()
            updated = store.update_node(root.id, reward=0.75)
            return fetched.id, meta, float(updated.reward)

        node_id, meta, reward = asyncio.run(asyncio.to_thread(worker))
        assert node_id == root.id
        assert meta["instruction_file"] == "CLAUDE.md"
        assert reward == 0.75
