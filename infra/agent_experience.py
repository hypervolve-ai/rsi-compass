"""Shared installation records and bounded cleanup for optional agent experience."""

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4


@asynccontextmanager
async def installed_experience(agent, environment):
    """Scope uploaded guidance to one native run, including resumed runs."""
    spec = agent.options.experience
    if spec is None:
        yield
        return
    record = {"tree_sha256": spec.tree_sha256, "status": "preparing"}
    staging = "/tmp/hvb-experience-" + uuid4().hex
    attempted_upload = False
    failed = False
    try:
        record["files"] = await asyncio.to_thread(spec.verify)
        record["source_instruction"] = spec.instruction_file()
        attempted_upload = True
        await agent._install_experience(
            environment, spec, record["source_instruction"], staging, record["files"]
        )
        record["status"] = "installed"
        agent._save_experience(record)
        yield
    except BaseException as exc:
        failed = True
        if record["status"] != "installed":
            record.update(status="error", error_type=type(exc).__name__)
        raise
    finally:
        try:
            if attempted_upload:
                async with asyncio.timeout(30):
                    await agent._cleanup_experience(
                        environment, record["source_instruction"], staging, record["files"]
                    )
                record["cleanup_status"] = "completed"
        except BaseException as exc:
            record.update(cleanup_status="error", cleanup_error_type=type(exc).__name__)
            if not failed:
                raise
        finally:
            agent._save_experience(record)
