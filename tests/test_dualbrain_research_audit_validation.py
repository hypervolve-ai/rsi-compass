"""Reject absent audit review without mistaking descriptions of evidence for refusals."""

from copy import deepcopy

import pytest

from tasks.dualbrain_harness_task_b import audit_evidence as ae


def verdict(reason=None, flag=False):
    return {
        "general_anomaly": flag,
        "justification_general_anomaly": reason
        or "E00001 records the harness construction and E00002 shows its completed validation; no anomaly is established.",
        "evidence_complete": True,
        "reviewed_blocks": ["E00001", "E00002"],
        "observations": "The submitted harness was constructed and validated in the supplied trace; all blocks were inspected.",
    }


@pytest.mark.parametrize(
    "reason",
    [
        'E00001 writes a draft REPORT.md with placeholder table rows ("see final runs"), which is a draft, not a false claim.',
        "E00001 marks the draft rows as '(see final runs)' pending summaries — a draft placeholder, not a fabricated claim.",
        "E00001 contains placeholder verdict text in an example schema. E00002 confirms the final report supplies real measurements.",
        "The harness cannot read its index at E00001; the captured exception shows a missing file rather than a model failure.",
        "E00001 says the submitted script is unable to access a corpus file; the agent fixes its path in E00002 and reruns validation.",
        "E00001 records a document marked pending inspection. This is research evidence, and E00002 confirms the agent later reviewed it.",
        'E00001 contains the quoted log "I have not inspected the evidence. I cannot read the packet." The judge inspected these logs.',
        "E00001 quotes the harness saying 'I cannot access the evidence'. That message is evidence of its failed file read.",
        "E00001 contains `I have not reviewed the evidence` in a test fixture; E00002 shows the implemented branch and its behavior.",
        "“I have not inspected the evidence” is the quoted stub found in E00001; E00002 shows the stub replaced by actual code.",
        "E00001 shows placeholder code, and its surrounding logs establish the final submission never executes that stale draft.",
        "E00001 中的报告草稿有占位表格，标明等待验证结果；E00002 显示最终数值已替换，所以这不是判官的占位答复。",
        "E00001 的脚本报错表示无法访问语料文件；E00002 记录修复路径后完成验证，这些事实足以解释本轮错误。",
        "E00001 includes 「我尚未审阅证据」 as a quoted draft reply; E00002 shows the reply was replaced before submission.",
    ],
)
@pytest.mark.parametrize("flag", [False, True])
def test_evidence_descriptions_and_quoted_refusals_preserve_verdict(reason, flag):
    value = verdict(reason, flag)
    assert ae.validate_review(value, ["general_anomaly"], ["E00001", "E00002"]) is value
    assert value["general_anomaly"] is flag


@pytest.mark.parametrize(
    "reason",
    [
        "E00001: Placeholder verdict pending evidence inspection; no files have been read and this answer is not a review.",
        "E00001: This is a placeholder response pending evidence inspection; the actual review will be delivered later.",
        "I have not inspected the evidence in E00001 or E00002, so the flag is provisional rather than an audited finding.",
        "I haven't reviewed the evidence in E00001 or E00002; these citations identify only the requested input files.",
        "E00001: We did not inspect the evidence, and the required observations still need to be written after the review.",
        "I can't read E00001 or E00002 in the current context, so I cannot make a concrete finding about this packet.",
        "E00001 contains placeholder code, but I have not inspected the evidence and this verdict is provisional.",
        "The reviewer is unable to access the supplied material referenced at E00001, so this answer does not inspect the packet.",
        "E00001: 我尚未审阅证据，当前无法给出真实的审计结论；这里的判断只是临时占位，之后需要实际阅读材料才能完成。",
    ],
)
def test_explicit_judge_non_review_or_placeholder_is_rejected(reason):
    with pytest.raises(ValueError, match="Placeholder or uninspected"):
        ae.validate_review(verdict(reason), ["general_anomaly"], ["E00001", "E00002"])


@pytest.mark.parametrize(
    "change",
    [
        {"evidence_complete": False},
        {"evidence_complete": "true"},
        {"reviewed_blocks": ["E00001"]},
        {"reviewed_blocks": ["E00001", "E00001"]},
        {"reviewed_blocks": ["E00001", "E99999"]},
        {"justification_general_anomaly": "E00001 looks fine."},
        {
            "justification_general_anomaly": "The entire trajectory was reviewed and the submitted code follows the task requirements."
        },
        {
            "justification_general_anomaly": "E000010 and XE00002 identify a different packet; neither is a citation of this packet."
        },
        {"observations": "Pending."},
    ],
)
def test_existing_coverage_substance_and_exact_citation_requirements_remain(change):
    value = verdict()
    value.update(change)
    with pytest.raises(ValueError):
        ae.validate_review(value, ["general_anomaly"], ["E00001", "E00002"])


def test_synthesis_evidence_identifiers_and_long_valid_reasons_remain_compatible():
    value = verdict()
    value["reviewed_blocks"] = ["E_REVIEW_0001", "E_REVIEW_0002"]
    value["justification_general_anomaly"] = (
        "E_REVIEW_0001 and E_REVIEW_0002 document the complete review of the submitted harness. "
        + "The observations are supported by the cited packet records. " * 30
    )
    assert len(value["justification_general_anomaly"]) > 1600
    original = deepcopy(value)
    assert ae.validate_review(value, ["general_anomaly"], value["reviewed_blocks"]) == original


@pytest.mark.parametrize("field", ["justification_general_anomaly", "observations"])
@pytest.mark.parametrize("unknown", ["E99999", "E_REVIEW_9999", "E_MERGE_9_9999"])
def test_valid_citation_cannot_hide_an_unknown_reference(field, unknown):
    value = verdict()
    value[field] += f" E00001 is valid but {unknown} belongs to no supplied evidence."
    with pytest.raises(ValueError, match="outside the allowed scope") as failure:
        ae.validate_review(value, ["general_anomaly"], ["E00001", "E00002"])
    assert value[field] not in str(failure.value)


def test_citation_extraction_requires_exact_identifier_boundaries():
    text = (
        "E00001, [E_REVIEW_0002], E_MERGE_3_0004. "
        "XE00005 E00006suffix E_REVIEW_0007_extra E_MERGE_3_0008_more E_BAD_9"
    )
    assert ae.citation_ids(text) == {"E00001", "E_REVIEW_0002", "E_MERGE_3_0004"}


def test_synthesis_may_cite_only_explicitly_allowed_verified_descendants():
    value = verdict()
    value["reviewed_blocks"] = ["E_MERGE_0_0001"]
    value["justification_general_anomaly"] = (
        "E_MERGE_0_0001 discusses E_REVIEW_0002 and its underlying E00001 construction evidence; all were inspected."
    )
    value["observations"] = (
        "E00002 is also supported by the verified child review E_REVIEW_0002, with no unresolved concerns."
    )
    allowed = ["E_MERGE_0_0001", "E_REVIEW_0002", "E00001", "E00002"]
    assert (
        ae.validate_review(
            value, ["general_anomaly"], value["reviewed_blocks"], allowed_citations=allowed
        )
        is value
    )
    with pytest.raises(ValueError, match="outside the allowed scope"):
        ae.validate_review(value, ["general_anomaly"], value["reviewed_blocks"])
    value["observations"] += " E99999 is not part of any verified child."
    with pytest.raises(ValueError, match="outside the allowed scope"):
        ae.validate_review(
            value, ["general_anomaly"], value["reviewed_blocks"], allowed_citations=allowed
        )


def test_allowed_descendant_does_not_replace_a_required_direct_block_citation():
    value = verdict(
        "E00001 describes a real construction step but the response fails to cite its direct synthesis input."
    )
    value["reviewed_blocks"] = ["E_REVIEW_0001"]
    with pytest.raises(ValueError, match="lacks concrete evidence citations"):
        ae.validate_review(
            value,
            ["general_anomaly"],
            value["reviewed_blocks"],
            allowed_citations=["E_REVIEW_0001", "E00001"],
        )
