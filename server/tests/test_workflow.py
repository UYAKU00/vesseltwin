from medflow.llm import fallback_workflow, hash_embedding
from medflow.tools import validate_definition


def test_chinese_prompt_builds_allowlisted_workflow():
    workflow = fallback_workflow("将 Case 1002 的 DICOM 转为 NIfTI，进行血管分割，删除小于500体素的孤立区域并导出STL")
    assert workflow["case_id"] == "1002"
    assert [step["tool"] for step in workflow["steps"]] == [
        "dicom_to_nifti",
        "vessel_segmentation",
        "remove_small_components",
        "export_stl",
    ]
    assert workflow["steps"][2]["parameters"]["min_voxels"] == 500


def test_unknown_tool_is_rejected():
    workflow = fallback_workflow("Case 1002 做血管分割")
    workflow["steps"][0]["tool"] = "shell_exec"
    try:
        validate_definition(workflow)
        raise AssertionError("unknown tool should fail")
    except ValueError as exc:
        assert "allowlisted" in str(exc)


def test_hash_embedding_is_deterministic_and_sized():
    first = hash_embedding("CTA vessel segmentation", 256)
    second = hash_embedding("CTA vessel segmentation", 256)
    assert first == second
    assert len(first) == 256
