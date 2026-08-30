import hashlib
import json
import math
import re
from typing import Any

import httpx

from .config import Settings
from .tools import TOOL_REGISTRY, validate_definition

SYSTEM_PROMPT = """You convert vascular digital-twin research requests into a safe JSON workflow.
Only use tools from the supplied allowlist. Never output shell commands or file-system paths.
Return one JSON object with workflow_name, case_id and steps. Each step has id, tool, name,
parameters and depends_on. Dependencies may only reference previous steps."""


def _case_id(prompt: str) -> str:
    match = re.search(r"(?:Case|病例|case)\s*[-_：:]?\s*(\d{3,8})", prompt, re.IGNORECASE)
    return match.group(1) if match else "unknown"


def fallback_workflow(prompt: str) -> dict[str, Any]:
    case_id = _case_id(prompt)
    selected: list[tuple[str, dict[str, Any]]] = []
    if "DICOM" in prompt.upper() or "NIFTI" in prompt.upper() or "转换" in prompt:
        selected.append(("dicom_to_nifti", {"case_id": case_id}))
    if "配准" in prompt:
        selected.append(("rigid_registration", {"metric": "mutual_information", "sampling": 0.3}))
    if "分割" in prompt or "血管" in prompt:
        selected.append(("vessel_segmentation", {"model": "vessel-baseline", "gpu_id": 0}))
    if "连通" in prompt or "孤立" in prompt or "去噪" in prompt:
        voxel_match = re.search(r"(\d+)\s*体素", prompt)
        selected.append(("remove_small_components", {"min_voxels": int(voxel_match.group(1)) if voxel_match else 500, "connectivity": 26}))
    if "STL" in prompt.upper() or "三维" in prompt or "导出" in prompt:
        selected.append(("export_stl", {"output_name": f"{case_id}_vessels.stl"}))
    if "中心线" in prompt or "拓扑" in prompt:
        selected.append(("extract_centerline", {"minimum_branch_length_mm": 5, "smoothing": True}))
    if "1D" in prompt.upper() or "弹性血管" in prompt or "血管网络" in prompt:
        selected.append(("build_1d_network", {"wall_model": "elastic", "blood_density": 1060, "blood_viscosity": 0.004}))
    if "Windkessel" in prompt or "边界" in prompt or "四肢血压" in prompt:
        selected.append(("fit_windkessel", {"outlet_groups": ["arms", "legs", "head_neck", "visceral"], "max_iterations": 300}))
    if "仿真" in prompt or "血流动力学" in prompt or "压力波" in prompt or "流量波" in prompt:
        selected.append(("run_hemodynamics", {"cycles": 8, "time_step": 0.001}))
    if "报告" in prompt:
        selected.append(("generate_twin_report", {"include_waveforms": True, "include_parameters": True}))
    if not selected:
        selected = [("vessel_segmentation", {"model": "vessel-baseline", "gpu_id": 0})]
    steps = []
    previous: str | None = None
    for index, (tool, parameters) in enumerate(selected, start=1):
        step_id = f"step_{index}"
        steps.append({"id": step_id, "tool": tool, "name": TOOL_REGISTRY[tool]["title"], "parameters": parameters, "depends_on": [previous] if previous else []})
        previous = step_id
    return validate_definition({"workflow_name": f"Case {case_id} 血管数字孪生", "case_id": case_id, "steps": steps})


async def generate_workflow(prompt: str, settings: Settings) -> tuple[dict[str, Any], str]:
    if not settings.llm_base_url or not settings.llm_chat_model:
        return fallback_workflow(prompt), "rule_fallback"
    payload = {
        "model": settings.llm_chat_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"request": prompt, "tools": TOOL_REGISTRY}, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        return validate_definition(json.loads(content)), "llm"
    except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return fallback_workflow(prompt), "rule_fallback"


def hash_embedding(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += -1.0 if digest[4] & 1 else 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


async def embed_text(text: str, settings: Settings) -> list[float]:
    if not settings.llm_base_url or not settings.llm_embedding_model:
        return hash_embedding(text, settings.embedding_dimensions)
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/embeddings",
                json={"model": settings.llm_embedding_model, "input": text},
                headers=headers,
            )
            response.raise_for_status()
            raw = [float(value) for value in response.json()["data"][0]["embedding"]]
        return (raw[: settings.embedding_dimensions] + [0.0] * settings.embedding_dimensions)[: settings.embedding_dimensions]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return hash_embedding(text, settings.embedding_dimensions)


async def answer_with_evidence(question: str, evidence: list[dict[str, Any]], settings: Settings) -> tuple[str, str]:
    if not evidence:
        return "知识库中没有找到足够证据，无法可靠回答这个问题。", "retrieval_only"
    if not settings.llm_base_url or not settings.llm_chat_model:
        sources = "；".join(f"[{item['source']}] {item['content'][:120]}" for item in evidence[:3])
        return f"当前未配置大模型。已检索到以下相关记录：{sources}", "retrieval_only"
    context = "\n\n".join(f"SOURCE {index + 1} ({item['source']}):\n{item['content']}" for index, item in enumerate(evidence))
    payload = {
        "model": settings.llm_chat_model,
        "messages": [
            {"role": "system", "content": "Answer only from the supplied evidence. If evidence is insufficient, say so. Cite sources as [1], [2]."},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nEVIDENCE:\n{context}"},
        ],
        "temperature": 0.1,
    }
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"], "llm"
    except (httpx.HTTPError, KeyError, TypeError):
        return "模型调用失败，但检索证据已返回，请直接查看证据列表。", "retrieval_only"
