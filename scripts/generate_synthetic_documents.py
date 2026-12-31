import json
import math
import os
import re
import shutil
import time
import argparse
from typing import Any, Dict, List, Tuple

import requests

import accl.synthetic_generation.settings as settings
import accl.synthetic_generation.annotation_rule_batched as arb
from accl.synthetic_generation.annotation_rule_batched import RuleBatchedAnnotator


BASE_DIR = settings.BASE_DIR
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw_data")
GENERATED_DOC_DIR = os.path.join(BASE_DIR, "generated_doc")
GENERATED_DATA_DIR = os.path.join(BASE_DIR, "generated_data")
API_URL = settings.LLM_API_BASE_URL
API_KEY = settings.LLM_API_KEY
CHINESE_PRIMARY_MODEL = settings.LLM_MODELS["Chinese"]
ENGLISH_PRIMARY_MODEL = settings.LLM_MODELS["English"]

TARGET_LENGTHS = {
    ("Chinese", "Annual"): 233401,
    ("Chinese", "Building"): 56354,
    ("Chinese", "Legal"): 39538,
    ("Chinese", "Technical"): 58303,
    ("English", "Annual"): 103892,
    ("English", "Building"): 123963,
    ("English", "Legal"): 176011,
    ("English", "Technical"): 79375,
}

MIN_RATIO = 0.90
MAX_RATIO = 1.15
MAX_EXPANSION_ROUNDS = 30
MAX_RETRIES_SHORT = 3


def _safe_chunk_units(language: str) -> int:
    return 450 if language == "Chinese" else 900


def _safe_completion_tokens(language: str) -> int:
    return 8000 if language == "Chinese" else 8000


def _progress_file(language: str, category: str, doc_id: str) -> str:
    return os.path.join(GENERATED_DOC_DIR, f"progress_{doc_id}.json")


def _write_progress(progress_file: str, payload: Dict[str, Any]) -> None:
    os.makedirs(GENERATED_DOC_DIR, exist_ok=True)
    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _append_generated_section(
    language: str,
    category: str,
    doc_id: str,
    title: str,
    generated_sections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    chunks = [title, ""]
    for sec in generated_sections:
        chunks.append(sec["section_name"])
        chunks.append(sec["text"])
        chunks.append("")

    content = "\n".join(chunks).strip()
    return {
        "doc_id": doc_id,
        "language": language,
        "category": category,
        "title": title,
        "content": content,
        "generation_method": "SAGE",
        "generation_model": CHINESE_PRIMARY_MODEL if language == "Chinese" else ENGLISH_PRIMARY_MODEL,
    }


def _write_generated_doc(doc: Dict[str, Any]) -> None:
    language = doc["language"]
    category = doc["category"]
    doc_id = doc["doc_id"]
    doc_dir = os.path.join(GENERATED_DOC_DIR, language, category, "doc")
    os.makedirs(doc_dir, exist_ok=True)

    doc_file = os.path.join(doc_dir, f"{doc_id}.jsonl")
    with open(doc_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def _extract_json(content: str) -> Dict[str, Any]:
    text = (content or "").strip()
    if not text:
        return {}

    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    else:
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        return json.loads(text)
    except Exception:
        return {}


def _extract_text(content: str) -> str:
    text = (content or "").strip()
    if not text:
        return ""

    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _call_chat(model: str, prompt: str, max_tokens: int = 8000, retries: int = 6) -> str:
    retries = min(retries, MAX_RETRIES_SHORT)

    content, err = _call_chat_single_model(model, prompt, max_tokens=max_tokens, retries=retries)
    if not content:
        raise RuntimeError(f"Generation failed for {model}: {err}")
    return content


def _call_chat_single_model(model: str, prompt: str, max_tokens: int = 8000, retries: int = 6) -> Tuple[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.35,
        "max_tokens": max_tokens,
    }

    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=240)
            print(f"API_CALL model={model} attempt={attempt} status={response.status_code}")
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"], ""

            last_error = response.text[:600]
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * attempt)
                continue
            break
        except Exception as exc:
            last_error = str(exc)
            print(f"API_CALL_EXCEPTION model={model} attempt={attempt} error={last_error}")
            time.sleep(2 * attempt)

    return "", last_error


def _topic(category: str, language: str) -> str:
    zh = {
        "Annual": "企业年度经营与可持续发展",
        "Building": "建筑项目建设与合规管理",
        "Legal": "法律合规与风险控制",
        "Technical": "技术方案设计与实施评估",
    }
    en = {
        "Annual": "annual business performance and sustainability",
        "Building": "building project delivery and compliance management",
        "Legal": "legal compliance and risk control",
        "Technical": "technical solution design and implementation evaluation",
    }
    return zh[category] if language == "Chinese" else en[category]


def _count_units(text: str, language: str) -> int:
    if language == "Chinese":
        return len(text)
    return max(1, len(re.findall(r"\S+", text or "")))


def _target_range(language: str, category: str) -> Tuple[int, int, int]:
    target = TARGET_LENGTHS[(language, category)]
    return target, int(target * MIN_RATIO), int(target * MAX_RATIO)


def _calc_section_count(target: int, language: str) -> int:
    if language == "Chinese":
        per_section = 3200
    else:
        per_section = 3200
    count = int(math.ceil(target / per_section))
    return max(18, min(72, count))


def _fallback_blueprint(language: str, category: str, target: int) -> Dict[str, Any]:
    section_count = _calc_section_count(target, language)
    base = target // section_count
    sections = []
    for i in range(section_count):
        sid = f"S{i + 1:03d}"
        incoming = [] if i == 0 else [f"S{i:03d}"]
        outgoing = [] if i == section_count - 1 else [f"S{i + 2:03d}"]
        sections.append(
            {
                "id": sid,
                "name": f"Section {i + 1}",
                "goal": f"Develop core arguments for {category} with dependency continuity.",
                "target_len": base,
                "anchors": [f"{category}_anchor_{i+1}_a", f"{category}_anchor_{i+1}_b"],
                "incoming": incoming,
                "outgoing": outgoing,
                "paragraph_plan": [
                    {"pid": f"{sid}_P01", "focus": "Context", "depends_on": []},
                    {"pid": f"{sid}_P02", "focus": "Evidence", "depends_on": [f"{sid}_P01"]},
                    {"pid": f"{sid}_P03", "focus": "Transition", "depends_on": [f"{sid}_P02"]},
                ],
            }
        )
    global_deps = []
    for i in range(section_count - 1):
        global_deps.append({"source": f"S{i + 1:03d}", "target": f"S{i + 2:03d}", "relation": "logical_flow"})
    return {
        "title": f"{language} {category} SAGE Blueprint",
        "global_objective": f"Generate long-form {category} document with explicit dependency trace.",
        "sections": sections,
        "global_dependencies": global_deps,
        "quality_checks": ["dependency_consistency", "length_control", "anchor_coverage"],
    }


def _normalize_blueprint(blueprint: Dict[str, Any], language: str, category: str, target: int) -> Dict[str, Any]:
    if not blueprint or "sections" not in blueprint or not isinstance(blueprint.get("sections"), list):
        return _fallback_blueprint(language, category, target)

    sections = []
    for idx, section in enumerate(blueprint.get("sections", []), start=1):
        sec = dict(section) if isinstance(section, dict) else {}
        sec_id = sec.get("id") or f"S{idx:03d}"
        sec_name = sec.get("name") or f"Section {idx}"
        sec_target = sec.get("target_len")
        if not isinstance(sec_target, int) or sec_target <= 0:
            sec_target = max(500, target // max(1, len(blueprint.get("sections", []))))
        sec["id"] = sec_id
        sec["name"] = sec_name
        sec["target_len"] = sec_target
        sec["goal"] = sec.get("goal") or f"Advance {category} argument for {sec_name}."
        sec["anchors"] = sec.get("anchors") if isinstance(sec.get("anchors"), list) else []
        sec["incoming"] = sec.get("incoming") if isinstance(sec.get("incoming"), list) else []
        sec["outgoing"] = sec.get("outgoing") if isinstance(sec.get("outgoing"), list) else []
        sec["paragraph_plan"] = sec.get("paragraph_plan") if isinstance(sec.get("paragraph_plan"), list) else []
        sections.append(sec)

    total = sum(int(s["target_len"]) for s in sections)
    if total <= 0:
        return _fallback_blueprint(language, category, target)
    scale = target / total
    for sec in sections:
        sec["target_len"] = max(400, int(sec["target_len"] * scale))

    deps = blueprint.get("global_dependencies")
    if not isinstance(deps, list):
        deps = []
    if not deps:
        for i in range(len(sections) - 1):
            deps.append({"source": sections[i]["id"], "target": sections[i + 1]["id"], "relation": "logical_flow"})

    return {
        "title": blueprint.get("title") or f"{language} {category} SAGE Blueprint",
        "global_objective": blueprint.get("global_objective") or f"Generate long-form {category} report.",
        "sections": sections,
        "global_dependencies": deps,
        "quality_checks": blueprint.get("quality_checks", ["dependency_consistency", "length_control"]),
    }


def _build_blueprint(language: str, category: str, model: str, target: int) -> Dict[str, Any]:
    section_count = _calc_section_count(target, language)
    if section_count > 40:
        return _fallback_blueprint(language, category, target)

    topic = _topic(category, language)

    if language == "Chinese":
        prompt = (
            "你是SAGE蓝图规划器。必须一次性输出章节和段落依赖图。"
            "严格JSON: {"
            "\"title\":str,"
            "\"global_objective\":str,"
            "\"sections\":[{"
            "\"id\":str,\"name\":str,\"goal\":str,\"target_len\":int,"
            "\"anchors\":[str],\"incoming\":[str],\"outgoing\":[str],"
            "\"paragraph_plan\":[{\"pid\":str,\"focus\":str,\"depends_on\":[str]}]"
            "}],"
            "\"global_dependencies\":[{\"source\":str,\"target\":str,\"relation\":str}],"
            "\"quality_checks\":[str]"
            "}。"
            f"语言=中文; 类别={category}; 主题={topic}; 总目标长度={target}; 章节数={section_count};"
            "要求:"
            "1) sections里每章必须声明incoming/outgoing，且与global_dependencies一致;"
            "2) paragraph_plan要体现段落间依赖;"
            "3) target_len之和接近总目标;"
            "4) 不得出现孤立章节。"
        )
    else:
        prompt = (
            "You are a SAGE blueprint planner. You must output section and paragraph dependency graph. "
            "Return STRICT JSON: {"
            "\"title\":str,"
            "\"global_objective\":str,"
            "\"sections\":[{"
            "\"id\":str,\"name\":str,\"goal\":str,\"target_len\":int,"
            "\"anchors\":[str],\"incoming\":[str],\"outgoing\":[str],"
            "\"paragraph_plan\":[{\"pid\":str,\"focus\":str,\"depends_on\":[str]}]"
            "}],"
            "\"global_dependencies\":[{\"source\":str,\"target\":str,\"relation\":str}],"
            "\"quality_checks\":[str]"
            "}. "
            f"Language=English; category={category}; topic={topic}; target_total_length={target}; sections={section_count}. "
            "Requirements:"
            "1) each section must provide incoming/outgoing aligned with global_dependencies;"
            "2) paragraph_plan must include paragraph dependencies;"
            "3) sum(target_len) should be close to target_total_length;"
            "4) no isolated sections."
        )

    raw = _call_chat(model, prompt, max_tokens=7000)
    blueprint = _extract_json(raw)
    return _normalize_blueprint(blueprint, language, category, target)


def _draft_section_chunks(
    language: str,
    category: str,
    model: str,
    section: Dict[str, Any],
    generated_sections: List[Dict[str, str]],
    global_dependencies: List[Dict[str, str]],
    progress: Dict[str, Any],
    progress_file: str,
) -> Dict[str, Any]:
    sec_id = section.get("id", "")
    sec_name = section.get("name", sec_id or "Unnamed")
    sec_goal = section.get("goal", "")
    target_len = int(section.get("target_len", 2500 if language == "Chinese" else 1800))
    anchors = section.get("anchors", [])[:8]
    incoming = section.get("incoming", [])[:8]
    outgoing = section.get("outgoing", [])[:8]
    paragraph_plan = section.get("paragraph_plan", [])
    chunk_budget = _safe_chunk_units(language)
    chunk_count = max(1, int(math.ceil(target_len / max(1, chunk_budget))))

    previous_text = "\n\n".join(
        [
            f"[{s.get('section_id', '')}] {s.get('section_name', '')}\n{s.get('text', '')}"
            for s in generated_sections
        ]
    )

    chunk_texts: List[str] = []
    chunk_meta: List[Dict[str, Any]] = []
    for chunk_idx in range(1, chunk_count + 1):
        current_len = _count_units("\n\n".join(chunk_texts), language)
        print(
            f"HEARTBEAT section={sec_id} chunk={chunk_idx}/{chunk_count} "
            f"section_current={current_len} section_target={target_len}"
        )
        if language == "Chinese":
            prompt = (
                "你是SAGE分段生成器。只生成当前章节的一个chunk，并保持依赖连续性。"
                "严格JSON输出: {\"chunk_text\":str,\"validation\":{\"dependency\":str,\"anchor_coverage\":str,\"length\":int}}。"
                f"section_id={sec_id}; section_name={sec_name}; chunk={chunk_idx}/{chunk_count};"
                f"section_goal={sec_goal}; chunk_target_len={chunk_budget}; anchors={anchors};"
                f"incoming={incoming}; outgoing={outgoing}; paragraph_plan={paragraph_plan};"
                f"global_dependencies={global_dependencies[:40]}."
                "必须承接incoming并为outgoing铺垫。"
                f"\n章节已生成内容:\n{' '.join(chunk_texts)}"
                f"\n全局已生成章节:\n{previous_text}"
            )
        else:
            prompt = (
                "You are a SAGE chunk generator. Produce one chunk for current section with dependency continuity. "
                "Return STRICT JSON: {\"chunk_text\":str,\"validation\":{\"dependency\":str,\"anchor_coverage\":str,\"length\":int}}. "
                f"section_id={sec_id}; section_name={sec_name}; chunk={chunk_idx}/{chunk_count}; "
                f"section_goal={sec_goal}; chunk_target_len={chunk_budget}; anchors={anchors}; "
                f"incoming={incoming}; outgoing={outgoing}; paragraph_plan={paragraph_plan}; "
                f"global_dependencies={global_dependencies[:40]}. "
                "Must carry incoming logic and prepare outgoing sections. "
                f"\nCurrent section generated chunks:\n{' '.join(chunk_texts)}"
                f"\nGlobal generated context:\n{previous_text}"
            )

        raw = _call_chat(model, prompt, max_tokens=_safe_completion_tokens(language))
        payload = _extract_json(raw)
        chunk_text = ""
        if payload and isinstance(payload, dict):
            chunk_text = (payload.get("chunk_text") or "").strip()
            chunk_meta.append(payload)
        if not chunk_text:
            chunk_text = _extract_text(raw)
        if not chunk_text:
            raise RuntimeError(f"Invalid section draft for {language}/{category}/{sec_name}")
        chunk_texts.append(chunk_text)
        progress["completed_chunks"] += 1
        progress["percent"] = round(
            (progress["completed_chunks"] / max(1, progress["total_chunks"])) * 100,
            2,
        )
        progress["current_section"] = sec_id
        progress["current_section_chunk"] = f"{chunk_idx}/{chunk_count}"
        _write_progress(progress_file, progress)
        print(
            f"DOC_PROGRESS {language}/{category}/{progress['doc_id']} "
            f"{progress['completed_chunks']}/{progress['total_chunks']} ({progress['percent']}%)"
        )

    return {
        "section_id": sec_id,
        "section_name": sec_name,
        "text": "\n\n".join(chunk_texts).strip(),
        "chunk_count": chunk_count,
        "chunk_budget": chunk_budget,
        "chunks": chunk_meta,
        "target_len": target_len,
    }


def _expand_short_sections(
    language: str,
    category: str,
    model: str,
    sections: List[Dict[str, Any]],
    global_dependencies: List[Dict[str, str]],
    target: int,
) -> None:
    for round_idx in range(1, MAX_EXPANSION_ROUNDS + 1):
        full_text = "\n\n".join([f"{s['section_name']}\n{s['text']}" for s in sections])
        current_len = _count_units(full_text, language)
        min_len = int(target * MIN_RATIO)
        if current_len >= min_len:
            return

        shortages = []
        for section in sections:
            tgt = int(section.get("target_len", 1))
            got = _count_units(section.get("text", ""), language)
            ratio = got / max(1, tgt)
            if ratio < 0.90:
                shortages.append((ratio, section))

        shortages.sort(key=lambda x: x[0])
        if not shortages:
            shortages = [(1.0, s) for s in sections[: max(1, len(sections) // 4)]]

        for _, section in shortages:
            needed = int(section.get("target_len", 2000)) - _count_units(section.get("text", ""), language)
            if needed <= 0:
                continue

            if language == "Chinese":
                prompt = (
                    "你是SAGE局部扩写器。为指定章节追加新增内容，不要重写已有内容。"
                    "严格JSON输出: {\"append_text\":str,\"validation\":object}。"
                    f"章节id={section.get('section_id')}; 章节名={section.get('section_name')};"
                    f"需补长度约={needed}; 目标长度={section.get('target_len')};"
                    f"incoming={section.get('incoming')}; outgoing={section.get('outgoing')};"
                    f"global_dependencies={global_dependencies[:40]};"
                    f"当前文本:\n{section.get('text','')}"
                )
            else:
                prompt = (
                    "You are a SAGE local expander. Append new content only, do not rewrite existing section text. "
                    "Return STRICT JSON: {\"append_text\":str,\"validation\":object}. "
                    f"section_id={section.get('section_id')}; section_name={section.get('section_name')}; "
                    f"needed_length~{needed}; target_len={section.get('target_len')}; "
                    f"incoming={section.get('incoming')}; outgoing={section.get('outgoing')}; "
                    f"global_dependencies={global_dependencies[:40]}; "
                    f"current_text:\n{section.get('text','')}"
                )

            raw = _call_chat(model, prompt, max_tokens=_safe_completion_tokens(language))
            payload = _extract_json(raw)
            expanded = payload.get("append_text", "") if isinstance(payload, dict) else ""
            if expanded.strip():
                section["text"] = (section.get("text", "") + "\n\n" + expanded.strip()).strip()
                section["expansion_round"] = round_idx


def _force_length_fill(language: str, model: str, sections: List[Dict[str, Any]], target: int) -> None:
    min_len = int(target * MIN_RATIO)
    for _ in range(20):
        full_text = "\n\n".join([f"{s['section_name']}\n{s['text']}" for s in sections])
        current_len = _count_units(full_text, language)
        print(f"HEARTBEAT length_fill current={current_len} min={min_len} target={target}")
        if current_len >= min_len:
            return
        gap = min_len - current_len
        for section in sorted(sections, key=lambda s: _count_units(s.get("text", ""), language)):
            if gap <= 0:
                break
            append_target = min(_safe_chunk_units(language) * 5, max(_safe_chunk_units(language) * 2, gap // 2))
            if language == "Chinese":
                prompt = (
                    "你是补长写作器。仅追加新的正文内容，不重写原文。"
                    "严格JSON输出: {\"append_text\":str}。"
                    f"章节={section.get('section_name')}; 追加目标长度约={append_target};"
                    "要求与章节主题保持一致，并延续上下文逻辑。"
                    f"\n当前章节文本:\n{section.get('text','')}"
                )
            else:
                prompt = (
                    "You are a length-filler writer. Append new text only without rewriting. "
                    "Return STRICT JSON: {\"append_text\":str}. "
                    f"section={section.get('section_name')}; target_append_length~{append_target}. "
                    "Keep topic and continuity with current section text. "
                    f"\nCurrent section text:\n{section.get('text','')}"
                )
            raw = _call_chat(model, prompt, max_tokens=_safe_completion_tokens(language))
            payload = _extract_json(raw)
            add_text = payload.get("append_text", "") if isinstance(payload, dict) else ""
            if not add_text.strip():
                add_text = _extract_text(raw)
            if add_text.strip():
                section["text"] = (section.get("text", "") + "\n\n" + add_text.strip()).strip()
                gap -= _count_units(add_text, language)


def _gen_ckpt_file(language: str, category: str, doc_id: str) -> str:
    return os.path.join(GENERATED_DOC_DIR, f"gen_ckpt_{doc_id}.json")


def _save_gen_ckpt(ckpt_file: str, state: Dict[str, Any]) -> None:
    os.makedirs(GENERATED_DOC_DIR, exist_ok=True)
    with open(ckpt_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _load_gen_ckpt(ckpt_file: str) -> Dict[str, Any]:
    if not os.path.isfile(ckpt_file):
        return {}
    with open(ckpt_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _generate_document(language: str, category: str, doc_id: str) -> Dict[str, Any]:
    model = CHINESE_PRIMARY_MODEL if language == "Chinese" else ENGLISH_PRIMARY_MODEL
    target, min_len, max_len = _target_range(language, category)
    ckpt_file = _gen_ckpt_file(language, category, doc_id)
    ckpt = _load_gen_ckpt(ckpt_file)

    if ckpt and ckpt.get("phase") == "done":
        print(f"RESUME {doc_id} generation already complete, loading from checkpoint")
        return ckpt["result"]

    if ckpt and ckpt.get("blueprint"):
        print(f"RESUME {doc_id} found checkpoint at phase={ckpt.get('phase')}")
        blueprint = ckpt["blueprint"]
        sections = blueprint.get("sections", [])
        global_dependencies = blueprint.get("global_dependencies", [])
        generated_sections = ckpt.get("completed_sections", [])
        total_chunks = ckpt.get("total_chunks", 0)
        completed_chunks = ckpt.get("completed_chunks", 0)
        progress = ckpt.get("progress", {})
        progress_file = _progress_file(language, category, doc_id)
    else:
        blueprint = _build_blueprint(language, category, model, target)
        sections = blueprint.get("sections", [])
        global_dependencies = blueprint.get("global_dependencies", [])
        if not sections:
            raise RuntimeError(f"Blueprint has no sections for {language}/{category}")
        sections = blueprint.get("sections", [])
        total_chunks = 0
        for section in sections:
            sec_target = int(section.get("target_len", 1000))
            total_chunks += max(1, int(math.ceil(sec_target / max(1, _safe_chunk_units(language)))))
        progress = {
            "doc_id": doc_id,
            "language": language,
            "category": category,
            "stage": "generation",
            "total_chunks": total_chunks,
            "completed_chunks": 0,
            "percent": 0.0,
            "current_section": "",
            "current_section_chunk": "",
        }
        progress_file = _progress_file(language, category, doc_id)
        _write_progress(progress_file, progress)
        generated_sections: List[Dict[str, Any]] = []
        completed_chunks = 0
        _save_gen_ckpt(ckpt_file, {
            "phase": "blueprint",
            "doc_id": doc_id, "language": language, "category": category,
            "model": model, "target": target, "min_len": min_len, "max_len": max_len,
            "blueprint": blueprint,
            "completed_sections": generated_sections,
            "total_chunks": total_chunks, "completed_chunks": completed_chunks,
            "progress": progress, "global_dependencies": global_dependencies,
        })

    completed_ids = {s.get("section_id", "") for s in generated_sections}
    for section in sections:
        sid = section.get("id", "")
        if sid in completed_ids:
            continue
        section_json = _draft_section_chunks(
            language, category, model, section, generated_sections,
            global_dependencies, progress, progress_file,
        )
        generated_sections.append({
            "section_id": section_json.get("section_id", section.get("id", "")),
            "section_name": section_json.get("section_name", section.get("name", "")),
            "text": section_json.get("text", ""),
            "target_len": int(section.get("target_len", 1)),
            "incoming": section.get("incoming", []),
            "outgoing": section.get("outgoing", []),
            "annotation": section_json,
        })
        completed_chunks = progress.get("completed_chunks", completed_chunks)
        _save_gen_ckpt(ckpt_file, {
            "phase": "draft",
            "doc_id": doc_id, "language": language, "category": category,
            "model": model, "target": target, "min_len": min_len, "max_len": max_len,
            "blueprint": blueprint,
            "completed_sections": generated_sections,
            "total_chunks": total_chunks, "completed_chunks": completed_chunks,
            "progress": progress, "global_dependencies": global_dependencies,
        })

    phase = ckpt.get("phase", "")
    if phase not in ("expand_done", "fill_done", "done"):
        _expand_short_sections(language, category, model, generated_sections, global_dependencies, target)
        _save_gen_ckpt(ckpt_file, {
            "phase": "expand_done",
            "doc_id": doc_id, "language": language, "category": category,
            "model": model, "target": target, "min_len": min_len, "max_len": max_len,
            "blueprint": blueprint,
            "completed_sections": generated_sections,
            "total_chunks": total_chunks, "completed_chunks": completed_chunks,
            "progress": progress, "global_dependencies": global_dependencies,
        })

    if phase not in ("fill_done", "done"):
        _force_length_fill(language, model, generated_sections, target)

    title = blueprint.get("title") or f"{language} {category} SAGE-027"
    chunks = [title, ""]
    for sec in generated_sections:
        chunks.append(sec["section_name"])
        chunks.append(sec["text"])
        chunks.append("")
    content = "\n".join(chunks).strip()
    actual = _count_units(content, language)

    if actual < min_len:
        raise RuntimeError(
            f"Length gate failed for {language}/{category}: actual={actual}, min={min_len}, target={target}"
        )

    result = {
        "doc_id": doc_id, "language": language, "category": category,
        "model": model, "title": title, "content": content,
        "blueprint": blueprint, "sections": generated_sections,
        "length_target": target, "length_actual": actual,
        "length_min": min_len, "length_max": max_len,
    }
    _save_gen_ckpt(ckpt_file, {"phase": "done", "result": result})
    return result


def _sync_save_and_annotate(language: str, category: str, doc_id: str, generated: Dict[str, Any]) -> int:
    _write_generated_doc(_append_generated_section(language, category, doc_id, generated["title"], generated["sections"]))
    annotated_count = _annotate_doc(language, category, doc_id)
    if annotated_count <= 0:
        raise RuntimeError(f"Annotation failed for {language}/{category}/{doc_id}")
    return annotated_count


def _ensure_layout() -> None:
    for language in settings.LANGUAGES:
        for category in settings.CATEGORIES:
            root = os.path.join(GENERATED_DOC_DIR, language, category)
            os.makedirs(os.path.join(root, "doc"), exist_ok=True)
            os.makedirs(os.path.join(root, "regulation"), exist_ok=True)
            readme_src = os.path.join(RAW_DATA_DIR, language, category, "readme.txt")
            readme_dst = os.path.join(root, "readme.txt")
            if os.path.exists(readme_src) and not os.path.exists(readme_dst):
                shutil.copy2(readme_src, readme_dst)


def _save_generated_doc(doc: Dict[str, Any]) -> None:
    language = doc["language"]
    category = doc["category"]
    doc_id = doc["doc_id"]
    doc_dir = os.path.join(GENERATED_DOC_DIR, language, category, "doc")

    doc_file = os.path.join(doc_dir, f"{doc_id}.jsonl")
    with open(doc_file, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "doc_id": doc_id,
                    "language": language,
                    "category": category,
                    "title": doc["title"],
                    "content": doc["content"],
                    "generation_method": "SAGE",
                    "generation_model": doc["model"],
                    "length_target": doc["length_target"],
                    "length_actual": doc["length_actual"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    meta_file = os.path.join(doc_dir, f"{doc_id}_sage_meta.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "doc_id": doc_id,
                "language": language,
                "category": category,
                "blueprint": doc["blueprint"],
                "sections": doc["sections"],
                "length_target": doc["length_target"],
                "length_actual": doc["length_actual"],
                "length_min": doc["length_min"],
                "length_max": doc["length_max"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _annotate_doc(language: str, category: str, doc_id: str) -> int:
    arb.PROCESSED_DATA_DIR = GENERATED_DOC_DIR
    arb.ANNOTATED_DATA_DIR = GENERATED_DATA_DIR

    annotator = RuleBatchedAnnotator()
    annotator.reset_stats()
    results = annotator.annotate_document(doc_id, language, category, incremental=True)
    if not results:
        return 0
    annotator.save_annotation(results, doc_id, language, category, save_mode="final")
    return len(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=settings.LANGUAGES, default=None)
    parser.add_argument("--category", choices=settings.CATEGORIES, default=None)
    args = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("LLM_API_KEY is empty")

    _ensure_layout()

    summary: List[List[Any]] = []

    languages = [args.lang] if args.lang else settings.LANGUAGES
    categories = [args.category] if args.category else settings.CATEGORIES

    for language in languages:
        for category in categories:
            doc_id = f"{language}_{category}_027"
            target, min_len, max_len = _target_range(language, category)

            doc_dir = os.path.join(GENERATED_DOC_DIR, language, category, "doc")
            doc_file = os.path.join(doc_dir, f"{doc_id}.jsonl")
            doc_exists = os.path.isfile(doc_file)
            if doc_exists:
                print(f"SKIP_GENERATION {language}/{category}/{doc_id} doc already exists, proceeding to annotation")
                summary.append([language, category, doc_id, "skipped_generation", "doc_exists", target, min_len, max_len])
            else:
                try:
                    print(f"RUN_START {language}/{category}/{doc_id} stage=generation")
                    generated = _generate_document(language, category, doc_id)
                    _write_generated_doc(_append_generated_section(language, category, doc_id, generated["title"], generated["sections"]))
                    summary.append(
                        [
                            language,
                            category,
                            doc_id,
                            "generated",
                            generated["length_actual"],
                            target,
                            min_len,
                            max_len,
                        ]
                    )
                    print(f"RUN_DONE {language}/{category}/{doc_id} stage=generation")
                except Exception as exc:
                    summary.append([language, category, doc_id, "generation_failed", str(exc), target, min_len, max_len])
                    continue

            try:
                print(f"RUN_START {language}/{category}/{doc_id} stage=annotation")
                annotated_count = _annotate_doc(language, category, doc_id)
                if annotated_count > 0:
                    summary.append([language, category, doc_id, "annotated", annotated_count])
                else:
                    summary.append([language, category, doc_id, "annotation_failed", "NO_RESULTS"])
                print(f"RUN_DONE {language}/{category}/{doc_id} stage=annotation")
            except Exception as exc:
                summary.append([language, category, doc_id, "annotation_failed", str(exc)])

    print("SUMMARY_START")
    for item in summary:
        print("|".join([str(x) for x in item]))
    print("SUMMARY_END")


if __name__ == "__main__":
    main()
