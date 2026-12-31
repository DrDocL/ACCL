"""
LLM Configuration and Prompt Templates.
Rule batching support for efficient processing.
"""

# ========== Stage 1: Per-Segment Analysis (Batch Rules) ==========

STAGE1_BATCH_PROMPT_CN = """
你是一个专业的文档合规性审查专家。请针对**单个文档片段**与**多条规则**进行合规性分析。

## 任务要求
1. 分析该片段与每条规则的相关性
2. 判断该片段对每条规则的合规性
3. 为每条规则提供证据和解释

## 输入数据
- 片段 ID: {segment_id}
- 片段内容：{segment_content}
- 片段位置：{segment_location}
- 规则列表：{rules_list}

## 输出格式（严格使用 JSON 格式）
{
    "segment_id": "实际片段ID",
    "segment_location": "片段位置",
    "rule_analyses": [
        {
            "rule_id": "规则 ID",
            "rule_content": "规则内容摘要",
            "is_relevant": true,
            "relevance_score": 0.0,
            "individual_compliance": "compliant",
            "evidence": "判断依据的原文引用",
            "analysis": "详细分析",
            "confidence": "high"
        }
    ]
}

## 注意事项
1. 必须输出有效的 JSON 格式
2. rule_analyses 数组必须包含所有输入规则的分析结果
3. evidence 必须引用片段或规则的原文
"""

STAGE1_BATCH_PROMPT_EN = """
You are a professional document compliance review expert. Please analyze **a single document segment** 
against **multiple rules** for compliance.

## Task Requirements
1. Analyze relevance of this segment to each rule
2. Determine compliance of this segment for each rule
3. Provide evidence and explanation for each rule

## Input Data
- Segment ID: {segment_id}
- Segment Content: {segment_content}
- Segment Location: {segment_location}
- Rules List: {rules_list}

## Output Format (Strictly use JSON format)
{
    "segment_id": "actual_segment_id",
    "segment_location": "segment location",
    "rule_analyses": [
        {
            "rule_id": "Rule ID",
            "rule_content": "Rule content summary",
            "is_relevant": true,
            "relevance_score": 0.0,
            "individual_compliance": "compliant",
            "evidence": "Original text citation as basis",
            "analysis": "Detailed analysis",
            "confidence": "high"
        }
    ]
}

## Notes
1. Must output valid JSON format
2. rule_analyses array must contain analysis for ALL input rules
3. evidence must quote original text from segment or rule
"""

# ========== Stage 2: Consolidation (Batch Rules) ==========

STAGE2_BATCH_PROMPT_CN = """
你是一个专业的文档合规性审查专家。请**综合多个片段的分析结果**，对**一批规则**做出最终合规判定。

## 任务要求
1. 汇总所有片段对每条规则的合规性判断
2. 分析片段之间的关联性和一致性
3. 根据严格模式做出最终判定：**任何片段不合规 = 整体不合规**
4. 标签只有两种：compliant / non_compliant

## 输入数据
- 规则列表：{rules_list}
- 片段分析结果汇总：{stage1_results_summary}

## 输出格式（严格使用 JSON 格式，不得添加任何字段）
{
    "rule_determinations": [
        {
            "rule_id": "规则 ID",
            "rule_content": "规则内容摘要",
            "stage2_consolidation": {
                "total_segments_analyzed": 0,
                "relevant_segments": 0,
                "compliant_segments": 0,
                "non_compliant_segments": 0
            },
            "final_determination": {
                "compliance_status": "compliant",
                "determination_basis": "strict_mode_applied",
                "reason": "详细判定理由"
            },
            "explanation": "整体合规性解释"
        }
    ]
}

## 注意事项
1. 必须输出有效的 JSON 格式
2. compliance_status 必须遵循严格模式
3. rule_determinations 数组必须包含所有输入规则的判定结果
"""

STAGE2_BATCH_PROMPT_EN = """
You are a professional document compliance review expert. Please **consolidate multiple segment analysis 
results** to make final compliance determination for **a batch of rules**.

## Task Requirements
1. Summarize compliance judgments from all segments for each rule
2. Analyze correlations and consistency between segments
3. Make final determination using strict mode: **Any non-compliant segment = Overall non-compliant**
4. Only two labels: compliant / non_compliant

## Input Data
- Rules List: {rules_list}
- Stage 1 Results Summary: {stage1_results_summary}

## Output Format (Strictly use JSON format, no extra fields)
{
    "rule_determinations": [
        {
            "rule_id": "Rule ID",
            "rule_content": "Rule content summary",
            "stage2_consolidation": {
                "total_segments_analyzed": 0,
                "relevant_segments": 0,
                "compliant_segments": 0,
                "non_compliant_segments": 0
            },
            "final_determination": {
                "compliance_status": "compliant",
                "determination_basis": "strict_mode_applied",
                "reason": "Detailed reason"
            },
            "explanation": "Overall compliance explanation"
        }
    ]
}

## Notes
1. Must output valid JSON format
2. compliance_status must follow strict mode
3. rule_determinations array must contain determination for ALL input rules
"""

def get_stage1_batch_prompt(language, segment_id, segment_content, segment_location, rules_batch):
    """
    Get Stage 1 batch prompt for multiple rules.

    Args:
        language: "Chinese" or "English"
        segment_id: Segment identifier
        segment_content: Full segment content
        segment_location: Segment location in document
        rules_batch: List of rule dictionaries

    Returns:
        str: Formatted prompt
    """
    if language == "Chinese":
        template = STAGE1_BATCH_PROMPT_CN
    else:
        template = STAGE1_BATCH_PROMPT_EN

    # Format rules list
    rules_text = ""
    for i, rule in enumerate(rules_batch, 1):
        rules_text += f"[Rule {i}] ID: {rule['rule_id']}\n"
        rules_text += f"Content: {rule['rule_content'][:500]}...\n\n"

    prompt = template.replace('{segment_id}', segment_id)
    prompt = prompt.replace('{segment_content}', segment_content)
    prompt = prompt.replace('{segment_location}', segment_location)
    prompt = prompt.replace('{rules_list}', rules_text)
    return prompt

def get_stage2_batch_prompt(language, rules_batch, stage1_results_summary):
    """
    Get Stage 2 batch prompt for multiple rules.

    Args:
        language: "Chinese" or "English"
        rules_batch: List of rule dictionaries
        stage1_results_summary: Formatted summary of stage 1 results

    Returns:
        str: Formatted prompt
    """
    if language == "Chinese":
        template = STAGE2_BATCH_PROMPT_CN
    else:
        template = STAGE2_BATCH_PROMPT_EN

    # Format rules list
    rules_text = ""
    for i, rule in enumerate(rules_batch, 1):
        rules_text += f"[Rule {i}] ID: {rule['rule_id']}\n"
        rules_text += f"Content: {rule['rule_content'][:300]}...\n\n"

    prompt = template.replace('{rules_list}', rules_text)
    prompt = prompt.replace('{stage1_results_summary}', stage1_results_summary)
    return prompt
