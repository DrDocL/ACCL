"""
LLM API Client with retry and JSON validation.
Enhanced with JSON validation, error feedback, and 10 retry attempts.
"""

import requests
import json
import time
import logging
import re
from accl.synthetic_generation.settings import (
    LLM_API_BASE_URL,
    LLM_API_KEY,
    LLM_MODELS,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT,
    LLM_RETRY_TIMES,
    LLM_JSON_RETRY_MAX  # 引入：JSON 验证失败后的最大重试次数
)

logger = logging.getLogger("CLIMB_Annotation")

class LLMClient:
    """
    Client for calling LLM API with retry logic and JSON validation.
    """

    def __init__(self, language="Chinese"):
        self.language = language
        self.model = LLM_MODELS[language]
        self.api_key = LLM_API_KEY
        self.api_url = LLM_API_BASE_URL
        self.max_json_retry = LLM_JSON_RETRY_MAX  # 使用配置中的值

    def _make_request(self, messages):
        """Make a single API request."""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=LLM_TIMEOUT
            )

            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                logger.warning(f"Rate limit exceeded (429). Waiting...")
                time.sleep(5)
                return None
            else:
                logger.error(f"API request failed with status {response.status_code}: {response.text[:500]}")
                return None

        except requests.exceptions.Timeout:
            logger.error(f"API request timeout after {LLM_TIMEOUT} seconds")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None

    def _extract_json_from_response(self, content):
        """
        Extract JSON from LLM response content.
        Handles markdown code blocks and other common formatting issues.

        Returns:
            str: Cleaned JSON string or None
        """
        if not content:
            return None

        # Remove markdown code blocks
        content = content.strip()

        # Pattern 1: ```json ... ```
        json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
        if json_match:
            content = json_match.group(1)

        # Pattern 2: ``` ... ``` (without language specifier)
        if not json_match:
            json_match = re.search(r'```\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                content = json_match.group(1)

        # Pattern 3: Find JSON object between first { and last }
        if not content.strip().startswith('{'):
            start_idx = content.find('{')
            end_idx = content.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                content = content[start_idx:end_idx + 1]

        return content.strip()

    def _validate_json(self, content, required_fields=None):
        """
        Validate JSON content.

        Args:
            content: JSON string to validate
            required_fields: List of required field names

        Returns:
            tuple: (is_valid, parsed_data or error_message)
                   - is_valid=True: parsed_data 是字典
                   - is_valid=False: error_message 是字符串
        """
        # Extract JSON
        cleaned = self._extract_json_from_response(content)

        if not cleaned:
            return False, "No JSON content found in response"

        # Try to parse
        try:
            parsed = json.loads(cleaned)  # ✅ 这里解析成字典

            # Check required fields
            if required_fields:
                for field in required_fields:
                    if field not in parsed:
                        return False, f"Missing required field: {field}"

            return True, parsed  # ✅ 返回字典

        except json.JSONDecodeError as e:
            return False, f"JSON parse error: {str(e)}"  # 返回错误字符串

    def _repair_json(self, content):
        """
        Attempt to repair common JSON issues.
        Enhanced with more repair patterns.
        """
        content = content.strip()

        # 1. Remove trailing commas before } or ]
        content = re.sub(r',\s*}', '}', content)
        content = re.sub(r',\s*]', ']', content)

        # 2. Fix single quotes to double quotes (for property names and strings)
        content = re.sub(r"'([^']+)'\s*:", r'"\1":', content)
        content = re.sub(r":\s*'", ': "', content)
        content = re.sub(r"'\s*([,}\]])", r'"\1', content)

        # 3. Fix unquoted property names
        content = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', content)

        # 4. Fix missing closing braces/brackets
        open_braces = content.count('{')
        close_braces = content.count('}')
        if open_braces > close_braces:
            content += '}' * (open_braces - close_braces)

        open_brackets = content.count('[')
        close_brackets = content.count(']')
        if open_brackets > close_brackets:
            content += ']' * (open_brackets - close_brackets)

        # 5. Fix escaped quotes issues
        content = re.sub(r'\\\\"', '\\"', content)
        content = re.sub(r'""', '"', content)

        # 6. Fix missing commas between adjacent objects: }{ → },{  and }" → },"
        content = re.sub(r'\}\s*\{', '},{', content)
        content = re.sub(r'(\})\s*(")', r'\1,\2', content)

        # 7. Remove markdown artifacts
        content = re.sub(r'```json', '', content)
        content = re.sub(r'```', '', content)
        content = content.strip()

        # 8. Ensure starts with { or [
        if not content.startswith('{') and not content.startswith('['):
            start_idx = content.find('{')
            if start_idx == -1:
                start_idx = content.find('[')
            if start_idx != -1:
                content = content[start_idx:]

        logger.debug(f"Repaired JSON length: {len(content)} chars")

        return content

    def _extract_partial_results(self, content, required_fields):
        """
        Try to extract partial valid JSON from broken output.
        Useful for batch results where some items are valid.
        """
        objects = []

        # Pattern for finding JSON objects
        pattern = r'\{[^{}]*"rule_id"[^{}]*\}'
        matches = re.findall(pattern, content, re.DOTALL)

        for match in matches:
            try:
                obj = json.loads(match)
                if required_fields:
                    if all(field in obj for field in required_fields):
                        objects.append(obj)
                else:
                    objects.append(obj)
            except:
                continue

        return objects if objects else None

    def call(self, prompt, retry_times=None, required_fields=None):
        """
        Call LLM API with retry logic and JSON validation.

        Args:
            prompt: The prompt string to send
            retry_times: Number of retries (default from settings)
            required_fields: List of required JSON fields to validate

        Returns:
            str: LLM response content or None on failure
        """
        if retry_times is None:
            retry_times = LLM_JSON_RETRY_MAX

        messages = [
            {"role": "system", "content": "You are a helpful assistant. Output ONLY valid JSON. No markdown, no explanations, no extra text."},
            {"role": "user", "content": prompt + "\n\nIMPORTANT: Output MUST be valid JSON format. No markdown code blocks. No extra text."}
        ]

        for attempt in range(retry_times):
            logger.info(f"LLM API call attempt {attempt + 1}/{retry_times}")

            response = self._make_request(messages)

            if response and "choices" in response:
                content = response["choices"][0]["message"]["content"]

                # Validate JSON
                is_valid, result = self._validate_json(content, required_fields)

                if is_valid:
                    # Log token usage
                    if "usage" in response:
                        usage = response["usage"]
                        logger.info(f"Token usage - Prompt: {usage['prompt_tokens']}, "
                                   f"Completion: {usage['completion_tokens']}, "
                                   f"Total: {usage['total_tokens']}")

                    return content
                else:
                    logger.warning(f"JSON validation failed: {result}")

                    # Try to repair and parse
                    repaired = self._repair_json(content)
                    is_valid, result = self._validate_json(repaired, required_fields)

                    if is_valid:
                        logger.info("JSON repaired successfully")
                        return repaired

                    # Retry with error feedback
                    if attempt < retry_times - 1:
                        logger.info(f"Retrying with error feedback...")
                        messages.append({
                            "role": "assistant",
                            "content": content
                        })
                        messages.append({
                            "role": "user",
                            "content": f"Your previous output was not valid JSON. Error: {result}. Please output ONLY valid JSON without markdown or extra text."
                        })
                        time.sleep(2)
                    else:
                        # Last attempt: return repaired version even if not perfect
                        logger.warning(f"Returning repaired JSON on final attempt")
                        return repaired
            else:
                # Wait before retry
                if attempt < retry_times - 1:
                    wait_time = 2 ** attempt
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

        logger.error(f"LLM API call failed after {retry_times} attempts")
        return None

    def call_with_json_parse(self, prompt, retry_times=None, required_fields=None):
        """
        Call LLM API and parse response as JSON.
        Enhanced with detailed error location feedback.
        """
        if retry_times is None:
            retry_times = LLM_JSON_RETRY_MAX

        messages = [
            {"role": "system",
             "content": "You are a helpful assistant. Output ONLY valid JSON. No markdown, no explanations, no extra text."},
            {"role": "user",
             "content": prompt + "\n\nIMPORTANT: Output MUST be valid JSON format. No markdown code blocks. No extra text."}
        ]

        last_error = None
        last_content = None

        for attempt in range(retry_times):
            logger.info(f"LLM API call attempt {attempt + 1}/{retry_times}")

            response = self._make_request(messages)

            if response and "choices" in response:
                content = response["choices"][0]["message"]["content"]
                last_content = content

                # Validate JSON
                is_valid, result = self._validate_json(content, required_fields)

                if is_valid:
                    if "usage" in response:
                        usage = response["usage"]
                        logger.info(f"Token usage - Prompt: {usage['prompt_tokens']}, "
                                    f"Completion: {usage['completion_tokens']}, "
                                    f"Total: {usage['total_tokens']}")
                    return result
                else:
                    last_error = result

                    # Extract error location
                    error_location = self._extract_error_location(last_error)

                    logger.warning(f"JSON validation failed (attempt {attempt + 1}/{retry_times}): {last_error}")

                    # Show context around error
                    if error_location and last_content:
                        context_start = max(0, error_location - 100)
                        context_end = min(len(last_content), error_location + 100)
                        logger.warning(f"Error context: ...{last_content[context_start:context_end]}...")

                    # Try to repair
                    repaired = self._repair_json(content)
                    is_valid, result = self._validate_json(repaired, required_fields)

                    if is_valid:
                        logger.info(f"JSON repaired successfully on attempt {attempt + 1}")
                        return result

                    # Retry with MORE SPECIFIC error feedback
                    if attempt < retry_times - 1:
                        logger.info(f"Retrying with detailed error feedback...")
                        messages.append({
                            "role": "assistant",
                            "content": content
                        })

                        # Build detailed error message
                        error_feedback = (
                            f"Your JSON output has errors and cannot be parsed.\n\n"
                            f"ERROR TYPE: {last_error.split(':')[0] if ':' in last_error else 'Parse error'}\n"
                            f"ERROR LOCATION: Line 1, Character {error_location if error_location else 'unknown'}\n\n"
                            f"ERROR DETAILS: {last_error}\n\n"
                        )

                        if error_location and last_content:
                            # Show the problematic area
                            context_start = max(0, error_location - 50)
                            context_end = min(len(last_content), error_location + 50)
                            error_feedback += (
                                f"PROBLEMATIC TEXT:\n"
                                f"...{last_content[context_start:context_end]}...\n\n"
                                f"The error is near the ^ position above.\n\n"
                            )

                        error_feedback += (
                            f"COMMON FIXES:\n"
                            f"1. Check for missing commas between array elements: [{{...}} {{...}}] should be [{{...}}, {{...}}]\n"
                            f"2. Check for missing commas between object properties: {{\"a\": 1 \"b\": 2}} should be {{\"a\": 1, \"b\": 2}}\n"
                            f"3. Check for unescaped quotes in string values\n"
                            f"4. Check for trailing commas before }} or ]\n"
                            f"5. Check that all brackets and braces are properly closed\n"
                            f"6. Use double quotes \" for all strings, not single quotes '\n\n"
                            f"Please output the COMPLETE corrected JSON now. ONLY JSON, no other text."
                        )

                        messages.append({
                            "role": "user",
                            "content": error_feedback
                        })
                        time.sleep(2)
                    else:
                        # Final attempt: extract partial results
                        logger.warning(f"Final attempt: trying to extract partial results from broken JSON")
                        partial = self._extract_partial_results(content, required_fields)
                        if partial:
                            logger.info(f"Extracted partial results: {len(partial)} items")
                            return partial
                        try:
                            return json.loads(repaired)
                        except:
                            return None
            else:
                if attempt < retry_times - 1:
                    wait_time = min(2 ** attempt, 10)
                    logger.info(f"API call failed, retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

        logger.error(f"LLM API call failed after {retry_times} attempts. Last error: {last_error}")
        return None

    def _extract_error_location(self, error_message):
        """
        Extract character position from JSON error message.

        Example: "JSON parse error: Expecting ',' delimiter: line 1 column 11187 (char 11186)"
        Returns: 11186
        """
        import re
        match = re.search(r'char\s*(\d+)', error_message)
        if match:
            return int(match.group(1))
        match = re.search(r'column\s*(\d+)', error_message)
        if match:
            return int(match.group(1))
        return None


