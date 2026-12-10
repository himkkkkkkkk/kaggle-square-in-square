"""Two-stage contrastive analysis and source generation using an LLM API."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .cases import CaseStore


def compact_report(report: dict) -> dict:
    results = sorted(report.get("results", []), key=lambda x: -float(x.get("gap", 0.0)))
    return {
        "total_score": report.get("total_score"),
        "valid_puzzles": report.get("valid_puzzles"),
        "stopped_early": report.get("stopped_early", False),
        "timeout_n": report.get("timeout_n"),
        "runtime_stats": report.get("runtime_stats", {}),
        "largest_gaps": [
            {"n": x["n"], "gap": x.get("gap"), "side": x.get("side_length"), "valid": x.get("valid")}
            for x in results[:12]
        ],
    }


def parse_json_object(text: str, fallback: dict) -> dict:
    try:
        start, end = text.index("{"), text.rindex("}")
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else fallback
    except (ValueError, json.JSONDecodeError):
        return {**fallback, "raw_response": text[:4000]}


class LLMClient:
    def __init__(self, model: str):
        self.model = model
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        self.api_key = os.environ.get("DEEPSEEK_API_KEY")

    def complete(self, system: str, prompt: str, temperature: float, max_tokens: int = 16000) -> str:
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set; use --mock for the offline smoke test")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        context = ssl.create_default_context()
        last_error = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=240, context=context) as response:
                    data = json.loads(response.read())
                return data["choices"][0]["message"]["content"]
            except Exception as error:
                last_error = error
                if attempt == 0:
                    time.sleep(2.0)
        raise RuntimeError(f"LLM request failed: {last_error}")


@dataclass
class Generation:
    source: str
    analysis: dict
    critic: dict
    packet: dict


class ContrastiveAgent:
    """Analyzer -> critic -> generator. Negative code is evidence, never a seed."""

    def __init__(self, model: str, mock: bool = False):
        self.mock = mock
        self.client = None if mock else LLMClient(model)

    def _complete(self, system: str, prompt: str, temperature: float, max_tokens: int = 16000) -> str:
        if self.mock:
            return "{}"
        return self.client.complete(system, prompt, temperature, max_tokens)

    @staticmethod
    def _packet_text(packet: dict, lessons: list[dict]) -> str:
        positive = packet.get("positive")
        negative_cards = [CaseStore.case_card(x) for x in packet.get("negatives", [])]
        return json.dumps({
            "positive_case": CaseStore.case_card(positive) if positive else None,
            "negative_cases": negative_cards,
            "verified_lessons": lessons,
            "warning": "Negative examples are failure evidence. Do not copy or initialize from their code.",
        }, ensure_ascii=False)

    def generate(
        self,
        parent_source: str,
        parent_report: dict,
        role: str,
        case_packet: dict,
        lessons: list[dict],
        system_contract: str,
    ) -> Generation:
        packet_text = self._packet_text(case_packet, lessons)
        if self.mock:
            analysis = {
                "comparison": "Offline mock: exercise the case loop without changing the parent.",
                "failure_diagnosis": ["mock candidate intentionally performs no source mutation"],
                "transferable_mechanism": "preserve the incumbent and verify case recording",
                "applicability": "smoke test only",
                "proposed_change": "return parent unchanged",
                "expected_effect": "a valid_no_improvement negative case",
                "main_risk": "none",
                "falsification_test": "the run fails if no case is recorded",
                "lesson": {
                    "statement": "Mock candidates must not be treated as algorithmic evidence",
                    "scope": "offline smoke tests",
                    "polarity": "negative",
                },
            }
            critic = {"approve": True, "issues": []}
            return Generation(parent_source, analysis, critic, case_packet)

        analyzer_prompt = f"""You are the contrastive analysis stage of a self-improving program agent.
Task: improve a square-packing search program, role={role}.
Current score report: {json.dumps(compact_report(parent_report), ensure_ascii=False)}
Positive/negative cases and verified lessons: {packet_text}

Compare mechanisms, not superficial formatting. Distinguish silent_noop, zero_valid,
valid_no_improvement, timeout and interaction_regression. Do not invent evidence.
Return one JSON object with keys: comparison, failure_diagnosis, transferable_mechanism,
applicability, proposed_change, expected_effect, main_risk, falsification_test, lesson.
lesson is {{statement, scope, polarity}}. State what result would falsify the hypothesis.
"""
        analysis_raw = self._complete(
            "You diagnose program-search experiments using only supplied execution evidence.",
            analyzer_prompt, 0.4, 5000,
        )
        analysis = parse_json_object(analysis_raw, {
            "comparison": "Analyzer did not return valid JSON",
            "proposed_change": "Make one conservative, evidence-bounded change",
            "falsification_test": "Strict sandbox evaluation must improve without regressions",
        })

        critic_prompt = f"""Review this proposed analysis before code generation.
Analysis: {json.dumps(analysis, ensure_ascii=False)}
Evidence: {packet_text}
Return JSON {{approve: boolean, issues: [string]}}. Reject claims unsupported by evidence,
copying negative/reference coordinates, changes to the evaluator, or multi-module unfocused rewrites.
"""
        critic_raw = self._complete("You are a strict evidence and safety critic.", critic_prompt, 0.1, 1500)
        critic = parse_json_object(critic_raw, {"approve": True, "issues": ["critic response was not JSON"]})
        if critic.get("approve") is False:
            analysis["critic_overrides"] = critic.get("issues", [])
            analysis["proposed_change"] = "Address the critic issues with one conservative module-focused change"

        generator_prompt = f"""{system_contract}

You are modifying an existing modular implementation. Return only a complete replacement for
search/algorithm.py. Keep packing_core.py, packing_constructors.py and packing_optimizers.py imports
working; you may call their public primitives but cannot rewrite those files in this response.
Role: {role}. Make one focused, executable change; do not leave new primitives uncalled.

Validated analysis:
{json.dumps(analysis, ensure_ascii=False)}

Critic:
{json.dumps(critic, ensure_ascii=False)}

Current parent report:
{json.dumps(compact_report(parent_report), ensure_ascii=False)}

Contrastive cases:
{packet_text}

Current parent source:
{parent_source}
"""
        source = self._complete(
            "You return only complete executable Python source, with no Markdown fences.",
            generator_prompt, 0.9 if role in {"invent", "moonshot"} else 0.6, 24000,
        )
        return Generation(source, analysis, critic, case_packet)
