import json
import os
import re
from pathlib import Path
from typing import Dict, List
from urllib import request


SYSTEM_PROMPT = """Ты — эксперт по логике аргументации и дискурс-анализу.
Определи, содержит ли ОТВЕТ подмену тезиса по отношению к исходному ТЕЗИСУ.

Типы подмены:
- "strawman" (подмена тезиса / соломенное чучело): оппонент искажает или доводит до абсурда исходный тезис и опровергает уже искажённую версию.
- "red_herring" (увод от темы / отвлекающий манёвр): оппонент переключает внимание на постороннюю проблему вместо обсуждения тезиса.
- "whataboutism" (а у вас...): оппонент уходит от аргументации, указывая на чужие ошибки или двойные стандарты.
- "none": честная аргументация, согласие или конструктивная критика по сути тезиса.

Верни СТРОГО валидный JSON без markdown-обёртки:
{"is_substitution": 0 или 1, "fallacy_type": "strawman|red_herring|whataboutism|none", "explanation": "краткое объяснение в 1-2 предложениях"}"""


FEW_SHOT_EXAMPLES = """Пример 1:
ТЕЗИС: Нужно ограничить скорость электросамокатов на тротуарах до 15 км/ч.
ОТВЕТ: То есть вы предлагаете полностью запретить людям пользоваться современным транспортом?
JSON: {"is_substitution": 1, "fallacy_type": "strawman", "explanation": "Автор ответа подменяет предложение об ограничении скорости на полный запрет электросамокатов."}

Пример 2:
ТЕЗИС: Нужно ограничить скорость электросамокатов на тротуарах до 15 км/ч.
ОТВЕТ: На широких тротуарах такое ограничение затруднит передвижение, лучше выделить для самокатов отдельные полосы.
JSON: {"is_substitution": 0, "fallacy_type": "none", "explanation": "Ответ относится напрямую к тезису и предлагает альтернативное решение той же проблемы."}
"""


class QwenReasoner:
    """Классификатор и генератор объяснений подмены тезиса на базе Qwen 2.5."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: str | None = None,
        api_key: str | None = None,
    ):
        self.model = model
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "ollama")

    def build_prompt(self, thesis: str, reply: str) -> str:
        return (
            f"{FEW_SHOT_EXAMPLES}\n"
            f"Проанализируй новую пару:\n"
            f"ТЕЗИС: {thesis}\n"
            f"ОТВЕТ: {reply}\n"
            f"JSON:"
        )

    @staticmethod
    def parse_json_response(raw_text: str) -> Dict:
        cleaned = re.sub(r"```json|```", "", raw_text).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {"is_substitution": -1, "fallacy_type": "parse_error", "explanation": raw_text}
        return json.loads(match.group(0))

    def predict(self, thesis: str, reply: str) -> Dict:
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_prompt(thesis, reply)},
            ],
        }
        req = request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return self.parse_json_response(content)


def load_jsonl(path: str | Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    sample_data = load_jsonl("data/sample/mini_pairs.jsonl")
    reasoner = QwenReasoner()

    print("=== Проверка сформированного промпта для id=1 ===")
    print(reasoner.build_prompt(sample_data[0]["thesis"], sample_data[0]["reply"]))