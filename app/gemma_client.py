from __future__ import annotations

from dataclasses import dataclass

from app.cases import BankFile
from app.config import HOSTED_MODEL_CANDIDATES, api_key, use_hosted
from app.extract import EXTRACT_INSTRUCTION, parse_model_text
from app.schemas import BankFacts


@dataclass
class HostedExtractor:
    model_id: str
    available: bool

    def extract(self, bank_file: BankFile) -> BankFacts:
        from google import genai

        client = genai.Client(api_key=api_key())
        prompt = (
            f"{EXTRACT_INSTRUCTION}\n\n"
            f"Institution: {bank_file.institution_id}\n"
            f"Title: {bank_file.title}\n\n"
            f"{bank_file.body}\n"
        )
        response = client.models.generate_content(model=self.model_id, contents=prompt)
        text = getattr(response, "text", None) or ""
        if not text:
            raise RuntimeError("empty model response")
        return parse_model_text(bank_file.institution_id, text)


def load_hosted() -> HostedExtractor | None:
    if not use_hosted():
        return None
    try:
        from google import genai  # noqa: F401
    except Exception:
        return None
    return HostedExtractor(model_id=HOSTED_MODEL_CANDIDATES[0], available=True)
