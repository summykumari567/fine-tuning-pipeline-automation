"""Dataset curation: clean, dedup, filter, and PII-scrub raw text data."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterator

from datasketch import MinHash, MinHashLSH
from langdetect import LangDetectException, detect
from tqdm import tqdm

logger = logging.getLogger(__name__)

PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}\b"),
    "ssn":   re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


class DataCurator:
    """Streaming curator over JSONL records with a `text` field."""

    def __init__(
        self,
        min_tokens: int = 32,
        max_tokens: int = 4096,
        lang: str = "en",
        dedup_threshold: float = 0.85,
        scrub_pii: bool = True,
    ):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.lang = lang
        self.dedup_threshold = dedup_threshold
        self.scrub_pii = scrub_pii
        self.lsh = MinHashLSH(threshold=dedup_threshold, num_perm=128)
        self._doc_idx = 0

    def curate_file(self, in_path: str | Path, out_path: str | Path) -> dict:
        in_path, out_path = Path(in_path), Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stats = {"total": 0, "kept": 0, "dropped_lang": 0,
                 "dropped_length": 0, "dropped_dup": 0}

        with in_path.open() as fin, out_path.open("w") as fout:
            for record in tqdm(self._iter_jsonl(fin), desc=f"curate:{in_path.name}"):
                stats["total"] += 1
                text = record.get("text", "")
                if not self._check_length(text):
                    stats["dropped_length"] += 1
                    continue
                if not self._check_language(text):
                    stats["dropped_lang"] += 1
                    continue
                if self._is_duplicate(text):
                    stats["dropped_dup"] += 1
                    continue
                if self.scrub_pii:
                    text = self._scrub_pii(text)
                    record["text"] = text
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats["kept"] += 1

        logger.info("Curation stats: %s", stats)
        return stats

    @staticmethod
    def _iter_jsonl(fp) -> Iterator[dict]:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Skipping malformed JSON: %s", e)

    def _check_length(self, text: str) -> bool:
        n = len(text.split())
        return self.min_tokens <= n <= self.max_tokens

    def _check_language(self, text: str) -> bool:
        try:
            return detect(text[:1000]) == self.lang
        except LangDetectException:
            return False

    def _is_duplicate(self, text: str) -> bool:
        mh = self._minhash(text)
        if self.lsh.query(mh):
            return True
        self.lsh.insert(f"doc_{self._doc_idx}", mh)
        self._doc_idx += 1
        return False

    @staticmethod
    def _minhash(text: str, num_perm: int = 128) -> MinHash:
        mh = MinHash(num_perm=num_perm)
        for tok in set(text.lower().split()):
            mh.update(tok.encode("utf-8"))
        return mh

    @staticmethod
    def _scrub_pii(text: str) -> str:
        for tag, pat in PII_PATTERNS.items():
            text = pat.sub(f"<{tag.upper()}>", text)
        return text


def curate(input_path: str, output_path: str, **kwargs) -> dict:
    return DataCurator(**kwargs).curate_file(input_path, output_path)