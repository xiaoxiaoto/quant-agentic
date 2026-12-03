"""Kronos 上游源码与 Hugging Face 预训练权重下载及下载期校验客户端。"""

from __future__ import annotations

import hashlib
import re
from contextlib import nullcontext
from pathlib import Path
from typing import ClassVar

import httpx

from src.commons.logging import LogManager

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class KronosAssetsClient:
    """负责 Kronos 固定版本上游源码、预训练权重下载及上游源码完整性校验。"""

    _RAW_BASE_URL: ClassVar[str] = "https://raw.githubusercontent.com/shiyu-coder/Kronos"
    _DEFAULT_TIMEOUT_SECONDS: ClassVar[float] = 30.0
    _DEFAULT_RETRIES: ClassVar[int] = 1
    _FILES: ClassVar[dict[str, str]] = {
        "model/__init__.py": "f8f856ca3fedadcaac97e196be23d1aeda1c3c9ffe8903d66d43ea3bcac6240c",
        "model/kronos.py": "0a5f90282e2039c2de0771473419715c845def154896dbd0f5747837e6241032",
        "model/module.py": "a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f",
        "LICENSE": "acb2d194d378204e5f2be4dcd24d39ecac437903620c790c3315a96dab388fdc",
    }

    UPSTREAM: ClassVar[str] = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
    TOKENIZER: ClassVar[str] = "NeoQuasar/Kronos-Tokenizer-base"
    TOKENIZER_REVISION: ClassVar[str] = "0e0117387f39004a9016484a186a908917e22426"

    @classmethod
    def verify_source(cls, source: Path) -> None:
        """校验本地缓存的 Kronos 上游源码文件完整性。"""
        for name, expected in cls._FILES.items():
            path = source / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Kronos 上游源码缺失或校验失败：{name}，请运行 bootstrap")

    @classmethod
    def create_http_client(cls, *, timeout: float | None = None) -> httpx.Client:
        """创建带默认超时与重试策略的同步 HTTP 会话。"""
        return httpx.Client(
            timeout=cls._DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout,
            transport=httpx.HTTPTransport(retries=cls._DEFAULT_RETRIES),
            follow_redirects=True,
        )

    @classmethod
    def resolve_revision(cls, repo: str, revision: str | None) -> str:
        """校验或自动解析 Hugging Face 仓库的 40 位完整提交 SHA。"""
        normalized = revision.strip() if isinstance(revision, str) else None
        if normalized:
            if not re.fullmatch(r"[0-9a-f]{40}", normalized):
                raise ValueError("模型与 tokenizer revision 均需使用完整提交 SHA")
            return normalized
        from huggingface_hub import HfApi

        sha = HfApi().model_info(repo).sha
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError(f"无法自动解析 Hugging Face 仓库 {repo} 的完整提交 SHA")
        return sha

    @classmethod
    def bootstrap(
        cls,
        source: Path,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
        *,
        model_name: str,
        http: httpx.Client | None = None,
    ) -> tuple[Path, Path]:
        """下载固定提交版本的上游源码和 Hugging Face 预训练权重；revision 留空时自动解析最新提交 SHA。"""
        from huggingface_hub import snapshot_download

        resolved_model_revision = cls.resolve_revision(model_name, model_revision)
        resolved_tokenizer_revision = cls.resolve_revision(cls.TOKENIZER, tokenizer_revision)
        missing = [
            (name, digest)
            for name, digest in cls._FILES.items()
            if not ((source / name).is_file() and hashlib.sha256((source / name).read_bytes()).hexdigest() == digest)
        ]
        if missing:
            logger.info("开始下载缺失的 Kronos 上游源码文件 count=%d", len(missing))
            client_context = nullcontext(http) if http is not None else cls.create_http_client()
            with client_context as client:
                for name, digest in missing:
                    url = f"{cls._RAW_BASE_URL}/{cls.UPSTREAM}/{name}"
                    response = client.get(url)
                    response.raise_for_status()
                    data = response.content
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Kronos 上游源码校验失败：{name}")
                    path = source / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
        logger.info(
            "开始下载或校验 Kronos 预训练权重 model=%s rev=%s tokenizer=%s",
            model_name,
            resolved_model_revision[:8],
            cls.TOKENIZER,
        )
        model, tokenizer = (
            Path(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "model.safetensors"]))
            for repo, rev in ((model_name, resolved_model_revision), (cls.TOKENIZER, resolved_tokenizer_revision))
        )
        return model, tokenizer
