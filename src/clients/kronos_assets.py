"""Kronos 上游源码、Hugging Face 权重下载与模型包清单校验客户端。"""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar

import httpx


class KronosAssetsClient:
    """负责 Kronos 固定版本源码与权重下载、摘要计算及模型包清单核验。"""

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
    MODEL: ClassVar[str] = "NeoQuasar/Kronos-small"
    TOKENIZER: ClassVar[str] = "NeoQuasar/Kronos-Tokenizer-base"
    MODEL_REVISION: ClassVar[str] = "901c26c1332695a2a8f243eb2f37243a37bea320"
    TOKENIZER_REVISION: ClassVar[str] = "0e0117387f39004a9016484a186a908917e22426"
    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    CHECKSUM_NAME: ClassVar[str] = "sha256.json"

    @staticmethod
    def sha256_file(path: Path) -> str:
        """计算单个文件的 SHA-256 十六进制摘要。"""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def verify_source(cls, source: Path) -> None:
        """校验本地缓存的 Kronos 上游源码文件完整性。"""
        for name, expected in cls._FILES.items():
            path = source / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Kronos 上游源码缺失或校验失败：{name}，请运行 bootstrap")

    @classmethod
    def load_manifest(cls, path: Path, *, exported: bool = False) -> dict[str, Any]:
        """加载并核验 Kronos 模型包中的文件内容与 SHA-256 摘要。"""
        checksum = path / cls.CHECKSUM_NAME
        if exported or checksum.is_file():
            if not checksum.is_file():
                raise ValueError(f"Kronos 产物缺失：{checksum.name}")
            files = json.loads(checksum.read_text(encoding="utf-8"))
            actual = {str(file.relative_to(path)) for file in path.rglob("*") if file.is_file() and file != checksum}
            if actual != set(files) or cls.MANIFEST_NAME not in actual:
                raise ValueError("Kronos 模型包文件清单不一致")
            for name, value in files.items():
                if cls.sha256_file(path / name) != value:
                    raise ValueError(f"Kronos 模型校验失败：{name}")
        manifest_path = path / cls.MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(f"Kronos 产物缺失：{manifest_path.name}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def resolve_artifact_assets(path: Path, manifest: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
        """解析模型包内的预训练权重、分词器与可选微调检查点路径。"""
        checkpoint = manifest.get("checkpoint")
        if checkpoint not in (None, "checkpoint"):
            raise ValueError("Kronos 模型检查点路径无效")
        if path.joinpath("pretrained").is_dir():
            assets = {**manifest["assets"], "model": str(path / "pretrained"), "tokenizer": str(path / "tokenizer")}
        else:
            assets = manifest["assets"]
        return assets, (path / checkpoint if checkpoint else None)

    @classmethod
    def create_http_client(cls, *, timeout: float | None = None) -> httpx.Client:
        """创建带默认超时与重试策略的同步 HTTP 会话。"""
        return httpx.Client(
            timeout=cls._DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout,
            transport=httpx.HTTPTransport(retries=cls._DEFAULT_RETRIES),
            follow_redirects=True,
        )

    @classmethod
    def bootstrap(
        cls,
        source: Path,
        model_revision: str,
        tokenizer_revision: str,
        *,
        http: httpx.Client | None = None,
    ) -> tuple[Path, Path]:
        """下载固定提交版本的上游源码和 Hugging Face 预训练权重。"""
        from huggingface_hub import snapshot_download

        if any(not re.fullmatch(r"[0-9a-f]{40}", value) for value in (model_revision, tokenizer_revision)):
            raise ValueError("模型与 tokenizer revision 均需使用完整提交 SHA")
        missing = [
            (name, digest)
            for name, digest in cls._FILES.items()
            if not ((source / name).is_file() and hashlib.sha256((source / name).read_bytes()).hexdigest() == digest)
        ]
        if missing:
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
        model, tokenizer = (
            Path(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "model.safetensors"]))
            for repo, rev in ((cls.MODEL, model_revision), (cls.TOKENIZER, tokenizer_revision))
        )
        return model, tokenizer
