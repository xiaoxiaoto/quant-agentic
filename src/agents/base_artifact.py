"""TimesFM / Kronos LoRA 通用底座产物目录布局、完整性校验与隔离加载适配器。"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from src.agents.kronos import KronosAgent
from src.agents.timesfm import TimesFMAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.model_registry import ModelRegistryEntry

BASE_MANIFEST_NAME = "manifest.json"
BASE_CHECKPOINT_DIR = "checkpoint"


class BaseArtifactError(ValueError):
    """通用底座产物目录缺失、布局无效或完整性校验失败。"""


@dataclass(frozen=True)
class ResolvedFrozenAssets:
    """严格日内路径共享的冻结底座资产校验与解析结果。"""

    family: Literal["timesfm", "kronos"]
    model_id: str
    checkpoint_dir: Path
    load_mode: str
    checksum_sha256: str | None
    backbone: str | None = None
    backbone_revision: str | None = None
    backbone_digest: str | None = None
    source_path: Path | None = None
    source_digest: str | None = None
    tokenizer_path: Path | None = None
    tokenizer_digest: str | None = None


class BaseArtifactStore:
    """通用底座产物目录布局、清单读写、SHA256 完整性校验与隔离加载适配器。"""

    _PINNED_REV_RE: ClassVar[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{7,64}$|^sha256:[0-9a-fA-F]{16,64}$")

    MANIFEST_NAME: ClassVar[str] = BASE_MANIFEST_NAME
    CHECKPOINT_DIR: ClassVar[str] = BASE_CHECKPOINT_DIR

    @staticmethod
    def _hash_file_contents(path: Path, digest: Any) -> None:
        """流式计算单个文件的完整字节 SHA256，防止同大小权重或配置替换绕过校验。"""
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)

    @staticmethod
    def _looks_like_local_path(raw: str) -> bool:
        """判断主干标识是否为本地文件系统路径。"""
        return raw.startswith(("/", "./", "../", "~")) or Path(raw).exists()

    @classmethod
    def _resolve_hf_snapshot_by_revision(cls, repo_id: str, revision: str) -> Path | None:
        """按指定不可变提交哈希定位本地 HuggingFace 缓存快照目录。"""
        if "/" not in repo_id or cls._looks_like_local_path(repo_id):
            return None
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        snap_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision.strip()
        return snap_dir if snap_dir.is_dir() else None

    @classmethod
    def _resolve_hf_cached_snapshot(cls, repo_id: str) -> tuple[str | None, Path | None]:
        """若存在本地 HuggingFace 缓存快照，解析其提交哈希与快照目录。"""
        if "/" not in repo_id or cls._looks_like_local_path(repo_id):
            return None, None
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
        ref_main = hub_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
            snap_dir = hub_dir / "snapshots" / rev
            if rev and snap_dir.is_dir():
                return rev, snap_dir
        return None, None

    @classmethod
    def checkpoint_dir(cls, artifact_dir: str | Path) -> Path:
        """返回底座产物目录下的检查点子目录路径。"""
        return Path(artifact_dir) / cls.CHECKPOINT_DIR

    @classmethod
    def write_manifest(cls, artifact_dir: str | Path, manifest: Mapping[str, Any]) -> Path:
        """写入通用底座清单文件并返回清单路径。"""
        root = Path(artifact_dir)
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / cls.MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(dict(manifest), ensure_ascii=False, indent=2, allow_nan=False, default=str),
            encoding="utf-8",
        )
        return manifest_path

    @classmethod
    def read_manifest(cls, artifact_dir: str | Path) -> dict[str, Any]:
        """读取并解析通用底座清单文件。"""
        manifest_path = Path(artifact_dir) / cls.MANIFEST_NAME
        if not manifest_path.is_file():
            raise BaseArtifactError(f"底座产物清单不存在：{manifest_path}")
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BaseArtifactError(f"底座产物清单解析失败：{manifest_path}") from exc
        if not isinstance(payload, dict):
            raise BaseArtifactError(f"底座产物清单格式非法：{manifest_path}")
        return payload

    @staticmethod
    def compute_checksum(artifact_dir: str | Path) -> str:
        """计算底座产物目录内全部文件的确定性 SHA256 摘要。"""
        root = Path(artifact_dir)
        if not root.is_dir():
            raise BaseArtifactError(f"底座产物目录不存在：{root}")
        digest = hashlib.sha256()
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            digest.update(b"\0")
        return digest.hexdigest()

    @classmethod
    def compute_asset_digest(cls, asset_path: str | Path | None) -> str | None:
        """计算主干模型、分词器或上游源码目录的完整字节确定性 SHA256 摘要。"""
        if asset_path is None:
            return None
        raw = str(asset_path).strip()
        if not raw:
            return None
        target = Path(raw)
        digest = hashlib.sha256()
        if target.is_file():
            digest.update(target.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(target.stat().st_size).encode("utf-8"))
            digest.update(b"\0")
            cls._hash_file_contents(target, digest)
            return digest.hexdigest()
        if target.is_dir():
            git_head = target / ".git" / "HEAD"
            if git_head.is_file():
                head_txt = git_head.read_text(encoding="utf-8", errors="ignore").strip()
                digest.update(f"git_head:{head_txt}\n".encode())
                if head_txt.startswith("ref: "):
                    ref_file = target / ".git" / head_txt[5:].strip()
                    if ref_file.is_file():
                        digest.update(ref_file.read_text(encoding="utf-8", errors="ignore").strip().encode("utf-8"))
                        digest.update(b"\n")
            files = sorted(p for p in target.rglob("*") if p.is_file() and ".git" not in p.parts)
            for path in files:
                rel = path.relative_to(target).as_posix()
                size = path.stat().st_size
                digest.update(f"{rel}:{size}\0".encode())
                cls._hash_file_contents(path, digest)
                digest.update(b"\0")
            return digest.hexdigest()
        # 远端模型仓库标识或版本号字符串
        digest.update(raw.encode("utf-8"))
        return digest.hexdigest()

    @classmethod
    def compute_pinned_backbone_digest(cls, backbone: str, revision: str) -> str:
        """基于主干标识与固定不可变修订哈希计算确定性 SHA256 血缘摘要。"""
        return hashlib.sha256(f"{backbone.strip()}@{revision.strip()}".encode()).hexdigest()

    @classmethod
    def resolve_pinned_timesfm_backbone(
        cls,
        backbone: str | None,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """在微调前解析并固定实际加载的 TimesFM 主干快照，返回 (backbone, revision, digest, pinned_load_path)。"""
        if backbone is None or not backbone.strip():
            return None, None, None, None
        raw = backbone.strip()
        target = Path(raw)
        if target.exists():
            resolved = target.resolve()
            digest = cls.compute_asset_digest(resolved)
            git_head = resolved / ".git" / "HEAD" if resolved.is_dir() else None
            rev = f"sha256:{digest[:16]}" if digest else None
            if git_head is not None and git_head.is_file():
                head_txt = git_head.read_text(encoding="utf-8", errors="ignore").strip()
                if head_txt.startswith("ref: "):
                    ref_file = resolved / ".git" / head_txt[5:].strip()
                    if ref_file.is_file():
                        rev = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                elif head_txt:
                    rev = head_txt
            return str(resolved), rev, digest, str(resolved)
        hf_rev, hf_snap = cls._resolve_hf_cached_snapshot(raw)
        if hf_rev is not None and hf_snap is not None:
            resolved_snap = hf_snap.resolve()
            return raw, hf_rev, cls.compute_asset_digest(resolved_snap), str(resolved_snap)
        return raw, None, None, None

    @classmethod
    def resolve_backbone_provenance(cls, backbone: str | None) -> tuple[str | None, str | None, str | None]:
        """解析训练主干的固定修订版本与可验证资产摘要（兼容旧调用签名）。"""
        resolved_backbone, rev, digest, _ = cls.resolve_pinned_timesfm_backbone(backbone)
        return resolved_backbone, rev, digest

    @classmethod
    def resolve_and_verify_frozen_assets(
        cls,
        entry: ModelRegistryEntry,
        family: Literal["timesfm", "kronos"],
        *,
        manifest: Mapping[str, Any] | None = None,
        verify_checksum: bool = True,
        require_complete: bool = True,
    ) -> ResolvedFrozenAssets:
        """统一校验并解析冻结底座检查点、主干血缘与外部源码/分词器资产，供预检、加载、报告与缓存共用。"""
        if require_complete and verify_checksum and not (entry.checksum_sha256 and entry.checksum_sha256.strip()):
            raise BaseArtifactError(f"底座 {entry.model_id} 缺少完整产物 SHA256 校验和，禁止进入严格日内路径")
        ckpt_dir = cls.verify(
            entry.artifact_dir,
            expected_sha256=entry.checksum_sha256,
            verify_checksum=verify_checksum,
            model_id=entry.model_id,
        )
        if manifest is None:
            resolved_manifest: Mapping[str, Any] = cls.read_manifest(entry.artifact_dir)
        else:
            resolved_manifest = manifest
        summary = (
            resolved_manifest.get("finetune_summary")
            if isinstance(resolved_manifest.get("finetune_summary"), Mapping)
            else {}
        )
        if family == "timesfm":
            raw_backbone = (
                resolved_manifest.get("backbone")
                or (summary.get("checkpoint_path") if isinstance(summary, Mapping) else None)
                or (summary.get("backbone") if isinstance(summary, Mapping) else None)
            )
            backbone = str(raw_backbone).strip() if isinstance(raw_backbone, str) and raw_backbone.strip() else None
            raw_digest = resolved_manifest.get("backbone_digest")
            expected_digest = str(raw_digest).strip() if isinstance(raw_digest, str) and raw_digest.strip() else None
            raw_rev = resolved_manifest.get("backbone_revision")
            backbone_revision = str(raw_rev).strip() if isinstance(raw_rev, str) and raw_rev.strip() else None
            if require_complete:
                if backbone is None:
                    raise BaseArtifactError(f"TimesFM 底座 {entry.model_id} 清单缺少训练主干标识（backbone）")
                if expected_digest is None:
                    raise BaseArtifactError(f"TimesFM 底座 {entry.model_id} 清单缺少主干版本摘要（backbone_digest）")
                if cls._looks_like_local_path(backbone):
                    if not Path(backbone).exists():
                        raise BaseArtifactError(f"TimesFM 底座 {entry.model_id} 冻结本地主干路径不存在：{backbone}")
                    actual_digest = cls.compute_asset_digest(backbone)
                    if actual_digest != expected_digest:
                        raise BaseArtifactError(
                            f"TimesFM 底座 {entry.model_id} 冻结主干摘要不一致"
                            f"（期望 {expected_digest}，实际 {actual_digest}）"
                        )
                else:
                    if backbone_revision is None or not cls._PINNED_REV_RE.fullmatch(backbone_revision):
                        raise BaseArtifactError(
                            f"TimesFM 底座 {entry.model_id} 仅记录了可变远端主干名 {backbone!r}，"
                            "缺少可验证的固定修订哈希（backbone_revision）或本地主干快照"
                        )
                    hf_snap = cls._resolve_hf_snapshot_by_revision(backbone, backbone_revision)
                    if hf_snap is None:
                        raise BaseArtifactError(
                            f"TimesFM 底座 {entry.model_id} 缺少对应主干修订 {backbone}@{backbone_revision} "
                            "的可核验本地快照资产，拒绝仅凭修订字符串通过严格校验"
                        )
                    actual_digest = cls.compute_asset_digest(hf_snap)
                    if actual_digest != expected_digest:
                        raise BaseArtifactError(
                            f"TimesFM 底座 {entry.model_id} 冻结远端主干快照摘要不一致"
                            f"（期望 {expected_digest}，实际 {actual_digest}）"
                        )
            else:
                actual_digest = expected_digest or cls.compute_asset_digest(backbone)
            return ResolvedFrozenAssets(
                family="timesfm",
                model_id=entry.model_id,
                checkpoint_dir=ckpt_dir,
                load_mode="self_contained_checkpoint",
                checksum_sha256=entry.checksum_sha256,
                backbone=backbone,
                backbone_revision=backbone_revision,
                backbone_digest=actual_digest,
            )

        raw_backbone = (
            resolved_manifest.get("backbone")
            or (summary.get("model_path") if isinstance(summary, Mapping) else None)
            or (summary.get("backbone") if isinstance(summary, Mapping) else None)
        )
        backbone = str(raw_backbone).strip() if isinstance(raw_backbone, str) and raw_backbone.strip() else None
        raw_backbone_digest = resolved_manifest.get("backbone_digest")
        backbone_digest = (
            str(raw_backbone_digest).strip()
            if isinstance(raw_backbone_digest, str) and raw_backbone_digest.strip()
            else cls.compute_asset_digest(backbone)
        )
        raw_source = resolved_manifest.get("source_path") or (
            summary.get("source_path") if isinstance(summary, Mapping) else None
        )
        raw_tokenizer = resolved_manifest.get("tokenizer_path") or (
            summary.get("tokenizer_path") if isinstance(summary, Mapping) else None
        )
        source_str = str(raw_source).strip() if isinstance(raw_source, str) and raw_source.strip() else None
        tokenizer_str = str(raw_tokenizer).strip() if isinstance(raw_tokenizer, str) and raw_tokenizer.strip() else None
        raw_src_digest = resolved_manifest.get("source_digest")
        expected_src_digest = (
            str(raw_src_digest).strip() if isinstance(raw_src_digest, str) and raw_src_digest.strip() else None
        )
        raw_tok_digest = resolved_manifest.get("tokenizer_digest")
        expected_tok_digest = (
            str(raw_tok_digest).strip() if isinstance(raw_tok_digest, str) and raw_tok_digest.strip() else None
        )

        frozen_source: Path | None = None
        frozen_tokenizer: Path | None = None
        if require_complete:
            for required_name in ("config.json", "model.safetensors"):
                if not (ckpt_dir / required_name).is_file():
                    raise BaseArtifactError(
                        f"Kronos 底座 {entry.model_id} 检查点目录缺少加载必需文件：{ckpt_dir / required_name}"
                    )
            if source_str is None:
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 清单缺少冻结源码路径（source_path）")
            if expected_src_digest is None:
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 清单缺少冻结源码完整摘要（source_digest）")
            src_path = Path(source_str)
            if not src_path.exists():
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 冻结源码路径不存在：{src_path}")
            try:
                KronosAssetsClient.verify_source(src_path)
            except ValueError as exc:
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 冻结源码布局不完整：{exc}") from exc
            actual_src_digest = cls.compute_asset_digest(src_path)
            if actual_src_digest != expected_src_digest:
                raise BaseArtifactError(
                    f"Kronos 底座 {entry.model_id} 冻结源码摘要不一致"
                    f"（期望 {expected_src_digest}，实际 {actual_src_digest}）"
                )
            frozen_source = src_path

            if tokenizer_str is None:
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 清单缺少冻结分词器路径（tokenizer_path）")
            if expected_tok_digest is None:
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 清单缺少冻结分词器完整摘要（tokenizer_digest）")
            tok_path = Path(tokenizer_str)
            if not tok_path.exists():
                raise BaseArtifactError(f"Kronos 底座 {entry.model_id} 冻结分词器路径不存在：{tok_path}")
            for required_name in ("config.json", "model.safetensors"):
                if not (tok_path / required_name).is_file():
                    raise BaseArtifactError(
                        f"Kronos 底座 {entry.model_id} 分词器目录缺少加载必需文件：{tok_path / required_name}"
                    )
            actual_tok_digest = cls.compute_asset_digest(tok_path)
            if actual_tok_digest != expected_tok_digest:
                raise BaseArtifactError(
                    f"Kronos 底座 {entry.model_id} 冻结分词器摘要不一致"
                    f"（期望 {expected_tok_digest}，实际 {actual_tok_digest}）"
                )
            frozen_tokenizer = tok_path
        else:
            if source_str is not None and Path(source_str).exists():
                frozen_source = Path(source_str)
            if tokenizer_str is not None and Path(tokenizer_str).exists():
                frozen_tokenizer = Path(tokenizer_str)
            actual_src_digest = expected_src_digest or cls.compute_asset_digest(frozen_source)
            actual_tok_digest = expected_tok_digest or cls.compute_asset_digest(frozen_tokenizer)

        return ResolvedFrozenAssets(
            family="kronos",
            model_id=entry.model_id,
            checkpoint_dir=ckpt_dir,
            load_mode="lora_checkpoint_with_external_source_and_tokenizer",
            checksum_sha256=entry.checksum_sha256,
            backbone=backbone,
            backbone_digest=backbone_digest,
            source_path=frozen_source,
            source_digest=actual_src_digest,
            tokenizer_path=frozen_tokenizer,
            tokenizer_digest=actual_tok_digest,
        )

    @classmethod
    def verify(
        cls,
        artifact_dir: str | Path,
        *,
        expected_sha256: str | None = None,
        verify_checksum: bool = True,
        model_id: str | None = None,
    ) -> Path:
        """校验底座检查点目录存在性与可选的 SHA256 完整性，返回检查点目录路径。"""
        root = Path(artifact_dir)
        label = model_id or str(root)
        ckpt_dir = cls.checkpoint_dir(root)
        if not ckpt_dir.is_dir():
            raise BaseArtifactError(f"底座 {label} 缺少检查点目录 {ckpt_dir}")
        if verify_checksum and expected_sha256 is not None and cls.compute_checksum(root) != expected_sha256:
            raise BaseArtifactError(f"底座 {label} 产物 SHA256 与注册表不一致")
        return ckpt_dir

    @classmethod
    def load_timesfm(
        cls,
        base_agent: TimesFMAgent,
        entry: ModelRegistryEntry,
        *,
        verify_checksum: bool = True,
        verify_frozen_assets: bool = False,
    ) -> TimesFMAgent:
        """校验底座产物并构造加载自包含合并 LoRA 检查点的隔离 TimesFM 实例。"""
        if verify_frozen_assets:
            resolved = cls.resolve_and_verify_frozen_assets(
                entry,
                "timesfm",
                verify_checksum=verify_checksum,
                require_complete=True,
            )
            return base_agent.clone_isolated(checkpoint_path=str(resolved.checkpoint_dir))
        ckpt_dir = cls.verify(
            entry.artifact_dir,
            expected_sha256=entry.checksum_sha256,
            verify_checksum=verify_checksum,
            model_id=entry.model_id,
        )
        return base_agent.clone_isolated(checkpoint_path=str(ckpt_dir))

    @classmethod
    def load_kronos(
        cls,
        base_agent: KronosAgent,
        entry: ModelRegistryEntry,
        *,
        verify_checksum: bool = True,
        verify_frozen_assets: bool = False,
    ) -> KronosAgent:
        """校验底座产物并构造加载 LoRA 检查点的隔离 Kronos 实例（严格路径强制绑定并核验清单冻结源码与分词器）。"""
        if verify_frozen_assets:
            resolved = cls.resolve_and_verify_frozen_assets(
                entry,
                "kronos",
                verify_checksum=verify_checksum,
                require_complete=True,
            )
            strict_kwargs: dict[str, Any] = {
                "source": resolved.source_path,
                "model_path": resolved.checkpoint_dir,
                "tokenizer_path": resolved.tokenizer_path,
            }
            if "freeze_assets" in inspect.signature(base_agent.clone_isolated).parameters:
                strict_kwargs["freeze_assets"] = True
            return base_agent.clone_isolated(**strict_kwargs)
        ckpt_dir = cls.verify(
            entry.artifact_dir,
            expected_sha256=entry.checksum_sha256,
            verify_checksum=verify_checksum,
            model_id=entry.model_id,
        )
        frozen_source: Path | None = None
        frozen_tokenizer: Path | None = None
        try:
            manifest = cls.read_manifest(entry.artifact_dir)
        except BaseArtifactError:
            manifest = {}
        summary = manifest.get("finetune_summary") if isinstance(manifest.get("finetune_summary"), dict) else {}
        raw_source = manifest.get("source_path") or (summary.get("source_path") if isinstance(summary, dict) else None)
        raw_tokenizer = manifest.get("tokenizer_path") or (
            summary.get("tokenizer_path") if isinstance(summary, dict) else None
        )
        if isinstance(raw_source, str) and raw_source.strip() and Path(raw_source.strip()).exists():
            frozen_source = Path(raw_source.strip())
        if isinstance(raw_tokenizer, str) and raw_tokenizer.strip() and Path(raw_tokenizer.strip()).exists():
            frozen_tokenizer = Path(raw_tokenizer.strip())

        clone_kwargs: dict[str, Any] = {"model_path": ckpt_dir}
        if frozen_source is not None:
            clone_kwargs["source"] = frozen_source
        if frozen_tokenizer is not None:
            clone_kwargs["tokenizer_path"] = frozen_tokenizer
        return base_agent.clone_isolated(**clone_kwargs)
