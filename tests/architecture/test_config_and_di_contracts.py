"""配置与依赖注入契约架构门禁。

强制校验：
1. `Settings.model_fields` 与 `.env.example` 键集合完全一致；
2. `src/configs/__init__.py` 保持为空（禁止重导出破坏类组织约束）；
3. `src/`（除 `src/configs/settings.py`）禁止直接实例化分组 `*Settings` 基类，必须统一通过 `Settings` 读取；
4. `src/apps/https/` 路由禁止直接实例化 `RuntimeDependencies`、`ShadowLedger` 或 `Settings`，
   必须通过 FastAPI 依赖注入获取。
"""

from __future__ import annotations

import ast
import pathlib

from pydantic_settings import BaseSettings

from src.configs.settings import Settings

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent.parent
SRC_ROOT: pathlib.Path = REPO_ROOT / "src"
ENV_EXAMPLE_PATH: pathlib.Path = REPO_ROOT / ".env.example"

# 自动从 Settings 基类推导全部分组配置类，作为单一事实来源
SETTINGS_GROUP_NAMES: frozenset[str] = frozenset(
    base.__name__ for base in Settings.__bases__ if issubclass(base, BaseSettings) and base is not BaseSettings
)

# 路由层禁止直接构造的运行期核心对象（必须通过 src/runtime/dependencies.py 依赖注入）
ROUTER_FORBIDDEN_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "RuntimeDependencies",
        "ShadowLedger",
        "Settings",
    }
)


def _parse_env_example_keys(content: str) -> set[str]:
    """解析 `.env.example` 中的配置键名（统一转为小写，与 `Settings.model_fields` 对齐）。"""
    keys: set[str] = set()
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key:
            keys.add(key.lower())
    return keys


def _find_env_contract_drift(settings_fields: set[str], env_example_content: str) -> list[str]:
    """比对 `Settings` 字段与 `.env.example` 键集合，返回带修复指引的漂移项列表。"""
    env_keys = _parse_env_example_keys(env_example_content)
    missing_in_example = sorted(settings_fields - env_keys)
    extra_in_example = sorted(env_keys - settings_fields)
    errors: list[str] = []
    if missing_in_example:
        upper_names = ", ".join(name.upper() for name in missing_in_example)
        errors.append(
            f"以下 Settings 字段缺少 `.env.example` 契约条目：{upper_names}。"
            "请在 `.env.example` 对应功能区块补充默认值说明。"
        )
    if extra_in_example:
        upper_names = ", ".join(name.upper() for name in extra_in_example)
        errors.append(
            f"`.env.example` 中存在未在 `src/configs/settings.py` 定义的孤儿配置键：{upper_names}。"
            "请同步清理 `.env.example` 或在对应 Settings 分组类中补齐字段。"
        )
    return errors


def _call_target_name(node: ast.Call) -> str | None:
    """提取调用表达式被调用的类/函数名称（支持 `Name()` 与 `mod.Name()`）。"""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _find_forbidden_instantiations(
    source: str,
    *,
    forbidden_names: frozenset[str],
    display_path: str,
    guidance: str,
) -> list[str]:
    """扫描源码中禁止直接实例化的类名调用，返回违规列表。"""
    tree = ast.parse(source, filename=display_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = _call_target_name(node)
            if target in forbidden_names:
                violations.append(f"{display_path}:{node.lineno}: 禁止直接构造 `{target}(...)`（{guidance}）")
    return violations


def test_env_example_matches_settings_fields() -> None:
    """校验 `.env.example` 与 `Settings` 字段双向完全同步，防止配置契约漂移。"""
    assert ENV_EXAMPLE_PATH.is_file(), f"缺少配置契约文件：{ENV_EXAMPLE_PATH}"
    errors = _find_env_contract_drift(
        set(Settings.model_fields.keys()),
        ENV_EXAMPLE_PATH.read_text(encoding="utf-8"),
    )
    assert not errors, "配置契约漂移：\n  " + "\n  ".join(errors)


def test_configs_init_stays_empty() -> None:
    """校验 `src/configs/__init__.py` 不做重导出（仅允许可选模块文档字符串），统一从 `src.configs.settings` 导入。"""
    init_path = SRC_ROOT / "configs" / "__init__.py"
    assert init_path.is_file(), f"缺少包初始化文件：{init_path}"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    non_doc_nodes = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        )
    ]
    assert not non_doc_nodes, (
        "`src/configs/__init__.py` 禁止重导出或包含业务逻辑（非豁免模块须由类管理）；"
        "请直接从 `src.configs.settings` 导入 `Settings`。"
    )


def test_no_direct_settings_group_instantiation() -> None:
    """校验业务代码禁止直接实例化分组 `*Settings` 类，必须统一通过 `Settings` 读取。"""
    assert SETTINGS_GROUP_NAMES, "Settings 必须继承至少一个分组配置基类"
    settings_file = (SRC_ROOT / "configs" / "settings.py").resolve()
    violations: list[str] = []
    for py in sorted(SRC_ROOT.rglob("*.py")):
        if py.resolve() == settings_file:
            continue
        violations.extend(
            _find_forbidden_instantiations(
                py.read_text(encoding="utf-8"),
                forbidden_names=SETTINGS_GROUP_NAMES,
                display_path=str(py.relative_to(REPO_ROOT)),
                guidance="请统一通过 `from src.configs.settings import Settings` 注入并读取配置",
            )
        )
    assert not violations, "配置分组类直接实例化违规：\n  " + "\n  ".join(violations)


def test_http_routers_do_not_construct_runtime_or_ledger_directly() -> None:
    """校验 `src/apps/https/` 路由不得直接构造 `RuntimeDependencies`、`ShadowLedger` 或 `Settings`。"""
    https_root = SRC_ROOT / "apps" / "https"
    violations: list[str] = []
    for py in sorted(https_root.rglob("*.py")):
        violations.extend(
            _find_forbidden_instantiations(
                py.read_text(encoding="utf-8"),
                forbidden_names=ROUTER_FORBIDDEN_CONSTRUCTORS,
                display_path=str(py.relative_to(REPO_ROOT)),
                guidance="请通过 `src/runtime/dependencies.py` 的 FastAPI 依赖注入获取共享实例",
            )
        )
    assert not violations, "HTTP 路由依赖注入契约违规：\n  " + "\n  ".join(violations)


def test_config_and_di_gates_catch_historical_violation_patterns() -> None:
    """用典型违规样本验证配置与依赖注入门禁能够准确拦截并给出修复指引。"""
    # 1. 新增 Settings 字段但忘记同步 `.env.example`，或残留孤儿配置键
    drift = _find_env_contract_drift(
        {"host", "port", "new_strategy_flag"},
        "HOST=0.0.0.0\nPORT=8000\nLEGACY_REMOVED_KEY=1\n",
    )
    assert len(drift) == 2
    assert "NEW_STRATEGY_FLAG" in drift[0]
    assert "LEGACY_REMOVED_KEY" in drift[1]

    # 2. 业务模块直接实例化分组配置类 TradingSettings()
    group_violations = _find_forbidden_instantiations(
        "from src.configs.settings import TradingSettings\ncfg = TradingSettings()\n",
        forbidden_names=SETTINGS_GROUP_NAMES,
        display_path="src/services/decision/sample.py",
        guidance="请统一通过 Settings 读取",
    )
    assert len(group_violations) == 1
    assert "TradingSettings" in group_violations[0]

    # 3. HTTP 路由内直接构造独立账本 ShadowLedger() 或 RuntimeDependencies()
    router_violations = _find_forbidden_instantiations(
        "def endpoint():\n    ledger = ShadowLedger()\n    return ledger\n",
        forbidden_names=ROUTER_FORBIDDEN_CONSTRUCTORS,
        display_path="src/apps/https/v1/sample.py",
        guidance="请通过 FastAPI 依赖注入获取共享实例",
    )
    assert len(router_violations) == 1
    assert "ShadowLedger" in router_violations[0]
