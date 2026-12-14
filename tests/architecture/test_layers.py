"""Architecture test: enforce dependency direction and code organization.

Walks every Python module under ``src/``, parses imports via ``ast``, and asserts
that each ``src.<other-layer>`` import is to a layer this file is allowed to import.

Allowed direction (a layer may import any layer to its left):

    (contracts | configs | commons) -> (repositories | clients) -> agents -> services -> runtime -> apps

``contracts``、``configs`` 与 ``commons`` 同级隔离，``repositories`` 与 ``clients`` 同级隔离，
``apps.https`` 与 ``apps.clis`` 也同级隔离。
Equivalently: higher-indexed layers in ``LAYER_ORDER`` may depend on lower-indexed
layers, never the reverse. Same-layer imports are always allowed.

Catches edge cases that ``import-linter`` misses:
- conditional imports inside ``if TYPE_CHECKING:`` and function bodies
- imports inside class bodies and nested scopes

Also enforces project code organization:
- non-exempt modules must contain a top-level class
- non-exempt modules must not define top-level functions
- class bodies must be ordered as private variables, public variables, private methods, public methods

Exempt paths are handled outside this ``src`` scan when applicable:
- main.py
- src/apps/https/**
- tests/**
"""

from __future__ import annotations

import ast
import configparser
import pathlib

# 所有已知层名称（用于识别模块所属层）
LAYERS: list[str] = [
    "contracts",
    "configs",
    "commons",
    "repositories",
    "clients",
    "agents",
    "services",
    "runtime",
    "apps",
]

# 层级顺序：同一 index 的包为同级，可互相不依赖；高 index 层可依赖低 index 层，反之禁止。
# contracts、configs 与 commons 同处第 0 级，repositories 与 clients 同处第 1 级，各组互不可见。
LAYER_ORDER: dict[str, int] = {
    "contracts": 0,
    "configs": 0,
    "commons": 0,
    "repositories": 1,
    "clients": 1,
    "agents": 2,
    "services": 3,
    "runtime": 4,
    "apps": 5,
}

# apps 层内同级隔离的子包（https 与 clis 互不可见）
APPS_ISOLATED_SUBPACKAGES: set[str] = {"https", "clis"}

SRC_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent.parent / "src"
REPO_ROOT: pathlib.Path = SRC_ROOT.parent
IMPORTLINTER_PATH: pathlib.Path = REPO_ROOT / ".importlinter"

CLASS_MEMBER_ORDER: dict[str, int] = {
    "private_variable": 0,
    "public_variable": 1,
    "private_method": 2,
    "public_method": 3,
}


def _layer_of(path: pathlib.Path) -> str | None:
    """返回文件所属层名称，不在已知层中则返回 ``None``。"""
    try:
        parts = path.relative_to(SRC_ROOT).parts
    except ValueError:
        return None
    if not parts:
        return None
    head = parts[0]
    return head if head in LAYER_ORDER else None


def _imported_layer(module: str | None) -> str | None:
    """返回 ``src.<layer>...`` 导入语句的层名称，不匹配则返回 ``None``。"""
    if not module or not module.startswith("src."):
        return None
    parts = module.split(".")
    if len(parts) < 2:
        return None
    candidate = parts[1]
    return candidate if candidate in LAYER_ORDER else None


def _package_of(path: pathlib.Path) -> tuple[str, ...]:
    """返回 ``src/`` 下 Python 文件所属的完整包路径元组（例如 ``('src', 'apps', 'https')``）。"""
    rel = path.relative_to(SRC_ROOT.parent)
    parts = rel.with_suffix("").parts
    if not parts:
        return ()
    if parts[-1] == "__init__":
        return tuple(parts[:-1])
    return tuple(parts[:-1])


def _iter_imports(
    tree: ast.AST,
    *,
    current_package: tuple[str, ...] = (),
) -> list[tuple[str, int]]:
    """返回 AST 中全部导入的 ``(module, lineno)``，支持相对导入与 ``from pkg import subpkg`` 写法。"""
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base_parts: list[str]
            if node.level > 0:
                if not current_package:
                    continue
                keep = len(current_package) - (node.level - 1)
                if keep <= 0:
                    continue
                base_parts = list(current_package[:keep])
                if node.module:
                    base_parts.extend(node.module.split("."))
            else:
                base_parts = node.module.split(".") if node.module else []
            base_module = ".".join(base_parts)
            if not base_module:
                continue
            out.append((base_module, node.lineno))
            for alias in node.names:
                if alias.name != "*":
                    out.append((f"{base_module}.{alias.name}", node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.append((alias.name, node.lineno))
    return out


def _find_layer_violations(
    source: str,
    *,
    own: str,
    own_apps_sub: str | None,
    current_package: tuple[str, ...],
    display_path: str,
) -> list[str]:
    """对单份源码执行分层导入与 apps 子包隔离检查，返回违规描述列表。"""
    own_idx = LAYER_ORDER[own]
    try:
        tree = ast.parse(source, filename=display_path)
    except SyntaxError as exc:
        return [f"{display_path}: syntax error — {exc}"]

    violations: list[str] = []
    seen_keys: set[tuple[int, str, str | None]] = set()
    for module, lineno in _iter_imports(tree, current_package=current_package):
        target = _imported_layer(module)
        if target is None:
            continue
        if target == own:
            if own_apps_sub is not None:
                target_apps_sub = _imported_apps_subpackage(module)
                if target_apps_sub is not None and target_apps_sub != own_apps_sub:
                    key = (lineno, target, target_apps_sub)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        violations.append(
                            f"{display_path}:{lineno}  apps.{own_apps_sub} -> apps.{target_apps_sub}  ({module})"
                        )
            continue
        target_idx = LAYER_ORDER[target]
        if target_idx >= own_idx:
            key = (lineno, target, None)
            if key not in seen_keys:
                seen_keys.add(key)
                violations.append(f"{display_path}:{lineno}  {own} -> {target}  ({module})")
    return violations


def _is_docstring(node: ast.stmt) -> bool:
    """Return whether a statement is a docstring expression."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _apps_subpackage_of(path: pathlib.Path) -> str | None:
    """返回 ``src/apps/<subpackage>`` 下的隔离入口子包名称。"""
    try:
        parts = path.relative_to(SRC_ROOT).parts
    except ValueError:
        return None
    if len(parts) >= 2 and parts[0] == "apps" and parts[1] in APPS_ISOLATED_SUBPACKAGES:
        return parts[1]
    return None


def _imported_apps_subpackage(module: str | None) -> str | None:
    """返回 ``src.apps.<subpackage>...`` 导入语句的隔离入口子包名称。"""
    if not module or not module.startswith("src.apps."):
        return None
    parts = module.split(".")
    if len(parts) < 3:
        return None
    candidate = parts[2]
    return candidate if candidate in APPS_ISOLATED_SUBPACKAGES else None


def _is_exempt_src_path(path: pathlib.Path) -> bool:
    """Return whether a source file is exempt from class organization checks."""
    rel = path.relative_to(SRC_ROOT)
    return len(rel.parts) >= 2 and rel.parts[0] == "apps" and rel.parts[1] == "https"


def _module_has_content(tree: ast.Module) -> bool:
    """Return whether a module has content beyond docstrings, imports, and pass."""
    for node in tree.body:
        if _is_docstring(node):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        return True
    return False


def _target_name(node: ast.expr) -> str | None:
    """Return the assigned name for simple class-body assignments."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _assignment_name(node: ast.stmt) -> str | None:
    """Return the first simple assignment target name for class-body variables."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            name = _target_name(target)
            if name:
                return name
        return None
    if isinstance(node, ast.AnnAssign):
        return _target_name(node.target)
    if isinstance(node, ast.AugAssign):
        return _target_name(node.target)
    return None


def _is_private_name(name: str) -> bool:
    """Return whether a member name is private or protected."""
    return name.startswith("_")


def _class_member_kind(node: ast.stmt) -> str | None:
    """Return the ordered member category for a class-body statement."""
    name = _assignment_name(node)
    if name:
        return "private_variable" if _is_private_name(name) else "public_variable"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return "private_method" if _is_private_name(node.name) else "public_method"
    return None


def test_layered_imports() -> None:
    """Fail if any module imports from a layer it is not allowed to depend on."""
    assert SRC_ROOT.is_dir(), f"Expected src root at {SRC_ROOT}"

    violations: list[str] = []
    for py in SRC_ROOT.rglob("*.py"):
        own = _layer_of(py)
        if own is None:
            continue
        rel = str(py.relative_to(SRC_ROOT.parent))
        violations.extend(
            _find_layer_violations(
                py.read_text(encoding="utf-8"),
                own=own,
                own_apps_sub=_apps_subpackage_of(py),
                current_package=_package_of(py),
                display_path=rel,
            )
        )

    assert not violations, "Layered architecture violations:\n  " + "\n  ".join(violations)


def test_import_resolution_catches_top_level_deferred_and_relative_imports() -> None:
    """使用内存 AST 验证顶层导入、延迟导入、相对导入违规拦截与合法同层导入放行。"""
    # 1. 顶层 from src import apps（runtime -> apps 违规）
    v1 = _find_layer_violations(
        "from src import apps\n",
        own="runtime",
        own_apps_sub=None,
        current_package=("src", "runtime"),
        display_path="src/runtime/sample.py",
    )
    assert len(v1) == 1
    assert "runtime -> apps" in v1[0]

    # 2. 函数内延迟导入 from src.apps import clis（apps.https -> apps.clis 违规）
    v2 = _find_layer_violations(
        "def handler():\n    from src.apps import clis\n    return clis\n",
        own="apps",
        own_apps_sub="https",
        current_package=("src", "apps", "https"),
        display_path="src/apps/https/sample.py",
    )
    assert len(v2) == 1
    assert "apps.https -> apps.clis" in v2[0]

    # 3. 相对导入 from .. import clis（apps.https -> apps.clis 违规）
    v3 = _find_layer_violations(
        "from .. import clis\n",
        own="apps",
        own_apps_sub="https",
        current_package=("src", "apps", "https"),
        display_path="src/apps/https/sample.py",
    )
    assert len(v3) == 1
    assert "apps.https -> apps.clis" in v3[0]

    # 4. 跨层相对导入 from ..runtime import dependencies（services -> runtime 违规）
    v4 = _find_layer_violations(
        "from ..runtime import dependencies\n",
        own="services",
        own_apps_sub=None,
        current_package=("src", "services"),
        display_path="src/services/sample.py",
    )
    assert len(v4) == 1
    assert "services -> runtime" in v4[0]

    # 5. 合法同层相对导入与向下导入应全部放行
    v5 = _find_layer_violations(
        "from . import joint_trainer\nfrom .. import gold_unified\nfrom src.contracts.enums import trading\n",
        own="services",
        own_apps_sub=None,
        current_package=("src", "services", "gold_unified"),
        display_path="src/services/gold_unified/sample.py",
    )
    assert v5 == []


def test_class_managed_modules() -> None:
    """Fail if non-exempt source modules are not managed by classes."""
    assert SRC_ROOT.is_dir(), f"Expected src root at {SRC_ROOT}"

    violations: list[str] = []
    for py in SRC_ROOT.rglob("*.py"):
        if _is_exempt_src_path(py):
            continue
        rel = py.relative_to(SRC_ROOT.parent)
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        except SyntaxError as exc:
            violations.append(f"{rel}: syntax error - {exc}")
            continue
        if not _module_has_content(tree):
            continue

        top_level_classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        if not top_level_classes:
            violations.append(f"{rel}: non-exempt module must contain at least one top-level class")

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                violations.append(f"{rel}:{node.lineno}: top-level function `{node.name}` is not allowed")

        for class_node in top_level_classes:
            highest_seen = -1
            for member in class_node.body:
                if _is_docstring(member):
                    continue
                kind = _class_member_kind(member)
                if kind is None:
                    continue
                order = CLASS_MEMBER_ORDER[kind]
                if order < highest_seen:
                    violations.append(
                        f"{rel}:{member.lineno}: `{class_node.name}` member order must be "
                        "private variables, public variables, private methods, public methods"
                    )
                    break
                highest_seen = max(highest_seen, order)

    assert not violations, "Class organization violations:\n  " + "\n  ".join(violations)


def test_services_subpackages_acyclic() -> None:
    """校验 src/services/ 各业务子域之间不存在循环依赖，且研究域不反向污染核心交易域。"""
    services_root = SRC_ROOT / "services"
    assert services_root.is_dir(), f"Expected services root at {services_root}"

    graph: dict[str, set[str]] = {}
    for py in services_root.rglob("*.py"):
        rel = py.relative_to(services_root)
        if len(rel.parts) < 2:
            continue
        domain = rel.parts[0]
        graph.setdefault(domain, set())
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for module, _lineno in _iter_imports(tree, current_package=_package_of(py)):
            if not module.startswith("src.services."):
                continue
            parts = module.split(".")
            if len(parts) < 3:
                continue
            target_domain = parts[2]
            if target_domain != domain and (services_root / target_domain).is_dir():
                graph[domain].add(target_domain)

    # DFS 检测任意长度有向环
    color: dict[str, int] = {}
    path_stack: list[str] = []
    cycles: list[str] = []

    def _dfs(node: str) -> None:
        color[node] = 1
        path_stack.append(node)
        for nxt in sorted(graph.get(node, set())):
            state = color.get(nxt, 0)
            if state == 1:
                cycle_start = path_stack.index(nxt)
                cycles.append(" -> ".join([*path_stack[cycle_start:], nxt]))
            elif state == 0:
                _dfs(nxt)
        path_stack.pop()
        color[node] = 2

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            _dfs(node)

    assert not cycles, "Service subpackage cyclic dependencies detected:\n  " + "\n  ".join(cycles)


def _load_services_layer_order() -> dict[str, int]:
    """以 `.importlinter` 的 `services_layers` 契约为单一事实来源，解析服务子域层级顺序。"""
    parser = configparser.ConfigParser()
    parser.read(IMPORTLINTER_PATH, encoding="utf-8")
    section = "importlinter:contract:services_layers"
    assert parser.has_section(section), f"缺少 {section} 契约配置，请检查 {IMPORTLINTER_PATH}"
    raw_layers = [line.strip() for line in parser.get(section, "layers").splitlines() if line.strip()]
    # `.importlinter` 自顶向下排列（高层在上、低层在下），反转后索引越大层级越高
    order: dict[str, int] = {}
    for idx, line in enumerate(reversed(raw_layers)):
        for entry in line.split("|"):
            pkg = entry.strip()
            assert pkg.startswith("src.services."), f"services_layers 条目必须以 src.services. 开头：{pkg}"
            domain = pkg.removeprefix("src.services.")
            order[domain] = idx
    return order


def _find_service_layer_violations(
    source: str,
    *,
    own_domain: str,
    current_package: tuple[str, ...],
    display_path: str,
    layer_order: dict[str, int],
) -> list[str]:
    """对单个服务模块执行 `services_layers` 有向分层与同级隔离检查（含延迟与相对导入）。"""
    own_idx = layer_order[own_domain]
    try:
        tree = ast.parse(source, filename=display_path)
    except SyntaxError as exc:
        return [f"{display_path}: syntax error — {exc}"]

    violations: list[str] = []
    seen: set[tuple[int, str]] = set()
    for module, lineno in _iter_imports(tree, current_package=current_package):
        if not module.startswith("src.services."):
            continue
        parts = module.split(".")
        if len(parts) < 3:
            continue
        target_domain = parts[2]
        if target_domain == own_domain or target_domain not in layer_order:
            continue
        target_idx = layer_order[target_domain]
        if target_idx >= own_idx:
            key = (lineno, target_domain)
            if key not in seen:
                seen.add(key)
                relation = "同级隔离" if target_idx == own_idx else "禁止向上反向依赖"
                violations.append(
                    f"{display_path}:{lineno}  services.{own_domain} -> services.{target_domain} "
                    f"({relation}，导入 `{module}`；请将共享逻辑下沉至更低子域或通过 `src/contracts` 注入接口)"
                )
    return violations


def test_services_layered_imports() -> None:
    """校验 src/services/ 各子域严格遵守 `.importlinter` 中 `services_layers` 的方向与同级隔离。"""
    services_root = SRC_ROOT / "services"
    layer_order = _load_services_layer_order()

    # 校验所有实际子包均已在 `.importlinter` 注册，防止新增子域静默绕过分层契约
    actual_domains = {
        child.name
        for child in services_root.iterdir()
        if child.is_dir() and not child.name.startswith("__") and (child / "__init__.py").is_file()
    }
    unregistered = sorted(actual_domains - set(layer_order))
    assert not unregistered, (
        "发现未注册到 `.importlinter` [importlinter:contract:services_layers] 的服务子域："
        f"{unregistered}。请在 `.importlinter` 中声明其层级位置。"
    )

    violations: list[str] = []
    for py in sorted(services_root.rglob("*.py")):
        rel = py.relative_to(services_root)
        if len(rel.parts) < 2:
            continue
        domain = rel.parts[0]
        if domain not in layer_order:
            continue
        violations.extend(
            _find_service_layer_violations(
                py.read_text(encoding="utf-8"),
                own_domain=domain,
                current_package=_package_of(py),
                display_path=str(py.relative_to(REPO_ROOT)),
                layer_order=layer_order,
            )
        )

    assert not violations, "Services subpackage layer violations:\n  " + "\n  ".join(violations)


def test_services_layer_violations_catch_deferred_and_sibling_imports() -> None:
    """用历史反向依赖与同级串台场景验证 `services_layers` AST 门禁可精确拦截延迟与相对导入。"""
    layer_order = _load_services_layer_order()

    # 1. 历史场景：执行域通过函数内延迟导入反向引用研究域（import-linter 漏检且不成环）
    v1 = _find_service_layer_violations(
        "def run_eval():\n"
        "    from src.services.research import full_pipeline_evaluator\n"
        "    return full_pipeline_evaluator\n",
        own_domain="execution",
        current_package=("src", "services", "execution"),
        display_path="src/services/execution/sample.py",
        layer_order=layer_order,
    )
    assert len(v1) == 1
    assert "services.execution -> services.research" in v1[0]
    assert "禁止向上反向依赖" in v1[0]

    # 2. 同级研究域通过相对导入串台（kronos -> qlib）
    v2 = _find_service_layer_violations(
        "from ..qlib import exporter\n",
        own_domain="kronos",
        current_package=("src", "services", "kronos"),
        display_path="src/services/kronos/sample.py",
        layer_order=layer_order,
    )
    assert len(v2) == 1
    assert "services.kronos -> services.qlib" in v2[0]
    assert "同级隔离" in v2[0]

    # 3. 合法向下依赖（research -> execution、execution -> decision）应放行
    v3 = _find_service_layer_violations(
        "from src.services.execution import shadow_ledger\nfrom ..decision import decision_engine\n",
        own_domain="research",
        current_package=("src", "services", "research"),
        display_path="src/services/research/sample.py",
        layer_order=layer_order,
    )
    assert v3 == []
