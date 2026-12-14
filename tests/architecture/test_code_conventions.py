"""代码注释与文档字符串规范架构门禁。

强制校验：
1. `src/` 与 `main.py` 中的所有模块、类、函数文档字符串必须使用中文（至少包含中文字符）；
2. `src/` 与 `main.py` 中的所有注释与文档字符串不得残留计划文档条款编号（如 `§9.2`、`G-1`）。
"""

from __future__ import annotations

import ast
import io
import pathlib
import re
import tokenize

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent.parent
SRC_ROOT: pathlib.Path = REPO_ROOT / "src"
MAIN_PATH: pathlib.Path = REPO_ROOT / "main.py"

HAN_PATTERN: re.Pattern[str] = re.compile(r"[\u4e00-\u9fff]")
CLAUSE_NUMBER_PATTERN: re.Pattern[str] = re.compile(r"§\s*\d+(?:\.\d+)*|(?<![A-Za-z0-9_])G-\d+(?![A-Za-z0-9_])")


def _iter_source_files() -> list[pathlib.Path]:
    """返回需要接受中文与条款编号门禁校验的全部生产源码文件。"""
    files = sorted(SRC_ROOT.rglob("*.py"))
    if MAIN_PATH.is_file():
        files.append(MAIN_PATH)
    return files


def _find_docstring_and_clause_violations(source: str, *, display_path: str) -> list[str]:
    """扫描单份源码的文档字符串语种与注释/文档字符串中的计划条款编号，返回违规列表。"""
    violations: list[str] = []
    tree = ast.parse(source, filename=display_path)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if not doc:
                continue
            lineno = getattr(node, "lineno", 1)
            if not HAN_PATTERN.search(doc):
                first_line = doc.splitlines()[0].strip()[:60]
                violations.append(
                    f"{display_path}:{lineno}: 文档字符串必须使用中文，当前为 `{first_line}`；请改写为简洁中文说明。"
                )
            matched = CLAUSE_NUMBER_PATTERN.search(doc)
            if matched:
                violations.append(
                    f"{display_path}:{lineno}: 文档字符串禁止包含计划文档条款编号 `{matched.group(0)}`；"
                    "请改用业务语义描述而非文档编号。"
                )

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        matched = CLAUSE_NUMBER_PATTERN.search(token.string)
        if matched:
            violations.append(
                f"{display_path}:{token.start[0]}: 代码注释禁止包含计划文档条款编号 `{matched.group(0)}`；"
                "请改用业务语义描述而非文档编号。"
            )

    return violations


def test_source_docstrings_are_chinese_and_free_of_clause_numbers() -> None:
    """校验生产源码文档字符串全部为中文，且注释与文档字符串不含计划条款编号。"""
    violations: list[str] = []
    for py in _iter_source_files():
        violations.extend(
            _find_docstring_and_clause_violations(
                py.read_text(encoding="utf-8"),
                display_path=str(py.relative_to(REPO_ROOT)),
            )
        )
    assert not violations, "代码注释与文档字符串规范违规：\n  " + "\n  ".join(violations)


def test_convention_gate_catches_english_docstrings_and_clause_numbers() -> None:
    """用历史常见违规模式（英文 docstring、§9.2 / G-1 条款编号）证明门禁可精确拦截。"""
    # 1. 英文文档字符串
    v_en = _find_docstring_and_clause_violations(
        'class Foo:\n    """Compute spread cost."""\n    pass\n',
        display_path="src/services/sample.py",
    )
    assert len(v_en) == 1
    assert "必须使用中文" in v_en[0]

    # 2. 含计划文档条款编号（§9.2 与 G-1）的文档字符串与注释
    v_clause = _find_docstring_and_clause_violations(
        'class Bar:\n    """按计划要求（§9.2）执行风控校验。"""\n    # 满足 G-1 准入条件\n    pass\n',
        display_path="src/services/sample.py",
    )
    assert len(v_clause) == 2
    assert "§9.2" in v_clause[0]
    assert "G-1" in v_clause[1]

    # 3. 合法中文文档字符串与注释（允许包含英文专有名词如 PIT、RFQ、SQLite）应放行
    v_ok = _find_docstring_and_clause_violations(
        'class Baz:\n    """按 PIT 口径读取 SQLite 双边报价。"""\n    # 仅处理 NORMAL 状态的 RFQ 报价\n    pass\n',
        display_path="src/services/sample.py",
    )
    assert v_ok == []
