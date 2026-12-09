"""六维度并行 Code Review 与逐一修复动态工作流脚本（配合 `run_workflow` 使用）。

先覆盖架构实现、后端基础与接口质量、后端服务质量与性能、前端质量与性能、代码风格、
代码规范与同层结构一致性六个只读审查维度，对照 `CLAUDE.md`、`agents/review/AGENT.md`、
`agents/architecture/AGENT.md` 与 `agents/coding/AGENT.md` 审查当前工作区改动；
再按严重级别从高到低逐一修复审查发现的问题，最后输出结构化修复概要。

Args 支持用 review 和 worker 分别配置 agent、model 和 reasoning_effort。
支持的 Coding Agent 与推理强度：
- codex：model 可选 gpt-6.2-sol、gpt-6.2-astra、gpt-6.1-terra、gpt-6.1-sol、gpt-6-astra、
  gpt-6-sol、gpt-6-luna、gpt-5.6-sol、gpt-5.6-terra、gpt-5.6-luna、gpt-reserve、codex-auto-review；
  reasoning_effort 可选 none、minimal、low、medium、high、xhigh、max、ultra。
- antigravity（别名 agy）：model 可选 gemini-4-neon、gemini-4-carbon、gemini-4-hydrogen、
  claude-opus-5-5、claude-sonnet-5-5；
  reasoning_effort 可选 low、medium、high、xhigh、max。
- antigravity-desktop（别名 agy-desktop、desktop、self）：使用当前 Antigravity 桌面端内置的
  `run_workflow` `agent()` 原语执行；model 可选 inherit、flash_lite、flash、pro；
  reasoning_effort 固定为 inherit。
- omp：model 可用 provider/model（如 gemini/gemini-4-neon、openai-codex/gpt-6.2-sol、
  openai-codex/gpt-6.1-terra、antigravity-cli/gemini-4-hydrogen、antigravity-cli/claude-opus-5-5、
  taocheche/tencent-tokenhub-deepseek-v4-flash-0731）或模糊模型名；
  reasoning_effort 可选 off、minimal、low、medium、high、xhigh、max、auto。
"""

import asyncio
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

WORKSPACE_ROOT = Path(WORKSPACES[0]).resolve() if WORKSPACES else Path.cwd().resolve()
TASK_DIR_NAME = ".workflow-tasks"
TASK_ID_PATTERN = r"[a-zA-Z0-9_-]{1,100}"
EFFORTS = {
    "codex": {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"},
    "antigravity": {"low", "medium", "high", "xhigh", "max"},
    "antigravity-desktop": {"inherit"},
    "omp": {"off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"},
}
AGENT_ALIASES = {
    "agy": "antigravity",
    "agy-desktop": "antigravity-desktop",
    "desktop": "antigravity-desktop",
    "self": "antigravity-desktop",
}
AVAILABLE_MODELS = {
    "codex": (
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-reserve",
        "codex-auto-review",
    ),
    "antigravity": (
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    ),
    "antigravity-desktop": (
        "inherit",
        "flash_lite",
        "flash",
        "pro",
    ),
    "omp": (
        "gemini/gemini-4-neon",
        "openai-codex/gpt-6.2-sol",
        "openai-codex/gpt-6.2-astra",
        "openai-codex/gpt-6.1-sol",
        "openai-codex/gpt-6.1-terra",
        "openai-codex/gpt-6-sol",
        "openai-codex/gpt-6-astra",
        "openai-codex/gpt-6-luna",
        "openai-codex/gpt-5.6-sol",
        "openai-codex/gpt-5.6-terra",
        "openai-codex/gpt-5.6-luna",
        "openai-codex/gpt-daybreak-blue-latest",
        "antigravity-cli/gemini-4-neon",
        "antigravity-cli/gemini-4-hydrogen",
        "antigravity-cli/gemini-4-carbon",
        "antigravity-cli/gemini-4-argon",
        "antigravity-cli/gemini-3.8-flash",
        "antigravity-cli/claude-opus-5-5",
        "antigravity-cli/claude-sonnet-5-5",
        "taocheche/tencent-tokenhub-deepseek-v4-flash-0731",
    ),
}
DEFAULT_MODELS = {
    "codex": {"review": "gpt-6.2-sol", "worker": "gpt-6.2-sol"},
    "antigravity": {"review": "gemini-4-neon", "worker": "gemini-4-hydrogen"},
    "antigravity-desktop": {"review": "inherit", "worker": "inherit"},
    "omp": {"review": "gemini/gemini-4-neon", "worker": "openai-codex/gpt-6.1-terra"},
}
DEFAULT_AGENTS = {"review": "antigravity-desktop", "worker": "antigravity-desktop"}
DEFAULT_EFFORTS = {
    "codex": {"review": "medium", "worker": "low"},
    "antigravity": {"review": "medium", "worker": "low"},
    "antigravity-desktop": {"review": "inherit", "worker": "inherit"},
    "omp": {"review": "medium", "worker": "low"},
}
DESKTOP_RETRY_ATTEMPTS = 4
DESKTOP_RETRY_BASE_DELAY_SECONDS = 5.0
DESKTOP_DEFAULT_CONCURRENCY = 2
ROLE_LABELS = {"review": "审查者", "worker": "执行者"}

FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "dimension": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
                    "category": {
                        "type": "string",
                        "enum": ["architecture", "quality", "performance", "style", "convention"],
                    },
                    "file": {"type": "string"},
                    "line": {"type": "string"},
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "fix": {"type": "string"},
                },
                "required": ["severity", "category", "file", "line", "title", "detail", "fix"],
            },
        },
        "residual_risks": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["dimension", "findings", "residual_risks", "summary"],
}

COMMON_RULES = """
重要约束：
1. 本次任务仅执行只读 Code Review，严禁修改任何文件！
2. 仅审查当前工作区改动，以所附改动清单和差异工件为依据，覆盖新增未跟踪源码文件。
   若对应审查范围无改动，直接返回空 `findings` 并在 `summary` 说明。
3. 务必先检查实际代码和行号，只报告经源码证实的真实问题，不要猜测或编造。
4. 每条 finding 必须给出精确的 `file`、`line`（如 `L45-L62`）、`severity`（`blocker` / `major` / `minor`）、
   `category`（`architecture` / `quality` / `performance` / `style` / `convention`）、
   `title`、`detail` 和可执行的 `fix`。
5. 优先使用当前引擎的文件读取及搜索工具批量核实源码。
"""

REVIEWS = [
    {
        "role": "架构与分层审查",
        "dimension": "架构实现",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}` 的当前工作区改动执行【架构实现】维度 Code Review。
{COMMON_RULES}

请对照 `CLAUDE.md` 与 `agents/architecture/AGENT.md` 重点审查本次改动的全部 Python 文件与配置契约：
1. 分层依赖方向：`(contracts | configs | commons) -> (repositories | clients) -> agents -> services -> runtime -> apps`，
   且 `contracts`/`configs`/`commons` 互不依赖、`repositories` 与 `clients` 互不依赖、`apps.https` 与 `apps.clis` 互不依赖、`runtime` 不导入 `apps`、只有 `main.py` 可跨层装配。
2. 模块职责边界：纯数据在 `contracts`，配置在 `configs`，公共基础组件在 `commons`，ORM/DB 在 `repositories`，外部 HTTP 在 `clients`，
   模型/LLM 编排在 `agents`，业务流程在 `services`，DI/生命周期在 `runtime`，HTTP 入口在 `apps/https`，CLI 入口在 `apps/clis`。
   检查是否存在业务逻辑泄漏到 `apps/https`、或持久化/HTTP 耦合越界、或在路由内直接构造独立账本/客户端。
3. Python 类组织规范（非豁免模块，豁免路径仅 `main.py`、`src/apps/https/**`、`tests/**`）：
   - 是否以类管理代码，无顶层业务函数；
   - 类成员顺序是否严格遵守：
     1) 私有类变量 `_name`/`__name` -> 2) 公开类变量
     -> 3) 私有方法 `def _name`/`def __name` -> 4) 公开方法 `def name`。
4. 配置与契约：`.env.example` 是否按统一 `# ===...===` 功能块清晰分节并与 `src/configs/` 字段及默认值对齐。

完成后返回符合输出 Schema 的结构化结果。""",
    },
    {
        "role": "后端基础与接口质量审查",
        "dimension": "代码质量（基础层与接口层）",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}` 的当前工作区改动执行【代码质量】维度 Code Review
（范围：contracts, configs, commons, repositories, clients, agents, runtime, apps, main.py, tests）。
{COMMON_RULES}

请对照 `agents/review/AGENT.md` 与 `CLAUDE.md` 重点审查该范围内所有修改与新增文件：
1. 正确性与边界条件：空值/None、时区/PIT 时间过滤、数值精度与非有限浮点（`inf`/`nan`）、
   状态机转换、并发竞态、路由参数校验与 HTTP 状态码。
2. 异常处理：是否吞掉异常、错误类型是否合理、事务/连接/锁是否正确释放。
3. 安全与凭据脱敏：Cookie、Token、API Key、京东登录态/二维码/授权凭证、
   用户敏感信息是否会泄露到日志、异常消息、API 响应或前端状态中；SQL 拼接是否安全（防注入）。
4. 中文注释与文档字符串规范：新增/修改的 Python 代码注释和 docstring 是否使用中文，
   是否误含计划文档条款编号（如 `§1.0`、`G-1`、`G-2` 等）。
5. 改动收敛度与测试覆盖：是否存在无关改动或遗漏的关键边界测试。

完成后返回符合输出 Schema 的结构化结果。""",
    },
    {
        "role": "后端服务质量与性能审查",
        "dimension": "代码质量与性能（services 与数据库层）",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}` 的当前工作区改动执行【代码质量 + 性能】维度 Code Review
（范围：全部修改与新增的 `src/services/**` 与 `src/repositories/**`）。
{COMMON_RULES}

请重点审查该范围内所有修改与新增文件：
1. **代码质量**：业务正确性、PIT 防前视偏差、资金/克重/成本核算边界、时区一致性（UTC 与北京时间）、
   异常处理、中文注释规范（不得含 `§x.x` 或 `G-x` 编号）。
2. **异步与事件循环阻塞**：`async def` 路径中是否存在同步 SQLite 读写、同步文件 I/O、同步网络调用、
   或重 CPU 计算直接阻塞事件循环（未用 `asyncio.to_thread` 或合适异步封装）。
3. **SQLite 性能与锁竞争**：是否统一使用 `BEGIN IMMEDIATE`（避免 WAL 下 `DEFERRED` 升级写锁绕过 `busy_timeout`）、
   N+1 查询、循环内逐条 commit、缺少必要索引、长事务占用写锁、全表扫描或无上限查询。
4. **重复请求 / 轮询冗余 / 内存边界**：是否存在重复拉取外部接口、后台任务重叠执行、
   取消保护不完整、无上限增长的列表/字典/缓存或泄漏句柄。

完成后返回符合输出 Schema 的结构化结果。""",
    },
    {
        "role": "前端代码质量与性能审查",
        "dimension": "前端质量与性能（web/）",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}/web` 的当前工作区改动执行【代码质量 + 性能】维度 Code Review。
{COMMON_RULES}

请重点审查 `web/` 下所有修改与新增文件（如无 `web/` 改动则直接返回空 findings）：
1. **正确性与边界条件**：API 契约与后端 schema 是否一致、表单校验（如 `min`/`step`/日期解析）、
   空态/加载态/错误态处理、竞态条件（快速切换 tab/筛选/轮询返回乱序覆盖）、定时器与 `AbortController` 清理。
2. **安全与隐私**：是否存在 `dangerouslySetInnerHTML`、凭据/Cookie 不当暴露或持久化、
   未校验协议的外部链接跳转（`window.open` / `<a href>`）。
3. **轮询冗余与网络请求**：是否存在重复轮询、页面不可见时继续高频轮询、静态接口重复拉取或请求风暴。
4. **React 重渲染与内存边界**：`useEffect` 依赖循环或不稳定引用、
   单轮轮询多次分散 `setState` 导致整树重渲染、大列表无分页/虚拟化渲染、未清理的定时器或事件监听器。
5. **测试覆盖**：`web/src/__tests__/` 是否覆盖关键新增交互与边界。

完成后返回符合输出 Schema 的结构化结果。""",
    },
    {
        "role": "代码风格审查",
        "dimension": "代码风格（Python / 前端 / 配置）",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}` 的当前工作区改动执行【代码风格】维度 Code Review
（范围：本次改动的全部 Python 文件、`web/` 前端文件及配置文件）。
{COMMON_RULES}

请对照 `CLAUDE.md` 与 `agents/coding/AGENT.md` 重点审查本次改动的全部修改与新增文件：
1. **Python 命名规范**：
   - 模块与包使用 `lower_with_under`（内部 `_lower_with_under`）；
   - 类与异常使用 `CapWords`（内部 `_CapWords`）；
   - 函数、方法、参数、局部变量与非常量变量使用 `lower_with_under`
     （保护 `_lower_with_under`，私有 `__lower_with_under`）；
   - 全局与类常量使用 `CAPS_WITH_UNDER`（内部 `_CAPS_WITH_UNDER`）。
2. **Python 类组织与成员顺序**（非豁免模块，豁免路径仅 `main.py`、`src/apps/https/**`、`tests/**`）：
   - 是否以类管理业务代码，无顶层业务函数；
   - 类体成员顺序是否严格遵守：
     1) 私有类变量 `_name`/`__name` -> 2) 公开类变量
     -> 3) 私有方法 `def _name`/`def __name` -> 4) 公开方法 `def name`。
3. **中文注释与文档字符串规范**：
   - 新增/修改的 Python 代码注释与 docstring 是否全部使用中文；
   - 是否误含计划文档条款编号（如 `§1.0`、`§9.2`、`G-1`、`G-2` 等）；
   - 是否存在被注释掉的死代码、过时或无信息量注释。
4. **格式、类型与配置风格**：
   - Python 代码是否符合 Python 3.12+ 现代类型注解风格（如 `X | None`、`list[T]`）、import 排序与格式整洁
     （可只读检查 `uv run ruff check` / `uv run ruff format --check` 对改动文件的输出，严禁自动修改文件）；
   - `.env.example` 等配置文件是否按统一 `# ===...===` 功能块清晰分节；
   - `web/` 前端代码（如有改动）是否命名一致、避免滥用 `any`、无残留调试 `console.log` 或无关格式化噪声。
5. **改动收敛度与风格一致性**：新增代码是否与周边既有代码风格保持一致，是否存在无关重排、未使用导入/变量或多余嵌套。

完成后返回符合输出 Schema 的结构化结果。""",
    },
    {
        "role": "代码规范与一致性审查",
        "dimension": "代码规范与同层结构一致性",
        "prompt": f"""你正在对 `{WORKSPACE_ROOT}` 的当前工作区改动执行【代码规范与同层结构一致性】维度 Code Review
（范围：本次改动的全部 Python 模块、脚本与 `web/` 前端文件，并与同层既有实现横向对照）。
{COMMON_RULES}

请对照 `CLAUDE.md`、`agents/coding/AGENT.md` 以及各层既有基准代码，重点审查以下四个一致性维度：
1. **同层脚本与模块命名风格一致性**：
   - 将本次新增/修改的文件与同层目录（`src/contracts/`、`src/configs/`、`src/commons/`、`src/repositories/`、`src/clients/`、
     `src/agents/`、`src/services/`、`src/runtime/`、`src/apps/https/`、`src/apps/clis/`、`scripts/`、`web/src/` 等）既有文件横向对比；
   - 检查文件/模块命名的词序、单复数、前缀/后缀、领域缩写是否与同层规范保持一致，避免同层命名风格割裂。
2. **同层类命名风格一致性**：
   - 检查同层及同类职责的类命名是否遵循统一前缀/后缀与语义约定
     （如 `*Repository`、`*Client`/`*Gateway`、`*Agent`、`*Service`、`*Settings`、`*Error` 等）；
   - 检查内部辅助类、数据契约/请求响应模型的命名是否与同层既有类型一致。
3. **类中方法结构一致性**：
   - 横向对比同层同类职责的类的内部结构：初始化与依赖注入顺序（`__init__`）、核心入口方法命名与参数/返回值签名、
     同步/异步风格、私有辅助方法拆分粒度与命名习惯，
     以及类体 4 段成员顺序（私有类变量 -> 公开类变量 -> 私有方法 -> 公开方法）；
   - 确保同层同类组件具备一致或高度相似的对外契约与内部组织结构。
4. **相似功能的代码结构一致性**：
   - 识别本次改动中与现有模块功能相似的实现（如不同预测/研究 Agent、不同外部行情采集 Client/Service、
     不同仓储 CRUD 与事务封装、不同 FastAPI Router、前端同类面板/Hook/API 请求封装等）；
   - 对比它们的控制流、入参校验、错误处理与降级、日志/审计记录、配置读取、持久化/事务模式（如 SQLite `BEGIN IMMEDIATE`）
     及返回结构是否保持一致或相似，指出不必要的实现分叉。
5. **基准对照与可执行性**：
   - 每条 finding 使用 `category="convention"`，必须在 `detail` 中明确给出同层参照文件/类名作为对照依据，
     不凭主观偏好报问题；
   - 在 `fix` 中给出清晰的对齐方案；若涉及文件/类/方法重命名或签名对齐，须说明需同步更新的引用与测试范围。

完成后返回符合输出 Schema 的结构化结果。""",
    },
]

FIX_SCHEMA = {
    "type": "object",
    "properties": {
        "issue_id": {"type": "string"},
        "dimension": {"type": "string"},
        "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
        "category": {
            "type": "string",
            "enum": ["architecture", "quality", "performance", "style", "convention"],
        },
        "file": {"type": "string"},
        "line": {"type": "string"},
        "title": {"type": "string"},
        "status": {
            "type": "string",
            "enum": ["fixed", "already_fixed", "skipped", "failed"],
        },
        "changes": {"type": "string"},
        "verification": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": [
        "issue_id",
        "dimension",
        "severity",
        "category",
        "file",
        "line",
        "title",
        "status",
        "changes",
        "verification",
        "reason",
    ],
}

SEVERITY_RANK = {"blocker": 0, "major": 1, "minor": 2}


class RoleConfig:
    """读取标准角色配置。"""

    @staticmethod
    def read(options, role):
        config = options.get(role, {})
        if not isinstance(config, dict):
            raise ValueError(f"{role} 必须是 JSON 对象")
        allowed = {"agent", "model", "reasoning_effort"}
        if role == "worker":
            allowed.add("allowed_commands")
        unknown = config.keys() - allowed
        if unknown:
            raise ValueError(f"{role} 有未识别的配置项 {sorted(unknown)}")
        engine = config.get("agent", DEFAULT_AGENTS[role])
        if isinstance(engine, str):
            engine = AGENT_ALIASES.get(engine, engine)
        if not isinstance(engine, str) or engine not in EFFORTS:
            raise ValueError(f"{role}.agent 可选 {', '.join(sorted(EFFORTS))}")
        default_model = DEFAULT_MODELS[engine][role]
        model = config.get("model", default_model)
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{role}.model 必须是非空字符串")
        model = model.strip()
        variant_effort = None
        if engine == "antigravity":
            if "orchestrator" in model.lower():
                raise ValueError(f"{role}.model 请使用可独立配置推理强度的单模型")
            variant = re.search(r"-(low|medium|high|xhigh|max)$", model)
            if variant:
                variant_effort = variant[1]
        elif engine == "antigravity-desktop":
            if model not in AVAILABLE_MODELS["antigravity-desktop"]:
                raise ValueError(f"{role}.model 可选 {', '.join(AVAILABLE_MODELS['antigravity-desktop'])}")
        elif engine == "omp":
            variant = re.search(r":(off|minimal|low|medium|high|xhigh|max|auto)$", model)
            if variant:
                variant_effort = variant[1]
                model = model[: variant.start()]
                if not model:
                    raise ValueError(f"{role}.model 必须包含模型名称")
        default_effort = DEFAULT_EFFORTS[engine][role]
        effort = config.get("reasoning_effort", variant_effort or default_effort)
        if not isinstance(effort, str) or effort not in EFFORTS[engine]:
            raise ValueError(f"{role}.reasoning_effort 可选 {', '.join(sorted(EFFORTS[engine]))}")
        if variant_effort and effort != variant_effort:
            raise ValueError(f"{role}.model 的强度后缀与 reasoning_effort 冲突，请传入不带后缀的模型名")
        result = {"agent": engine, "model": model, "reasoning_effort": effort}
        if "allowed_commands" in config:
            commands = config["allowed_commands"]
            if engine != "antigravity":
                raise ValueError("worker.allowed_commands 适用于 Antigravity 执行者")
            if not isinstance(commands, list) or not all(
                isinstance(command, str)
                and command.strip()
                and not re.search(r"[\x00-\x1f\x7f()*]", command)
                and not command.strip().startswith("regex:")
                for command in commands
            ):
                raise ValueError("worker.allowed_commands 必须是具体命令前缀列表")
            result["allowed_commands"] = [command.strip() for command in commands]
        return result


class WorkflowArtifacts:
    """写入面板读取的工作流工件。"""

    @staticmethod
    def write(path, value):
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(value, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def json(value):
        return json.dumps(value, ensure_ascii=False, indent=2)

    @staticmethod
    def reserve(path, state):
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(WorkflowArtifacts.json(state))

    @staticmethod
    def strict_schema(schema):
        if isinstance(schema, list):
            return [WorkflowArtifacts.strict_schema(item) for item in schema]
        if not isinstance(schema, dict):
            return schema
        strict = {key: WorkflowArtifacts.strict_schema(value) for key, value in schema.items()}
        if strict.get("type") == "object":
            strict["additionalProperties"] = False
        return strict

    @classmethod
    async def structured(cls, session, prompt, schema, result_file):
        schema_file = result_file.with_name(f"{result_file.stem}-schema.json")
        cls.write(schema_file, cls.json(cls.strict_schema(schema)))
        raw_file = result_file.with_name(f".{result_file.stem}-{uuid4().hex}.json")
        try:
            result = await session.run(prompt, schema_file, raw_file)
            cls.write(result_file, cls.json(result))
            return result
        finally:
            raw_file.unlink(missing_ok=True)


class RoleSession:
    """在编排轨迹内维护一个角色的 CLI 会话。"""

    def __init__(
        self,
        config,
        binary,
        workspace,
        skip_git_check=False,
        images=(),
        *,
        writable=False,
        sandbox=None,
        session_id=None,
        role_name=None,
    ):
        self._config = config
        self._binary = binary
        self._workspace = workspace
        self._skip_git_check = skip_git_check
        self._images = tuple(images)
        self._writable = writable
        self._sandbox = sandbox
        self._session_id = session_id
        self._role_name = role_name
        self._native_agent = None
        self._desktop_turns = 0

    @staticmethod
    async def _run_process(command, workspace, prompt=None):
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=workspace,
            stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await process.communicate(prompt.encode() if prompt is not None else None)
        except asyncio.CancelledError:
            if process.returncode is None:
                process.terminate()
                await process.wait()
            raise
        return process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")

    async def _run_codex(self, prompt, schema_file, result_file):
        command = [
            self._binary,
            "-a",
            "never",
            "exec",
            "--cd",
            str(self._workspace),
            "--sandbox",
            self._sandbox or ("workspace-write" if self._writable else "read-only"),
            "--json",
            "--color",
            "never",
            "--model",
            self._config["model"],
            "-c",
            f'model_reasoning_effort="{self._config["reasoning_effort"]}"',
            "--output-schema",
            str(schema_file),
            "--output-last-message",
            str(result_file),
        ]
        if self._skip_git_check:
            command.append("--skip-git-repo-check")
        if self._session_id:
            command.extend(["resume", self._session_id])
        elif self._images:
            for image in self._images:
                command.extend(["--image", str(image)])
        code, stdout, stderr = await self._run_process([*command, "-"], self._workspace, prompt)
        for line in stdout.splitlines():
            if line.startswith("{"):
                event = json.loads(line)
                if event.get("type") == "thread.started":
                    self._session_id = event["thread_id"]
        if code:
            raise RuntimeError(f"Codex 退出码 {code}\n{(stderr or stdout)[-2500:]}")
        if not self._session_id:
            raise RuntimeError("Codex 未返回会话 ID")
        return json.loads(result_file.read_text(encoding="utf-8"))

    async def _run_antigravity(self, prompt, schema_file):
        command = [
            self._binary,
            "--mode",
            "accept-edits" if self._writable else "plan",
            "--sandbox",
            "--disable-slash-commands",
            "--output-format",
            "json",
            "--json-schema",
            str(schema_file),
            "--model",
            self._config["model"],
            "--effort",
            self._config["reasoning_effort"],
        ]
        if not self._writable:
            permissions = {"deny": ["write_file(*)", "command(*)", "mcp(*)", "execute_url(*)"]}
            command.extend(["--settings", json.dumps({"permissions": permissions})])
        elif self._config.get("allowed_commands"):
            permissions = {"allow": [f"command({item})" for item in self._config["allowed_commands"]]}
            command.extend(["--settings", json.dumps({"permissions": permissions})])
        if self._session_id:
            command.extend(["--conversation", self._session_id])
        code, stdout, stderr = await self._run_process([*command, "--print", prompt], self._workspace)
        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Antigravity 未返回 JSON（退出码 {code}）\n{(stderr or stdout)[-2500:]}") from error
        if code or envelope.get("status") != "SUCCESS":
            raise RuntimeError(f"Antigravity 运行失败\n{envelope.get('error') or stderr[-2500:]}")
        self._session_id = envelope["conversation_id"]
        if not self._session_id:
            raise RuntimeError("Antigravity 未返回会话 ID")
        if not isinstance(envelope.get("structured_output"), dict):
            reason = envelope.get("error") or stderr.strip() or envelope.get("finished_reason") or "缺少结构化输出"
            if self._writable and 'required the "command" permission' in reason:
                raise RuntimeError(
                    "Antigravity 执行者遇到需要批准的终端命令。请在 worker.allowed_commands 中指定允许的命令前缀。"
                )
            raise RuntimeError(f"Antigravity 未完成结构化回复\n{reason[-2500:]}")
        return envelope["structured_output"]

    @staticmethod
    def _extract_json_object(text):
        """从模型最终文本中提取结构化 JSON 对象。"""
        stripped = text.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        for match in reversed(list(re.finditer(r"```(?:json)?\s*([\s\S]*?)```", stripped))):
            try:
                parsed = json.loads(match.group(1).strip())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        decoder = json.JSONDecoder()
        for index, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(stripped, index)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        return None

    async def _run_omp(self, prompt, schema_file):
        schema_text = schema_file.read_text(encoding="utf-8")
        structured_prompt = (
            f"{prompt}\n\n"
            "## 输出格式要求（严格遵守）\n"
            "你的最终回复必须且只能是一个合法的 JSON 对象（不要包含任何解释文字或 Markdown 代码块包裹），"
            f"严格符合以下 JSON Schema：\n```json\n{schema_text}\n```"
        )
        session_dir = self._workspace / TASK_DIR_NAME / ".omp-sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        command = [
            self._binary,
            "-p",
            "--mode",
            "json",
            "--cwd",
            str(self._workspace),
            "--session-dir",
            str(session_dir),
            "--model",
            self._config["model"],
            "--thinking",
            self._config["reasoning_effort"],
            "--no-title",
            "--auto-approve",
        ]
        if self._writable:
            command.extend(["--approval-mode", "yolo"])
        else:
            command.extend(["--no-tools", "--tools", "read,grep,glob"])
        if self._session_id:
            command.extend(["--resume", self._session_id])
        message_args = []
        if not self._session_id and self._images:
            message_args.extend(f"@{image}" for image in self._images)
        message_args.append(structured_prompt)
        code, stdout, stderr = await self._run_process([*command, "--", *message_args], self._workspace)
        last_assistant = None
        for line in stdout.splitlines():
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_type = event.get("type")
            if event_type == "session" and event.get("id"):
                self._session_id = event["id"]
            elif event_type == "agent_end":
                for message in reversed(event.get("messages", [])):
                    if isinstance(message, dict) and message.get("role") == "assistant":
                        last_assistant = message
                        break
            elif event_type in {"turn_end", "message_end"}:
                message = event.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    last_assistant = message
        if code:
            raise RuntimeError(f"OMP 退出码 {code}\n{(stderr or stdout)[-2500:]}")
        if not self._session_id:
            raise RuntimeError("OMP 未返回会话 ID")
        if not isinstance(last_assistant, dict):
            raise RuntimeError(f"OMP 未返回助手回复\n{(stderr or stdout)[-2500:]}")
        if last_assistant.get("stopReason") == "error" or last_assistant.get("errorMessage"):
            error_msg = last_assistant.get("errorMessage") or "未知错误"
            raise RuntimeError(f"OMP 运行失败\n{str(error_msg)[-2500:]}")
        text_parts = [
            block.get("text", "")
            for block in last_assistant.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        parsed = self._extract_json_object("\n".join(text_parts))
        if not isinstance(parsed, dict):
            raise RuntimeError(f"OMP 未返回符合 Schema 的 JSON 对象\n{''.join(text_parts)[-2500:]}")
        return parsed

    @staticmethod
    def _is_retryable_desktop_error(error):
        """判断桌面端内置 Agent 报错是否属于可重试的限流或临时传输异常。"""
        message = str(error).lower()
        retry_markers = (
            "resource_exhausted",
            "resourceexhausted",
            "http 429",
            "code 429",
            "too many requests",
            "rate limit",
            "temporarily unavailable",
            "http 503",
            "code 503",
            "overloaded",
        )
        return any(marker in message for marker in retry_markers)

    async def _run_antigravity_desktop(self, prompt, schema_file):
        """使用 Antigravity 桌面端内置的 run_workflow agent 原语执行单轮结构化调用。"""
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        native_agent_factory = globals().get("agent")
        if not callable(native_agent_factory):
            raise RuntimeError("antigravity-desktop 仅支持在 Antigravity 桌面端 run_workflow 环境中运行")

        for attempt in range(1, DESKTOP_RETRY_ATTEMPTS + 1):
            if self._native_agent is None:
                self._native_agent = native_agent_factory(
                    role=self._role_name,
                    type_name="self",
                    workspace="inherit",
                    model=self._config["model"],
                )
            try:
                result = await self._native_agent(prompt, schema)
                self._desktop_turns += 1
                break
            except Exception as error:
                if not self._is_retryable_desktop_error(error) or attempt >= DESKTOP_RETRY_ATTEMPTS:
                    raise
                if self._desktop_turns == 0:
                    self._native_agent = None
                delay = DESKTOP_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                logger = globals().get("log")
                if callable(logger):
                    logger(
                        f"[{self._role_name or 'agent'}] 触发限流/配额波动，"
                        f"{delay:.0f}s 后进行第 {attempt + 1}/{DESKTOP_RETRY_ATTEMPTS} 次尝试"
                    )
                await asyncio.sleep(delay)

        if isinstance(result, str):
            parsed = self._extract_json_object(result)
            if isinstance(parsed, dict):
                return parsed
        return result

    @property
    def session_id(self):
        return self._session_id

    @classmethod
    def open(
        cls,
        config,
        workspace,
        skip_git_check=False,
        images=(),
        *,
        writable=False,
        sandbox=None,
        session_id=None,
        role_name=None,
    ):
        if config["agent"] == "antigravity-desktop":
            if session_id:
                raise ValueError("antigravity-desktop 不支持通过会话 ID 恢复历史会话")
            if not callable(globals().get("agent")):
                raise RuntimeError("antigravity-desktop 仅支持在 Antigravity 桌面端 run_workflow 环境中运行")
            return cls(
                config,
                None,
                workspace,
                skip_git_check,
                images,
                writable=writable,
                sandbox=sandbox,
                session_id=session_id,
                role_name=role_name,
            )
        executables = {"codex": "codex", "antigravity": "agy", "omp": "omp"}
        executable = executables[config["agent"]]
        binary = shutil.which(executable)
        if not binary:
            fallbacks = {
                "codex": Path.home() / ".codex/packages/standalone/current/bin/codex",
                "agy": Path.home() / ".local/bin/agy",
                "omp": Path.home() / ".local/bin/omp",
            }
            fallback = fallbacks.get(executable)
            if fallback and fallback.is_file():
                binary = str(fallback)
        if not binary:
            raise RuntimeError(f"找不到 {executable}，请确认已安装且在 PATH 中")
        return cls(
            config,
            binary,
            workspace,
            skip_git_check,
            images,
            writable=writable,
            sandbox=sandbox,
            session_id=session_id,
            role_name=role_name,
        )

    async def run(self, prompt, schema_file, result_file):
        """执行一次结构化调用，并按角色保留会话 ID。"""
        if self._config["agent"] == "codex":
            result = await self._run_codex(prompt, schema_file, result_file)
        elif self._config["agent"] == "omp":
            result = await self._run_omp(prompt, schema_file)
        elif self._config["agent"] == "antigravity-desktop":
            result = await self._run_antigravity_desktop(prompt, schema_file)
        else:
            result = await self._run_antigravity(prompt, schema_file)
        if not isinstance(result, dict):
            raise RuntimeError("角色未返回结构化工件")
        return result

    @classmethod
    async def git_state(cls, workspace, skip_git_check):
        """读取仓库状态，排除编排工件目录。"""
        code, stdout, stderr = await cls._run_process(["git", "rev-parse", "--is-inside-work-tree"], workspace)
        if code or stdout.strip() != "true":
            if skip_git_check:
                return {"status": "", "diff": ""}
            raise RuntimeError(f"当前工作区无法读取 Git 状态\n{stderr.strip()}")
        result = {}
        worktree = [".", f":(exclude,top){TASK_DIR_NAME}"]
        code, stdout, stderr = await cls._run_process(
            ["git", "status", "--short", "--untracked-files=all", "--", *worktree],
            workspace,
        )
        if code:
            raise RuntimeError(f"Git 检查失败\n{stderr.strip()}")
        result["status"] = stdout.strip()
        has_head, _, _ = await cls._run_process(["git", "rev-parse", "--verify", "HEAD"], workspace)
        diff = ["git", "diff", "--no-ext-diff", "--no-textconv", *([] if has_head else ["HEAD"]), "--", *worktree]
        if has_head:
            diff[2:2] = ["--cached"]
            unstaged = ["git", "diff", "--no-ext-diff", "--no-textconv", "--", *worktree]
        else:
            unstaged = None
        code, stdout, stderr = await cls._run_process(diff, workspace)
        if code:
            raise RuntimeError(f"Git 差异读取失败\n{stderr.strip()}")
        result["diff"] = stdout
        if unstaged:
            code, stdout, stderr = await cls._run_process(unstaged, workspace)
            if code:
                raise RuntimeError(f"Git 差异读取失败\n{stderr.strip()}")
            result["diff"] += stdout
        return result


class CodeReviewWorkflow:
    """并行审查六个维度，再按严重度逐条修复。"""

    def __init__(self, workspace, options):
        if not isinstance(options, dict):
            raise ValueError("Args 必须是 JSON 对象")
        known_options = {"task_id", "review", "worker", "skip_git_check", "max_concurrency"}
        unknown = options.keys() - known_options
        if unknown:
            raise ValueError(f"未识别的工作流参数 {sorted(unknown)}")
        self._workspace = workspace
        self._directory = workspace / TASK_DIR_NAME
        self._task_id = options.get("task_id") or f"review-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        if not isinstance(self._task_id, str) or not re.fullmatch(TASK_ID_PATTERN, self._task_id):
            raise ValueError("task_id 仅允许 1–100 个字母、数字、下划线或连字符")
        self._skip_git_check = options.get("skip_git_check", False)
        self._roles = {role: RoleConfig.read(options, role) for role in ROLE_LABELS}
        default_concurrency = (
            DESKTOP_DEFAULT_CONCURRENCY if self._roles["review"]["agent"] == "antigravity-desktop" else len(REVIEWS)
        )
        max_concurrency = options.get("max_concurrency", default_concurrency)
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency 必须是大于等于 1 的整数")
        self._max_concurrency = min(max_concurrency, len(REVIEWS))
        self._review_semaphore = asyncio.Semaphore(self._max_concurrency)
        self._state = {
            "workflow": "code-review",
            "task_id": self._task_id,
            "status": "REVIEWING",
            "last_phase": "REVIEWING",
            "roles": self._roles,
            "handoff_history": [],
        }

    def _artifact_path(self, suffix):
        return self._directory / f"{self._task_id}-{suffix}"

    def _save_state(self):
        WorkflowArtifacts.write(self._artifact_path("state.json"), WorkflowArtifacts.json(self._state))

    def _record_handoff(self, from_role, to_role, trigger, reason):
        self._state["handoff_history"].append(
            {
                "seq": len(self._state["handoff_history"]) + 1,
                "timestamp": datetime.now().astimezone().isoformat(),
                "from_role": from_role,
                "to_role": to_role,
                "trigger": trigger,
                "reason": reason,
            }
        )
        self._save_state()
        log(reason)

    def _finish(self, status, summary):
        self._state["status"] = status
        self._state["summary"] = summary
        self._save_state()
        log(summary)

    def _start_fixes(self, count):
        self._state["status"] = self._state["last_phase"] = "EXECUTING"
        self._state["completed_fixes"] = 0
        self._state["total_fixes"] = count
        self._record_handoff(
            "reviewer",
            "executor",
            "review_rework",
            f"六维审查完成，交由执行者逐条修复 {count} 项问题",
        )

    async def _review_dimension(self, indexed, snapshot, patch):
        index, item = indexed
        async with self._review_semaphore:
            session = RoleSession.open(
                self._roles["review"],
                self._workspace,
                self._skip_git_check,
                role_name=item["role"],
            )
            result = await WorkflowArtifacts.structured(
                session,
                f"{item['prompt']}\n\n"
                f"使用文件读取和搜索工具核实差异及源码，保持工作区只读。\n"
                f"改动清单（包含未跟踪文件）\n{snapshot['status'] or '（工作区干净）'}\n"
                f"已跟踪文件的 Git 差异工件：{patch}",
                FINDING_SCHEMA,
                self._artifact_path(f"review-r{index}.json"),
            )
            return {**result, "dimension": item["dimension"]}

    @staticmethod
    def _summarize_reviews(results):
        summary, risks = [], []
        for result in results:
            dimension = result["dimension"]
            counts = dict.fromkeys(SEVERITY_RANK, 0)
            for finding in result["findings"]:
                counts[finding["severity"]] += 1
            summary.append({"dimension": dimension, "counts": counts, "summary": result["summary"]})
            risks.extend({"dimension": dimension, "risk": risk} for risk in result["residual_risks"])
            log(f"[{dimension}] {result['summary']}")
        return summary, risks

    @staticmethod
    def _collect_findings(review_results: list[dict]) -> list[dict]:
        """汇总各审查维度的问题，去重并按严重级别与位置排序。"""
        deduped: list[dict] = []
        seen: set[tuple[str, str, str]] = set()

        for result in review_results:
            dimension = result.get("dimension", "")
            for finding in result.get("findings", []):
                key = (
                    finding.get("file", "").strip(),
                    finding.get("line", "").strip(),
                    finding.get("title", "").strip(),
                )
                if key in seen:
                    continue
                seen.add(key)
                deduped.append({**finding, "dimension": dimension})

        deduped.sort(
            key=lambda item: (
                SEVERITY_RANK.get(item.get("severity", "minor"), 99),
                item.get("file", ""),
                item.get("line", ""),
                item.get("title", ""),
            )
        )

        for index, item in enumerate(deduped, start=1):
            item["issue_id"] = f"ISSUE-{index:02d}"
        return deduped

    def _build_fix_prompt(self, item: dict) -> str:
        """构造单条审查问题的修复提示词。"""
        return f"""你正在对 `{self._workspace}` 修复 Code Review 发现的单条问题。

待修复问题信息：
- 编号：{item["issue_id"]}
- 来源维度：{item["dimension"]}
- 严重级别：{item["severity"]}
- 问题类别：{item["category"]}
- 文件：{item["file"]}
- 行号：{item["line"]}
- 标题：{item["title"]}
- 详情：{item["detail"]}
- 建议修复方案：{item["fix"]}

执行要求：
1. 先读取目标文件最新源码，核实该问题当前是否仍然存在（前面的修复步骤可能已经改动行号或顺带解决了重叠问题）：
   - 若确认已被前面步骤解决，不要重复修改，将 `status` 设为 `"already_fixed"` 并在 `reason` 说明依据；
   - 若经源码核实为误报或无法安全自动修复，不要强行改动，将 `status` 设为 `"skipped"` 并在 `reason` 说明原因。
2. 仅做与当前问题直接相关的最小化精准改动，禁止顺手重构无关代码或扩大修改范围。
3. 严格遵守 `CLAUDE.md`、`agents/architecture/AGENT.md` 与 `agents/coding/AGENT.md` 规范：
   - Python 代码注释和 docstring 使用中文，不得包含计划文档条款编号；
   - 非豁免模块遵守类组织与成员顺序规范以及分层依赖方向；
   - 如涉及同层命名或代码结构一致性对齐，务必同步更新所有引用处与测试，确保无破坏性遗漏；
   - Python 命令统一使用 `uv run`。
4. 修复完成后，针对受影响文件运行轻量级定向验证
   （例如 `uv run ruff check <file>`、相关单元测试或前端 `npm run typecheck`）：
   - 验证通过则将 `status` 设为 `"fixed"`，在 `changes` 简述修改内容，在 `verification` 如实记录验证命令与结果；
   - 若验证失败请排查修复；若仍无法解决则将 `status` 设为 `"failed"` 并在 `reason` 说明失败原因。

完成后返回符合输出 Schema 的结构化结果。"""

    async def _fix_findings(self, findings):
        if not findings:
            return []
        self._start_fixes(len(findings))
        phase("按严重度逐条修复")
        worker = RoleSession.open(
            self._roles["worker"],
            self._workspace,
            self._skip_git_check,
            writable=True,
            role_name=ROLE_LABELS["worker"],
        )
        results = []
        for index, item in enumerate(findings, 1):
            result = await WorkflowArtifacts.structured(
                worker,
                self._build_fix_prompt(item),
                FIX_SCHEMA,
                self._artifact_path(f"exec-{index}-summary.json"),
            )
            results.append(result)
            self._state["completed_fixes"] = index
            self._save_state()
            log(f"[{item['issue_id']}][{result['status']}] {item['file']}:{item['line']} {item['title']}")
        return results

    @staticmethod
    def _summarize_fixes(results):
        by_status = dict.fromkeys(("fixed", "already_fixed", "skipped", "failed"), 0)
        by_severity = dict.fromkeys(SEVERITY_RANK, 0)
        for result in results:
            by_status[result["status"]] += 1
            by_severity[result["severity"]] += 1
        return {
            "total_issues": len(results),
            "by_status": by_status,
            "by_severity": by_severity,
            "changed_files": list(dict.fromkeys(item["file"] for item in results if item["status"] == "fixed")),
        }

    async def run(self):
        """执行审查和修复，并记录面板可读取的终态。"""
        WorkflowArtifacts.reserve(self._artifact_path("state.json"), self._state)
        try:
            snapshot = await RoleSession.git_state(self._workspace, self._skip_git_check)
            patch = self._artifact_path("review-diff.patch")
            WorkflowArtifacts.write(patch, snapshot["diff"])
            phase("六维只读并行审查")
            results = await parallel(
                list(enumerate(REVIEWS, 1)),
                lambda indexed: self._review_dimension(indexed, snapshot, patch),
            )
            summary, risks = self._summarize_reviews(results)
            fixes = await self._fix_findings(self._collect_findings(results))
            fix_summary = self._summarize_fixes(fixes)
            outstanding = fix_summary["by_status"]["failed"] + fix_summary["by_status"]["skipped"]
            final_status = "NEEDS_ATTENTION" if outstanding else "APPROVED"
            self._finish(final_status, f"已审查六个维度，修复结果 {len(fixes)} 项，待确认 {outstanding} 项")
        except asyncio.CancelledError:
            self._finish("INTERRUPTED", "审查工作流已中断")
            raise
        except Exception as error:
            self._finish("FAILED", str(error))
            raise
        print(
            WorkflowArtifacts.json(
                {
                    **self._state,
                    "final_status": self._state["status"].lower(),
                    "review_summary": summary,
                    "fix_summary": fix_summary,
                    "fixes": fixes,
                    "residual_risks": risks,
                }
            )
        )


await CodeReviewWorkflow(WORKSPACE_ROOT, globals().get("args", {})).run()
