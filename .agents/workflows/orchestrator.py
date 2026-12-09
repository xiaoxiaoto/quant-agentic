"""编排规划、执行与审查。通过 Antigravity 的 /run-workflow 调用此脚本。

Args 示例：{"task": "实现并验证所需改动", "planner": {"agent": "codex"},
"worker": {"agent": "antigravity", "model": "gemini-4-hydrogen", "reasoning_effort": "low"},
"review": {"agent": "omp", "model": "gemini/gemini-4-neon", "reasoning_effort": "high"}}。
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
import hashlib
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
    # "codex": {"planner": "gpt-6.2-sol", "worker": "gpt-6.2-sol", "review": "gpt-6.2-sol"},
    "codex": {"planner": "gpt-6.2-astra", "worker": "gpt-6.2-astra", "review": "gpt-6.2-astra"},
    "antigravity": {"planner": "gemini-4-neon", "worker": "gemini-4-hydrogen", "review": "gemini-4-neon"},
    "antigravity-desktop": {"planner": "inherit", "worker": "inherit", "review": "inherit"},
    "omp": {
        "planner": "gemini/gemini-4-neon",
        "worker": "gemini/gemini-4-neon",
        "review": "gemini/gemini-4-neon",
    },
}
DEFAULT_AGENTS = {"planner": "codex", "worker": "antigravity-desktop", "review": "codex"}
DEFAULT_EFFORTS = {
    "codex": {"planner": "high", "worker": "high", "review": "medium"},
    "antigravity": {"planner": "high", "worker": "high", "review": "medium"},
    "antigravity-desktop": {"planner": "inherit", "worker": "inherit", "review": "inherit"},
    "omp": {"planner": "high", "worker": "high", "review": "medium"},
}
DESKTOP_RETRY_ATTEMPTS = 4
DESKTOP_RETRY_BASE_DELAY_SECONDS = 5.0
ROLE_LABELS = {"planner": "规划者", "worker": "执行者", "review": "审查者"}

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "spec_markdown": {"type": "string"},
        "target_files": {"type": "array", "items": {"type": "string"}},
        "dependencies": {"type": "array", "items": {"type": "string"}},
        "verification_commands": {"type": "array", "items": {"type": "string"}},
        "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
        "replanning_triggers": {"type": "array", "items": {"type": "string"}},
        "escalation_boundaries": {"type": "array", "items": {"type": "string"}},
        "milestones": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "summary",
        "spec_markdown",
        "target_files",
        "dependencies",
        "verification_commands",
        "acceptance_criteria",
        "replanning_triggers",
        "escalation_boundaries",
        "milestones",
    ],
}

REPLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "decision": {"type": "string", "enum": ["patch_plan", "rewrite_plan", "escalate_to_user"]},
        "root_cause": {"type": "string"},
        "executor_instructions": {"type": "string"},
        "updated_plan": {
            "anyOf": [
                PLAN_SCHEMA,
                {"type": "null"},
            ]
        },
    },
    "required": ["decision", "root_cause", "executor_instructions", "updated_plan"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "approved": {"type": "boolean"},
        "summary": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
                    "file": {"type": "string"},
                    "line": {"type": "string"},
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "fix": {"type": "string"},
                },
                "required": ["severity", "file", "line", "title", "detail", "fix"],
            },
        },
        "residual_risks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["approved", "summary", "issues", "residual_risks"],
}

EXECUTION_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["completed", "needs_replan", "blocked"]},
        "summary": {"type": "string"},
        "changed_files": {"type": "array", "items": {"type": "string"}},
        "verification": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "output_summary": {"type": "string"},
                },
                "required": ["command", "passed", "output_summary"],
                "additionalProperties": False,
            },
        },
        "deviations": {"type": "array", "items": {"type": "string"}},
        "handoff_signal": {
            "type": "object",
            "properties": {
                "trigger": {
                    "type": "string",
                    "enum": [
                        "none",
                        "architecture_divergence",
                        "deep_dependency_coupling",
                        "verification_failure",
                        "boundary_exceeded",
                        "other",
                    ],
                },
                "detail": {"type": "string"},
                "failed_commands": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["trigger", "detail", "failed_commands"],
            "additionalProperties": False,
        },
    },
    "required": ["status", "summary", "changed_files", "verification", "deviations", "handoff_signal"],
    "additionalProperties": False,
}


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
        if self._writable and not self._sandbox:
            command = [self._binary, "--dangerously-bypass-approvals-and-sandbox", "exec"]
        else:
            command = [
                self._binary,
                "-a",
                "never",
                "exec",
                "--sandbox",
                self._sandbox or ("workspace-write" if self._writable else "read-only"),
            ]
        command.extend(
            [
                "--cd",
                str(self._workspace),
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
        )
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
        if self._writable:
            # 可写执行者授予最高权限，跳过无头模式下的沙箱与交互式审批拦截
            command.append("--dangerously-skip-permissions")
        else:
            permissions = {"deny": ["write_file(*)", "command(*)", "mcp(*)", "execute_url(*)"]}
            command.extend(["--sandbox", "--settings", json.dumps({"permissions": permissions})])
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


class OrchestratorWorkflow:
    """用一份实施计划、工件和交接历史协调三个独立角色。"""

    def __init__(self, workspace, options):
        if not isinstance(options, dict):
            raise ValueError("Args 必须是 JSON 对象")
        known_options = {
            "task",
            "prompt",
            "description",
            "task_id",
            "planner",
            "worker",
            "review",
            "steer_file",
            "steering_notes",
            "skip_git_check",
            "max_replan_rounds",
            "max_fix_rounds",
            "consecutive_failure_threshold",
            "images",
        }
        unknown = options.keys() - known_options
        if unknown:
            raise ValueError(f"未识别的工作流参数 {sorted(unknown)}")
        self._workspace = workspace
        self._directory = workspace / TASK_DIR_NAME
        self._task = (options.get("task") or options.get("prompt") or options.get("description") or "").strip()
        if not self._task:
            raise ValueError("缺少必填参数 task")
        self._task_id = options.get("task_id") or f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        if not isinstance(self._task_id, str) or not re.fullmatch(TASK_ID_PATTERN, self._task_id):
            raise ValueError("task_id 仅允许 1–100 个字母、数字、下划线或连字符")
        steer = options.get("steer_file")
        self._steer_file = (
            (workspace / Path(steer).expanduser()).resolve() if steer else self._artifact_path("steer.md")
        )
        self._instructions = options.get("steering_notes") or ""
        self._steer_hashes = set()
        self._skip_git_check = options.get("skip_git_check", False)
        self._max_replans = self._round_limit(options, "max_replan_rounds", 0)
        self._max_fixes = self._round_limit(options, "max_fix_rounds", 0)
        self._threshold = self._round_limit(options, "consecutive_failure_threshold", 1)
        self._roles = {role: RoleConfig.read(options, role) for role in ROLE_LABELS}
        raw_images = options.get("images", [])
        if not isinstance(raw_images, list) or not all(isinstance(image, str) for image in raw_images):
            raise ValueError("images 必须是文件路径字符串列表")
        images = [(workspace / Path(image).expanduser()).resolve(strict=True) for image in raw_images]
        if images and all(config["agent"] not in {"codex", "omp"} for config in self._roles.values()):
            raise ValueError("images 参数需要至少一个 Codex 或 OMP 角色")
        self._images = images
        self._sessions = {}
        self._state = {
            "workflow": "orchestrator",
            "architecture": "bidirectional_dynamic_handoff",
            "task_id": self._task_id,
            "status": "PLANNING",
            "roles": self._roles,
            "plan_version": 1,
            "replan_rounds": 0,
            "fix_rounds": 0,
            "steer_rounds": 0,
            "consecutive_failure_threshold": self._threshold,
            "consecutive_verification_failures": {},
            "handoff_history": [],
        }
        self._plan = None
        self._report = None
        self._review = None
        self._changed_files = []
        self._execution_turn = 0
        self._review_round = 0

    @staticmethod
    def _round_limit(options, name, minimum):
        value = options.get(name, 2)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
        return value

    def _artifact_path(self, suffix):
        return self._directory / f"{self._task_id}-{suffix}"

    def _save_state(self):
        WorkflowArtifacts.write(self._artifact_path("state.json"), WorkflowArtifacts.json(self._state))

    def _set_phase(self, status, title, role):
        self._state["status"] = status
        self._state["last_phase"] = status
        self._save_state()
        config = self._roles[role]
        phase(f"{title} · {ROLE_LABELS[role]} · {config['model']} / {config['reasoning_effort']}")

    def _record_handoff(self, from_role, to_role, trigger, reason, detail=""):
        self._state["handoff_history"].append(
            {
                "seq": len(self._state["handoff_history"]) + 1,
                "timestamp": datetime.now().astimezone().isoformat(),
                "from_role": from_role,
                "to_role": to_role,
                "reason": reason,
                "trigger": trigger,
                "plan_version": self._state["plan_version"],
                "detail": detail,
            }
        )
        self._save_state()
        log(reason)

    def _finish(self, status, summary):
        self._state["status"] = status
        self._state["summary"] = summary
        self._save_state()
        log(summary)

    def _take_instruction(self):
        try:
            text = self._steer_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""
        digest = hashlib.sha256(text.encode()).hexdigest()
        if not text or digest in self._steer_hashes:
            return ""
        self._steer_hashes.add(digest)
        self._instructions = "\n\n".join(filter(None, (self._instructions, text)))
        return text

    def _task_context(self):
        content = f"## 用户任务\n{self._task}"
        if self._instructions:
            content += f"\n\n## 补充任务指令\n{self._instructions}"
        return content

    def _render_plan(self):
        plan = self._plan
        version = self._state["plan_version"]
        blocks = [f"# 实施蓝图 v{version}", plan["summary"], plan["spec_markdown"]]
        for key, label in (
            ("target_files", "目标文件"),
            ("dependencies", "依赖"),
            ("verification_commands", "验证命令"),
            ("acceptance_criteria", "验收标准"),
            ("replanning_triggers", "重规划触发条件"),
            ("escalation_boundaries", "回退边界"),
            ("milestones", "阶段检查点"),
        ):
            if plan[key]:
                blocks.append(f"## {label}\n" + "\n".join(f"- {item}" for item in plan[key]))
        return "\n\n".join(blocks) + "\n"

    def _publish_plan(self, plan):
        self._plan = plan
        version = self._state["plan_version"]
        content = self._render_plan()
        WorkflowArtifacts.write(self._artifact_path(f"plan-v{version}.md"), content)
        WorkflowArtifacts.write(self._artifact_path("plan.md"), content)

    async def _call_role(self, role, schema, artifact, prompt):
        writable = role == "worker"
        boundary = (
            "仅按蓝图在当前工作区实施、修复和验证。保留用户已有改动，禁止提交、推送或破坏性回退。"
            if writable
            else "只读检查源码与 Git 差异。禁止修改工作区、暂存、提交或推送。"
        )
        envelope = (
            f"你是 {ROLE_LABELS[role]}，工作区为 {self._workspace}。{boundary}"
            "\n遵守仓库内适用的工程规范。返回符合输出 JSON Schema 的结果。"
            f"\n\n{self._task_context()}\n\n{prompt}\n"
        )
        return await WorkflowArtifacts.structured(
            self._sessions[role],
            envelope,
            schema,
            self._artifact_path(f"{artifact}.json"),
        )

    async def _git_state(self, artifact):
        state = await RoleSession.git_state(self._workspace, self._skip_git_check)
        diff_file = self._artifact_path(f"{artifact}-diff.patch")
        WorkflowArtifacts.write(diff_file, state["diff"])
        return f"{state['status'] or '（无状态行）'}\nGit 差异文件：{diff_file}"

    async def _initial_plan(self, baseline):
        self._set_phase("PLANNING", "只读探索与蓝图", "planner")
        self._take_instruction()
        prompt = (
            "只读探索仓库。基于实际源码写出完整实施蓝图，包括目标文件、依赖、可直接运行的验证命令、"
            "验收标准、触发条件及回退边界。优先使用工作区相对路径和可单独运行的验证命令。"
            f"同一验证连续失败 {self._threshold} 次时交回规划者。"
            f"\n\n## 初始 Git 状态\n{baseline}"
        )
        WorkflowArtifacts.write(self._artifact_path("plan-spec.md"), prompt)
        plan = await self._call_role("planner", PLAN_SCHEMA, "plan-v1", prompt)
        self._publish_plan(plan)
        self._record_handoff("planner", "executor", "blueprint_ready", "蓝图就绪，交由执行者实施", plan["summary"])

    async def _replan(self, source, trigger, detail, instruction=False):
        if instruction:
            field, status, category, title = "steer_rounds", "STEERING", "steer-", "对齐任务指令"
        else:
            field, status, category, title = "replan_rounds", "REPLANNING", "replan-r", "异常回退与重规划"
        self._state[field] += 1
        self._set_phase(status, title, "planner")
        self._record_handoff(source, "planner", trigger, title, detail)
        artifact = f"{category}{self._state[field]}"
        plan = await self._call_role(
            "planner",
            REPLAN_SCHEMA,
            artifact,
            (
                f"## {title}\n触发器 {trigger}\n{detail}\n\n{self._render_plan()}"
                f"\n## 最新执行报告\n{WorkflowArtifacts.json(self._report)}"
                f"\n## 连续验证失败\n{WorkflowArtifacts.json(self._state['consecutive_verification_failures'])}"
                f"\n## 当前 Git 状态\n{await self._git_state(artifact)}"
                "\n\n只读核实根因。patch_plan 或 rewrite_plan 时，在 updated_plan 返回完整新版蓝图，"
                "并在 executor_instructions 写明恢复执行的步骤。需要用户决策时用 escalate_to_user，"
                "updated_plan 返回 null。"
            ),
        )
        if plan["decision"] == "escalate_to_user":
            self._finish("ESCALATED", plan["root_cause"])
            return ""
        self._state["plan_version"] += 1
        self._state["consecutive_verification_failures"].clear()
        self._publish_plan(plan["updated_plan"])
        self._record_handoff(
            "planner",
            "executor",
            "steer_plan_patched" if instruction else plan["decision"],
            "新版蓝图已发布，交回执行者",
            self._plan["summary"],
        )
        return plan["executor_instructions"]

    async def _execute(self, instructions):
        self._execution_turn += 1
        self._set_phase("EXECUTING", "执行与本地验证", "worker")
        self._report = await self._call_role(
            "worker",
            EXECUTION_SCHEMA,
            f"exec-{self._execution_turn}-summary",
            (
                f"{self._render_plan()}\n## 本轮执行指令\n{instructions}"
                "\n\n核实最新源码，处理本轮范围并运行蓝图要求及受影响的验证。"
                "使用编辑工具改文件，以当前工作区为目录逐条运行验证命令，并按实际命令和结果填写 verification。"
                "\n如发现架构分歧、深层依赖或超出回退边界，停在当前进度并如实填写 handoff_signal。"
                "\n工具或权限受阻时，保留已完成的改动，并用结构化结果说明未完成项与阻塞原因。"
            ),
        )
        self._changed_files = list(dict.fromkeys(self._changed_files + self._report["changed_files"]))

    def _execution_issue(self):
        report = self._report
        signal = report["handoff_signal"]
        trigger, detail = signal["trigger"], signal["detail"] or report["summary"]
        verification = {item["command"].strip(): item["passed"] for item in report["verification"]}
        failures = {command for command, passed in verification.items() if command and not passed}
        failures.update(command.strip() for command in signal["failed_commands"] if command.strip())
        counters = self._state["consecutive_verification_failures"]
        for command in verification.keys() - failures:
            counters.pop(command, None)
        for command in failures:
            counters[command] = counters.get(command, 0) + 1
        self._save_state()
        if trigger in {"architecture_divergence", "deep_dependency_coupling", "boundary_exceeded"}:
            return trigger, detail, []
        repeated = sorted(command for command in failures if counters[command] >= self._threshold)
        if repeated:
            return "consecutive_verification_failure", "连续验证失败：" + "、".join(repeated), []
        if failures and (report["status"] == "completed" or trigger == "verification_failure"):
            return "verification_failure", detail, sorted(failures)
        if report["status"] != "completed" or trigger != "none":
            return trigger if trigger != "none" else report["status"], detail, []
        return "", "", []

    async def _acceptance(self):
        self._review_round += 1
        self._set_phase("REVIEWING", "阶段验收", "review")
        self._record_handoff(
            "executor",
            "reviewer",
            "milestone_review",
            "执行结束，交由审查者验收",
            self._report["summary"],
        )
        artifact = f"review-r{self._review_round}"
        self._review = await self._call_role(
            "review",
            REVIEW_SCHEMA,
            artifact,
            (
                f"{self._render_plan()}\n## 本任务累计改动\n{WorkflowArtifacts.json(self._changed_files)}"
                f"\n## 最新执行报告\n{WorkflowArtifacts.json(self._report)}"
                f"\n## 当前 Git 状态\n{await self._git_state(artifact)}"
                "\n\n独立读取实际代码与所提供的 Git 差异文件，对照任务、当前蓝图和验证记录逐项验收。"
                "忽略与任务无关的已有改动。发现问题请给出严重度、文件路径、行号、证据与可行修复。"
                "只有在验收通过且不存在待修复问题时才设置 approved=true。"
            ),
        )

    async def _run_steps(self):
        instructions = "按当前蓝图实施并验证。"
        retries = 0
        while True:
            pending = self._take_instruction()
            if pending:
                instructions = await self._replan("user", "user_steer", pending, instruction=True)
                if self._state["status"] == "ESCALATED":
                    return
                retries = 0
            await self._execute(instructions)
            trigger, detail, failed = self._execution_issue()
            pending = self._take_instruction()
            if pending:
                instructions = await self._replan("user", "user_steer", pending, instruction=True)
                if self._state["status"] == "ESCALATED":
                    return
                retries = 0
                continue
            if failed and retries < self._threshold - 1:
                retries += 1
                instructions = "定位并修复失败的验证，再重跑：" + "、".join(failed)
                WorkflowArtifacts.write(self._artifact_path(f"local-retry-{self._execution_turn}.md"), instructions)
                self._record_handoff("executor", "executor", "local_self_heal", "执行者本地重试", detail)
                continue
            if trigger:
                if self._state["replan_rounds"] >= self._max_replans:
                    self._finish("ESCALATED", f"已达到重规划上限，需处理的问题：{detail}")
                    return
                instructions = await self._replan("executor", trigger, detail)
                if self._state["status"] == "ESCALATED":
                    return
                retries = 0
                continue
            await self._acceptance()
            pending = self._take_instruction()
            if pending:
                instructions = await self._replan("user", "user_steer", pending, instruction=True)
                if self._state["status"] == "ESCALATED":
                    return
                retries = 0
                continue
            issues, summary = self._review["issues"], self._review["summary"]
            if self._review["approved"] and not issues:
                self._finish("APPROVED", summary)
                return
            if self._state["fix_rounds"] >= self._max_fixes:
                self._finish("NEEDS_ATTENTION", summary)
                return
            self._state["fix_rounds"] += 1
            retries = 0
            instructions = (
                f"核实并处理第 {self._review_round} 轮审查意见，重新验证。\n{summary}\n{WorkflowArtifacts.json(issues)}"
            )
            WorkflowArtifacts.write(self._artifact_path(f"rework-{self._state['fix_rounds']}.md"), instructions)
            self._record_handoff("reviewer", "executor", "review_rework", "审查者交回执行者返工", summary)

    async def run(self):
        """启动单任务轨迹，输出面板可读取的终态。"""
        WorkflowArtifacts.reserve(self._artifact_path("state.json"), self._state)
        log(f"任务 ID {self._task_id} · 任务指令文件 {self._steer_file}")
        try:
            baseline = await self._git_state("baseline")
            for role, config in self._roles.items():
                self._sessions[role] = RoleSession.open(
                    config,
                    self._workspace,
                    self._skip_git_check,
                    self._images,
                    writable=role == "worker",
                    role_name=ROLE_LABELS[role],
                )
            await self._initial_plan(baseline)
            await self._run_steps()
        except asyncio.CancelledError:
            self._finish("INTERRUPTED", "工作流已中断")
            raise
        except Exception as error:
            self._finish("FAILED", str(error))
            raise
        print(
            WorkflowArtifacts.json(
                {
                    **self._state,
                    "task": self._task,
                    "final_status": self._state["status"].lower(),
                    "changed_files": self._changed_files,
                    "residual_risks": self._review["residual_risks"] if self._review else [],
                    "artifacts": {
                        "state_file": str(self._artifact_path("state.json")),
                        "latest_plan_file": str(self._artifact_path("plan.md")),
                        "steer_file": str(self._steer_file),
                    },
                }
            )
        )


await OrchestratorWorkflow(WORKSPACE_ROOT, globals().get("args", {})).run()
