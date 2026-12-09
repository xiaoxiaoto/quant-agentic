"""将任务一次性交给指定的 Coding Agent，并返回其执行结果。

Args 示例：{"task": "实现并验证所需改动", "agent": "codex",
"model": "gpt-6.2-sol", "reasoning_effort": "medium"}。
也可通过 worker 对象传入相同配置。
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
    "codex": {"worker": "gpt-6.2-sol"},
    "antigravity": {"worker": "gemini-4-neon"},
    "antigravity-desktop": {"worker": "inherit"},
    "omp": {"worker": "taocheche/tencent-tokenhub-deepseek-v4-flash-0731"},
}
DEFAULT_AGENTS = {"worker": "codex"}
DEFAULT_EFFORTS = {
    "codex": {"worker": "medium"},
    "antigravity": {"worker": "medium"},
    "antigravity-desktop": {"worker": "inherit"},
    "omp": {"worker": "medium"},
}
DESKTOP_RETRY_ATTEMPTS = 4
DESKTOP_RETRY_BASE_DELAY_SECONDS = 5.0
ROLE_LABELS = {"worker": "执行者"}

EXECUTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "status": {"type": "string", "enum": ["completed", "blocked"]},
        "summary": {"type": "string"},
        "changed_files": {"type": "array", "items": {"type": "string"}},
        "verification": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "command": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "output_summary": {"type": "string"},
                },
                "required": ["command", "passed", "output_summary"],
            },
        },
        "deviations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "summary", "changed_files", "verification", "deviations"],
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


class HandoffCodingAgentWorkflow:
    """派发任务并记录单次执行的状态与结果。"""

    def __init__(self, workspace, options):
        if not isinstance(options, dict):
            raise ValueError("Args 必须是 JSON 对象")
        role_keys = {"agent", "model", "reasoning_effort"}
        known_options = role_keys | {
            "task",
            "prompt",
            "description",
            "task_id",
            "worker",
            "worker_session_id",
            "images",
            "sandbox",
            "skip_git_check",
        }
        unknown = options.keys() - known_options
        if unknown:
            raise ValueError(f"未识别的工作流参数 {sorted(unknown)}")
        self._workspace = workspace
        self._directory = workspace / TASK_DIR_NAME
        task = options.get("task") or options.get("prompt") or options.get("description")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("缺少必填参数 task")
        self._task = task.strip()
        worker = options.get("worker", {})
        if not isinstance(worker, dict):
            raise ValueError("worker 必须是 JSON 对象")
        merged_worker = {**{key: options[key] for key in role_keys if key in options}, **worker}
        self._roles = {"worker": RoleConfig.read({"worker": merged_worker}, "worker")}
        self._task_id = options.get("task_id") or f"handoff-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        self._session_id = options.get("worker_session_id")
        for key, value in (("task_id", self._task_id), ("worker_session_id", self._session_id)):
            if key == "worker_session_id" and value is None:
                continue
            if not isinstance(value, str) or not re.fullmatch(TASK_ID_PATTERN, value):
                raise ValueError(f"{key} 仅允许 1–100 个字母、数字、下划线或连字符")
        raw_images = options.get("images", [])
        if not isinstance(raw_images, list) or not all(isinstance(image, str) for image in raw_images):
            raise ValueError("images 必须是文件路径字符串列表")
        if raw_images and self._session_id:
            raise ValueError("images 仅能用于新会话")
        self._sandbox = options.get("sandbox")
        if self._sandbox not in (None, "read-only", "workspace-write", "danger-full-access"):
            raise ValueError("sandbox 必须是有效的 Codex 沙箱模式")
        if self._roles["worker"]["agent"] != "codex" and self._sandbox:
            raise ValueError("sandbox 仅适用于 Codex")
        if self._roles["worker"]["agent"] == "antigravity-desktop" and self._session_id:
            raise ValueError("worker_session_id 不适用于 antigravity-desktop")
        if self._roles["worker"]["agent"] not in {"codex", "omp"} and raw_images:
            raise ValueError("images 仅适用于 Codex 或 OMP")
        self._images = [(workspace / Path(image).expanduser()).resolve(strict=True) for image in raw_images]
        self._skip_git_check = options.get("skip_git_check", False)
        self._state = {
            "workflow": "handoff_coding_agent",
            "architecture": "direct_handoff",
            "task_id": self._task_id,
            "status": "EXECUTING",
            "last_phase": "EXECUTING",
            "roles": self._roles,
            "handoff_history": [],
        }
        self._record_handoff("user", "executor", "fast_dispatch", "将任务交给指定的 Coding Agent")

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

    def _finish(self, status, summary, session=None):
        self._state.update(
            status=status,
            summary=summary,
            worker_session_id=session.session_id if session else None,
        )
        self._save_state()
        log(summary)

    async def run(self):
        """派发单次执行并输出面板可读取的终态。"""
        WorkflowArtifacts.reserve(self._artifact_path("state.json"), self._state)
        request_file = self._artifact_path("spec.md")
        result_file = self._artifact_path("exec-1-summary.json")
        worker = self._roles["worker"]
        session = None
        try:
            phase(f"派发执行 · {ROLE_LABELS['worker']} · {worker['model']} / {worker['reasoning_effort']}")
            prompt = (
                f"# 任务指令\n\n{self._task}\n\n"
                f"在工作区 {self._workspace} 完成任务，遵守适用的仓库规范并保留用户已有改动。"
                "执行必要验证并如实报告，遇到阻塞时提供原因和已完成的内容。"
            )
            WorkflowArtifacts.write(request_file, prompt)
            session = RoleSession.open(
                worker,
                self._workspace,
                self._skip_git_check,
                self._images,
                writable=True,
                sandbox=self._sandbox,
                session_id=self._session_id,
                role_name=ROLE_LABELS["worker"],
            )
            report = await WorkflowArtifacts.structured(session, prompt, EXECUTION_SCHEMA, result_file)
            if report["status"] == "completed" and all(item["passed"] for item in report["verification"]):
                self._finish("COMPLETED", report["summary"], session)
            else:
                self._finish("NEEDS_ATTENTION", report["summary"], session)
        except asyncio.CancelledError:
            self._finish("INTERRUPTED", "派发已中断", session)
            raise
        except Exception as error:
            self._finish("FAILED", str(error), session)
            raise
        print(
            WorkflowArtifacts.json(
                {
                    **self._state,
                    "task": self._task,
                    "final_status": self._state["status"].lower(),
                    "latest_execution": report,
                    "artifacts": {
                        "state_file": str(self._artifact_path("state.json")),
                        "spec_file": str(request_file),
                        "latest_summary_file": str(result_file),
                    },
                }
            )
        )


await HandoffCodingAgentWorkflow(WORKSPACE_ROOT, globals().get("args", {})).run()
