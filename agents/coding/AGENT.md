# Coding Agent Guide

Use this guide for implementation, refactoring, and bug fixes.

## Workflow

1. Identify the target layer and files before editing.
2. State assumptions when the request or existing code leaves room for interpretation.
3. Make the smallest change that solves the requested behavior.
4. Remove only unused code introduced by your own change.
5. Run the narrowest useful verification, then broaden if the change touches shared behavior.

## Change discipline

- 代码注释与文档字符串必须使用中文（Code comments and docstrings must be in Chinese），且注释中不得存在（§9.2）、G-1 等计划文档条款编号。
- Do not add features, abstractions, configuration, or defensive handling that was not requested.
- Match existing style and naming.
- Mention unrelated cleanup opportunities separately instead of folding them into the patch.

## Python naming

- Modules and packages: `lower_with_under`; internal modules: `_lower_with_under`.
- Classes and exceptions: `CapWords`; internal classes: `_CapWords`.
- Functions, methods, parameters, locals, and non-constant variables: `lower_with_under`; internal/protected names: `_lower_with_under`; private instance attributes and methods: `__lower_with_under`.
- Global and class constants: `CAPS_WITH_UNDER`; internal constants: `_CAPS_WITH_UNDER`.

## Python class organization

- New non-exempt `.py` modules must manage behavior with classes.
- Exempt paths are `main.py`, `src/routers/**`, and `tests/**`.
- Keep class bodies in this order: private variables, public variables, private methods, public methods.
- Do not add top-level business functions in non-exempt modules.

## 新增同构功能与流水线代码规范

新增与现有模块同构的功能子系统或流程型能力（记为 `<feature>` / `<Feature>`）时，须先对照仓库内已有的同类标杆实现，保持目录结构、脚本命名、类名、方法签名与契约风格高度一致，避免同一类能力各写一套风格：

1. **强类型契约先行**
   - 领域对象、请求参数与响应报告统一在契约层定义强类型模型（如 `<Feature>StatusResponse`、`<Feature><Action>Request/Report`）；禁止在服务层与接口层之间透传无约束的裸 `dict[str, Any]`。
2. **核心适配器与产物逻辑下沉**
   - 外部引擎加载、产物/配置清单解析、完整性校验（如哈希校验）与结果映射应统一收拢到对应的底层封装模块，避免散落在业务编排层。
   - 并发或离线任务优先在进程内通过独立实例与局部状态隔离（如隔离随机种子/上下文）实现，避免在非必要场景下用外部子进程或内部 worker 子命令绕过进程内隔离。
3. **服务层按职责拆分 + 薄门面编排**
   - 禁止将多阶段业务流程堆砌在单个超大文件中；应按稳定职责拆分为细粒度组件（如输入构建、核心执行、评估/校验与统一编排门面），使同类子系统的文件命名与公开方法命名保持对称。
   - 仅当某子系统确有特有能力时，再按清晰职责名词补充独立模块，不得与标准核心模块职责重叠。
4. **CLI 与路由层统一范式**
   - 同类 CLI 入口保持一致的参数分组、解析构造、可测试执行入口（返回退出码并输出结构化结果）与异常退出约定，直接调用服务门面。
   - 接口路由统一抽取依赖类型别名、输入/输出路径边界校验辅助函数以及通用的加锁与异常映射封装，消除重复的锁管理与 `try/except/finally` 样板；路由处理函数统一按 `<verb>_<feature>_<resource>` 命名并显式声明响应模型。
5. **鲁棒性底线**
   - 持久化产物或版本化目录发布必须遵循：临时目录原子写入 + 完整性校验清单 + 回读自检后再原子切换，失败时清理临时内容。
   - 所有外部路径与时间/范围参数必须在入口处做显式边界校验，防止目录穿越、状态污染与非法区间输入。
