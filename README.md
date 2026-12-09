# quant-agentic

积存黄金研究与影子交易后端，提供行情质量校验、历史时间点回放、启发式决策、独立风控、模拟记账和银行流水对账。

基于 FastAPI，依赖方向如下：

```
(contracts | configs) → (repositories | clients) → agents → services → runtime → routers
```

## Quickstart

```bash
uv sync                       # install runtime + dev dependencies
cp .env.example .env          # local settings (git-ignored)
make dev                      # uv run uvicorn main:app --reload --port 8000
curl http://127.0.0.1:8000/health
```

## Quality gates

```bash
make check-all                # lint, format, typecheck, architecture, tests
uv run lint-imports           # layered architecture contract
uv run pytest tests/architecture/
```

## Layout

| Path | Contents |
| --- | --- |
| `main.py` | Composition root — the only file allowed to import every layer |
| `src/contracts/` | Domain types, Pydantic v2 schemas, enums, domain exceptions |
| `src/configs/` | Settings, env, constants |
| `src/commons/` | Cross-layer foundational utilities (logging, redaction, context) |
| `src/repositories/` | ORM models and data access |
| `src/clients/` | 京东外部接口客户端，与 repositories 同级且互不依赖 |
| `src/agents/` | LLM orchestration, tools, prompt templates |
| `src/services/` | Business logic |
| `src/runtime/` | DI, middleware, lifespan, scheduler, request context |
| `src/apps/https/` | HTTP / WebSocket entry points |
| `src/apps/clis/` | CLI entry points (`python -m src.apps.clis`) |
| `tests/architecture/` | AST test enforcing the layer contract |
| `agents/` | Progressive-disclosure instructions for coding agents |
| `docs/` | Architecture and decision records |

See [`CLAUDE.md`](CLAUDE.md) for the full standard and [`docs/architecture.md`](docs/architecture.md) for the layer rationale.

## 当前实现边界

- 双边报价与采集到的多品种参考行情统一建表持久化到 `DATA_DIR/quant-agentic.sqlite3`（SQLite WAL 模式：`quotes`、`reference_quotes`），并保留按日 JSONL 审计日志与哈希完整性校验；历史 JSONL 文件查询时会自动幂等同步入库。
- 运行时状态（`ledger_orders`、`alerts`、`batch_instructions`、`control_state`、`news_events`、`macro_events`、`reconciliation_reports`）已拆分为独立 SQLite 规范表，支持重启恢复与增量落盘，兼容迁移旧版 `runtime_state` KV 数据。当前仍面向单机 SQLite 部署，不支持多机分布式协同。
- 已提供真实 LightGBM 训练与加载、TimesFM 3.0 本地推理、基于 `pydantic-ai` 的新闻结构化提取。未配置 LightGBM 产物时仍使用 `heuristic_v1` 研究模式，返回 `is_calibrated=false`；这不代表真实模型已上线或获得生产准入。
- RFQ 和执行适配器为模拟实现，未连接银行、未预留资金，也不支持部分成交。配置开关不代表真实交易授权。模拟盘支持可选开启 `SYNTHETIC_PAPER_QUOTE_ENABLED=true` 将 `CNY/g` 参考价按配置点差合成为 `is_synthetic=true` 报价，实盘决策强制排除所有合成报价。
- 波动率及夏普按实际平均采样间隔年化，不等间隔时仍是近似；ATR 字段使用价格标准差代理。缺少多重检验统计输入，`deflated_sharpe` 返回空值。
- 风控已核验现金、库存、单笔退出损失、最大黄金敞口，以及日/周累计亏损熔断（`NO_NEW_RISK` / `REDUCE_ONLY`）和信号冷却期；周末风险桶上限参数仍需结合实盘回测进一步校准。对账支持 `POST /api/v1/reconciliation/jd-holdings` 自动映射京东实盘持仓并持久化审计报告。

## 真实模型接入

所有依赖用 `uv sync` 安装。数值模型使用官方 LightGBM / TimesFM 库，新闻大模型使用 Pydantic AI Agent 和严格的 Pydantic 输出类型。配置项见 `.env.example`；密钥只写入本地 `.env`。TimesFM 和 News LLM 默认开启，启动前必须配置新闻模型名和密钥，缺失时明确报错；离线研究可在 `.env` 显式关闭两个开关。

**LightGBM**：macOS 上使用 CPU 训练和推理。官方 LightGBM 没有 Apple MPS 后端。[官方安装文档](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

从已完成点时特征和扣费净收益标签的 JSONL 训练，每行格式如下（`features` 为 `FeatureSet`，允许补充其余特征）：

```json
{"features":{"quote_id":"q1","as_of":"2025-01-01T00:00:00Z","return_1d":0.01},"horizon":"1w","net_return":0.005,"label_end_at":"2025-01-08T00:00:00Z"}
```

```bash
uv run python -m src.agents.lightgbm --input data/training/samples.jsonl --output data/models/lightgbm/v1
```

每期限至少 80 条递增时间样本，训练与校准集均须包含盈利和亏损样本。后 25% 用于概率和残差下界校准，清除跨分割标签后训练集至少 40 条；周级重叠标签可能需要更多数据。设置 `LIGHTGBM_MODEL_DIR=data/models/lightgbm/v1` 后启动服务。决策接口使用 `1w`，产物必须包含该期限；影子回放还需要 `1d`。推理时间必须晚于校准标签结束时间，模型直接预测净收益，不重复扣费。校准集 Brier 只表示校准内诊断，仍需独立样本外评估。

**TimesFM 3.0**：默认 `TIMESFM_ENABLED=true`；首次有效请求懒加载 `TIMESFM_CHECKPOINT` 权重。输入按小时进行因果采样，至少需要 32 个连续小时样本，长缺口截断上下文；因此周末后可能暂时不可用。`TIMESFM_DEVICE=cpu` 可在本机使用。启用后缺少有效特征的决策请求返回 503；影子运行对上下文不足记录预热弃权，推理错误则中止，不再使用动量冒充模型预测。下载权重仅限其许可证允许的非商业、非生产用途；生产使用需另行核实授权部署方式。[官方许可说明](https://github.com/google-research/timesfm#license-notice-for-pretrained-weights)

**News LLM**：设置 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` 以及业务开关 `NEWS_ENABLED=true`。服务须支持 OpenAI 兼容 Chat Completions 及 JSON Schema 结构化输出。未配置模型与密钥时本地可通过 `NEWS_ENABLED=false` 保持免凭据开箱运行。

```bash
curl -X POST http://localhost:8000/api/v1/models/news/extract \
  -H 'Content-Type: application/json' \
  -d '{"title":"政策新闻","content":"新闻原文","source":"授权新闻源","published_at":"2026-11-18T08:00:00+08:00"}'
```

模型只提取事件类别、严重度、可信度和摘要，不能覆盖来源和时间。通过校验后自动录入共享新闻风险引擎，高风险事件会阻止决策；可用时间从提取完成起计算，防止回放泄漏。上游失败返回 502，未启用返回 503；相同事件 ID 的冲突内容返回 409，修订新闻须使用新 ID。当前不包含新闻源采集，新闻事件仍存于单进程内存。

`GET /api/v1/models/status` 返回模型来源、期限、加载状态和失败原因；`POST /api/v1/decisions/evaluate` 的 `prediction` 返回实际预测版本与校准状态。已配置 LightGBM 推理失败时返回 503，不静默切换启发式。决策历史按来源、产品和可用时点隔离，并与新闻特征共用应用依赖。

## 京东客户端与实时参考行情

`src/clients/jd_gold.py` 统一封装 jdgold 的 31 个接口：授权、行情、持仓、早报、快讯、订单、条件单、收益日历、模拟交易、贵金属行情/K 线、资讯、黄金分析和达人排行。`clients` 与 `repositories` 同层且互不依赖，均由服务层调用。原技能中的本地代理、升级下载和浏览器展示不属于业务 API，未迁入应用。

客户端使用注入的 `httpx.AsyncClient`，连接由调用方关闭；应用使用 `runtime.jd_gold` 整合客户端和 SQLite 授权仓储，所有业务接口通过 `runtime.jd_gold.client` 调用。登录权限如下：

| 客户端方法 | 访问要求 |
| --- | --- |
| `holdings`、`morning_report`、`order_list`、`order_sum`、`conditional_orders`、`conditional_order_detail`、`income_calendar` | 京东账户登录授权 |
| 所有 `sim_*` 方法（含模拟行情、账户及买卖） | 京东账户登录授权 |
| `query_price`、`news_flash`、`stock_quote`、`stock_kline`、`news`、`latest_price` | 匿名请求，即使已登录也不发送账户令牌 |
| 所有 `gold_*` 方法、`fund_ranking` | 无需账户登录，但须配置 `JD_GATEWAY_API_KEY` |
| `auth_login_url`、`auth_status`、`auth_exchange` | 授权流程本身无需账户凭据 |

受保护查询缺少有效凭据时自动生成 PKCE 授权链接，抛出 `JDGoldLoginRequiredError`；调用方读取其 `authorize_url.get_secret_value()`，仅用于向用户展示或打开授权页面。并发请求复用十分钟内的待完成会话。用户确认浏览器授权完成后，显式调用 `await client.complete_login()`，再重新发起原查询；应用共享实例通过注入的授权仓储将凭据和待授权会话保存到 `DATA_DIR/quant-agentic.sqlite3`，重启后恢复，后续请求自动携带。直接构造客户端时可传入 `auth_store`；不传则仅存内存。后端 `expiresIn` 为毫秒，旧凭据可用至实际到期；过期后继续使用已有待授权会话，或自动准备新的授权链接。此流程不需要手工配置 `JD_ACCESS_TOKEN`，该配置仍可用于注入外部凭据（无法预知其过期时间，上游 401 后清除）。

```python
from src.clients.jd_gold import JDGoldLoginRequiredError

try:
    result = await client.holdings()
except JDGoldLoginRequiredError as error:
    authorize_url = error.authorize_url.get_secret_value()
    # 将链接交给用户打开，不写入日志。
```

收到用户授权成功确认后，在同一客户端实例上继续：

```python
await client.complete_login()
result = await client.holdings()
```

真实账号授权可在与用户浏览器同机的终端执行：

```bash
uv run python -m src.apps.clis.jd_auth login
# 用户完成浏览器授权并确认成功后，再执行兑换。
uv run python -m src.apps.clis.jd_auth complete
uv run python -m src.apps.clis.jd_auth verify
uv run python -m src.apps.clis.jd_auth status
```

命令行和应用通过 SQLAlchemy ORM 访问同一个 SQLite 文件。已有 `jd_auth.sqlite3` 的环境，停止应用和授权命令后将文件改名为 `quant-agentic.sqlite3` 即可保留登录态。请勿覆盖已有的同名数据库。数据库权限为 `0600`，内容为未加密的登录凭据，仅保存在 Git 忽略的数据目录；应按密钥文件管理，不上传或分享。每个上游地址仅保存一个账户登录态；应用目前按单进程运行，不支持多个账户并行授权。待授权会话十分钟过期，兑换成功后清除会话参数；401 清除持久化凭据。配置 `JD_ACCESS_TOKEN` 会在新建客户端时覆盖已保存凭据，浏览器授权模式应保持该配置为空。

仓储启动时会将当前上游在旧表 `jd_auth` 中的登录态补入 `jd_gold_auth`，已有的新表记录优先。应用运行时每 15 秒检查 SQLite 登录态。进入到期前五分钟时，服务自动准备待授权会话、保存到 SQLite 并写出提示。此时 `status` 会显示 `pending_login=true`，运行 `login` 可在本机打开该授权页面。京东黄金授权代理不下发 `refresh_token`，仍需本人完成授权后执行 `complete`。设置 `JD_PROACTIVE_AUTH_ENABLED=false` 可关闭后台检查，缺少有效凭据时的按需授权仍可用。

客户端不自动打开服务端浏览器，也不在后台轮询兑换；命令行 `login` 才负责打开本机浏览器。不复制技能内置密钥；登录授权不会提供分析网关密钥。401 清除登录态，403 保留受限错误，不重试或自动重放交易；模拟交易没有挂到应用路由或后台任务。已完成真实账号授权、SQLite 跨进程恢复与持仓查询权限验证；其余需授权业务接口依据原技能契约迁移，已做模拟测试，尚未逐一远端验收；公开参考行情的远端验证情况见下文。

默认 `LIVE_QUOTES_ENABLED=true`，服务启动后后台轮询全部 29 个参考行情品种：民生、兴业、广发、浙商、工商、中信、浦发 7 家银行积存金，京东金价指数，伦敦金、伦敦银、现货铂金、现货钯金，以及 17 个上金所黄金、白银、铂金品种。完整编码、名称、单位和价格方向由 `GET /api/v1/quotes/live/products` 返回。京东任务共用最多 3 个并发 HTTP 连接，参考行情每轮结束后默认等待 10 秒；关闭服务时停止轮询并释放连接。可通过 `.env` 的 `LIVE_QUOTES_INTERVAL_SECONDS` 调整等待时间（5～300 秒），`JD_TIMEOUT_SECONDS` 控制单次超时。测试进程显式关闭外部采集。

`live_quotes_products` 为可选元组配置：`LIVE_QUOTES_PRODUCTS=null` 默认轮询全部品种，也可使用 JSON 数组限定后台采集子集。例如：

```dotenv
LIVE_QUOTES_PRODUCTS=["CMBC-JCJ","CZB-JCJ","SGE-Au99.99","WG-XAUUSD"]
```

单品种接口保留原有路径，增加 `product_code` 查询参数，省略时仍为民生积存金 `CMBC-JCJ`。全量接口读取或采集全部支持品种，不受后台子集配置限制：

```bash
curl http://127.0.0.1:8000/api/v1/quotes/live/products
curl -X POST 'http://127.0.0.1:8000/api/v1/quotes/live/collect?product_code=CZB-JCJ'
curl 'http://127.0.0.1:8000/api/v1/quotes/live/latest?product_code=CZB-JCJ'
curl 'http://127.0.0.1:8000/api/v1/quotes/live/status?product_code=CZB-JCJ'
curl -X POST http://127.0.0.1:8000/api/v1/quotes/live/collect/all
curl http://127.0.0.1:8000/api/v1/quotes/live/latest/all
curl http://127.0.0.1:8000/api/v1/quotes/live/status/all
```

`POST /live/collect/all` 返回 `list[LiveQuoteStatus]`，每个品种独立记录成功时间、失败次数及错误；单个源失败不影响其他品种。`GET /live/status/all` 返回全部品种状态，`GET /live/latest/all` 仅返回已有记录的品种。后台子集之外的品种仍可手动采集，其状态中的 `running` 为 `false`。

参考价返回 `price`、原始单位 `unit`、源 `quote_at`、本地 `received_at`、价格方向 `price_side`、质量状态及载荷哈希。上金所白银使用 `CNY/kg`，国际贵金属使用 `USD/oz`，其余品种使用 `CNY/g`，不自动换算。兴业、广发、浦发的 `price_side=buy` 表示来源标注的买入价口径，仍不代表可成交报价。

民生专用单价入口继续严格拒绝缺少有效源时间、演示数据和产品不匹配的响应。其他行情若上游未提供有效源时间，保留 `quote_at=null` 并标记 `GAP`、`available_at=null`，允许展示参考价格，但不能判断报价时效或用于交易。具备源时间的陈旧和未来报价分别标为 `STALE`、`ANOMALY`。查询时重算时效，动态状态改变后不沿用原日志的记录哈希。各品种独立去重、保存及重启恢复，上游失败不覆盖最后保存值，并在下一轮重新尝试。

2026-11-18 公开行情实测中，29 个品种有 28 个返回价格，浦发积存金返回业务错误 `10009999`。银行、京东指数及国际贵金属的通用行情响应缺少有效源时间，上金所返回的部分源时间陈旧，分别按 `GAP`、`STALE` 展示；支持查询和采集不表示全部品种当前都有有效实时数据。

参考价与用于展示的 USD/CNY 汇率保存到 `DATA_DIR/quant-agentic.sqlite3`。采集实例启动时导入旧版 `references_*.jsonl`，保留原始接收时间和完整性校验。参考价返回固定 `is_tradable=false`。

### 京东后台采集与工作台刷新

工作台首次加载、自动刷新和手动刷新均从 SQLite 读取最近已提交的行情、资讯和实盘持仓。行情或新闻的显式采集 POST 接口可用于运维补采。

- `NEWS_SYNC_ENABLED=true` 时，每轮采集黄金资讯、快讯及已授权可访问的早报。快讯补扫至上一次成功进度，分页异常时保留已入库文章和原进度。固定窗口接口只能补到上游仍可查询的记录。启用 News LLM 后，已落库原文的风险提取可独立重试。只采集原文可设置 `NEWS_ENABLED=false`。
- `JD_HOLDINGS_SYNC_ENABLED=true` 时，在有效授权下按 `JD_HOLDINGS_SYNC_INTERVAL_SECONDS`（默认 60 秒）确认实盘持仓。快照按授权凭据隔离，内容改变才新增版本。过期凭据可读取该凭据对应的最后成功快照。换绑或凭据轮换后等待新快照。
- `GET /api/v1/jd/holdings/snapshot` 返回本地持仓、最近成功时间和采集状态。`GET /api/v1/jd/news` 返回所选频道的已采集文章，`query` 在已采集的黄金资讯内筛选。

在项目根目录预先构建前端后，由 macOS `launchd` 或 Linux `systemd` 托管下列命令。设置项目根目录为工作目录，固定 `DATA_DIR`，并启用异常退出重启。API 与 `live run` 共用采集互斥锁，同一个数据目录仅允许一个开启采集的实例。

```bash
pnpm --dir web build
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

仓库内提供 [launchd 模板](dev/quant-agentic.plist) 和 [systemd 用户服务模板](dev/quant-agentic.service)。安装前替换工作目录及 `uv` 的绝对路径，并按需配置 `.env`。使用 `launchd` 时替换日志路径并创建日志目录，`systemd` 使用 journal。

本地 HTTP 故障模拟（Postman CLI，无需登录）：

```bash
postman simulation run postman/simulations/jd-live.sim.yaml --port 4010 --output ndjson --no-history
```

将 `JD_LATEST_PRICE_URL` 指向 `http://127.0.0.1:4010/jd/latestPrice` 后启动应用；向 `http://127.0.0.1:4010/jd/control/error`、`/control/invalid`、`/control/slow`、`/control/stale` 或 `/control/normal` 发送 POST 可切换故障。`slow` 延迟 2 秒，验证超时时将 `JD_TIMEOUT_SECONDS` 设为 1。模拟器仅建模公开单价接口，不表示真实平台的可用性或错误响应保证。

## 外部黄金 K 线增量入库

```bash
uv run python -m src.apps.clis.external_bars
uv run python -m src.apps.clis.external_bars --source dukascopy --start 2025-01-01 --end 2025-02-01
```

默认同步上金所、Dukascopy 和 HistData。无日期参数时按各来源、品种和周期从已有数据继续，首次同步从 2024 年开始抓取国际现货，国内现货按上游可用范围回填。显式日期区间用于补历史或重跑，结束日期不含当天。国内日线使用北京时间交易日，其余用 UTC 日期。

| 品种 | 来源参数及入库标识 | 周期 |
|---|---|---|
| `SGE-Au99.99`（CNY/g） | `sge_daily` | 日线 |
| `WG-XAUUSD`（USD/oz） | `dukascopy`，分别入库为 `dukascopy_bid` 和 `dukascopy_ask` | 1、5、15、30、60 分钟 |
| `WG-XAUUSD`（USD/oz） | `histdata`，入库为 `histdata_bid` | 1、5、15、30、60 分钟 |

命令写入应用 SQLite 的 `market_kline_bars`。按品种、来源、周期、UTC 时间去重，报告各周期新增或修订数量和异常 OHLC 数量。分钟线只有集齐同一时间桶的全部分钟后才生成上层周期。部分来源失败时已提交数据仍可查询，命令以非零状态报告失败。

`GET /api/v1/quotes/bars/kline` 可按 `product_code`、`source`、`interval` 和时间范围查询。Qlib 的 `--kline-source` 可选择指定来源。

```bash
uv run python -m src.apps.clis.qlib_research export --source kline --instruments SGE-Au99.99 --freq day --kline-interval day --kline-source sge_daily
```

### 合并 XAUUSD 行情

查询 `GET /api/v1/quotes/bars/kline?product_code=WG-XAUUSD&interval=m60` 默认返回合并行情。支持 1、5、15、30、60 分钟和日线，从原始记录即时生成。响应中的 `source` 为 `xauusd_merged`，`origin_source` 标注实际选用的数据源。指定 `source` 可查询原始行情，京东的周线和月线可用 `source=jd_public_kline` 查询。

分钟和小时按 UTC 对齐，优先选 Dukascopy 买价的整根柱，缺柱时用 HistData 买价。日线按纽约交易日归并，前一日 18:00 开始，当日 17:00 收盘。优先用 Dukascopy 单源完整会话，再用 HistData 单源完整会话，最后用收盘后采集到的京东日线。京东历史日线的可用时间按纽约收盘估算。换源时保留各源原价。

```bash
uv run python -m src.apps.clis.qlib_research export --source kline --instruments WG-XAUUSD --freq day --output-dir data/qlib_xauusd_day
uv run python -m src.apps.clis.qlib_research export --source kline --instruments WG-XAUUSD --freq 1h --output-dir data/qlib_xauusd_hour
```

合并导出的周期随 `--freq` 选择。Qlib 的 `origin_source` 字段中，1 为 Dukascopy，2 为 HistData，3 为京东。

也可将 `--freq` 设为 `1min`、`5min`、`15min` 或 `30min` 导出对应的合并分钟线，导出覆盖库中的完整历史。Qlib 因子评估、训练和回测支持这些分钟周期。

```bash
uv run python -m src.apps.clis.qlib_research export --source kline --freq 1min --output-dir data/qlib_xauusd_1min
```

XAUUSD 短线实验可从「模型工作流 → Qlib 量化研究」执行。默认采用 60 分钟 K 线与 1d 预测期限，切换至 1／5／15／30 分钟时自动填入对应的研究预设。5 分钟预设使用 4h，15 分钟预设使用 1h，其余使用 1d。模型、预测期限、成交阈值、点差和费率均可在节点表单中修改。

现金按美元、交易数量按盎司计量。信号在收盘后产生，按下一根有效 K 线的收盘价加减点差及手续费模拟成交。1／5／15／30 分钟档遇到数据断档时，当根信号失效。一键流程在回测环节结束，输出成交点、费用、净值和买入持有基准。分钟频因子评估、训练和回测按持仓周期自动确定读取窗口，CLI 或 API 可显式指定起始时间。

## 模型训练工作流与参数命名规范

前端「模型工作流」画布统一支持四条训练流水线，所有节点参数与后端 Pydantic Schema 注释遵循股票/量化交易标准术语：

- **TimesFM 3.0 多因子**：`数据准备 (/api/v1/timesfm/prepare)` → `模型训练 (/api/v1/timesfm/train)` → `样本外回测 (/api/v1/timesfm/backtest)` → `模型导出 (/api/v1/timesfm/export)`
- **Kronos 积存金日频**：`数据准备 (/api/v1/kronos/prepare)` → `模型训练 (/api/v1/kronos/train)` → `样本外回测 (/api/v1/kronos/backtest)` → `模型导出 (/api/v1/kronos/export)`。
- **Qlib 量化研究**：`数据导出 (/api/v1/qlib/export)` 分支并行依赖至 `因子评估 (/api/v1/qlib/factors/evaluate)`、`模型训练 (/api/v1/qlib/train)`、`择时回测 (/api/v1/qlib/backtest)`，训练产物衔接 `盘前信号 (/api/v1/qlib/signal)`
- **LightGBM PIT**：`PIT 样本构建 (/api/v1/models/lightgbm/samples)` → `滚动验证 (/api/v1/models/lightgbm/validate)` → `模型训练与导出 (/api/v1/models/lightgbm/train)` → `历史回测 (/api/v1/backtest/run)`（同时保留一步式兼容接口 `POST /api/v1/models/train`）

### 统一参数术语表

| 参数字段 | 统一展示名称（股票/量化标准） | 说明 |
| --- | --- | --- |
| `product_code` / `instrument` / `reference_product_code` | 标的代码 | 单标的编码；多标的为「标的代码列表」 |
| `source_mode` | 行情数据源 | 多周期 K 线 (`kline`) / 参考行情 (`reference`) / 盘口双边报价 (`quotes`) |
| `freq` | K 线周期 | 日线 (`day`) / 60 分钟 (`1h`) / 30 分钟 / 15 分钟 / 5 分钟 / 1 分钟 |
| `horizons` / `horizon` | 持仓周期 | 目标收益预测与评估持有期限（`1h` / `4h` / `1d` / `1w`） |
| `factor_preset` | 因子组合 | 特征与因子预设集合 |
| `label_mode` | 收益标签口径 | 扣费净收益 (`net`) / 毛收益率 (`gross`) |
| `spread_pct` | 买卖点差比例 | 估算双边买卖点差比例 |
| `window_mode` | 样本滚动方式 | 固定滚动窗 (`rolling`) / 扩张滚动窗 (`expanding`) |
| `train_window_bars` / `step_bars` | 滚动训练窗口（K 线根数）/ 滚动推进步长（K 线根数） | 固定滚动窗长度与推进步长 |
| `context_length` / `stride` | 历史回看窗口（K 线根数）/ 样本采样步长 | 时序上下文回看长度与采样步长 |
| `n_splits` / `holdout_ratio` | 滚动验证折数 / 样本外留出比例 | Purged Walk-Forward 折数与尾部样本外留出比例 |
| `num_boost_round` / `confidence_level` | 迭代轮数 / 收益下界置信度 | 树模型迭代轮数与残差下界置信度 |
| `buy_thresh` / `sell_thresh` | 开仓阈值 / 平仓阈值 | 择时开仓与平仓预测收益阈值 |
| `initial_cash` / `trade_grams` / `trade_unit_grams` | 初始资金（元）/ 单笔交易量（克）/ 最小交易单位（克/手） | 回测资金与交易量口径 |
| `run_id` / `output_model_dir` | 实验批次号 / 模型导出目录 | 实验追踪标识与落盘模型目录 |


## Kronos 积存金日频

研发流程默认采用官方 Kronos-base 和配套 tokenizer。切换预训练模型时，在 `.env` 中设置 `KRONOS_MODEL_NAME`（Hugging Face 仓库 ID），可选填写 `KRONOS_MODEL_REVISION` 与 `KRONOS_TOKENIZER_REVISION`（留空时 `bootstrap` 自动解析仓库最新完整提交 SHA，填写时须为 40 位 SHA），再运行 `bootstrap` 下载并登记权重。初始化命令同时核验上游源码。工作台的 Kronos 页签也可以执行四节点流程。

```bash
uv sync --extra kronos
uv run --extra kronos python -m src.apps.clis.kronos_pipeline bootstrap
uv run --extra kronos python -m src.apps.clis.kronos_pipeline run-all
```

- `prepare` 冻结上金所 Au99.99 日棒版本及民生银行执行窗口报价。历史可见性无法验真的日棒标记为代理数据。缺少民生报价时，V0 使用上一交易日的可见 Au99.99 收盘价估算代理执行价。
- `train --params '{"train_mode":"backbone_finetune"}'` 启用主干微调。默认冻结主干并拟合收益校准。命令输出记录数据集、实验和模型路径。
- `backtest --params '{"run_id":"<实验 ID>","execution":"bank"}'` 检查 V1 证据。V1 使用数据准备时冻结的历史银行双边报价。授权行情源可以通过现有 `POST /api/v1/quotes` 录入民生双边报价，品种使用 `CMBC-JCJ`。采集到新的日线和真实报价后重新准备快照并训练。
- V0 通过后，将已导出的模型目录写入 `KRONOS_MODEL_DIR` 并启用 `KRONOS_SHADOW_ENABLED`。启用 `KRONOS_SYNTHETIC_ENABLED` 可在本地影子盘使用民生参考价合成报价。调度与手动触发共享同一套数据库幂等键。通过 `shadow-step` 手动检查执行，通过 `reconcile` 查询报告，使用 `reconcile --retry-shadow` 重新核对当天账务。Kronos 账本与现有模拟盘及实盘辅助账本独立。
- 默认在北京时间 16:30 冻结信号，在下一交易日 10:00–10:15 执行。交易日使用内置 XSHG 节假日日历及已观测的上金所历史日棒，银行时段由现有交易日历校验。部署前核对上金所和民生银行营业安排以及日历依赖覆盖年份。
- V1 和 V2 均通过后，核验账户和东八区执行窗口，再显式设置 `KRONOS_LIVE_ENABLED`、`KRONOS_LIVE_ACCOUNT` 和人工批准的最小交易克重。Kronos 实盘需先用 `POST /api/v1/kronos/live/reconciliation` 录入同账户官方流水与快照。用户在银行下单后，通过 `POST /api/v1/kronos/live/fills` 回填银行订单号、真实成交时间、价、量和费用，再对账。账户快照应与 Kronos 独立账本的初始资金及仓位一致。对账差异需人工核实并取得新的匹配报告，再运行 `resume shadow` 或 `resume live`。


## E11 主流程参数搜索与研究默认配置

主流程参数搜索针对 `POST /api/v1/models/fusion/pipeline` 对应的 E11 融合流水线，在单一 `kline_source` 与固定 `as_of` 行情快照上执行三折滚动验证（40%/50%/60% 训练截止，按全局最大持有期隔离）与独立 30% 留出集单次验收：

```bash
OMP_NUM_THREADS=1 uv run python -m src.apps.clis.fusion_pipeline_search \
  --instrument-id SGE_AU9999 \
  --kline-product SGE-Au99.99 \
  --kline-interval day \
  --kline-source sge_daily \
  --as-of 2026-11-26T07:30:00Z
```

- **报告落盘与退出码**：搜索报告原子写入 `DATA_DIR/fusion_pipeline_search/<run_id>.json`。通过留出集验收返回 `0`，数据不足或无合格候选返回 `2`，执行异常返回 `1`。
- **推荐报告配置**：在 `.env` 的融合模型配置块设置 `FUSION_PIPELINE_PRESET_REPORTS=["<run_id>"]`（默认 `[]`）。启动时校验报告版本、留出验收状态、路径与作用域，每个 `(instrument_id, kline_product, kline_interval)` 仅允许绑定一份报告。
- **默认值与两种实验模式**：
  - `GET /api/v1/models/fusion/pipeline/defaults` 按标的、品种与周期返回已验收推荐参数（`source="preset_report"`）或内置默认研究参数（`source="builtin_default"`）及原因说明，前端「研究 → 模型注册与热切换」自动读取预填。
  - `evaluation_mode="research"`：锁定 `kline_source` 与带时区的 `as_of`，严格校验 `available_at`（缺失、早于 `bar_time` 或随 `bar_time` 倒退直接报错），仅使用临时目录执行无持久化副作用复盘，禁止 `auto_promote=true`。
  - `evaluation_mode="registered"`：保留原有训练、写入 `factor_snapshots` / `model_registry` / `experiment_runs` 与可选自动晋升流程。
- **数据不足处理**：若标的历史数据缺失可信 `available_at` 或样本量不足以完成隔离切分，搜索记录 `status="insufficient_data"` 与具体原因；未配置匹配报告的标的（如缺少历史可用时间的积存金）保持内置研究默认值，前端明确提示原因。

### 日内同日平仓研究搜索（V0 代理价与 V1 银行双边报价）

针对分钟级（`m15` / `m60`）同日平仓策略优化，可通过 `--intraday-mode` 启用独立日内研究路径（默认关闭，不写入线上 Champion、生产账本或线上预设目录）：

```bash
# V0 代理研究证据（显式关闭底座因子，按完整交易日切分三折 + 尾部 30% 留出 + 压力测试）
OMP_NUM_THREADS=1 uv run python -m src.apps.clis.fusion_pipeline_search \
  --instrument-id CZBANK_GOLD \
  --kline-product WG-JDAU \
  --kline-interval m15 \
  --kline-source jd_sim_kline \
  --as-of 2026-11-26T07:30:00Z \
  --intraday-mode \
  --execution-mode proxy_v0

# V1 银行双边报价复验（仅接收同标的、授权来源、真实非合成、正常、可交易且未陈旧的 QuoteRaw）
OMP_NUM_THREADS=1 uv run python -m src.apps.clis.fusion_pipeline_search \
  --instrument-id CZBANK_GOLD \
  --kline-product WG-JDAU \
  --kline-interval m15 \
  --kline-source jd_sim_kline \
  --as-of 2026-11-26T07:30:00Z \
  --intraday-mode \
  --execution-mode bank_quote_v1 \
  --quote-product-code CZBANK_GOLD \
  --quote-source-id czbank_rfq
```

- **数据与时间语义要求**：首轮研究门槛默认 60 个合格交易日（自动剔除闭市日、未结束交易日及覆盖不足日期）、单验证折至少 5 笔往返且覆盖 3 个交易日、留出集至少 15 笔且覆盖 10 个交易日（可通过 CLI 参数调整）。费率有效区间断裂、批量回填缺失逐柱真实 `available_at` 或缺少真实双边报价时直接返回 `insufficient_data`（退出码 `2`），严禁用合成报价替代 V1 数据。
- **隔离快照准备、授权声明与只读预检**：
  - 所有真实研究均通过 `DATA_DIR=<隔离研究目录>` 与线上目录隔离，预先准备已执行 `PRAGMA wal_checkpoint(TRUNCATE)` 并关闭写入连接的独立 SQLite 快照，包含授权 K 线、持久化于 `instruments` 表的完整冻结产品费率/交易规则/开闭市交易日历，以及（V1 所需的）真实非合成银行双边报价。
  - V1 模式（`--execution-mode bank_quote_v1`）必须在 SQLite 同目录（`<DATA_DIR>/snapshot_manifest.json`）提供授权快照映射声明，缺失或与请求冲突将在预占前拒绝。最小合法声明示例（由授权数据提供方随快照一并交付）：
    ```json
    {
      "snapshot_id": "czbank_m15_v1_202611",
      "instrument_id": "CZBANK_GOLD",
      "currency": "CNY",
      "unit": "g",
      "allow_short": false,
      "kline_product": "WG-JDAU",
      "kline_source": "authorized_m15_kline",
      "kline_interval": "m15",
      "quote_product_code": "CZBANK_GOLD",
      "quote_source_id": "authorized_czbank_rfq"
    }
    ```
  - 先运行 `--preflight-only` 执行严格只读预检（在构造任何可写仓储前分流至 `mode=ro&immutable=1` 只读连接；遇未合并 WAL/SHM 侧文件、缺表、损坏产品配置/登记、缺少显式冻结费率/开闭市规则或缺少授权声明时返回结构化缺项；不建库、不建表、不改权限、不写 WAL/SHM、不触发 JSONL 同步、不创建 `_registry.lock` 或输出目录，也不加载权重或打开任何历史留出报告），仅查登记元数据输出 `evaluation_status`（`planned` / `reusable_consumed` / `blocked`）、`snapshot_id`、`authorized_mapping_digest`、合格交易日数、拟用三折与留出边界、`earliest_allowed_base_cutoff`、预热柱数、估算推理锚点数、按日 V1 RFQ 覆盖缺口与冻结资产证据（就绪返回 `0`，缺失快照或任何缺项返回 `2`）。
  - 若缺少截止早于最早锚点的 `m15` LoRA 底座对，可在同一隔离 `DATA_DIR` 下执行 `uv run --extra kronos python -m src.apps.clis.train_universal_base --cutoff <earliest_allowed_base_cutoff> --products <product> --intervals m15 --families timesfm kronos --kline-source <source> --seed 42` 离线补训（不依赖线上 `RuntimeDependencies`）；严格日内路径在预检、实际加载与缓存命中前均共用全字节 SHA256 冻结资产核验（TimesFM 校验自包含合并检查点与训练主干血缘，Kronos 校验 LoRA 检查点并强制绑定冻结源码与分词器完整字节，严禁继承活动资产）。
- **双底座四组配对与报告字段**：启用 `--enable-base-models` 时预算至少为 4（默认 24），阶段 0 使用同一固定 E11 参数与验证折完成 `tabular_only` / `timesfm_only` / `kronos_only` / `both_bases` 四组对照。报告原子写入 `DATA_DIR/fusion_pipeline_search/intraday/`（可通过 `--output-dir` 变更报告输出位置，但留出登记仍固定共享 `DATA_DIR/fusion_pipeline_search/intraday/_registry.json`），包含 `data_evidence`、`intraday_evidence`、`frozen_base_models`（含加载模式、LoRA SHA256、主干/源码/分词器完整摘要与 `is_retrospective_replay`）、`paired_ablation_summary`、`model_integration_signed_off`（使用 `--no-require-interval-training-evidence` 仅作兼容诊断，不签收）、逐折实际有限模型锚点/覆盖率与相对纯表格差值、`holdout` 与压力测试结果、`request_fingerprint` 与 `input_fingerprint`。日内报告不得配置到 `FUSION_PIPELINE_PRESET_REPORTS` 作为线上预设加载。
- **连续复评、跨进程预占、跨目录恢复与原路径复盘**：首次进入留出前通过跨进程文件锁原子校验重叠并预占区间（登记记录预定 `report_path`），报告原子落盘并回读终盘文件核验身份后才完成登记；若报告已发布但登记写入中断，从另一 `--output-dir` 重试可直接按原路径核验恢复原运行并复用实际路径（无需重跑候选），而仅存预占、报告损坏或身份不符时保留窗口占用并给出明确诊断；未进入留出的拒绝或数据不足报告不消耗窗口；新增至少 20 个未验收合格交易日后自动推进至互不重叠的新留出区间。通过 `FullPipelineExperimentService`（注入隔离 `search_repo` 与 `quote_repo` 并指定 `preset_run_id` 与可选 `replay_fold_index`）可按登记中的实际报告原路径加载，严格复盘标的、品种、来源、行情哈希、冻结 V1 报价池哈希（`query_frozen_pit_series`）与冻结底座身份。退出码保持一致：预检就绪或推荐通过返回 `0`，明确标识 `insufficient_data` 或 `rejected` 返回 `2`，参数错误、依赖或推理异常返回 `1`。
