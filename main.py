from contextlib import asynccontextmanager

from src.runtime.bootstrap import RuntimeBootstrap

RuntimeBootstrap.prepare_native_runtime()

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from src.apps.clis.__main__ import QuantCLI
from src.apps.https.dependencies import validation_error
from src.apps.https.health import router as health_router
from src.apps.https.v1 import api_v1_router
from src.apps.https.web_ui import router as web_ui_router
from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.runtime.dependencies import RuntimeDependencies
from src.runtime.middleware import RequestLoggingMiddleware

settings = Settings()
LogManager.configure(
    level="DEBUG" if settings.debug and settings.log_level.upper() == "INFO" else settings.log_level,
    json_format=settings.log_json,
)
logger = LogManager.get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """随应用启停京东采集和授权检查，并释放异步连接。"""
    logger.info("应用生命周期启动 name=%s debug=%s", settings.name, settings.debug)
    owned = application.state.runtime is None
    if owned:
        application.state.runtime = RuntimeDependencies(settings)
    runtime: RuntimeDependencies = application.state.runtime
    try:
        async with runtime.background_collection(), runtime.gold_unified_consumer():
            logger.info("应用已就绪，开始提供服务")
            yield
    finally:
        logger.info("应用开始关闭并释放运行时资源")
        try:
            await runtime.close()
        finally:
            if owned:
                application.state.runtime = None
        logger.info("应用关闭完成")


app = FastAPI(title=settings.name, lifespan=lifespan)
app.state.runtime = None
app.add_middleware(RequestLoggingMiddleware)
app.exception_handler(RequestValidationError)(validation_error)

app.include_router(health_router)
app.include_router(api_v1_router)
app.include_router(web_ui_router)

if __name__ == "__main__":
    QuantCLI.main()
