from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from logger import logger

# 自定义异常类
class ConfigError(Exception):
    """配置错误异常"""
    pass

class AgentExecutionError(Exception):
    """Agent执行过程中的异常"""
    pass

# 全局异常处理器
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"未捕获的异常: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "服务器内部错误",
            "detail": str(exc)
        }
    )

async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP异常: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail,
            "detail": exc.detail
        }
    )

async def agent_execution_handler(request: Request, exc: AgentExecutionError):
    logger.error(f"Agent执行异常: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Agent执行失败",
            "detail": str(exc)
        }
    )

async def config_error_handler(request: Request, exc: ConfigError):
    logger.error(f"配置错误: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=400,
        content={
            "status": "error",
            "message": "配置错误",
            "detail": str(exc)
        }
    )