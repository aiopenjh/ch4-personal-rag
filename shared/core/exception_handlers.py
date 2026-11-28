from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse


def register_exception_handlers(app: FastAPI):
    def fail(status, code, message, errors=None):
        return JSONResponse(status_code=status, content=APIResponse.fail(
            code=code, message=message, errors=errors).model_dump(mode="json"))

    @app.exception_handler(SharedException)
    async def business_error(request: Request, exc: SharedException):
        return fail(exc.status_code, exc.error_code, exc.message, exc.errors)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        fields = {}
        for error in exc.errors():
            key = ".".join(str(x) for x in error["loc"] if x != "body")
            fields.setdefault(key or "non_field_errors", []).append(error["msg"])
        return fail(422, "REQUEST_VALIDATION_ERROR", "요청 입력값 검증에 실패했습니다.", fields)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return fail(exc.status_code, "HTTP_ERROR", "요청한 경로 또는 메서드를 확인하세요.")

    @app.exception_handler(Exception)
    async def system_error(request: Request, exc: Exception):
        get_logger(__name__).error("system_error path=%s type=%s", request.url.path, type(exc).__name__)
        return fail(500, "INTERNAL_SERVER_ERROR", "서버 내부 오류가 발생했습니다.")
