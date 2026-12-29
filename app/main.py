from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.bank import router as bank_router
from app.db import create_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    app.state.fired_faults = {}
    try:
        yield
    finally:
        await app.state.pool.close()


app = FastAPI(title="FaultLine", lifespan=lifespan)
app.include_router(bank_router)
