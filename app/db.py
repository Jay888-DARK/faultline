import asyncpg
from app.config import get_database_url


async def create_pool(dsn: str | None = None) -> asyncpg.Pool:
    """Create an asyncpg connection pool configured for Supabase transaction pooler."""
    return await asyncpg.create_pool(
        dsn or get_database_url(),
        min_size=1,
        max_size=5,
        statement_cache_size=0,
    )
