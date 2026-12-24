"""Opens a Snowpark session: the local emulator by default, or a Snowflake account when one is configured.

SNOWGAUGE_SNOWFLAKE=1 with SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD (a programmatic access token works),
SNOWFLAKE_ROLE, SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE and SNOWFLAKE_SCHEMA.
"""

import logging
import os
from functools import lru_cache

from snowflake.snowpark import Session

from ..world.tables import marts, tables

PARAMETERS = ("account", "user", "password", "role", "warehouse", "database", "schema")


def uses_account() -> bool:
    return os.environ.get("SNOWGAUGE_SNOWFLAKE") == "1"


def load(session: Session) -> dict[str, int]:
    """Creates the raw tables and the marts. Runs once per local session, or once for an account."""
    counts = {}
    for name, frame in {**tables(), **marts()}.items():
        session.create_dataframe(frame).write.save_as_table(name, mode="overwrite")
        counts[name] = len(frame)
    return counts


@lru_cache(maxsize=1)
def session() -> Session:
    if uses_account():
        settings = {name: os.environ[f"SNOWFLAKE_{name.upper()}"] for name in PARAMETERS}
        return Session.builder.configs(settings).create()
    logging.getLogger("snowflake.snowpark").setLevel(logging.ERROR)
    local = Session.builder.config("local_testing", True).create()
    load(local)
    return local
