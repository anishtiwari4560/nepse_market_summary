import os
import snowflake.connector

def get_snowflake_connection():
    account = os.getenv("SNOWFLAKE_ACCOUNT")
    user = os.getenv("SNOWFLAKE_USER")
    password = os.getenv("SNOWFLAKE_PASSWORD")

    # Debug check to identify missing keys
    missing_vars = []
    if not account: missing_vars.append("SNOWFLAKE_ACCOUNT")
    if not user: missing_vars.append("SNOWFLAKE_USER")
    if not password: missing_vars.append("SNOWFLAKE_PASSWORD")

    if missing_vars:
        raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")

    return snowflake.connector.connect(
        user=user,
        password=password,
        account=account,
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database=os.getenv("SNOWFLAKE_DATABASE"),
        schema=os.getenv("SNOWFLAKE_SCHEMA")
    )
