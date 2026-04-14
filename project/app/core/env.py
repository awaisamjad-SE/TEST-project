import os

def is_serverless() -> bool:
    return os.getenv("IS_SERVERLESS", "false").lower() == "true"
