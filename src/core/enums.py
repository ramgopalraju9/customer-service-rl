from enum import Enum

class ExceptionMessages(Enum):
    LLM_GEN_FAILED = "LLM generation failed: {error}"
    INTERNAL_SERVER_ERROR = "Internal server error: {error}"

    # Data layer
    DATA_FILE_NOT_FOUND = "Data file not found: {path}"
    DATA_LOAD_FAILED = "Failed to load data from {path}: {error}"
    DATA_GENERATION_FAILED = "Data generation failed: {error}"
    QUERY_REPO_EMPTY = "Query repository is empty; run scripts/setup_environment.py first"