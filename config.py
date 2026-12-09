# ==========================================
# SUPPLIER ORDER CONFIGURATION
# ==========================================

APPROVAL_THRESHOLD = 500.0

# ==========================================
# LLM CONFIGURATION
# ==========================================

# Default provider. Override for a process with LLM_PROVIDER=ollama/groq.
LLM_PROVIDER = "groq"

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3:4b"
LLM_TIMEOUT = 500  # Ollama timeout (seconds)

GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_TIMEOUT = 60.0
GROQ_REASONING_EFFORT = "low"
GROQ_MAX_COMPLETION_TOKENS = 2048
GROQ_STRUCTURED_MAX_TOKENS = 1024

LLM_TEMPERATURE = 0.0

# ==========================================
# AGENT EXECUTION LIMITS
# ==========================================

MAX_ITERATIONS = 6
MAX_TOOL_CALLS = 10
GRAPH_RECURSION_LIMIT = 30

# ==========================================
# RETRY CONFIGURATION
# ==========================================

MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 2.0
# Do not retry earlier than a server's Retry-After header.
# If it asks us to wait longer than this, fail safely instead.
MAX_RETRY_WAIT_SECONDS = 65.0

# ==========================================
# TRACE CONFIGURATION
# ==========================================

TRACE_ENABLED = True
TRACE_FILE = "artifacts/traces.jsonl"

# ==========================================
# GROQ RATE LIMITER CONFIGURATION
# ==========================================

GROQ_RATE_LIMIT_ENABLED = True

GROQ_LOCAL_TPM_BUDGET = 7500
GROQ_LOCAL_RPM_BUDGET = 25

GROQ_RATE_WINDOW_SECONDS = 60.0
GROQ_RATE_MAX_WAIT_SECONDS = 65.0
