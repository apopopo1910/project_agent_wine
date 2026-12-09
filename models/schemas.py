
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict
from uuid import uuid4
from datetime import datetime, timezone

# ==========================================
# COMMON CONFIGURATION
# ==========================================

class ToolSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


WineColor = Literal["red", "white", "rosé", "sparkling"]
WineBody = Literal["light", "medium", "full"]
Acidity = Literal["low", "medium", "high"]
Tannins = Literal["none", "low", "medium", "high"]
Sweetness = Literal["dry", "off-dry", "sweet"]


# ==========================================
# WINE SEARCH - INPUT
# ==========================================

class WineSearchInput(ToolSchema):
    color: WineColor | None = None
    region: str | None = None
    grape_variety: str | None = None
    max_price: float | None = Field(default=None, gt=0)
    body: WineBody | None = None
    acidity: Acidity | None = None
    sweetness: Sweetness | None = None
    in_stock_only: bool = True
    limit: int = Field(default=20, ge=1, le=60)


# ==========================================
# WINE DETAILS - INPUT
# ==========================================

class WineDetailsInput(ToolSchema):
    wine_id: int = Field(gt=0)


# ==========================================
# WINE - OUTPUT
# ==========================================

class WineOutput(ToolSchema):
    wine_id: int = Field(gt=0)
    name: str
    producer: str
    country: str
    region: str
    appellation: str
    vintage: int
    color: WineColor
    grape_variety: str
    body: WineBody
    acidity: Acidity
    tannins: Tannins
    sweetness: Sweetness
    aromas: str
    purchase_price: float = Field(ge=0)
    selling_price: float = Field(ge=0)
    stock_quantity: int = Field(ge=0)
    min_stock: int = Field(ge=0)
    target_stock: int = Field(ge=0)
    drinking_window_start: int
    drinking_window_end: int
    supplier_id: int = Field(gt=0)


class WineSearchOutput(ToolSchema):
    wines: list[WineOutput]


# ==========================================
# DISH SEARCH - INPUT
# ==========================================

class DishSearchInput(ToolSchema):
    name: str = Field(min_length=2, max_length=150)


# ==========================================
# DISH - OUTPUT
# ==========================================

class DishOutput(ToolSchema):
    dish_id: int = Field(gt=0)
    name: str
    category: Literal[
        "starter",
        "fish",
        "meat",
        "vegetarian",
        "cheese",
        "dessert"
    ]
    ingredients: str
    sauce: str
    flavor_profile: str


class DishSearchOutput(ToolSchema):
    dishes: list[DishOutput]


# ==========================================
# INVENTORY - CHECK STOCK
# ==========================================

class StockCheckInput(ToolSchema):
    wine_id: int = Field(gt=0)


class StockCheckOutput(ToolSchema):
    wine_id: int
    name: str
    stock_quantity: int = Field(ge=0)
    min_stock: int = Field(ge=0)
    target_stock: int = Field(ge=0)

    status: Literal[
        "out_of_stock",
        "low_stock",
        "in_stock"
    ]

    recommended_quantity: int = Field(ge=0)


# ==========================================
# INVENTORY - LOW STOCK
# ==========================================

class LowStockInput(ToolSchema):
    include_out_of_stock: bool = True
    limit: int = Field(default=60, ge=1, le=60)


class LowStockOutput(ToolSchema):
    wines: list[StockCheckOutput]


# ==========================================
# INVENTORY - MATURITY ALERTS
# ==========================================

class MaturityInput(ToolSchema):
    reference_year: int | None = Field(
        default=None, ge=1900, le=2100
    )

    years_ahead: int = Field(default=1, ge=0, le=10)


class MaturityWineOutput(ToolSchema):
    wine_id: int
    name: str
    vintage: int
    stock_quantity: int = Field(gt=0)
    drinking_window_start: int
    drinking_window_end: int

    status: Literal[
        "past_optimal_window",
        "drink_now",
        "drink_soon"
    ]


class MaturityOutput(ToolSchema):
    reference_year: int
    wines: list[MaturityWineOutput]


# ==========================================
# INVENTORY - PROFIT MARGIN
# ==========================================

class MarginInput(ToolSchema):
    wine_id: int = Field(gt=0)


class MarginOutput(ToolSchema):
    wine_id: int
    name: str
    purchase_price: float = Field(ge=0)
    selling_price: float = Field(ge=0)
    stock_quantity: int = Field(ge=0)

    gross_profit: float
    margin_percentage: float | None
    markup_percentage: float | None
    potential_stock_profit: float


# ==========================================
# SUPPLIER - DETAILS
# ==========================================

class SupplierDetailsInput(ToolSchema):
    supplier_id: int = Field(gt=0)


class SupplierOutput(ToolSchema):
    supplier_id: int = Field(gt=0)
    name: str
    email: str | None
    delivery_days: int | None = Field(ge=0)


# ==========================================
# SUPPLIER - ORDER ITEMS
# ==========================================

class OrderItemInput(ToolSchema):
    wine_id: int = Field(gt=0)
    quantity: int = Field(gt=0, le=1000)


class OrderItemOutput(ToolSchema):
    wine_id: int
    name: str
    quantity: int = Field(gt=0)
    unit_cost: float = Field(ge=0)
    line_total: float = Field(ge=0)


# ==========================================
# SUPPLIER - RESTOCK PLAN
# ==========================================

class RestockPlanInput(ToolSchema):
    include_out_of_stock: bool = True


class SupplierOrderPlan(ToolSchema):
    supplier_id: int
    supplier_name: str
    items: list[OrderItemOutput]
    total_amount: float = Field(ge=0)
    approval_required: bool


class RestockPlanOutput(ToolSchema):
    orders: list[SupplierOrderPlan]
    total_amount: float = Field(ge=0)


# ==========================================
# SUPPLIER - PURCHASE ORDER
# ==========================================

class PurchaseOrderInput(ToolSchema):
    supplier_id: int = Field(gt=0)
    items: list[OrderItemInput] = Field(
        min_length=1, max_length=60
    )


class PurchaseOrderOutput(SupplierOrderPlan):
    order_id: int
    created_at: str

    status: Literal[
        "draft",
        "pending_approval"
    ]
# ==========================================
# TOOL REGISTRY - TOOL CALL
# ==========================================

class ToolCall(ToolSchema):
    tool_name: str = Field(min_length=1)
    arguments: dict = Field(default_factory=dict)


# ==========================================
# TOOL REGISTRY - TOOL RESULT
# ==========================================

class ToolResult(ToolSchema):
    tool_name: str
    success: bool

    data: dict | None = None

    error_type: str | None = None
    error_message: str | None = None

    execution_time_ms: float = Field(ge=0)


# ==========================================
# SKILL ROUTING
# ==========================================

class SkillRoutingOutput(ToolSchema):

    status: Literal[
        "selected",
        "clarification_required",
        "out_of_scope"
    ]

    skill: str | None = None

    reason: str

    clarification_question: str | None = None



# ==========================================
# PERSISTENT STATE - TASK STATUS
# ==========================================

TaskStatus = Literal[
    "created",
    "running",
    "waiting_clarification",
    "waiting_approval",
    "completed",
    "failed",
    "rejected"
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ==========================================
# PERSISTENT STATE - TASK CONTEXT
# ==========================================

class TaskContext(ToolSchema):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    messages: list[dict] = Field(
        default_factory=list
    )

    tool_results: list[ToolResult] = Field(
        default_factory=list
    )

    tool_call_count: int = Field(default=0, ge=0)

    iteration_count: int = Field(default=0, ge=0)

    clarification_question: str | None = None

    pending_order_ids: list[int] = Field(
        default_factory=list
    )

    final_response: str | None = None

    error_message: str | None = None


# ==========================================
# PERSISTENT STATE - TASK STATE
# ==========================================

class TaskState(ToolSchema):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    task_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    session_id: str = Field(min_length=1)

    request: str = Field(min_length=1)

    skill: str | None = None

    status: TaskStatus = "created"

    context: TaskContext = Field(
        default_factory=TaskContext
    )

    retry_count: int = Field(default=0, ge=0)

    created_at: str = Field(default_factory=utc_now)

    updated_at: str = Field(default_factory=utc_now)
