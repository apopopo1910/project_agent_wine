
from dataclasses import dataclass
from typing import Callable
from time import perf_counter

from pydantic import BaseModel, ValidationError

from models.schemas import (
    ToolCall,
    ToolResult,

    WineSearchInput,
    WineSearchOutput,
    WineDetailsInput,
    WineOutput,
    DishSearchInput,
    DishSearchOutput,

    StockCheckInput,
    StockCheckOutput,
    LowStockInput,
    LowStockOutput,
    MaturityInput,
    MaturityOutput,
    MarginInput,
    MarginOutput,

    SupplierDetailsInput,
    SupplierOutput,
    RestockPlanInput,
    RestockPlanOutput,
    PurchaseOrderInput,
    PurchaseOrderOutput
)

from tools.wine_tools import (
    search_wines,
    get_wine_details,
    get_dish_details
)

from tools.inventory_tools import (
    check_stock,
    get_low_stock_wines,
    get_maturity_alerts,
    calculate_margin
)

from tools.supplier_tools import (
    get_supplier_details,
    prepare_restock_plan,
    create_purchase_order
)


# ==========================================
# TOOL DEFINITION
# ==========================================

@dataclass(frozen=True)
class ToolDefinition:

    name: str
    description: str

    function: Callable

    input_schema: type[BaseModel]
    output_schema: type[BaseModel]

    read_only: bool = True


# ==========================================
# TOOL REGISTRY
# ==========================================

class ToolRegistry:

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}


    # Register a new tool
    def register(self, tool: ToolDefinition):

        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered."
            )

        self._tools[tool.name] = tool


    # Retrieve a registered tool
    def get_tool(self, name: str) -> ToolDefinition:

        if name not in self._tools:
            raise LookupError(
                f"Unknown tool: {name}"
            )

        return self._tools[name]


    # List registered tools
    def list_tools(self) -> list[str]:

        return list(self._tools.keys())


    # Generate tool definitions for the LLM
    def get_tool_specs(
        self,
        allowed_tools: set[str],
        allow_write: bool = False
    ) -> list[dict]:

        specs = []

        for tool in self._tools.values():

            if tool.name not in allowed_tools:
                continue

            if not tool.read_only and not allow_write:
                continue

            specs.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": (
                        tool.input_schema.model_json_schema()
                    )
                }
            })

        return specs


    # Execute a tool safely
    def execute(
        self,
        call: ToolCall,
        allowed_tools: set[str],
        allow_write: bool = False
    ) -> ToolResult:

        start_time = perf_counter()

        stage = "lookup"

        try:

            # 1. Check tool existence
            tool = self.get_tool(call.tool_name)

            # 2. Check permissions
            stage = "permission"

            if tool.name not in allowed_tools:
                raise PermissionError(
                    f"Tool '{tool.name}' is not allowed."
                )

            if not tool.read_only and not allow_write:
                raise PermissionError(
                    f"Write access denied for '{tool.name}'."
                )

            # 3. Validate input
            stage = "input_validation"

            validated_input = (
                tool.input_schema.model_validate(
                    call.arguments
                )
            )

            # 4. Execute the tool
            stage = "execution"

            raw_output = tool.function(validated_input)

            # 5. Validate output
            stage = "output_validation"

            if isinstance(raw_output, BaseModel):
                raw_output = raw_output.model_dump()

            validated_output = (
                tool.output_schema.model_validate(raw_output)
            )

            return ToolResult(
                tool_name=call.tool_name,
                success=True,
                data=validated_output.model_dump(mode="json"),
                execution_time_ms=(
                    perf_counter() - start_time
                ) * 1000
            )

        except ValidationError as error:

            return ToolResult(
                tool_name=call.tool_name,
                success=False,
                error_type=stage,
                error_message=str(error),
                execution_time_ms=(
                    perf_counter() - start_time
                ) * 1000
            )

        except Exception as error:

            return ToolResult(
                tool_name=call.tool_name,
                success=False,
                error_type=type(error).__name__,
                error_message=str(error),
                execution_time_ms=(
                    perf_counter() - start_time
                ) * 1000
            )


# ==========================================
# REGISTER ALL DOMAIN TOOLS
# ==========================================

def build_tool_registry() -> ToolRegistry:

    registry = ToolRegistry()

    # Wine tools

    registry.register(
        ToolDefinition(
            name="search_wines",
            description=(
                "Search wines by color, region, grape variety, "
                "price, body, acidity, sweetness and availability."
            ),
            function=search_wines,
            input_schema=WineSearchInput,
            output_schema=WineSearchOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="get_wine_details",
            description=(
                "Retrieve detailed information about a wine "
                "using its unique wine ID."
            ),
            function=get_wine_details,
            input_schema=WineDetailsInput,
            output_schema=WineOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="get_dish_details",
            description=(
                "Search the restaurant menu by full or partial "
                "dish name."
            ),
            function=get_dish_details,
            input_schema=DishSearchInput,
            output_schema=DishSearchOutput
        )
    )

    # Inventory tools

    registry.register(
        ToolDefinition(
            name="check_stock",
            description=(
                "Check current stock, minimum stock, target stock "
                "and recommended restocking quantity for a wine."
            ),
            function=check_stock,
            input_schema=StockCheckInput,
            output_schema=StockCheckOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="get_low_stock_wines",
            description=(
                "Identify wines that have reached their "
                "minimum stock level or are out of stock."
            ),
            function=get_low_stock_wines,
            input_schema=LowStockInput,
            output_schema=LowStockOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="get_maturity_alerts",
            description=(
                "Identify available wines approaching or past "
                "the end of their optimal drinking window."
            ),
            function=get_maturity_alerts,
            input_schema=MaturityInput,
            output_schema=MaturityOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="calculate_margin",
            description=(
                "Calculate gross profit, margin percentage, "
                "markup percentage and potential stock profit."
            ),
            function=calculate_margin,
            input_schema=MarginInput,
            output_schema=MarginOutput
        )
    )

    # Supplier tools

    registry.register(
        ToolDefinition(
            name="get_supplier_details",
            description=(
                "Retrieve supplier contact information "
                "and delivery time."
            ),
            function=get_supplier_details,
            input_schema=SupplierDetailsInput,
            output_schema=SupplierOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="prepare_restock_plan",
            description=(
                "Prepare a restocking plan grouped by supplier "
                "without creating or sending purchase orders."
            ),
            function=prepare_restock_plan,
            input_schema=RestockPlanInput,
            output_schema=RestockPlanOutput
        )
    )

    registry.register(
        ToolDefinition(
            name="create_purchase_order",
            description=(
                "Save a purchase order as a draft or as pending "
                "manager approval. Never send it to a supplier."
            ),
            function=create_purchase_order,
            input_schema=PurchaseOrderInput,
            output_schema=PurchaseOrderOutput,
            read_only=False
        )
    )

    return registry
