
from dataclasses import dataclass

from harness.tool_registry import ToolRegistry


# ==========================================
# SKILL DEFINITION
# ==========================================

@dataclass(frozen=True)
class SkillDefinition:

    name: str
    description: str
    instructions: str

    allowed_tools: frozenset[str]

    examples: tuple[str, ...]

    allow_write: bool = False


# ==========================================
# SKILL REGISTRY
# ==========================================

class SkillRegistry:

    def __init__(self, tool_registry: ToolRegistry):

        self._skills: dict[str, SkillDefinition] = {}

        self._tool_registry = tool_registry


    # Register a skill
    def register(self, skill: SkillDefinition):

        if skill.name in self._skills:
            raise ValueError(
                f"Skill '{skill.name}' is already registered."
            )

        # Check that all required tools exist
        registered_tools = set(
            self._tool_registry.list_tools()
        )

        unknown_tools = (
            skill.allowed_tools - registered_tools
        )

        if unknown_tools:
            raise ValueError(
                f"Skill '{skill.name}' references "
                f"unknown tools: {sorted(unknown_tools)}"
            )

        # Check write permissions consistency
        for name in skill.allowed_tools:

            tool = self._tool_registry.get_tool(name)

            if not tool.read_only and not skill.allow_write:

                raise ValueError(
                    f"Skill '{skill.name}' cannot use "
                    f"write tool '{name}'."
                )

        self._skills[skill.name] = skill


    # Retrieve a skill
    def get_skill(self, name: str) -> SkillDefinition:

        if name not in self._skills:
            raise LookupError(
                f"Unknown skill: {name}"
            )

        return self._skills[name]


    # List registered skills
    def list_skills(self) -> list[str]:

        return list(self._skills.keys())


    # Generate skill descriptions for the LLM
    def get_skill_specs(self) -> list[dict]:

        return [
            {
                "name": skill.name,
                "description": skill.description,
                "examples": list(skill.examples)
            }
            for skill in self._skills.values()
        ]


    # Retrieve available tools for a selected skill
    def get_skill_tools(
        self,
        skill_name: str,
        write_authorized: bool = False
    ) -> list[dict]:

        skill = self.get_skill(skill_name)

        return self._tool_registry.get_tool_specs(
            allowed_tools=set(skill.allowed_tools),
            allow_write=(
                skill.allow_write and write_authorized
            )
        )


# ==========================================
# REGISTER ALL DOMAIN SKILLS
# ==========================================

def build_skill_registry(
    tool_registry: ToolRegistry
) -> SkillRegistry:

    from skills.wine_pairing import WINE_PAIRING_SKILL
    from skills.inventory import INVENTORY_SKILL
    from skills.supplier_order import SUPPLIER_ORDER_SKILL

    registry = SkillRegistry(tool_registry)

    registry.register(WINE_PAIRING_SKILL)
    registry.register(INVENTORY_SKILL)
    registry.register(SUPPLIER_ORDER_SKILL)

    return registry
