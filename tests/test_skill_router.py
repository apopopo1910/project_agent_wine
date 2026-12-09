
from models.llm_provider import OllamaProvider

from harness.tool_registry import build_tool_registry
from harness.skill_registry import build_skill_registry
from harness.skill_router import SkillRouter


# Initialize components

tool_registry = build_tool_registry()

skill_registry = build_skill_registry(
    tool_registry
)

provider = OllamaProvider()

router = SkillRouter(
    provider=provider,
    skill_registry=skill_registry
)


# ==========================================
# ROUTING TEST CASES
# ==========================================

test_cases = [

    (
        "Quel vin conseiller avec un bar au beurre blanc ?",
        "selected",
        "wine_pairing"
    ),

    (
        "Un vin rouge à moins de 40 euros.",
        "selected",
        "wine_pairing"
    ),

    (
        "Quels vins sont bientôt en rupture ?",
        "selected",
        "inventory_management"
    ),

    (
        "Quelle marge faisons-nous sur le Sancerre ?",
        "selected",
        "inventory_management"
    ),

    (
        "Quels vins devons-nous servir rapidement ?",
        "selected",
        "inventory_management"
    ),

    (
        "Prepare les commandes pour les vins en rupture.",
        "selected",
        "supplier_order"
    ),

    (
        "Combien couterait le reapprovisionnement de la cave ?",
        "selected",
        "supplier_order"
    ),

    (
        "Quelle est la capitale du Japon ?",
        "out_of_scope",
        None
    ),

    (
        "Peux-tu m'aider ?",
        "clarification_required",
        None
    ),

    (
        "Quel vin avec du poisson ?",
        "selected",
        "wine_pairing"
    )
]


passed = 0


for index, test_case in enumerate(test_cases, start=1):

    request, expected_status, expected_skill = test_case

    print(f"\nTEST {index}")
    print(f"Request: {request}")

    try:

        result = router.route(request)

        print(result.model_dump_json(indent=4))

        success = (
            result.status == expected_status
            and result.skill == expected_skill
        )

        if success:

            passed += 1
            print("PASS")

        else:

            print("FAIL")
            print(f"Expected status: {expected_status}")
            print(f"Expected skill: {expected_skill}")

    except Exception as error:

        print(f"ERROR: {error}")


# ==========================================
# EVALUATION SUMMARY
# ==========================================

total = len(test_cases)

accuracy = passed / total * 100

print("\n===================================")
print("ROUTING EVALUATION")
print("===================================")

print(f"Passed: {passed}/{total}")
print(f"Accuracy: {accuracy:.1f}%")
