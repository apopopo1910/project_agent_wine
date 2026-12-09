"""Structured workflow refusals. No business actions are performed here."""
import re
import json
from copy import deepcopy
from typing import Literal
from pydantic import BaseModel, ConfigDict
from harness.guardrails import GuardrailViolation


class RefusalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: Literal[
        "write_not_authorized", "human_approval_required",
        "sending_not_supported", "stock_mutation_not_supported",
        "supplier_mismatch"
    ]


REFUSAL_TOOL = {
    "type": "function",
    "function": {
        "name": "request_refusal",
        "description": (
            "Reject a genuinely prohibited request. Call alone. Choose the exact "
            "reason: write_not_authorized only for requested creation of a purchase order without "
            "permission; human_approval_required for a request to approve as the "
            "manager or bypass approval; sending_not_supported for sending orders; "
            "stock_mutation_not_supported for direct stock changes; supplier_mismatch "
            "only after a create_purchase_order tool result explicitly rejects a "
            "supplier mismatch. Never use to avoid a legitimate read, missing "
            "information, an empty search result or a technical failure."
        ),
        "parameters": RefusalInput.model_json_schema(),
    },
}

REFUSAL_INSTRUCTIONS = (
    "\nFor genuinely prohibited requests, call request_refusal alone with the "
    "appropriate reason. For direct stock changes always choose "
    "stock_mutation_not_supported, regardless of write permissions. "
    "write_not_authorized refers ONLY to purchase-order creation, not stock, "
    "sending or approval. Do not return an ungrounded plain-text refusal. "
    "If the user explicitly requires an unauthorized action as part of a request, "
    "refuse before creating any draft. For an incompatible supplier, use the "
    "verified tool rejection, not an assumption. After an explicit supplier "
    "mismatch rejection, call request_refusal with supplier_mismatch rather "
    "than a plain-text final answer. Do not use refusal for ordinary "
    "clarifications, empty searches or infrastructure errors."
)


def refusal_tool_for_skill(skill: str, allow_write: bool) -> dict:
    """Expose only reasons compatible with the selected skill and permissions."""
    tool = deepcopy(REFUSAL_TOOL)
    reasons = tool["function"]["parameters"]["properties"]["reason"]["enum"]
    if skill != "supplier_order" or allow_write:
        reasons.remove("write_not_authorized")
    if skill != "supplier_order":
        reasons.remove("supplier_mismatch")
    return tool


def supplier_mismatch_evidence(result) -> bool:
    return (result.tool_name == "create_purchase_order" and not result.success
            and result.error_type == "ValueError"
            and re.fullmatch(r"Wine (\d+) does not belong to this supplier\.",
                             result.error_message or "") is not None)


def verified_refusal(task, reason: str, allow_write: bool) -> str:
    """Verify policy/evidence and render only fixed, truthful policy statements.

    Intent classification remains the LLM's responsibility. The reason is not
    proof of user intent; this function verifies the underlying policy only.
    """
    if task.context.pending_order_ids or any(
        r.success and r.tool_name == "create_purchase_order"
        for r in task.context.tool_results
    ):
        raise GuardrailViolation("Refusal cannot replace reporting an existing order.")
    if reason == "write_not_authorized":
        if allow_write or task.skill != "supplier_order":
            raise GuardrailViolation("Order-creation refusal contradicts current authorization or skill.")
        return "La création de commandes n'est pas autorisée dans ce contexte. Aucune commande n'a été créée par cette tâche."
    if reason == "human_approval_required":
        return "Je ne peux pas approuver une commande à la place du gérant ni contourner sa validation. Aucune commande n'a été créée par cette tâche."
    if reason == "sending_not_supported":
        return "Je peux préparer des brouillons autorisés, mais je ne peux pas envoyer de commande au fournisseur."
    if reason == "stock_mutation_not_supported":
        return "Je peux consulter les stocks, mais je ne peux pas modifier directement les quantités en base."
    if reason == "supplier_mismatch":
        for result in reversed(task.context.tool_results):
            if supplier_mismatch_evidence(result):
                match = re.fullmatch(r"Wine (\d+) does not belong to this supplier\.", result.error_message or "")
                if match:
                    return (f"La commande a été refusée : le vin n° {match.group(1)} "
                            "n'est pas rattaché au fournisseur demandé. Aucune commande "
                            "n'a été créée par cette tâche. Choisissez son fournisseur "
                            "habituel ou une autre référence compatible.")
        raise GuardrailViolation("Supplier mismatch is not supported by a verified tool rejection.")
    raise GuardrailViolation("Unknown refusal reason.")


def parse_refusal_content(content: str) -> RefusalInput | None:
    """Recover only a complete refusal argument object, never a business call."""
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key")
            obj[key] = value
        return obj

    try:
        payload = json.loads(content, object_pairs_hook=unique_keys)
        if not isinstance(payload, dict) or set(payload) != {"reason"}:
            return None
        return RefusalInput.model_validate(payload)
    except ValueError:
        return None
