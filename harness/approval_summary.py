"""Deterministic summary of saved purchase orders at the approval checkpoint.

Uses validated, persisted tool results, never LLM text or a new business write.
This describes the creation-time snapshot, not subsequent approval decisions.
"""


def format_approval_summary(task, threshold: float) -> str:
    pending_ids = list(dict.fromkeys(task.context.pending_order_ids))
    pending_set = set(pending_ids)
    orders = {}
    failed_count = 0
    for result in task.context.tool_results:
        if result.tool_name != "create_purchase_order":
            continue
        if not result.success:
            failed_count += 1
            continue
        data = result.data or {}
        if "order_id" in data:
            orders[data["order_id"]] = data

    lines = ["Validation du gérant nécessaire.",
             f"Seuil d'approbation : {threshold:.2f} € (au-delà de ce montant par commande)."]
    # Pending orders first; also acknowledge drafts saved in the same task.
    display_ids = pending_ids + [oid for oid, data in orders.items()
                                if oid not in pending_set and data.get("status") == "draft"]
    for oid in display_ids:
        data = orders.get(oid)
        status = "en attente d'approbation" if oid in pending_set else "brouillon"
        lines.append(f"\nCommande n° {oid} — {status}")
        if data is None or data.get("status") != (
            "pending_approval" if oid in pending_set else "draft"
        ):
            lines.append("Détails vérifiés indisponibles. Consultez la commande enregistrée avant toute décision.")
            continue
        # Registry output validation guarantees these fields on successful calls.
        try:
            detail = [f"Fournisseur : {data['supplier_name']} (n° {data['supplier_id']})"]
            for item in data["items"]:
                detail.append(
                    f"- {item['name']} (vin n° {item['wine_id']}) : "
                    f"{item['quantity']} bouteille(s) × {item['unit_cost']:.2f} € "
                    f"= {item['line_total']:.2f} €"
                )
            detail.append(f"Montant total : {data['total_amount']:.2f} €")
        except (KeyError, TypeError, ValueError):
            # Keep the approval checkpoint usable even if old evidence is incomplete.
            lines.append("Détails vérifiés indisponibles. Consultez la commande enregistrée avant toute décision.")
        else:
            lines.extend(detail)
    if failed_count:
        lines.append(f"\n{failed_count} tentative(s) de création ont échoué. Ces tentatives ne sont pas présentées comme des commandes enregistrées.")
    lines.append("\nAucune commande n'a été envoyée au fournisseur.")
    return "\n".join(lines)
