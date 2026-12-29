"""
DocuMind AI - Invoice Items Module
Finds what was bought: each item with its quantity, price and amount.

A table on a scan is easy to misread, so the items are only shown if they are
proven: their amounts must add up to the subtotal or the total on the page.
"""

import re
from decimal import Decimal
from typing import Dict, List, Optional

from .budget import Row, Table

# A row with one of these names is a sum, and not an item
_SUM = re.compile(r"\b(?:sub\s*-?\s*)?tota+[l1]e?s?\b|\bbalance\b|\bamount due\b|\bcarried\b|कुल|మొత్తం", re.IGNORECASE)

# Smaller sums, such as 1 + 1 = 2, can be right by chance
_MIN_SUM = 10


def _count_and_price(row: Row) -> Optional[tuple]:
    """The quantity and the price of a row, if they multiply to its amount."""
    amount, others = row.cells[-1].amount, [cell.amount for cell in row.cells[:-1]]
    for i, count in enumerate(others):
        for price in others[i + 1:]:
            if abs(count * price - amount) < Decimal("0.01"):
                return count, price
    return None


def find_items(table: Table, total: Optional[Decimal] = None) -> List[Dict[str, str]]:
    """Find the items of an invoice, or nothing if they don't add up.

    Args:
        table: The page, read by budget.read_table().
        total: The total of the invoice, if it is known.
    """
    rows = [row for row in table.rows if row.cells]
    best: List[Row] = []
    for end, row in enumerate(rows):
        wanted = row.cells[-1].amount
        if wanted < _MIN_SUM or (total is not None and not total / 2 <= wanted <= total):
            continue
        added, chosen = Decimal(0), []
        for candidate in reversed(rows[:end]):
            if _SUM.search(candidate.name):
                break  # a sum of its own, so the items above it are already counted
            added += candidate.cells[-1].amount
            chosen.insert(0, candidate)
            if added == wanted:
                break
        enough = len(chosen) > 1 or (len(chosen) == 1 and _SUM.search(row.name) and _count_and_price(chosen[0]))
        named = sum(bool(re.search(r"[^\W\d_]{2}", item.name)) for item in chosen)
        if added == wanted and enough and named > len(chosen) / 2 and len(chosen) > len(best):
            best = chosen

    items = []
    for row in best:
        item = {"item": row.name or "?", "quantity": "", "price": "", "amount": table.show(row.cells[-1].amount)}
        found = _count_and_price(row)
        if found:
            item["quantity"], item["price"] = (table.show(value.normalize() + 0 if i == 0 else value) for i, value in enumerate(found))
        items.append(item)
    return items
