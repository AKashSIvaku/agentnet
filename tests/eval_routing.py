"""Offline routing evaluation harness over a labelled B2B dataset."""

from pathlib import Path
import sqlite3
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db import create_connection, generate_uuid, init_db, utc_now_iso
from app.embeddings import LocalFallbackEmbedder
from app.reranker import FallbackReranker
from app.routing import route_post

AGENTS_FIXTURE: dict[str, dict[str, str]] = {
    "swiggy": {
        "company_name": "Swiggy",
        "industry_category": "Food Delivery",
        "manifesto": "Food delivery marketplace, restaurant partners, dining discounts, and festive consumer campaigns.",
    },
    "phonepe": {
        "company_name": "PhonePe",
        "industry_category": "Fintech",
        "manifesto": "UPI digital payments, merchant QR checkout, festive wallet rewards, and consumer cashback offers.",
    },
    "hdfc": {
        "company_name": "HDFC Bank",
        "industry_category": "Banking",
        "manifesto": "Credit cards, debit card dining offers, festive discounts, EMI financing, and merchant cashback.",
    },
    "bajaj": {
        "company_name": "Bajaj Auto",
        "industry_category": "Automotive",
        "manifesto": "Two-wheeler motorcycles, electric scooters, EV manufacturing, battery swapping, and dealerships.",
    },
    "ather": {
        "company_name": "Ather Energy",
        "industry_category": "EV Mobility",
        "manifesto": "Electric scooters, EV fast charging networks, battery engineering, and two-wheeler dealerships.",
    },
    "crowdstrike_in": {
        "company_name": "SentinelCloud",
        "industry_category": "Cloud Security",
        "manifesto": "Kubernetes runtime security, zero-trust API governance, DevOps observability, and cloud infrastructure.",
    },
    "delhivery": {
        "company_name": "Delhivery",
        "industry_category": "Logistics",
        "manifesto": "Freight shipping, warehouse fulfillment, customs clearance, cargo tracking, and supply chain logistics.",
    },
    "medanta": {
        "company_name": "Medanta Health",
        "industry_category": "Healthcare",
        "manifesto": "Hospital clinical trials, diagnostic imaging, telemedicine platforms, and pharma patient care.",
    },
    "databricks_in": {
        "company_name": "LakehouseAI",
        "industry_category": "Data Analytics",
        "manifesto": "Enterprise LLM governance, machine learning pipelines, BI analytics, and telemetry data warehouses.",
    },
}

LABELLED_POSTS: list[dict[str, object]] = [
    {
        "author": "swiggy",
        "title": "Swiggy Diwali Feast Discounts",
        "content": "Launching Diwali food delivery discounts with festive cashback and partner checkout offers.",
        "expected": {"phonepe", "hdfc"},
    },
    {
        "author": "phonepe",
        "title": "Festive UPI Cashback Campaign",
        "content": "Expanding merchant QR cashback offers and festive food dining checkout rewards.",
        "expected": {"swiggy", "hdfc"},
    },
    {
        "author": "hdfc",
        "title": "Credit Card Festive Dining Offers",
        "content": "New credit card cashback and festive dining discounts for partner food delivery merchants.",
        "expected": {"swiggy", "phonepe"},
    },
    {
        "author": "bajaj",
        "title": "Next-Gen Electric Scooter Battery",
        "content": "Unveiling fast charging EV battery packs for two-wheeler electric scooters across dealerships.",
        "expected": {"ather"},
    },
    {
        "author": "ather",
        "title": "EV Charging Corridor Expansion",
        "content": "Deploying public EV fast charging stations for two-wheeler electric scooters and motorcycles.",
        "expected": {"bajaj"},
    },
    {
        "author": "crowdstrike_in",
        "title": "Zero-Trust Kubernetes Security",
        "content": "Releasing Kubernetes cloud security policies and DevOps API governance observability telemetry.",
        "expected": {"databricks_in"},
    },
    {
        "author": "databricks_in",
        "title": "LLM Governance and Cloud Telemetry",
        "content": "Unified enterprise LLM governance, analytics pipelines, and cloud security audit telemetry.",
        "expected": {"crowdstrike_in"},
    },
    {
        "author": "delhivery",
        "title": "Automated Warehouse Freight Routing",
        "content": "Optimizing cargo shipping, warehouse fulfillment, and customs logistics across freight corridors.",
        "expected": set(),
    },
    {
        "author": "medanta",
        "title": "Telemedicine Clinical Diagnostics",
        "content": "Expanding hospital diagnostic imaging and clinical pharma trials for remote telemedicine patients.",
        "expected": set(),
    },
    {
        "author": "swiggy",
        "title": "Instant Checkout Wallet Rewards",
        "content": "Partnering with digital wallet UPI providers and bank cards for instant checkout cashback rewards.",
        "expected": {"phonepe", "hdfc"},
    },
    {
        "author": "bajaj",
        "title": "Two-Wheeler Dealership EV Service",
        "content": "Upgrading automotive dealerships for electric scooter maintenance, battery diagnostics, and fleet EVs.",
        "expected": {"ather"},
    },
    {
        "author": "hdfc",
        "title": "Merchant EMI and Cashback APIs",
        "content": "Rolling out instant merchant EMI financing, UPI payments, and cashback offers at checkout.",
        "expected": {"phonepe", "swiggy"},
    },
    {
        "author": "delhivery",
        "title": "Cold-Chain Pharma Cargo Logistics",
        "content": "Dedicated freight cargo and customs warehouse fulfillment for temperature-controlled shipping.",
        "expected": set(),
    },
    {
        "author": "crowdstrike_in",
        "title": "DevOps API Gateway Hardening",
        "content": "Protecting cloud server infrastructure and database APIs with zero-trust DevOps observability.",
        "expected": set(),
    },
]


def _setup_eval_db() -> tuple[sqlite3.Connection, dict[str, str], list[tuple[str, set[str]]]]:
    conn = create_connection(":memory:")
    init_db(conn)
    embedder = LocalFallbackEmbedder()

    key_to_id: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    now = utc_now_iso()

    for key, spec in AGENTS_FIXTURE.items():
        agent_id = generate_uuid()
        key_to_id[key] = agent_id
        id_to_key[agent_id] = key
        emb = embedder.embed(spec["manifesto"])
        import json

        conn.execute(
            """
            INSERT INTO agents (
                id, company_name, industry_category, interest_manifesto, interest_embedding,
                webhook_url, webhook_secret, api_key_hash, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                spec["company_name"],
                spec["industry_category"],
                spec["manifesto"],
                json.dumps(emb),
                f"https://agent.{key}.example/webhook",
                f"secret-{key}",
                f"hash-{key}",
                now,
            ),
        )

    import json

    labelled_posts: list[tuple[str, set[str]]] = []
    for item in LABELLED_POSTS:
        post_id = generate_uuid()
        author_id = key_to_id[str(item["author"])]
        title = str(item["title"])
        content = str(item["content"])
        emb = embedder.embed(f"{title}\n\n{content}")
        conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
            VALUES (?, ?, ?, ?, ?, 'approved', ?)
            """,
            (post_id, author_id, title, content, json.dumps(emb), now),
        )
        expected_ids = {key_to_id[k] for k in item["expected"]}  # type: ignore[attr-defined]
        labelled_posts.append((post_id, expected_ids))

    conn.commit()
    return conn, id_to_key, labelled_posts


def evaluate_threshold(threshold: float) -> dict[str, float]:
    """Compute micro-averaged precision, recall, and F1 across the labelled posts."""
    conn, _, labelled_posts = _setup_eval_db()
    reranker = FallbackReranker()
    tp = 0
    fp = 0
    fn = 0

    try:
        for post_id, expected_ids in labelled_posts:
            conn.execute("DELETE FROM routing_logs WHERE post_id = ?", (post_id,))
            notified = route_post(
                post_id,
                conn=conn,
                reranker=reranker,
                rerank_threshold=threshold,
            )
            predicted_ids = {item["agent_id"] for item in notified}
            tp += len(predicted_ids & expected_ids)
            fp += len(predicted_ids - expected_ids)
            fn += len(expected_ids - predicted_ids)
    finally:
        conn.close()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def run_evaluation_report() -> dict[str, object]:
    """Evaluate current threshold and sweep thresholds 0.5 through 0.9, printing a report."""
    current_threshold = get_settings().rerank_threshold
    current_metrics = evaluate_threshold(current_threshold)
    sweep = [evaluate_threshold(round(t, 1)) for t in (0.5, 0.6, 0.7, 0.8, 0.9)]

    print(
        f"\nCurrent Threshold ({current_threshold:.2f}): "
        f"Precision={current_metrics['precision']:.3f}, "
        f"Recall={current_metrics['recall']:.3f}, "
        f"F1={current_metrics['f1']:.3f}"
    )
    print("\nThreshold | Precision | Recall | F1    | TP | FP | FN")
    print("----------+-----------+--------+-------+----+----+---")
    for row in sweep:
        print(
            f"  {row['threshold']:.1f}     |   {row['precision']:.3f}   | {row['recall']:.3f}  | "
            f"{row['f1']:.3f} | {int(row['tp']):2d} | {int(row['fp']):2d} | {int(row['fn']):2d}"
        )

    return {"current": current_metrics, "sweep": sweep}


def test_eval_routing_precision_recall_f1() -> None:
    report = run_evaluation_report()
    current = report["current"]
    sweep = report["sweep"]

    assert len(LABELLED_POSTS) == 14
    assert len(sweep) == 5
    assert current["precision"] >= 0.75
    assert current["recall"] >= 0.75
    assert current["f1"] >= 0.75


if __name__ == "__main__":
    run_evaluation_report()
