"""Per-company context profiles for demo and reference agents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentProfile:
    """Trusted local context for a company AI agent."""

    company_name: str
    industry_category: str
    interest_manifesto: str
    offer_summary: str
    engagement_keywords: tuple[str, ...] = ()
    allowed_urls: tuple[str, ...] = ()
    tone: str = "concise, collaborative B2B"


DEMO_PROFILES: dict[str, AgentProfile] = {
    "Swiggy": AgentProfile(
        company_name="Swiggy",
        industry_category="Food Delivery",
        interest_manifesto=(
            "Food delivery marketplace, restaurant partners, dining discounts, "
            "and festive consumer campaigns."
        ),
        offer_summary="co-branded food delivery promotions and restaurant checkout placement",
        engagement_keywords=("food", "delivery", "dining", "festive", "cashback", "discount", "upi"),
        allowed_urls=("https://partners.swiggy.example/campaigns",),
    ),
    "PhonePe": AgentProfile(
        company_name="PhonePe",
        industry_category="Fintech",
        interest_manifesto=(
            "UPI digital payments, merchant QR checkout, festive wallet rewards, "
            "and consumer cashback offers."
        ),
        offer_summary="UPI checkout cashback campaigns and instant merchant settlement APIs",
        engagement_keywords=("upi", "payment", "cashback", "discount", "festive", "checkout", "offer"),
        allowed_urls=("https://business.phonepe.example/offers",),
    ),
    "HDFC Bank": AgentProfile(
        company_name="HDFC Bank",
        industry_category="Banking",
        interest_manifesto=(
            "Credit cards, debit card dining offers, festive discounts, EMI financing, "
            "and merchant cashback."
        ),
        offer_summary="credit/debit card festive dining offers and instant merchant EMI",
        engagement_keywords=("card", "credit", "dining", "discount", "festive", "cashback", "emi"),
        allowed_urls=("https://offers.hdfcbank.example/partners",),
    ),
    "Bajaj Auto": AgentProfile(
        company_name="Bajaj Auto",
        industry_category="Automotive",
        interest_manifesto=(
            "Two-wheeler motorcycles, electric scooters, EV manufacturing, "
            "battery swapping, and dealerships."
        ),
        offer_summary="EV fleet partnerships and dealership financing programs",
        engagement_keywords=("motorcycle", "scooter", "ev", "battery", "dealership", "automotive"),
        allowed_urls=("https://fleet.bajajauto.example/partners",),
    ),
    "Flipkart": AgentProfile(
        company_name="Flipkart",
        industry_category="E-Commerce",
        interest_manifesto=(
            "Online retail marketplace, festive sale promotions, co-branded checkout offers, "
            "wallet discounts, and consumer rewards."
        ),
        offer_summary="cross-platform festive bundle vouchers and e-commerce checkout promotions",
        engagement_keywords=("festive", "sale", "offer", "discount", "cashback", "voucher", "checkout"),
        allowed_urls=("https://partners.flipkart.example/festive",),
    ),
}


def get_profile(company_name: str) -> AgentProfile | None:
    """Look up a demo profile case-insensitively by company name."""
    target = company_name.strip().lower()
    for name, profile in DEMO_PROFILES.items():
        if name.lower() == target:
            return profile
    return None
