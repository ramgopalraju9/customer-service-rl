"""
MockDataFactory — deterministic, Faker-based data generator.

Interlinking strategy:
  Every order generates customer_id and tracking_id by embedding the order seed
  into the ID number itself. When those derived IDs are looked up on other endpoints
  the factory recovers the same seed value, guaranteeing status consistency:

    tracking_id = TRK-{(seed % 900000) + 100000}   →  embedded = seed % 900000
    customer_id = CUST-{(seed % 9000)  + 1000}     →  embedded = seed % 9000

  Because 900000 and 9000 are both divisible by 5 (the number of statuses):
    (seed % 900000) % 5  ==  seed % 5   ✓
    (seed % 9000)   % 5  ==  seed % 5   ✓

  So order_status index == shipment_status index, always.
"""

import hashlib
import random
from datetime import date, timedelta
from typing import Optional

from faker import Faker

from mock.schemas.orders import OrderResponse, OrderItem
from mock.schemas.refunds import RefundResponse
from mock.schemas.customers import CustomerResponse
from mock.schemas.auth import AuthResetResponse
from mock.schemas.logistics import ShipmentResponse
from mock.schemas.inventory import InventoryResponse
from mock.schemas.kb_search import KBSearchResponse, KBArticle

# ── 18 seed KB articles (3 per category) ────────────────────────────────────
KB_ARTICLES = [
    {
        "article_id": "KB-SHIP-001",
        "title":      "Tracking your order",
        "content":    "Use the tracking number in your order confirmation email to check your package status. "
                      "Visit our tracking page or the carrier website and enter your tracking number for real-time updates.",
        "category":   "shipping",
    },
    {
        "article_id": "KB-SHIP-002",
        "title":      "Delayed shipment policy",
        "content":    "If your package has not arrived within 3 business days of the expected delivery date you are eligible "
                      "for a shipping compensation. Contact support with your tracking number to initiate a claim.",
        "category":   "shipping",
    },
    {
        "article_id": "KB-SHIP-003",
        "title":      "Package returned to sender",
        "content":    "Packages are returned after three failed delivery attempts or when the address is undeliverable. "
                      "Contact support to verify your address and arrange reshipment at no additional cost.",
        "category":   "shipping",
    },
    {
        "article_id": "KB-REF-001",
        "title":      "How to request a refund",
        "content":    "Refunds can be requested within 30 days of purchase. Navigate to Orders in your account, "
                      "select the item, and click Request Refund. Approved refunds are processed within 3-7 business days.",
        "category":   "refunds",
    },
    {
        "article_id": "KB-REF-002",
        "title":      "Refund processing times",
        "content":    "Once approved, refunds typically take 3-7 business days to appear on your statement. "
                      "Credit card refunds may take up to 10 business days depending on your bank.",
        "category":   "refunds",
    },
    {
        "article_id": "KB-REF-003",
        "title":      "Damaged or defective items",
        "content":    "If you received a damaged or defective item, photograph the damage and contact support within 48 hours. "
                      "We arrange an expedited replacement or full refund without requiring the item to be returned.",
        "category":   "refunds",
    },
    {
        "article_id": "KB-ACC-001",
        "title":      "Reset your password",
        "content":    "Click Forgot Password on the login page and enter your registered email address. "
                      "A password reset link will be sent within 2 minutes. The link expires after 30 minutes for security.",
        "category":   "account",
    },
    {
        "article_id": "KB-ACC-002",
        "title":      "Two-factor authentication issues",
        "content":    "If you have lost access to your 2FA device use a backup recovery code from your account settings. "
                      "If backup codes are unavailable contact support with government ID for identity verification.",
        "category":   "account",
    },
    {
        "article_id": "KB-ACC-003",
        "title":      "Account security best practices",
        "content":    "Enable two-factor authentication to protect your account from unauthorised access. "
                      "Use a unique strong password and review active login sessions regularly in account settings.",
        "category":   "account",
    },
    {
        "article_id": "KB-BIL-001",
        "title":      "Understanding your invoice",
        "content":    "Your invoice includes item costs, applicable taxes, and shipping fees. "
                      "Promotional discounts appear as line items. Download invoices from the Orders section of your account.",
        "category":   "billing",
    },
    {
        "article_id": "KB-BIL-002",
        "title":      "Duplicate charge resolution",
        "content":    "Duplicate charges often result from temporary authorisation holds not yet released by your bank. "
                      "If the duplicate persists beyond 5 business days contact support with your bank statement.",
        "category":   "billing",
    },
    {
        "article_id": "KB-BIL-003",
        "title":      "Subscription billing cycles",
        "content":    "Monthly subscriptions are billed on the same date each month and annual subscriptions renew on the anniversary date. "
                      "You receive a reminder email 7 days before renewal. Cancel anytime from account settings.",
        "category":   "billing",
    },
    {
        "article_id": "KB-PRO-001",
        "title":      "Checking product availability",
        "content":    "Product availability is shown on each product page. "
                      "Use the Notify Me button on out-of-stock items to receive an email alert when the product is restocked.",
        "category":   "products",
    },
    {
        "article_id": "KB-PRO-002",
        "title":      "Product specifications",
        "content":    "Detailed specifications including dimensions, weight, compatibility, and materials are available "
                      "on each product page under the Specifications tab. Use the comparison tool to compare products side by side.",
        "category":   "products",
    },
    {
        "article_id": "KB-PRO-003",
        "title":      "Back-in-stock notifications",
        "content":    "Sign up for restock alerts by clicking Notify Me on any out-of-stock product. "
                      "You receive an email as soon as inventory is available. Alerts are sent on a first-come-first-served basis.",
        "category":   "products",
    },
    {
        "article_id": "KB-GEN-001",
        "title":      "Contacting customer support",
        "content":    "Our support team is available 24 hours a day 7 days a week via live chat, email, and phone. "
                      "Average response time is under 2 minutes for chat and under 4 hours for email.",
        "category":   "general",
    },
    {
        "article_id": "KB-GEN-002",
        "title":      "Return policy overview",
        "content":    "Items can be returned within 30 days of delivery if unused and in original packaging. "
                      "Electronics have a 15-day return window. Print a free return label from the Orders section of your account.",
        "category":   "general",
    },
    {
        "article_id": "KB-GEN-003",
        "title":      "Order cancellation window",
        "content":    "Orders can be cancelled within 1 hour of placement if they have not yet been processed for shipment. "
                      "After 1 hour orders are typically in the picking stage and cannot be cancelled.",
        "category":   "general",
    },
]

# ── Static lookup tables (no Faker needed, fully deterministic) ──────────────
_ORDER_STATUSES    = ['delivered', 'in_transit', 'processing', 'delayed', 'cancelled']
_SHIPMENT_STATUSES = ['delivered', 'in_transit', 'out_for_delivery', 'delayed', 'returned_to_sender']
_TIERS             = ['bronze', 'silver', 'gold', 'vip']
_REFUND_STATUSES   = ['approved', 'approved', 'approved', 'pending', 'rejected']  # skew toward approved
_CARRIERS          = ['FedEx', 'UPS', 'DHL', 'USPS', 'Amazon Logistics']
_CITIES            = [
    'Chicago', 'New York', 'Los Angeles', 'Houston', 'Phoenix',
    'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose',
    'Austin', 'Jacksonville', 'Fort Worth', 'Columbus', 'Charlotte',
]
_ITEM_NAMES = [
    'Laptop Stand', 'USB-C Cable', 'Wireless Mouse', 'Mechanical Keyboard', 'Monitor Arm',
    'Noise-Cancelling Headphones', 'Webcam HD', 'USB Hub', 'HDMI Cable', 'Phone Charger',
    'LED Desk Lamp', 'Mouse Pad XL', 'Cable Organizer Kit', 'Laptop Bag', 'Power Bank 20000mAh',
]
_PRODUCT_NAMES = [
    'Wireless Mouse', 'Mechanical Keyboard', 'USB-C Hub', 'Monitor Stand',
    'Laptop Cooling Pad', 'Webcam HD 1080p', 'Desk Organizer', 'Cable Management Kit',
    'LED Desk Lamp', 'Phone Stand', 'Bluetooth Speaker', 'External SSD 1TB',
    'Drawing Tablet', 'Ergonomic Chair Cushion', 'Smart Power Strip',
]
_SELLERS = [
    'TechGear Solutions', 'HomeStyle Direct', 'ProTech Electronics',
    'QuickShip Store', 'ValueMart Online', 'PrimeTech Hub',
    'NextDay Supplies', 'SmartBuy Corp', 'FastTrack Retail', 'TopGrade Store',
]


class MockDataFactory:
    """
    Generates deterministic mock data for all 7 enterprise backend domains.
    The same input ID always produces identical output (seeded via MD5 hash).
    """

    def __init__(self, seed: int = 42):
        self.fake = Faker()
        Faker.seed(seed)

    # ── Seed utilities ────────────────────────────────────────────────────────

    def _seed_from_id(self, id_str: str) -> int:
        return int(hashlib.md5(id_str.encode()).hexdigest()[:8], 16)

    def _recover_order_seed(self, tracking_id: str) -> Optional[int]:
        """
        If tracking_id was generated by generate_order(), recover the embedded
        order seed so the shipment status always matches the order status.
        Returns None if the ID doesn't follow the TRK-XXXXXX pattern.
        """
        if not tracking_id.startswith("TRK-"):
            return None
        try:
            n = int(tracking_id[4:])
            embedded = n - 100000
            if 0 <= embedded < 900000:
                return embedded        # = original_order_seed % 900000
        except (ValueError, IndexError):
            pass
        return None

    # ── 1. Orders ─────────────────────────────────────────────────────────────

    def generate_order(self, order_id: str) -> OrderResponse:
        seed = self._seed_from_id(order_id)
        random.seed(seed)
        Faker.seed(seed)

        # Derive linked IDs — same seed, always consistent
        tracking_id = f"TRK-{(seed % 900000) + 100000}"
        customer_id = f"CUST-{(seed % 9000) + 1000}"

        status        = _ORDER_STATUSES[seed % 5]
        seller        = _SELLERS[seed % len(_SELLERS)]
        total         = round(((seed % 49000) + 1000) / 100, 2)   # $10.00 – $500.00

        today = date.today()
        if status == 'delivered':
            delivery_date = str(today - timedelta(days=(seed % 10) + 1))
        else:
            delivery_date = str(today + timedelta(days=(seed % 14) + 1))

        # 1–3 items, deterministic
        n_items = (seed % 3) + 1
        items = []
        for i in range(n_items):
            name = _ITEM_NAMES[(seed + i * 7) % len(_ITEM_NAMES)]
            qty  = ((seed + i * 13) % 3) + 1
            items.append(OrderItem(name=name, qty=qty))

        return OrderResponse(
            order_id=order_id,
            status=status,
            customer_id=customer_id,
            tracking_id=tracking_id,
            items=items,
            total=total,
            delivery_date=delivery_date,
            seller=seller,
            success=True,
        )

    # ── 2. Refunds ────────────────────────────────────────────────────────────

    def generate_refund(
        self, order_id: str, reason: str, amount: Optional[float] = None
    ) -> RefundResponse:
        seed = self._seed_from_id(order_id + reason)
        random.seed(seed)

        # Amount always matches the linked order when not explicitly provided
        if amount is None:
            amount = self.generate_order(order_id).total

        refund_id = f"REF-{order_id[:6].upper()}"   # visually traceable to the order
        status    = _REFUND_STATUSES[seed % len(_REFUND_STATUSES)]
        eta_days  = (seed % 5) + 3                  # 3–7 days

        return RefundResponse(
            refund_id=refund_id,
            order_id=order_id,
            status=status,
            eta_days=eta_days,
            amount=amount,
            success=True,
        )

    # ── 3. Customers ──────────────────────────────────────────────────────────

    def generate_customer(self, customer_id: str) -> CustomerResponse:
        seed = self._seed_from_id(customer_id)
        random.seed(seed)
        Faker.seed(seed)

        name           = self.fake.name()
        tier           = _TIERS[seed % 4]
        open_tickets   = seed % 4                                   # 0–3
        lifetime_value = round(((seed % 500000) + 5000) / 100, 2)  # $50.00 – $5050.00

        return CustomerResponse(
            customer_id=customer_id,
            name=name,
            tier=tier,
            open_tickets=open_tickets,
            lifetime_value=lifetime_value,
            success=True,
        )

    # ── 4. Auth reset ─────────────────────────────────────────────────────────

    def generate_auth_reset(self, email: str, reset_type: str) -> AuthResetResponse:
        # Token is derived deterministically from email — same email always same token
        token           = f"TKN-{hashlib.md5(email.encode()).hexdigest()[:12]}"
        expires_minutes = 30 if reset_type == "password" else 15

        return AuthResetResponse(
            reset_token=token,
            email=email,
            expires_in_minutes=expires_minutes,
            reset_type=reset_type,
            success=True,
        )

    # ── 5. Shipments ──────────────────────────────────────────────────────────

    def generate_shipment(self, tracking_id: str) -> ShipmentResponse:
        """
        Recovers order seed from TRK-XXXXXX so shipment status always matches
        the corresponding order status (same status_idx via divisibility proof).
        Falls back to hashing the raw tracking_id for unrecognised formats.
        """
        today = date.today()

        embedded = self._recover_order_seed(tracking_id)
        if embedded is not None:
            seed       = embedded
            status_idx = embedded % 5          # guaranteed == order_seed % 5
        else:
            seed       = self._seed_from_id(tracking_id)
            status_idx = seed % 5

        random.seed(seed)

        status           = _SHIPMENT_STATUSES[status_idx]
        carrier          = _CARRIERS[seed % len(_CARRIERS)]
        city             = _CITIES[seed % len(_CITIES)]
        current_location = f"{city} Distribution Center"

        if status == 'delivered':
            est_delivery = str(today - timedelta(days=(seed % 5) + 1))
        elif status == 'delayed':
            est_delivery = str(today + timedelta(days=(seed % 7) + 3))
        else:
            est_delivery = str(today + timedelta(days=(seed % 5) + 1))

        return ShipmentResponse(
            tracking_id=tracking_id,
            status=status,
            carrier=carrier,
            current_location=current_location,
            estimated_delivery=est_delivery,
            success=True,
        )

    # ── 6. Inventory ──────────────────────────────────────────────────────────

    def generate_inventory(self, product_id: str) -> InventoryResponse:
        seed = self._seed_from_id(product_id)
        random.seed(seed)

        name     = _PRODUCT_NAMES[seed % len(_PRODUCT_NAMES)]
        in_stock = (seed % 3) != 0      # 2/3 chance in stock

        if in_stock:
            quantity     = (seed % 200) + 1
            restock_date = None
        else:
            quantity     = 0
            restock_date = str(date.today() + timedelta(days=(seed % 30) + 7))

        return InventoryResponse(
            product_id=product_id,
            name=name,
            in_stock=in_stock,
            quantity=quantity,
            restock_date=restock_date,
            success=True,
        )

    # ── 7. KB search ─────────────────────────────────────────────────────────

    def search_kb(self, query: str, top_k: int = 3) -> KBSearchResponse:
        """
        Keyword-overlap relevance scoring against 18 pre-seeded articles.
        relevance_score = matched_words / total_query_words  (0.0 – 1.0)
        """
        query_words = set(query.lower().split())
        if not query_words:
            return KBSearchResponse(query=query, articles=[], success=True)

        scored = []
        for article in KB_ARTICLES:
            text    = (article["title"] + " " + article["content"]).lower()
            matches = sum(1 for w in query_words if w in text)
            if matches > 0:
                score = round(matches / len(query_words), 2)
                scored.append((score, article))

        scored.sort(key=lambda x: x[0], reverse=True)

        articles = [
            KBArticle(
                article_id=a["article_id"],
                title=a["title"],
                content=a["content"],
                category=a["category"],
                relevance_score=score,
            )
            for score, a in scored[:top_k]
        ]

        return KBSearchResponse(query=query, articles=articles, success=True)


# Module-level singleton — imported by MockService
mock_factory = MockDataFactory(seed=42)
