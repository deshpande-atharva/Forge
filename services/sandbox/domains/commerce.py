"""Commerce API — products, customers, orders.

Endpoints: CRUD for products and customers, create/get/list/cancel/ship/deliver orders,
           search products, check stock.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from services.sandbox.models import (
    CreateCustomer,
    CreateOrder,
    CreateProduct,
    OrderStatus,
    ProductCategory,
    UpdateProduct,
)
from services.sandbox.state import StateStore

router = APIRouter(prefix="/api/v1/commerce", tags=["commerce"])

store = StateStore()


# ── Products ────────────────────────────────────────────────


@router.post("/products", status_code=201)
def create_product(body: CreateProduct) -> dict:
    """Create a new product."""
    pid = store.next_id("PRD-")
    product = {
        "id": pid,
        "name": body.name,
        "category": body.category.value,
        "price": body.price,
        "stock": body.stock,
        "description": body.description,
    }
    store.put("products", pid, product)
    return product


@router.get("/products")
def list_products(
    category: ProductCategory | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    in_stock: bool | None = None,
) -> list[dict]:
    """List products with optional filters."""
    products = store.list_all("products")
    if category:
        products = [p for p in products if p["category"] == category.value]
    if min_price is not None:
        products = [p for p in products if p["price"] >= min_price]
    if max_price is not None:
        products = [p for p in products if p["price"] <= max_price]
    if in_stock is not None:
        if in_stock:
            products = [p for p in products if p["stock"] > 0]
        else:
            products = [p for p in products if p["stock"] == 0]
    return products


@router.get("/products/{product_id}")
def get_product(product_id: str) -> dict:
    """Get product by ID."""
    product = store.get("products", product_id)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    return product


@router.patch("/products/{product_id}")
def update_product(product_id: str, body: UpdateProduct) -> dict:
    """Update product fields."""
    product = store.get("products", product_id)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    updates = body.model_dump(exclude_none=True)
    for k, v in updates.items():
        product[k] = v
    store.put("products", product_id, product)
    return product


@router.get("/products/{product_id}/stock")
def check_stock(product_id: str) -> dict:
    """Check stock for a product."""
    product = store.get("products", product_id)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    return {"product_id": product_id, "stock": product["stock"], "in_stock": product["stock"] > 0}


@router.get("/products/search/")
def search_products(q: str = Query(..., min_length=1)) -> list[dict]:
    """Search products by name or description."""
    query = q.lower()
    products = store.list_all("products")
    return [
        p
        for p in products
        if query in p["name"].lower() or query in p.get("description", "").lower()
    ]


# ── Customers ───────────────────────────────────────────────


@router.post("/customers", status_code=201)
def create_customer(body: CreateCustomer) -> dict:
    """Create a new customer."""
    cid = store.next_id("CST-")
    customer = {
        "id": cid,
        "name": body.name,
        "email": body.email,
        "tier": body.tier,
        "created_at": store.next_timestamp(),
    }
    store.put("customers", cid, customer)
    return customer


@router.get("/customers")
def list_customers(tier: str | None = None) -> list[dict]:
    """List customers."""
    customers = store.list_all("customers")
    if tier:
        customers = [c for c in customers if c["tier"] == tier]
    return customers


@router.get("/customers/{customer_id}")
def get_customer(customer_id: str) -> dict:
    """Get customer by ID."""
    customer = store.get("customers", customer_id)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return customer


# ── Orders ──────────────────────────────────────────────────


@router.post("/orders", status_code=201)
def create_order(body: CreateOrder) -> dict:
    """Create a new order. Validates stock and decrements it."""
    # Validate customer exists
    customer = store.get("customers", body.customer_id)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer {body.customer_id} not found")

    # Validate products and calculate total
    total = 0.0
    for item in body.items:
        product = store.get("products", item.product_id)
        if not product:
            raise HTTPException(status_code=404, detail=f"Product {item.product_id} not found")
        if product["stock"] < item.quantity:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient stock for {item.product_id}: "
                f"requested {item.quantity}, available {product['stock']}",
            )
        total += product["price"] * item.quantity

    # Decrement stock
    for item in body.items:
        product = store.get("products", item.product_id)
        assert product is not None
        product["stock"] -= item.quantity
        store.put("products", item.product_id, product)

    oid = store.next_id("ORD-")
    ts = store.next_timestamp()
    order = {
        "id": oid,
        "customer_id": body.customer_id,
        "items": [{"product_id": i.product_id, "quantity": i.quantity} for i in body.items],
        "status": "pending",
        "total": round(total, 2),
        "created_at": ts,
        "updated_at": ts,
        "shipping_address": body.shipping_address,
    }
    store.put("orders", oid, order)
    return order


@router.get("/orders")
def list_orders(
    customer_id: str | None = None,
    status: OrderStatus | None = None,
) -> list[dict]:
    """List orders with optional filters."""
    orders = store.list_all("orders")
    if customer_id:
        orders = [o for o in orders if o["customer_id"] == customer_id]
    if status:
        orders = [o for o in orders if o["status"] == status.value]
    return orders


@router.get("/orders/{order_id}")
def get_order(order_id: str) -> dict:
    """Get order by ID."""
    order = store.get("orders", order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    return order


@router.post("/orders/{order_id}/cancel")
def cancel_order(order_id: str) -> dict:
    """Cancel an order. Restores stock."""
    order = store.get("orders", order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    if order["status"] not in ("pending", "confirmed"):
        raise HTTPException(
            status_code=400, detail=f"Cannot cancel order in {order['status']} status"
        )

    # Restore stock
    for item in order["items"]:
        product = store.get("products", item["product_id"])
        if product:
            product["stock"] += item["quantity"]
            store.put("products", item["product_id"], product)

    order["status"] = "cancelled"
    order["updated_at"] = store.next_timestamp()
    store.put("orders", order_id, order)
    return order


@router.post("/orders/{order_id}/confirm")
def confirm_order(order_id: str) -> dict:
    """Confirm a pending order."""
    order = store.get("orders", order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    if order["status"] != "pending":
        raise HTTPException(status_code=400, detail="Can only confirm pending orders")
    order["status"] = "confirmed"
    order["updated_at"] = store.next_timestamp()
    store.put("orders", order_id, order)
    return order


@router.post("/orders/{order_id}/ship")
def ship_order(order_id: str) -> dict:
    """Ship a confirmed order."""
    order = store.get("orders", order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    if order["status"] != "confirmed":
        raise HTTPException(status_code=400, detail="Can only ship confirmed orders")
    order["status"] = "shipped"
    order["updated_at"] = store.next_timestamp()
    store.put("orders", order_id, order)
    return order


@router.post("/orders/{order_id}/deliver")
def deliver_order(order_id: str) -> dict:
    """Mark a shipped order as delivered."""
    order = store.get("orders", order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    if order["status"] != "shipped":
        raise HTTPException(status_code=400, detail="Can only deliver shipped orders")
    order["status"] = "delivered"
    order["updated_at"] = store.next_timestamp()
    store.put("orders", order_id, order)
    return order
