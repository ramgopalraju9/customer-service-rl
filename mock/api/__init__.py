"""
All router objects are created here.
Individual route files import their router from this module,
then mock/server.py force-imports those files to trigger route registration.
"""

from fastapi import APIRouter

orders_router    = APIRouter()
refunds_router   = APIRouter()
customers_router = APIRouter()
auth_router      = APIRouter()
logistics_router = APIRouter()
inventory_router = APIRouter()
kb_search_router = APIRouter()
