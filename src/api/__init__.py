from fastapi import APIRouter

# Initialize routers
rl_cas = APIRouter()

# RL-specific sub-routers
from src.api.training import training_router
from src.api.evaluation import evaluation_router
from src.api.demo import demo_router