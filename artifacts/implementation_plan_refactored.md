# RL-CAS — RL Backend Implementation Plan

> **Version**: 2.0 — Production-Ready Architecture  
> **Date**: 2026-04-05  
> **Status**: Ready for Implementation

---

## Executive Summary

This document specifies a production-grade reinforcement learning backend for automated customer service. The system uses **Soft Actor-Critic (SAC)** for sample-efficient training, modular business-domain architecture, and enterprise-ready naming conventions. All components are designed for seamless implementation by autonomous coding agents with zero ambiguity.

**Key Improvements from v1.0**:
- **Algorithm**: SAC (Soft Actor-Critic) replaces PPO for better sample efficiency and continuous action space readiness
- **Architecture**: Fully modularized with clear separation of concerns
- **Naming**: Business-centric terminology throughout (no "demo" references)
- **Specifications**: Explicit contracts, type signatures, and validation rules for each component
- **Agent Readiness**: Each module has clear inputs, outputs, dependencies, and success criteria

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Technology Stack](#2-technology-stack)
3. [Module Specifications](#3-module-specifications)
4. [Implementation Sequence](#4-implementation-sequence)
5. [API Contracts](#5-api-contracts)
6. [Testing Strategy](#6-testing-strategy)
7. [Deployment Guide](#7-deployment-guide)

---

## 1. Architecture Overview

### 1.1 System Components

```mermaid
graph TB
    subgraph "API Layer — Port 8080"
        API[FastAPI Application]
        API --> PROD[Production Inference Endpoint]
        API --> EVAL[Evaluation Endpoint]
        API --> TRAIN[Training Control Endpoint]
        API --> MOCK[Mock Business Services]
    end

    subgraph "Orchestration Layer"
        PROD --> ORCH[Business Process Orchestrator]
        ORCH --> TRIAGE[Triage Service]
        ORCH --> RESOLVE[Resolution Service]
        ORCH --> ESCALATE[Escalation Service]
        TRIAGE & RESOLVE & ESCALATE --> LLM[Gemini 2.5 Pro Decision Engine]
    end

    subgraph "RL Training Pipeline"
        TRAIN --> TRAINER[SAC Training Manager]
        TRAINER --> ENV[Customer Service Environment]
        ENV --> TOOLS[Business Tool Executor]
        TOOLS --> MOCK
        TRAINER --> REPLAY[Experience Replay Buffer]
        TRAINER --> NETS[Actor-Critic Networks]
    end

    subgraph "Data Layer"
        DB[(Query Repository)]
        KB[(Knowledge Base)]
        METRICS[(Training Metrics Store)]
    end

    ENV --> DB
    TOOLS --> KB
    TRAINER --> METRICS

    style ORCH fill:#1E40AF,stroke:#7DD3FC,color:white
    style ENV fill:#7C2D12,stroke:#F97316,color:white
    style LLM fill:#581C87,stroke:#C084FC,color:white
    style TRAINER fill:#065F46,stroke:#10B981,color:white
```

### 1.2 Design Principles

1. **Modularity**: Each component is independently testable and replaceable
2. **Business Semantics**: All naming reflects business domain while fitting the existing RL-CAS package layout (orders, customers, resolutions, shared response wrappers)
3. **Type Safety**: Pydantic models with strict validation throughout
4. **Observability**: Structured logging, metrics, and tracing at every layer
5. **Scalability**: Async I/O for production, efficient batching for training

---

## 2. Technology Stack

### 2.1 Core Dependencies

Retain the existing dependency intent from the original plan, but package installation should be expressed through the current repository convention (`requirement.txt`) identified in the codebase analysis rather than introducing a new dependency-management file.

```txt
# Web Framework
fastapi==0.110.2
uvicorn[standard]==0.23.2
pydantic==2.7.0
pydantic-settings==2.2.1

# RL Framework
openenv-core>=1.0.0
torch>=2.2.0
numpy>=1.26.0

# Orchestration
langgraph>=0.2.0
langchain-core>=0.3.0

# LLM Provider
google-genai>=1.0.0

# Data & ML
scikit-learn>=1.4.0
pandas>=2.2.0

# HTTP Clients
httpx>=0.27.0
aiohttp>=3.9.0

# Configuration
pyyaml>=6.0.1
python-dotenv>=1.0.0

# Utilities
faker>=24.0.0
tenacity>=8.2.3

# Testing
pytest>=8.2.0
pytest-asyncio>=0.23.0
pytest-cov>=5.0.0
```

### 2.2 Project Structure

The implementation plan below preserves the original SAC-based backend logic, API contracts, training flow, and testing strategy, while refactoring folder paths, entry points, shared schemas, exception placement, and mock-server organization to match the analyzed RL-CAS codebase.

```
rl-cas/
├── src/
│   ├── api/                          # FastAPI application
│   │   ├── __init__.py
│   │   ├── server.py                 # Main application entry
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── inference.py          # Production inference endpoints
│   │   │   ├── evaluation.py         # Model evaluation endpoints
│   │   │   ├── training.py           # Training control endpoints
│   │   │   └── business_services.py  # Mock business API endpoints
│   │   └── middleware/
│   │       ├── __init__.py
│   │       ├── logging.py
│   │       └── error_handling.py
│   │
│   ├── environment/                  # RL Environment
│   │   ├── __init__.py
│   │   ├── models.py                 # Pydantic models for OpenEnv
│   │   ├── customer_service_env.py   # Main environment class
│   │   ├── episode_manager.py        # Episode lifecycle management
│   │   ├── state_manager.py          # Internal state tracking
│   │   ├── reward_calculator.py      # Multi-signal reward computation
│   │   └── observation_builder.py    # Observation vector construction
│   │
│   ├── business_tools/               # Business service integrations
│   │   ├── __init__.py
│   │   ├── base_tool.py              # Abstract tool interface
│   │   ├── tool_executor.py          # Orchestrates tool calls
│   │   ├── order_service.py          # Order management integration
│   │   ├── refund_service.py         # Refund processing integration
│   │   ├── customer_service.py       # CRM integration
│   │   ├── auth_service.py           # Authentication service
│   │   ├── logistics_service.py      # Shipping/tracking integration
│   │   ├── inventory_service.py      # Stock management integration
│   │   └── knowledge_base_service.py # KB search integration
│   │
│   ├── orchestration/                # Business process orchestration
│   │   ├── __init__.py
│   │   ├── process_state.py          # LangGraph state definition
│   │   ├── process_graph.py          # Business process graph
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── base_service.py       # Abstract service interface
│   │   │   ├── triage_service.py     # Initial classification
│   │   │   ├── resolution_service.py # Problem resolution
│   │   │   └── escalation_service.py # Quality gate & routing
│   │   └── decision_engine/
│   │       ├── __init__.py
│   │       ├── base_engine.py        # Abstract decision interface
│   │       └── gemini_engine.py      # Gemini 2.5 Pro implementation
│   │
│   ├── training/                     # SAC Training Pipeline
│   │   ├── __init__.py
│   │   ├── sac_trainer.py            # Main training orchestrator
│   │   ├── networks/
│   │   │   ├── __init__.py
│   │   │   ├── actor_network.py      # Policy network (Gaussian)
│   │   │   ├── critic_network.py     # Q-function networks (twin)
│   │   │   └── network_utils.py      # Shared layers & initialization
│   │   ├── replay_buffer.py          # Experience replay storage
│   │   ├── training_loop.py          # Episode collection & updates
│   │   ├── checkpoint_manager.py     # Model persistence
│   │   └── metrics_tracker.py        # Training metrics logging
│   │
│   ├── data/                         # Data management
│   │   ├── __init__.py
│   │   ├── query_repository.py       # Query dataset management
│   │   ├── knowledge_base.py         # KB article storage & search
│   │   ├── generators/
│   │   │   ├── __init__.py
│   │   │   ├── query_generator.py    # Synthetic query generation
│   │   │   └── kb_generator.py       # KB article generation
│   │   └── schemas/
│   │       ├── __init__.py
│   │       ├── query_schema.py       # Query data models
│   │       └── kb_schema.py          # KB article models
│   │
│   ├── config/                       # Configuration management
│   │   ├── __init__.py
│   │   ├── settings.py               # Pydantic settings
│   │   └── constants.py              # Business constants
│   │
│   └── utils/                        # Shared utilities
│       ├── __init__.py
│       ├── logging.py                # Structured logging
│       ├── metrics.py                # Metrics collection
│       └── validation.py             # Input validation
│
├── configs/
│   ├── production.yaml               # Production configuration
│   ├── training.yaml                 # Training hyperparameters
│   └── development.yaml              # Development settings
│
├── data/
│   ├── queries/
│   │   ├── training_queries.json     # Training dataset
│   │   └── evaluation_queries.json   # Evaluation dataset
│   ├── knowledge_base/
│   │   ├── articles/                 # KB markdown files
│   │   └── index.pkl                 # BM25 search index
│   └── seeds/
│       ├── query_templates.json      # Query generation templates
│       └── kb_templates.json         # KB article templates
│
├── checkpoints/                      # Model checkpoints
│   └── .gitkeep
│
├── logs/                             # Application logs
│   └── .gitkeep
│
├── metrics/                          # Training metrics
│   └── .gitkeep
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│
├── scripts/
│   ├── setup_environment.py          # Initial data generation
│   ├── start_services.sh             # Service startup script
│   └── run_training.py               # Training entry point
│
├── .env.example                      # Environment variables template
├── pyproject.toml                    # Project metadata & dependencies
├── pytest.ini                        # Test configuration
└── README.md                         # Project documentation
```

---

## 3. Module Specifications

### 3.1 Environment Module (`src/service/environment/`)

#### 3.1.1 `models.py`

**Purpose**: Define OpenEnv-compliant Pydantic models for actions, observations, and state.

**Dependencies**: `openenv-core`, `pydantic`, `numpy`, `src.schemas.environment`

**Exports**:

```python
from openenv.core import Action, Observation, State
from pydantic import Field, field_validator
import numpy as np
from typing import List

class CustomerServiceAction(Action):
    """
    Represents an action in the customer service environment.
    
    Action Space (12 discrete actions):
    - 0-6: Business tool invocations
    - 7-11: Terminal actions (resolution/routing)
    """
    action_id: int = Field(
        ...,
        ge=0,
        le=11,
        description="Discrete action identifier"
    )
    
    @field_validator('action_id')
    @classmethod
    def validate_action_id(cls, v: int) -> int:
        if not 0 <= v <= 11:
            raise ValueError(f"action_id must be in [0, 11], got {v}")
        return v

class CustomerServiceObservation(Observation):
    """
    Environment observation returned after each step.
    
    Observation Space (81-dimensional vector):
    - query_embedding: 64-dim TF-IDF vector
    - tools_invoked: 7-dim binary vector (one-hot per tool)
    - step_number: normalized step count [0, 1]
    - urgency_level: normalized urgency score [0, 1]
    - customer_tier_encoding: 3-dim one-hot (bronze/silver/gold)
    - tool_result_count: normalized count [0, 1]
    - resolution_confidence: model confidence [0, 1]
    - context_features: 4-dim additional context
    """
    query_embedding: List[float] = Field(
        default_factory=lambda: [0.0] * 64,
        min_length=64,
        max_length=64
    )
    tools_invoked: List[float] = Field(
        default_factory=lambda: [0.0] * 7,
        min_length=7,
        max_length=7
    )
    step_number: float = Field(default=0.0, ge=0.0, le=1.0)
    urgency_level: float = Field(default=0.0, ge=0.0, le=1.0)
    customer_tier_encoding: List[float] = Field(
        default_factory=lambda: [1.0, 0.0, 0.0],
        min_length=3,
        max_length=3
    )
    tool_result_count: float = Field(default=0.0, ge=0.0, le=1.0)
    resolution_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    context_features: List[float] = Field(
        default_factory=lambda: [0.0] * 4,
        min_length=4,
        max_length=4
    )
    
    # Inherited from openenv.core.Observation:
    # - done: bool
    # - reward: float | None
    # - metadata: dict
    
    def to_numpy(self) -> np.ndarray:
        """Convert observation to 81-dim numpy array for neural network input."""
        return np.concatenate([
            np.array(self.query_embedding, dtype=np.float32),
            np.array(self.tools_invoked, dtype=np.float32),
            np.array([self.step_number], dtype=np.float32),
            np.array([self.urgency_level], dtype=np.float32),
            np.array(self.customer_tier_encoding, dtype=np.float32),
            np.array([self.tool_result_count], dtype=np.float32),
            np.array([self.resolution_confidence], dtype=np.float32),
            np.array(self.context_features, dtype=np.float32)
        ])

class CustomerServiceState(State):
    """
    Internal environment state for episode tracking.
    """
    # Inherited from openenv.core.State:
    # - episode_id: str
    # - step_count: int
    
    query_text: str = ""
    query_category: str = "unknown"
    customer_tier: str = "bronze"
    urgency_score: float = 0.0
    tools_invoked_names: List[str] = Field(default_factory=list)
    tool_results: List[dict] = Field(default_factory=list)
    resolution_status: str = "in_progress"  # in_progress | resolved | escalated
    escalation_reason: str = ""
    required_tools: List[str] = Field(default_factory=list)
```

**Validation Rules**:
- All vector dimensions must match specifications exactly
- Normalized values must be in [0, 1]
- action_id must be valid discrete action
- Customer tier must be one of: bronze, silver, gold

**Success Criteria**:
- All models pass Pydantic validation
- `to_numpy()` produces correct shape (81,)
- Models serialize/deserialize correctly with `model_dump()` and `model_validate()`

---

#### 3.1.2 `customer_service_env.py`

**Purpose**: Main RL environment implementing OpenEnv interface.

**Dependencies**: `openenv-core`, `models.py`, `episode_manager.py`, `state_manager.py`, `reward_calculator.py`, `observation_builder.py`, `business_tools.tool_executor`

**Class Signature**:

```python
from openenv.core import Environment
from src.schemas.environment import (
    CustomerServiceAction,
    CustomerServiceObservation,
    CustomerServiceState
)
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.state_manager import StateManager
from src.service.environment.reward_calculator import RewardCalculator
from src.service.environment.observation_builder import ObservationBuilder
from src.service.business_tools.tool_executor import ToolExecutor
from typing import Optional
import logging

class CustomerServiceEnvironment(
    Environment[CustomerServiceAction, CustomerServiceObservation, CustomerServiceState]
):
    """
    OpenEnv-compliant RL environment for customer service automation.
    
    Action Space: 12 discrete actions
    - 0: invoke_order_service
    - 1: invoke_refund_service
    - 2: invoke_customer_service
    - 3: invoke_auth_service
    - 4: invoke_logistics_service
    - 5: invoke_inventory_service
    - 6: invoke_knowledge_base
    - 7: resolve_query
    - 8: request_customer_information
    - 9: route_to_billing_department
    - 10: route_to_technical_support
    - 11: escalate_to_human_agent
    
    Observation Space: 81-dimensional continuous vector
    
    Episode Termination:
    - Terminal action taken (actions 7-11)
    - Maximum steps reached (15 steps)
    - Critical error encountered
    """
    
    MAX_STEPS: int = 15
    
    ACTION_REGISTRY = {
        0: ("tool", "invoke_order_service"),
        1: ("tool", "invoke_refund_service"),
        2: ("tool", "invoke_customer_service"),
        3: ("tool", "invoke_auth_service"),
        4: ("tool", "invoke_logistics_service"),
        5: ("tool", "invoke_inventory_service"),
        6: ("tool", "invoke_knowledge_base"),
        7: ("terminal", "resolve_query"),
        8: ("terminal", "request_customer_information"),
        9: ("terminal", "route_to_billing_department"),
        10: ("terminal", "route_to_technical_support"),
        11: ("terminal", "escalate_to_human_agent"),
    }
    
    def __init__(
        self,
        tool_executor: ToolExecutor,
        episode_manager: EpisodeManager,
        reward_calculator: RewardCalculator,
        observation_builder: ObservationBuilder,
        max_steps: int = 15,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize environment with injected dependencies.
        
        Args:
            tool_executor: Handles business tool invocations
            episode_manager: Manages episode lifecycle and query sampling
            reward_calculator: Computes multi-signal rewards
            observation_builder: Constructs observation vectors
            max_steps: Maximum steps per episode
            logger: Optional logger instance
        """
        super().__init__()
        self.tool_executor = tool_executor
        self.episode_manager = episode_manager
        self.reward_calculator = reward_calculator
        self.observation_builder = observation_builder
        self.max_steps = max_steps
        self.logger = logger or logging.getLogger(__name__)
        
        self._state_manager: Optional[StateManager] = None
    
    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs
    ) -> CustomerServiceObservation:
        """
        Reset environment to initial state for new episode.
        
        Args:
            seed: Random seed for reproducibility
            episode_id: Optional episode identifier
            **kwargs: Additional reset parameters
        
        Returns:
            Initial observation with done=False, reward=0.0
        """
        # Sample new query from episode manager
        query_data = self.episode_manager.sample_query(seed=seed)
        
        # Initialize state manager for this episode
        self._state_manager = StateManager(
            episode_id=episode_id,
            query_data=query_data,
            max_steps=self.max_steps
        )
        
        # Build initial observation
        observation = self.observation_builder.build(
            state_manager=self._state_manager
        )
        observation.done = False
        observation.reward = 0.0
        observation.metadata = {
            "episode_id": self._state_manager.episode_id,
            "query_category": query_data["category"],
            "step": 0
        }
        
        self.logger.info(
            f"Episode {self._state_manager.episode_id} started",
            extra={"query_category": query_data["category"]}
        )
        
        return observation
    
    def step(
        self,
        action: CustomerServiceAction,
        timeout_s: Optional[float] = None,
        **kwargs
    ) -> CustomerServiceObservation:
        """
        Execute action and return resulting observation.
        
        Args:
            action: Action to execute
            timeout_s: Optional timeout for tool execution
            **kwargs: Additional step parameters
        
        Returns:
            Observation with updated state, reward, and done flag
        """
        if self._state_manager is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        action_type, action_name = self.ACTION_REGISTRY[action.action_id]
        
        self.logger.debug(
            f"Step {self._state_manager.step_count}: {action_name}",
            extra={"action_id": action.action_id, "action_type": action_type}
        )
        
        # Execute action
        if action_type == "tool":
            tool_result = self.tool_executor.execute(
                tool_name=action_name,
                context=self._state_manager.get_context(),
                timeout=timeout_s
            )
            self._state_manager.record_tool_invocation(action_name, tool_result)
            terminated = False
        else:  # terminal action
            self._state_manager.record_terminal_action(action_name)
            terminated = True
        
        # Check truncation
        self._state_manager.increment_step()
        truncated = self._state_manager.step_count >= self.max_steps
        
        # Compute reward
        reward = self.reward_calculator.compute(
            state_manager=self._state_manager,
            action_name=action_name,
            terminated=terminated,
            truncated=truncated
        )
        
        # Build observation
        observation = self.observation_builder.build(
            state_manager=self._state_manager
        )
        observation.done = terminated or truncated
        observation.reward = reward
        observation.metadata = {
            "episode_id": self._state_manager.episode_id,
            "action_name": action_name,
            "step": self._state_manager.step_count,
            "terminated": terminated,
            "truncated": truncated
        }
        
        if observation.done:
            self.logger.info(
                f"Episode {self._state_manager.episode_id} ended",
                extra={
                    "total_reward": self._state_manager.cumulative_reward,
                    "steps": self._state_manager.step_count,
                    "resolution_status": self._state_manager.resolution_status
                }
            )
        
        return observation
    
    @property
    def state(self) -> CustomerServiceState:
        """Return current environment state."""
        if self._state_manager is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self._state_manager.to_state()
```

**Key Implementation Notes**:
1. **Dependency Injection**: All dependencies injected via constructor for testability
2. **Error Handling**: Explicit runtime checks for uninitialized state
3. **Logging**: Structured logging at INFO (episode lifecycle) and DEBUG (step details)
4. **OpenEnv Contract**: `reset()` returns Observation, `step()` returns Observation (not tuple)
5. **Reward on Observation**: Reward set directly on observation object per OpenEnv spec

**Success Criteria**:
- `reset()` produces valid initial observation
- `step()` with tool action executes tool and returns observation with done=False
- `step()` with terminal action returns observation with done=True
- Episode truncates at MAX_STEPS
- All observations have correct shape (81-dim when converted to numpy)
- State property returns valid CustomerServiceState

---

#### 3.1.3 `episode_manager.py`

**Purpose**: Manage episode lifecycle, query sampling, and TF-IDF encoding.

**Dependencies**: `sklearn.feature_extraction.text`, `numpy`, `src.service.data.query_repository`

**Class Signature**:

```python
from typing import Dict, List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.service.data.query_repository import QueryRepository
import logging

class EpisodeManager:
    """
    Manages episode lifecycle and query dataset.
    
    Responsibilities:
    - Load and cache query datasets
    - Sample queries for episodes (with optional seeding)
    - Encode queries to TF-IDF vectors
    - Track episode statistics
    """
    
    def __init__(
        self,
        query_repository: QueryRepository,
        embedding_dim: int = 64,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize episode manager.
        
        Args:
            query_repository: Query dataset repository
            embedding_dim: Dimension of TF-IDF embeddings
            logger: Optional logger instance
        """
        self.query_repository = query_repository
        self.embedding_dim = embedding_dim
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize TF-IDF vectorizer
        self._vectorizer = TfidfVectorizer(
            max_features=embedding_dim,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Fit vectorizer on training corpus
        training_queries = query_repository.get_training_queries()
        corpus = [q["query_text"] for q in training_queries]
        self._vectorizer.fit(corpus)
        
        self.logger.info(
            f"EpisodeManager initialized with {len(training_queries)} training queries"
        )
        
        self._episode_count = 0
    
    def sample_query(self, seed: Optional[int] = None) -> Dict:
        """
        Sample a query for a new episode.
        
        Args:
            seed: Optional random seed for reproducibility
        
        Returns:
            Query data dictionary with keys:
            - query_text: str
            - category: str (order_status, refund, account, etc.)
            - customer_tier: str (bronze, silver, gold)
            - urgency_score: float [0, 1]
            - required_tools: List[str]
            - expected_resolution: str
        """
        if seed is not None:
            np.random.seed(seed)
        
        query_data = self.query_repository.sample_random_query()
        self._episode_count += 1
        
        self.logger.debug(
            f"Sampled query for episode {self._episode_count}",
            extra={"category": query_data["category"]}
        )
        
        return query_data
    
    def encode_query(self, query_text: str) -> np.ndarray:
        """
        Encode query text to TF-IDF vector.
        
        Args:
            query_text: Raw query string
        
        Returns:
            64-dimensional TF-IDF vector
        """
        vector = self._vectorizer.transform([query_text]).toarray()[0]
        return vector.astype(np.float32)
    
    def get_episode_count(self) -> int:
        """Return total number of episodes sampled."""
        return self._episode_count
```

**Success Criteria**:
- Loads training queries successfully
- TF-IDF vectorizer fits without errors
- `sample_query()` returns valid query dict with all required keys
- `encode_query()` produces 64-dim vector
- Seeded sampling produces reproducible results

---

#### 3.1.4 `state_manager.py`

**Purpose**: Track mutable episode state internally (not exposed via OpenEnv API).

**Dependencies**: `models.py`, `uuid`

**Class Signature**:

```python
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from uuid import uuid4
from src.schemas.environment import CustomerServiceState

@dataclass
class StateManager:
    """
    Internal mutable state tracker for episodes.
    
    This is NOT the OpenEnv State object. It's an internal helper
    for tracking episode progress and computing rewards.
    """
    episode_id: str = field(default_factory=lambda: str(uuid4()))
    query_text: str = ""
    query_category: str = "unknown"
    customer_tier: str = "bronze"
    urgency_score: float = 0.0
    required_tools: List[str] = field(default_factory=list)
    
    step_count: int = 0
    max_steps: int = 15
    
    tools_invoked: List[str] = field(default_factory=list)
    tool_results: List[Dict] = field(default_factory=list)
    
    resolution_status: str = "in_progress"  # in_progress | resolved | escalated
    terminal_action: Optional[str] = None
    
    cumulative_reward: float = 0.0
    
    def __init__(self, episode_id: Optional[str], query_data: Dict, max_steps: int):
        """Initialize from query data."""
        self.episode_id = episode_id or str(uuid4())
        self.query_text = query_data["query_text"]
        self.query_category = query_data["category"]
        self.customer_tier = query_data["customer_tier"]
        self.urgency_score = query_data["urgency_score"]
        self.required_tools = query_data["required_tools"]
        self.max_steps = max_steps
        
        self.step_count = 0
        self.tools_invoked = []
        self.tool_results = []
        self.resolution_status = "in_progress"
        self.terminal_action = None
        self.cumulative_reward = 0.0
    
    def record_tool_invocation(self, tool_name: str, result: Dict) -> None:
        """Record a tool invocation and its result."""
        self.tools_invoked.append(tool_name)
        self.tool_results.append({
            "tool": tool_name,
            "result": result,
            "step": self.step_count
        })
    
    def record_terminal_action(self, action_name: str) -> None:
        """Record terminal action taken."""
        self.terminal_action = action_name
        
        if action_name == "resolve_query":
            self.resolution_status = "resolved"
        elif action_name == "escalate_to_human_agent":
            self.resolution_status = "escalated"
        else:
            self.resolution_status = "routed"
    
    def increment_step(self) -> None:
        """Increment step counter."""
        self.step_count += 1
    
    def add_reward(self, reward: float) -> None:
        """Add to cumulative reward."""
        self.cumulative_reward += reward
    
    def get_context(self) -> Dict:
        """Get current context for tool execution."""
        return {
            "query_text": self.query_text,
            "query_category": self.query_category,
            "customer_tier": self.customer_tier,
            "tools_invoked": self.tools_invoked,
            "tool_results": self.tool_results,
            "step": self.step_count
        }
    
    def to_state(self) -> CustomerServiceState:
        """Convert to OpenEnv State object."""
        return CustomerServiceState(
            episode_id=self.episode_id,
            step_count=self.step_count,
            query_text=self.query_text,
            query_category=self.query_category,
            customer_tier=self.customer_tier,
            urgency_score=self.urgency_score,
            tools_invoked_names=self.tools_invoked.copy(),
            tool_results=self.tool_results.copy(),
            resolution_status=self.resolution_status,
            escalation_reason=self.terminal_action or "",
            required_tools=self.required_tools.copy()
        )
```

**Success Criteria**:
- Initializes correctly from query data
- Records tool invocations and results
- Tracks terminal actions and resolution status
- Converts to CustomerServiceState correctly

---

#### 3.1.5 `reward_calculator.py`

**Purpose**: Compute multi-signal reward based on episode state.

**Dependencies**: `state_manager.py`

**Reward Components** (7 signals):

1. **Resolution Success**: +10.0 if resolved with all required tools, -5.0 if resolved without required tools
2. **Efficiency**: +2.0 per step saved (max_steps - actual_steps)
3. **Redundancy Penalty**: -1.0 per duplicate tool call
4. **Sentiment**: +3.0 for positive resolution, -2.0 for negative
5. **Escalation Correctness**: +5.0 if escalated when required, -8.0 if escalated unnecessarily
6. **Speed Bonus**: +1.0 if resolved in ≤3 steps
7. **Step Penalty**: -0.1 per step (encourages efficiency)

**Class Signature**:

```python
from typing import Dict
from src.service.environment.state_manager import StateManager
import logging

class RewardCalculator:
    """
    Multi-signal reward computation for customer service environment.
    """
    
    # Reward weights
    RESOLUTION_SUCCESS = 10.0
    RESOLUTION_FAILURE = -5.0
    EFFICIENCY_WEIGHT = 2.0
    REDUNDANT_TOOL_PENALTY = -1.0
    SENTIMENT_POSITIVE = 3.0
    SENTIMENT_NEGATIVE = -2.0
    CORRECT_ESCALATION = 5.0
    WRONG_ESCALATION = -8.0
    SPEED_BONUS = 1.0
    SPEED_THRESHOLD = 3
    STEP_PENALTY = -0.1
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
    
    def compute(
        self,
        state_manager: StateManager,
        action_name: str,
        terminated: bool,
        truncated: bool
    ) -> float:
        """
        Compute reward for current step.
        
        Args:
            state_manager: Current episode state
            action_name: Action taken this step
            terminated: Whether episode terminated naturally
            truncated: Whether episode was truncated
        
        Returns:
            Scalar reward value
        """
        reward = 0.0
        
        # Step penalty (always applied)
        reward += self.STEP_PENALTY
        
        # Terminal rewards
        if terminated:
            reward += self._compute_terminal_reward(state_manager, action_name)
        
        # Truncation penalty
        if truncated:
            reward += self.RESOLUTION_FAILURE
        
        # Redundancy penalty (applied every step)
        redundant_count = self._count_redundant_tools(state_manager.tools_invoked)
        reward += redundant_count * self.REDUNDANT_TOOL_PENALTY
        
        state_manager.add_reward(reward)
        
        self.logger.debug(
            f"Reward computed: {reward:.2f}",
            extra={
                "action": action_name,
                "terminated": terminated,
                "truncated": truncated
            }
        )
        
        return reward
    
    def _compute_terminal_reward(
        self,
        state_manager: StateManager,
        action_name: str
    ) -> float:
        """Compute reward for terminal actions."""
        reward = 0.0
        
        if action_name == "resolve_query":
            # Check if all required tools were called
            required_tools_called = all(
                tool in state_manager.tools_invoked
                for tool in state_manager.required_tools
            )
            
            if required_tools_called:
                reward += self.RESOLUTION_SUCCESS
                
                # Speed bonus
                if state_manager.step_count <= self.SPEED_THRESHOLD:
                    reward += self.SPEED_BONUS
                
                # Efficiency bonus
                steps_saved = state_manager.max_steps - state_manager.step_count
                reward += steps_saved * self.EFFICIENCY_WEIGHT
                
                # Sentiment (simplified: assume positive if resolved correctly)
                reward += self.SENTIMENT_POSITIVE
            else:
                reward += self.RESOLUTION_FAILURE
                reward += self.SENTIMENT_NEGATIVE
        
        elif action_name == "escalate_to_human_agent":
            # Check if escalation was necessary
            # (Simplified: escalation correct if query category is "complex")
            escalation_needed = state_manager.query_category == "complex"
            
            if escalation_needed:
                reward += self.CORRECT_ESCALATION
            else:
                reward += self.WRONG_ESCALATION
        
        else:  # Other terminal actions (routing)
            # Neutral reward for routing
            reward += 0.0
        
        return reward
    
    def _count_redundant_tools(self, tools_invoked: List[str]) -> int:
        """Count number of redundant tool calls."""
        return len(tools_invoked) - len(set(tools_invoked))
```

**Success Criteria**:
- Returns scalar float reward
- Terminal rewards computed correctly
- Redundancy penalty applied
- All reward components sum correctly

---

#### 3.1.6 `observation_builder.py`

**Purpose**: Construct observation vectors from episode state.

**Dependencies**: `models.py`, `state_manager.py`, `episode_manager.py`

**Class Signature**:

```python
from src.schemas.environment import CustomerServiceObservation
from src.service.environment.state_manager import StateManager
from src.service.environment.episode_manager import EpisodeManager
import numpy as np
from typing import Dict

class ObservationBuilder:
    """
    Builds observation vectors from episode state.
    
    Observation components:
    - query_embedding: 64-dim TF-IDF vector
    - tools_invoked: 7-dim binary vector
    - step_number: normalized [0, 1]
    - urgency_level: normalized [0, 1]
    - customer_tier_encoding: 3-dim one-hot
    - tool_result_count: normalized [0, 1]
    - resolution_confidence: placeholder [0, 1]
    - context_features: 4-dim additional features
    """
    
    TOOL_INDEX_MAP = {
        "invoke_order_service": 0,
        "invoke_refund_service": 1,
        "invoke_customer_service": 2,
        "invoke_auth_service": 3,
        "invoke_logistics_service": 4,
        "invoke_inventory_service": 5,
        "invoke_knowledge_base": 6,
    }
    
    TIER_ENCODING = {
        "bronze": [1.0, 0.0, 0.0],
        "silver": [0.0, 1.0, 0.0],
        "gold": [0.0, 0.0, 1.0],
    }
    
    def __init__(self, episode_manager: EpisodeManager):
        self.episode_manager = episode_manager
    
    def build(self, state_manager: StateManager) -> CustomerServiceObservation:
        """
        Build observation from current state.
        
        Args:
            state_manager: Current episode state
        
        Returns:
            CustomerServiceObservation with all fields populated
        """
        # Query embedding
        query_embedding = self.episode_manager.encode_query(
            state_manager.query_text
        ).tolist()
        
        # Tools invoked (binary vector)
        tools_invoked = [0.0] * 7
        for tool_name in state_manager.tools_invoked:
            if tool_name in self.TOOL_INDEX_MAP:
                tools_invoked[self.TOOL_INDEX_MAP[tool_name]] = 1.0
        
        # Normalized step
        step_number = min(state_manager.step_count / state_manager.max_steps, 1.0)
        
        # Urgency level
        urgency_level = state_manager.urgency_score
        
        # Customer tier encoding
        customer_tier_encoding = self.TIER_ENCODING.get(
            state_manager.customer_tier,
            [1.0, 0.0, 0.0]
        )
        
        # Tool result count
        tool_result_count = min(len(state_manager.tool_results) / 7.0, 1.0)
        
        # Resolution confidence (placeholder for now)
        resolution_confidence = 0.5
        
        # Context features (placeholder)
        context_features = [
            float(len(state_manager.tools_invoked) > 0),
            float(state_manager.step_count > 5),
            float(state_manager.urgency_score > 0.7),
            float(state_manager.customer_tier == "gold")
        ]
        
        return CustomerServiceObservation(
            query_embedding=query_embedding,
            tools_invoked=tools_invoked,
            step_number=step_number,
            urgency_level=urgency_level,
            customer_tier_encoding=customer_tier_encoding,
            tool_result_count=tool_result_count,
            resolution_confidence=resolution_confidence,
            context_features=context_features,
            done=False,  # Set by environment
            reward=None,  # Set by environment
            metadata={}   # Set by environment
        )
```

**Success Criteria**:
- Produces valid CustomerServiceObservation
- All vector dimensions correct
- Normalized values in [0, 1]
- One-hot encodings sum to 1.0

---

### 3.2 Business Tools Module (`src/service/business_tools/`)

#### 3.2.1 `base_tool.py`

**Purpose**: Abstract interface for business tools.

**Class Signature**:

```python
from abc import ABC, abstractmethod
from typing import Dict, Optional
from pydantic import BaseModel

class ToolRequest(BaseModel):
    """Base request model for tool invocations."""
    context: Dict
    timeout: Optional[float] = 5.0

class ToolResponse(BaseModel):
    """Base response model for tool results."""
    success: bool
    data: Dict
    error: Optional[str] = None
    execution_time_ms: float

class BaseTool(ABC):
    """
    Abstract base class for business tools.
    
    All tools must implement:
    - execute(): Perform the tool's business logic
    - validate_context(): Validate required context fields
    """
    
    @abstractmethod
    def execute(self, request: ToolRequest) -> ToolResponse:
        """
        Execute tool logic.
        
        Args:
            request: Tool request with context and timeout
        
        Returns:
            Tool response with success status and data
        """
        pass
    
    @abstractmethod
    def validate_context(self, context: Dict) -> bool:
        """
        Validate that context contains required fields.
        
        Args:
            context: Context dictionary
        
        Returns:
            True if valid, False otherwise
        """
        pass
    
    @property
    @abstractmethod
    def tool_name(self) -> str:
        """Return tool identifier."""
        pass
```

**Success Criteria**:
- All concrete tools inherit from BaseTool
- All tools implement required methods
- ToolRequest and ToolResponse validate correctly

---

#### 3.2.2 `tool_executor.py`

**Purpose**: Orchestrate tool invocations with error handling and retries.

**Dependencies**: `base_tool.py`, `tenacity`, `httpx`

**Class Signature**:

```python
from typing import Dict, Optional
from src.business_tools.base_tool import BaseTool, ToolRequest, ToolResponse
from tenacity import retry, stop_after_attempt, wait_exponential
import httpx
import logging
import time

class ToolExecutor:
    """
    Orchestrates business tool invocations.
    
    Features:
    - Automatic retries with exponential backoff
    - Timeout handling
    - Error logging and metrics
    - HTTP client pooling
    """
    
    def __init__(
        self,
        api_base_url: str,
        timeout: float = 5.0,
        max_retries: int = 3,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize tool executor.
        
        Args:
            api_base_url: Base URL for business API services
            timeout: Default timeout for tool calls
            max_retries: Maximum retry attempts
            logger: Optional logger instance
        """
        self.api_base_url = api_base_url
        self.default_timeout = timeout
        self.max_retries = max_retries
        self.logger = logger or logging.getLogger(__name__)
        
        # HTTP client with connection pooling
        self.client = httpx.Client(
            base_url=api_base_url,
            timeout=timeout,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )
        
        # Tool registry
        self._tools: Dict[str, BaseTool] = {}
    
    def register_tool(self, tool: BaseTool) -> None:
        """Register a tool for execution."""
        self._tools[tool.tool_name] = tool
        self.logger.info(f"Registered tool: {tool.tool_name}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10)
    )
    def execute(
        self,
        tool_name: str,
        context: Dict,
        timeout: Optional[float] = None
    ) -> Dict:
        """
        Execute a business tool.
        
        Args:
            tool_name: Name of tool to execute
            context: Execution context
            timeout: Optional timeout override
        
        Returns:
            Tool result dictionary
        
        Raises:
            ValueError: If tool not registered
            TimeoutError: If execution exceeds timeout
        """
        if tool_name not in self._tools:
            raise ValueError(f"Tool not registered: {tool_name}")
        
        tool = self._tools[tool_name]
        
        # Validate context
        if not tool.validate_context(context):
            self.logger.warning(
                f"Invalid context for tool: {tool_name}",
                extra={"context": context}
            )
            return {
                "success": False,
                "error": "Invalid context",
                "data": {}
            }
        
        # Execute tool
        start_time = time.time()
        try:
            request = ToolRequest(
                context=context,
                timeout=timeout or self.default_timeout
            )
            response = tool.execute(request)
            
            execution_time = (time.time() - start_time) * 1000
            
            self.logger.info(
                f"Tool executed: {tool_name}",
                extra={
                    "success": response.success,
                    "execution_time_ms": execution_time
                }
            )
            
            return response.model_dump()
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            self.logger.error(
                f"Tool execution failed: {tool_name}",
                extra={"error": str(e), "execution_time_ms": execution_time},
                exc_info=True
            )
            return {
                "success": False,
                "error": str(e),
                "data": {},
                "execution_time_ms": execution_time
            }
    
    def close(self) -> None:
        """Close HTTP client."""
        self.client.close()
```

**Success Criteria**:
- Registers tools correctly
- Executes tools with retries
- Handles timeouts gracefully
- Returns consistent response format

---

#### 3.2.3 Individual Tool Implementations

Each tool (order_service.py, refund_service.py, etc.) follows this pattern:

```python
from src.business_tools.base_tool import BaseTool, ToolRequest, ToolResponse
import httpx
import time

class OrderService(BaseTool):
    """Order management service integration."""
    
    def __init__(self, http_client: httpx.Client):
        self.client = http_client
    
    @property
    def tool_name(self) -> str:
        return "invoke_order_service"
    
    def validate_context(self, context: Dict) -> bool:
        """Validate context contains order_id or customer_id."""
        return "order_id" in context or "customer_id" in context
    
    def execute(self, request: ToolRequest) -> ToolResponse:
        """Call order API endpoint."""
        start_time = time.time()
        
        try:
            # Extract order_id from context or query
            order_id = request.context.get("order_id", "ORD-12345")
            
            # Call mock API
            response = self.client.get(
                f"/mock/orders/{order_id}",
                timeout=request.timeout
            )
            response.raise_for_status()
            
            execution_time = (time.time() - start_time) * 1000
            
            return ToolResponse(
                success=True,
                data=response.json(),
                execution_time_ms=execution_time
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return ToolResponse(
                success=False,
                data={},
                error=str(e),
                execution_time_ms=execution_time
            )
```

**Tools to Implement**:
1. `order_service.py` → GET /mock/orders/{order_id}
2. `refund_service.py` → POST /mock/refunds/
3. `customer_service.py` → GET /mock/customers/{customer_id}
4. `auth_service.py` → POST /mock/auth/reset
5. `logistics_service.py` → GET /mock/shipments/{tracking_id}
6. `inventory_service.py` → GET /mock/products/{product_id}/stock
7. `knowledge_base_service.py` → POST /mock/kb/search

**Success Criteria** (per tool):
- Implements BaseTool interface
- Validates context correctly
- Calls correct API endpoint
- Returns ToolResponse with correct structure

---

### 3.3 Orchestration Module (`src/service/orchestration/`)

#### 3.3.1 `process_state.py`

**Purpose**: Define LangGraph state for business process orchestration.

**Dependencies**: `langgraph`, `typing`

```python
from typing import TypedDict, Annotated, List, Dict
import operator

class BusinessProcessState(TypedDict):
    """
    State for customer service business process orchestration.
    
    This state flows through the LangGraph nodes and accumulates
    information as the process progresses.
    """
    # Input
    query_text: str
    query_category: str
    customer_tier: str
    urgency_score: float
    
    # Process tracking
    current_service: str  # "triage" | "resolution" | "escalation"
    step_number: int
    episode_id: str
    
    # Tool invocations (accumulated)
    tools_invoked: Annotated[List[str], operator.add]
    tool_results: Annotated[List[Dict], operator.add]
    
    # Decision tracking (accumulated)
    decision_trace: Annotated[List[Dict], operator.add]
    
    # Outcomes
    resolution_status: str  # "in_progress" | "resolved" | "escalated" | "routed"
    resolution_text: str
    escalation_reason: str
    
    # Metrics
    total_reward: float
    execution_time_ms: float
```

**Success Criteria**:
- TypedDict validates correctly
- Annotated fields accumulate properly in LangGraph
- All fields have correct types

---

#### 3.3.2 `services/base_service.py`

**Purpose**: Abstract interface for orchestration services.

```python
from abc import ABC, abstractmethod
from typing import Dict, Tuple
from src.service.orchestration.process_state import BusinessProcessState

class BaseOrchestrationService(ABC):
    """
    Abstract base for orchestration services.
    
    Services make decisions about which actions to take
    in the business process.
    """
    
    @abstractmethod
    def decide(
        self,
        state: BusinessProcessState
    ) -> Tuple[int, str]:
        """
        Decide next action based on current state.
        
        Args:
            state: Current business process state
        
        Returns:
            Tuple of (action_id, reasoning)
        """
        pass
    
    @abstractmethod
    def get_available_actions(self, state: BusinessProcessState) -> List[int]:
        """
        Get list of valid actions for current state.
        
        Args:
            state: Current business process state
        
        Returns:
            List of valid action IDs
        """
        pass
    
    @property
    @abstractmethod
    def service_name(self) -> str:
        """Return service identifier."""
        pass
```

---

#### 3.3.3 `services/triage_service.py`

**Purpose**: Initial query classification and first tool selection.

```python
from src.orchestration.services.base_service import BaseOrchestrationService
from src.service.orchestration.process_state import BusinessProcessState
from src.orchestration.decision_engine.gemini_engine import GeminiDecisionEngine
from typing import Tuple, List
import logging

class TriageService(BaseOrchestrationService):
    """
    Triage service for initial query classification.
    
    Responsibilities:
    - Classify query intent
    - Select first tool to invoke
    - Set urgency and priority
    
    Available actions: 0-6 (tools only)
    """
    
    AVAILABLE_ACTIONS = list(range(7))  # Tools 0-6
    
    ROLE_PROMPT = """You are a customer service triage specialist.
Your role is to:
1. Quickly classify the customer query
2. Identify the most relevant business tool to gather initial information
3. Set appropriate urgency level

Available tools:
- 0: invoke_order_service (order status, delivery, items)
- 1: invoke_refund_service (refunds, returns)
- 2: invoke_customer_service (account info, history)
- 3: invoke_auth_service (password, login issues)
- 4: invoke_logistics_service (shipping, tracking)
- 5: invoke_inventory_service (product availability)
- 6: invoke_knowledge_base (policies, FAQs)

Select the SINGLE most relevant tool to start with."""
    
    def __init__(
        self,
        decision_engine: GeminiDecisionEngine,
        logger: Optional[logging.Logger] = None
    ):
        self.decision_engine = decision_engine
        self.logger = logger or logging.getLogger(__name__)
    
    @property
    def service_name(self) -> str:
        return "triage"
    
    def get_available_actions(self, state: BusinessProcessState) -> List[int]:
        """Return available tool actions."""
        return self.AVAILABLE_ACTIONS
    
    def decide(self, state: BusinessProcessState) -> Tuple[int, str]:
        """
        Decide first tool to invoke.
        
        Args:
            state: Current process state
        
        Returns:
            Tuple of (action_id, reasoning)
        """
        state_summary = {
            "query": state["query_text"],
            "category": state["query_category"],
            "customer_tier": state["customer_tier"],
            "urgency": state["urgency_score"]
        }
        
        action_id, reasoning = self.decision_engine.choose_action(
            state_summary=state_summary,
            role_prompt=self.ROLE_PROMPT,
            available_actions=self.AVAILABLE_ACTIONS
        )
        
        self.logger.info(
            f"Triage decision: action {action_id}",
            extra={"reasoning": reasoning}
        )
        
        return action_id, reasoning
```

**Success Criteria**:
- Returns valid tool action (0-6)
- Provides reasoning
- Integrates with decision engine

---

#### 3.3.4 `services/resolution_service.py`

**Purpose**: Iterative problem resolution with tool invocations.

```python
from src.orchestration.services.base_service import BaseOrchestrationService
from src.service.orchestration.process_state import BusinessProcessState
from src.orchestration.decision_engine.gemini_engine import GeminiDecisionEngine
from typing import Tuple, List
import logging

class ResolutionService(BaseOrchestrationService):
    """
    Resolution service for iterative problem solving.
    
    Responsibilities:
    - Decide whether to invoke more tools or terminate
    - Select next tool based on gathered information
    - Determine when sufficient information is available
    
    Available actions: 0-11 (all actions)
    Constraints:
    - Cannot invoke same tool twice
    - Must terminate after 6 tool invocations
    """
    
    MAX_TOOL_INVOCATIONS = 6
    
    ROLE_PROMPT = """You are a customer service resolution specialist.
Your role is to:
1. Analyze information gathered so far
2. Decide if you have enough information to resolve the query
3. If not, select the next most relevant tool
4. If yes, choose appropriate terminal action

Available actions:
Tools (0-6): invoke_order_service, invoke_refund_service, invoke_customer_service,
             invoke_auth_service, invoke_logistics_service, invoke_inventory_service,
             invoke_knowledge_base

Terminals (7-11):
- 7: resolve_query (you have all needed information)
- 8: request_customer_information (need more from customer)
- 9: route_to_billing_department
- 10: route_to_technical_support
- 11: escalate_to_human_agent (complex case)

Do NOT invoke the same tool twice. Choose terminal action when appropriate."""
    
    def __init__(
        self,
        decision_engine: GeminiDecisionEngine,
        logger: Optional[logging.Logger] = None
    ):
        self.decision_engine = decision_engine
        self.logger = logger or logging.getLogger(__name__)
    
    @property
    def service_name(self) -> str:
        return "resolution"
    
    def get_available_actions(self, state: BusinessProcessState) -> List[int]:
        """
        Return available actions based on current state.
        
        Rules:
        - Cannot invoke already-invoked tools
        - Must use terminal action if 6 tools invoked
        """
        tools_invoked = state["tools_invoked"]
        
        # Force terminal if max tools reached
        if len(tools_invoked) >= self.MAX_TOOL_INVOCATIONS:
            return list(range(7, 12))  # Terminals only
        
        # Available tools (not yet invoked)
        tool_name_to_id = {
            "invoke_order_service": 0,
            "invoke_refund_service": 1,
            "invoke_customer_service": 2,
            "invoke_auth_service": 3,
            "invoke_logistics_service": 4,
            "invoke_inventory_service": 5,
            "invoke_knowledge_base": 6,
        }
        
        invoked_ids = {
            tool_name_to_id[name]
            for name in tools_invoked
            if name in tool_name_to_id
        }
        
        available_tools = [i for i in range(7) if i not in invoked_ids]
        terminals = list(range(7, 12))
        
        return available_tools + terminals
    
    def decide(self, state: BusinessProcessState) -> Tuple[int, str]:
        """
        Decide next action in resolution process.
        
        Args:
            state: Current process state
        
        Returns:
            Tuple of (action_id, reasoning)
        """
        available_actions = self.get_available_actions(state)
        
        state_summary = {
            "query": state["query_text"],
            "category": state["query_category"],
            "tools_invoked": state["tools_invoked"],
            "tool_results": state["tool_results"],
            "step": state["step_number"]
        }
        
        action_id, reasoning = self.decision_engine.choose_action(
            state_summary=state_summary,
            role_prompt=self.ROLE_PROMPT,
            available_actions=available_actions
        )
        
        self.logger.info(
            f"Resolution decision: action {action_id}",
            extra={"reasoning": reasoning, "available": available_actions}
        )
        
        return action_id, reasoning
```

**Success Criteria**:
- Returns valid action from available set
- Enforces tool invocation limits
- Forces terminal action when appropriate

---

#### 3.3.5 `services/escalation_service.py`

**Purpose**: Final quality gate and routing decision.

```python
from src.orchestration.services.base_service import BaseOrchestrationService
from src.service.orchestration.process_state import BusinessProcessState
from src.orchestration.decision_engine.gemini_engine import GeminiDecisionEngine
from typing import Tuple, List
import logging

class EscalationService(BaseOrchestrationService):
    """
    Escalation service for final quality gate.
    
    Responsibilities:
    - Review resolution decision
    - Confirm appropriate terminal action
    - Provide final routing
    
    Available actions: 7-11 (terminals only)
    """
    
    AVAILABLE_ACTIONS = list(range(7, 12))  # Terminals only
    
    ROLE_PROMPT = """You are a customer service quality assurance specialist.
Your role is to:
1. Review all information gathered
2. Confirm the resolution decision is appropriate
3. Select the final terminal action

Available terminal actions:
- 7: resolve_query (complete resolution with all needed info)
- 8: request_customer_information (need customer to provide more details)
- 9: route_to_billing_department (billing-specific issue)
- 10: route_to_technical_support (technical issue beyond scope)
- 11: escalate_to_human_agent (complex case requiring human judgment)

Choose the most appropriate terminal action based on the full context."""
    
    def __init__(
        self,
        decision_engine: GeminiDecisionEngine,
        logger: Optional[logging.Logger] = None
    ):
        self.decision_engine = decision_engine
        self.logger = logger or logging.getLogger(__name__)
    
    @property
    def service_name(self) -> str:
        return "escalation"
    
    def get_available_actions(self, state: BusinessProcessState) -> List[int]:
        """Return terminal actions only."""
        return self.AVAILABLE_ACTIONS
    
    def decide(self, state: BusinessProcessState) -> Tuple[int, str]:
        """
        Decide final terminal action.
        
        Args:
            state: Current process state
        
        Returns:
            Tuple of (action_id, reasoning)
        """
        state_summary = {
            "query": state["query_text"],
            "category": state["query_category"],
            "tools_invoked": state["tools_invoked"],
            "tool_results": state["tool_results"],
            "decision_trace": state["decision_trace"],
            "step": state["step_number"]
        }
        
        action_id, reasoning = self.decision_engine.choose_action(
            state_summary=state_summary,
            role_prompt=self.ROLE_PROMPT,
            available_actions=self.AVAILABLE_ACTIONS
        )
        
        self.logger.info(
            f"Escalation decision: action {action_id}",
            extra={"reasoning": reasoning}
        )
        
        return action_id, reasoning
```

**Success Criteria**:
- Returns valid terminal action (7-11)
- Provides quality gate reasoning
- Integrates with decision engine

---

#### 3.3.6 `decision_engine/gemini_engine.py`

**Purpose**: Gemini 2.5 Pro integration for action selection.

**Dependencies**: `google-genai`, `src.config.settings`

```python
from google import genai
from typing import Dict, List, Tuple
import json
import logging

class GeminiDecisionEngine:
    """
    Gemini 2.5 Pro decision engine for action selection.
    
    Features:
    - Structured JSON output
    - Heuristic fallback for invalid responses
    - Temperature control for consistency
    """
    
    ACTION_DESCRIPTIONS = {
        0: "invoke_order_service — Look up order status, items, delivery date",
        1: "invoke_refund_service — Initiate or check refund request",
        2: "invoke_customer_service — Get customer account info and history",
        3: "invoke_auth_service — Reset password or resolve login issues",
        4: "invoke_logistics_service — Track shipment and delivery status",
        5: "invoke_inventory_service — Check product availability and stock",
        6: "invoke_knowledge_base — Search policies, FAQs, and documentation",
        7: "resolve_query — Provide complete resolution to customer",
        8: "request_customer_information — Ask customer for additional details",
        9: "route_to_billing_department — Transfer to billing specialists",
        10: "route_to_technical_support — Transfer to technical team",
        11: "escalate_to_human_agent — Escalate to human agent for complex case",
    }
    
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash-exp",
        temperature: float = 0.3,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize Gemini decision engine.
        
        Args:
            api_key: Gemini API key
            model: Model identifier
            temperature: Sampling temperature
            logger: Optional logger instance
        """
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.logger = logger or logging.getLogger(__name__)
    
    def choose_action(
        self,
        state_summary: Dict,
        role_prompt: str,
        available_actions: List[int]
    ) -> Tuple[int, str]:
        """
        Choose action using Gemini LLM.
        
        Args:
            state_summary: Current state information
            role_prompt: Role-specific system prompt
            available_actions: List of valid action IDs
        
        Returns:
            Tuple of (action_id, reasoning)
        """
        prompt = self._build_prompt(state_summary, available_actions)
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    system_instruction=role_prompt,
                    response_mime_type="application/json",
                    response_schema={
                        "type": "object",
                        "properties": {
                            "action": {"type": "integer"},
                            "reasoning": {"type": "string"}
                        },
                        "required": ["action", "reasoning"]
                    },
                    max_output_tokens=256,
                    temperature=self.temperature,
                )
            )
            
            data = json.loads(response.text)
            action = int(data["action"])
            reasoning = data.get("reasoning", "")
            
            # Validate action is in available set
            if action in available_actions:
                self.logger.debug(
                    f"Gemini selected action {action}",
                    extra={"reasoning": reasoning}
                )
                return action, reasoning
            else:
                self.logger.warning(
                    f"Gemini returned invalid action {action}, using fallback",
                    extra={"available": available_actions}
                )
                return self._heuristic_fallback(state_summary, available_actions), "fallback"
        
        except Exception as e:
            self.logger.error(
                f"Gemini API error: {e}",
                exc_info=True
            )
            return self._heuristic_fallback(state_summary, available_actions), "error_fallback"
    
    def _build_prompt(self, state_summary: Dict, available_actions: List[int]) -> str:
        """Build prompt from state and available actions."""
        action_list = "\n".join([
            f"- {aid}: {self.ACTION_DESCRIPTIONS[aid]}"
            for aid in available_actions
        ])
        
        prompt = f"""Current State:
{json.dumps(state_summary, indent=2)}

Available Actions:
{action_list}

Select the most appropriate action and provide reasoning."""
        
        return prompt
    
    def _heuristic_fallback(
        self,
        state_summary: Dict,
        available_actions: List[int]
    ) -> int:
        """
        Heuristic fallback when LLM fails.
        
        Strategy:
        1. If tools available and not many invoked yet, pick first available tool
        2. If only terminals available, pick resolve_query (7) if present
        3. Otherwise, pick first available action
        """
        tools_invoked = state_summary.get("tools_invoked", [])
        
        # Prefer tools if available and not many invoked
        available_tools = [a for a in available_actions if a < 7]
        if available_tools and len(tools_invoked) < 3:
            return available_tools[0]
        
        # Prefer resolve_query if available
        if 7 in available_actions:
            return 7
        
        # Default to first available
        return available_actions[0]
```

**Success Criteria**:
- Connects to Gemini API successfully
- Returns valid action from available set
- Provides reasoning string
- Fallback works when API fails

---

#### 3.3.7 `process_graph.py`

**Purpose**: LangGraph orchestration of business process.

**Dependencies**: `langgraph`, `process_state.py`, `services/*`, `business_tools.tool_executor`

```python
from langgraph.graph import StateGraph, END
from src.service.orchestration.process_state import BusinessProcessState
from src.orchestration.services.triage_service import TriageService
from src.orchestration.services.resolution_service import ResolutionService
from src.orchestration.services.escalation_service import EscalationService
from src.service.business_tools.tool_executor import ToolExecutor
from src.service.environment.reward_calculator import RewardCalculator
from typing import Dict
import logging
import time

class BusinessProcessGraph:
    """
    LangGraph orchestration for customer service business process.
    
    Graph structure:
    START → triage → tool_execution → resolution → [tool_execution | escalation]
                                                  → escalation → END
    """
    
    ACTION_REGISTRY = {
        0: "invoke_order_service",
        1: "invoke_refund_service",
        2: "invoke_customer_service",
        3: "invoke_auth_service",
        4: "invoke_logistics_service",
        5: "invoke_inventory_service",
        6: "invoke_knowledge_base",
        7: "resolve_query",
        8: "request_customer_information",
        9: "route_to_billing_department",
        10: "route_to_technical_support",
        11: "escalate_to_human_agent",
    }
    
    def __init__(
        self,
        triage_service: TriageService,
        resolution_service: ResolutionService,
        escalation_service: EscalationService,
        tool_executor: ToolExecutor,
        reward_calculator: RewardCalculator,
        logger: Optional[logging.Logger] = None
    ):
        """Initialize business process graph."""
        self.triage_service = triage_service
        self.resolution_service = resolution_service
        self.escalation_service = escalation_service
        self.tool_executor = tool_executor
        self.reward_calculator = reward_calculator
        self.logger = logger or logging.getLogger(__name__)
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Construct LangGraph state graph."""
        graph = StateGraph(BusinessProcessState)
        
        # Add nodes
        graph.add_node("triage", self._triage_node)
        graph.add_node("tool_execution", self._tool_execution_node)
        graph.add_node("resolution", self._resolution_node)
        graph.add_node("escalation", self._escalation_node)
        
        # Add edges
        graph.set_entry_point("triage")
        graph.add_edge("triage", "tool_execution")
        graph.add_conditional_edges(
            "tool_execution",
            self._route_after_tool,
            {
                "resolution": "resolution",
                "escalation": "escalation"
            }
        )
        graph.add_conditional_edges(
            "resolution",
            self._route_after_resolution,
            {
                "tool_execution": "tool_execution",
                "escalation": "escalation"
            }
        )
        graph.add_edge("escalation", END)
        
        return graph.compile()
    
    def _triage_node(self, state: BusinessProcessState) -> Dict:
        """Triage node: initial classification and first tool selection."""
        self.logger.info("Executing triage node")
        
        action_id, reasoning = self.triage_service.decide(state)
        action_name = self.ACTION_REGISTRY[action_id]
        
        return {
            "current_service": "triage",
            "decision_trace": [{
                "service": "triage",
                "action_id": action_id,
                "action_name": action_name,
                "reasoning": reasoning,
                "step": state["step_number"]
            }]
        }
    
    def _tool_execution_node(self, state: BusinessProcessState) -> Dict:
        """Tool execution node: invoke business tool."""
        self.logger.info("Executing tool execution node")
        
        # Get last decision
        last_decision = state["decision_trace"][-1]
        action_name = last_decision["action_name"]
        
        # Execute tool
        context = {
            "query_text": state["query_text"],
            "query_category": state["query_category"],
            "customer_tier": state["customer_tier"]
        }
        
        tool_result = self.tool_executor.execute(
            tool_name=action_name,
            context=context
        )
        
        # Compute step reward (simplified for orchestration)
        step_reward = 0.1 if tool_result["success"] else -0.5
        
        return {
            "tools_invoked": [action_name],
            "tool_results": [tool_result],
            "step_number": state["step_number"] + 1,
            "total_reward": state["total_reward"] + step_reward
        }
    
    def _resolution_node(self, state: BusinessProcessState) -> Dict:
        """Resolution node: decide next action."""
        self.logger.info("Executing resolution node")
        
        action_id, reasoning = self.resolution_service.decide(state)
        action_name = self.ACTION_REGISTRY[action_id]
        
        return {
            "current_service": "resolution",
            "decision_trace": [{
                "service": "resolution",
                "action_id": action_id,
                "action_name": action_name,
                "reasoning": reasoning,
                "step": state["step_number"]
            }]
        }
    
    def _escalation_node(self, state: BusinessProcessState) -> Dict:
        """Escalation node: final quality gate."""
        self.logger.info("Executing escalation node")
        
        action_id, reasoning = self.escalation_service.decide(state)
        action_name = self.ACTION_REGISTRY[action_id]
        
        # Determine resolution status
        if action_name == "resolve_query":
            resolution_status = "resolved"
            resolution_text = "Query resolved successfully"
        elif action_name == "escalate_to_human_agent":
            resolution_status = "escalated"
            resolution_text = "Escalated to human agent"
        else:
            resolution_status = "routed"
            resolution_text = f"Routed via {action_name}"
        
        # Compute terminal reward
        terminal_reward = 10.0 if resolution_status == "resolved" else 0.0
        
        return {
            "current_service": "escalation",
            "resolution_status": resolution_status,
            "resolution_text": resolution_text,
            "escalation_reason": reasoning,
            "total_reward": state["total_reward"] + terminal_reward,
            "decision_trace": [{
                "service": "escalation",
                "action_id": action_id,
                "action_name": action_name,
                "reasoning": reasoning,
                "step": state["step_number"]
            }]
        }
    
    def _route_after_tool(self, state: BusinessProcessState) -> str:
        """Route after tool execution."""
        # If max steps reached, go to escalation
        if state["step_number"] >= 15:
            return "escalation"
        return "resolution"
    
    def _route_after_resolution(self, state: BusinessProcessState) -> str:
        """Route after resolution decision."""
        last_decision = state["decision_trace"][-1]
        action_id = last_decision["action_id"]
        
        # If terminal action, go to escalation
        if action_id >= 7:
            return "escalation"
        # Otherwise, execute tool
        return "tool_execution"
    
    def invoke(self, initial_state: Dict) -> BusinessProcessState:
        """
        Execute business process for a query.
        
        Args:
            initial_state: Initial state dictionary
        
        Returns:
            Final state after process completion
        """
        start_time = time.time()
        
        result = self.graph.invoke(initial_state)
        
        execution_time = (time.time() - start_time) * 1000
        result["execution_time_ms"] = execution_time
        
        self.logger.info(
            f"Process completed in {execution_time:.2f}ms",
            extra={
                "resolution_status": result["resolution_status"],
                "steps": result["step_number"],
                "total_reward": result["total_reward"]
            }
        )
        
        return result
```

**Success Criteria**:
- Graph compiles without errors
- All nodes execute correctly
- Routing logic works as specified
- Final state contains all required fields

---

### 3.4 Training Module (`src/training/`)

#### 3.4.1 SAC Algorithm Overview

**Soft Actor-Critic (SAC)** is an off-policy, model-free RL algorithm that:
- Maximizes both expected return AND entropy (encourages exploration)
- Uses twin Q-networks to reduce overestimation bias
- Learns a stochastic policy (Gaussian distribution over actions)
- Is more sample-efficient than PPO for many tasks

**Key Components**:
1. **Actor Network**: Outputs mean and log_std for Gaussian policy
2. **Twin Critic Networks**: Two Q-functions to reduce bias
3. **Target Networks**: Soft-updated copies of critics for stability
4. **Replay Buffer**: Stores transitions for off-policy learning
5. **Entropy Temperature**: Auto-tuned to balance exploration/exploitation

---

#### 3.4.2 `networks/actor_network.py`

**Purpose**: Policy network outputting Gaussian distribution parameters.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

class ActorNetwork(nn.Module):
    """
    Actor network for SAC.
    
    Outputs mean and log_std for Gaussian policy over discrete actions.
    Uses Gumbel-Softmax for discrete action sampling during training.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        log_std_min: float = -20.0,
        log_std_max: float = 2.0
    ):
        """
        Initialize actor network.
        
        Args:
            obs_dim: Observation dimension (81)
            action_dim: Action dimension (12)
            hidden_dims: Hidden layer dimensions
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
        """
        super().__init__()
        
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        # Shared trunk
        layers = []
        in_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            in_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        
        # Policy heads
        self.mean_head = nn.Linear(in_dim, action_dim)
        self.log_std_head = nn.Linear(in_dim, action_dim)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        
        # Small initialization for policy head
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.constant_(self.mean_head.bias, 0.0)
    
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            obs: Observation tensor [batch_size, obs_dim]
        
        Returns:
            Tuple of (mean, log_std) tensors [batch_size, action_dim]
        """
        features = self.trunk(obs)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std
    
    def sample(
        self,
        obs: torch.Tensor,
        deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Args:
            obs: Observation tensor [batch_size, obs_dim]
            deterministic: If True, return mean action
        
        Returns:
            Tuple of (action, log_prob)
            - action: [batch_size, action_dim] logits
            - log_prob: [batch_size] log probability
        """
        mean, log_std = self.forward(obs)
        
        if deterministic:
            action_logits = mean
            log_prob = torch.zeros(obs.shape[0], device=obs.device)
        else:
            std = log_std.exp()
            normal = Normal(mean, std)
            action_logits = normal.rsample()  # Reparameterization trick
            log_prob = normal.log_prob(action_logits).sum(dim=-1)
        
        return action_logits, log_prob
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        """
        Get discrete action for environment interaction.
        
        Args:
            obs: Observation array [obs_dim]
            deterministic: If True, return argmax action
        
        Returns:
            Discrete action ID [0, 11]
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_logits, _ = self.sample(obs_tensor, deterministic)
            action_probs = F.softmax(action_logits, dim=-1)
            action = action_probs.argmax(dim=-1).item()
        return action
```

**Success Criteria**:
- Forward pass produces correct shapes
- Sampling works with and without deterministic mode
- get_action returns valid discrete action [0, 11]
- Weights initialize correctly

---

#### 3.4.3 `networks/critic_network.py`

**Purpose**: Twin Q-function networks for value estimation.

```python
import torch
import torch.nn as nn
import numpy as np
from typing import List

class CriticNetwork(nn.Module):
    """
    Critic network for SAC (Q-function).
    
    Takes observation and action logits, outputs Q-value.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256]
    ):
        """
        Initialize critic network.
        
        Args:
            obs_dim: Observation dimension (81)
            action_dim: Action dimension (12)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # Q-network
        layers = []
        in_dim = obs_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        
        self.q_network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(
        self,
        obs: torch.Tensor,
        action_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            obs: Observation tensor [batch_size, obs_dim]
            action_logits: Action logits [batch_size, action_dim]
        
        Returns:
            Q-value tensor [batch_size, 1]
        """
        x = torch.cat([obs, action_logits], dim=-1)
        q_value = self.q_network(x)
        return q_value


class TwinCriticNetwork(nn.Module):
    """
    Twin critic networks for SAC (reduces overestimation bias).
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256]
    ):
        """Initialize twin critics."""
        super().__init__()
        self.q1 = CriticNetwork(obs_dim, action_dim, hidden_dims)
        self.q2 = CriticNetwork(obs_dim, action_dim, hidden_dims)
    
    def forward(
        self,
        obs: torch.Tensor,
        action_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both critics.
        
        Returns:
            Tuple of (q1_value, q2_value)
        """
        q1 = self.q1(obs, action_logits)
        q2 = self.q2(obs, action_logits)
        return q1, q2
    
    def q1_forward(
        self,
        obs: torch.Tensor,
        action_logits: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass through Q1 only (for policy update)."""
        return self.q1(obs, action_logits)
```

**Success Criteria**:
- Forward pass produces correct shapes
- Twin critics produce independent Q-values
- Weights initialize correctly

---

#### 3.4.4 `replay_buffer.py`

**Purpose**: Experience replay buffer for off-policy learning.

```python
import numpy as np
from typing import Tuple
import torch

class ReplayBuffer:
    """
    Experience replay buffer for SAC.
    
    Stores transitions and samples random batches for training.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        capacity: int = 100000
    ):
        """
        Initialize replay buffer.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            capacity: Maximum buffer size
        """
        self.capacity = capacity
        self.size = 0
        self.ptr = 0
        
        # Preallocate arrays
        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
    
    def add(
        self,
        obs: np.ndarray,
        action_logits: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool
    ) -> None:
        """
        Add transition to buffer.
        
        Args:
            obs: Observation [obs_dim]
            action_logits: Action logits [action_dim]
            reward: Scalar reward
            next_obs: Next observation [obs_dim]
            done: Episode done flag
        """
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action_logits
        self.rewards[self.ptr] = reward
        self.next_observations[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu")
    ) -> Tuple[torch.Tensor, ...]:
        """
        Sample random batch from buffer.
        
        Args:
            batch_size: Number of transitions to sample
            device: Device to load tensors on
        
        Returns:
            Tuple of (obs, actions, rewards, next_obs, dones)
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.observations[indices]).to(device),
            torch.FloatTensor(self.actions[indices]).to(device),
            torch.FloatTensor(self.rewards[indices]).to(device),
            torch.FloatTensor(self.next_observations[indices]).to(device),
            torch.FloatTensor(self.dones[indices]).to(device),
        )
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size
```

**Success Criteria**:
- Adds transitions correctly
- Samples random batches
- Handles buffer wraparound
- Returns tensors on correct device

---

#### 3.4.5 `sac_trainer.py`

**Purpose**: Main SAC training orchestrator.

```python
import torch
import torch.nn.functional as F
from torch.optim import Adam
from src.training.networks.actor_network import ActorNetwork
from src.training.networks.critic_network import TwinCriticNetwork
from src.training.replay_buffer import ReplayBuffer
from src.environment.customer_service_env import CustomerServiceEnvironment
from src.environment.models import CustomerServiceAction
import numpy as np
import logging
from typing import Dict, Optional

class SACTrainer:
    """
    Soft Actor-Critic (SAC) trainer for customer service environment.
    
    Features:
    - Twin Q-networks with target networks
    - Automatic entropy temperature tuning
    - Off-policy learning with replay buffer
    - Soft target updates
    """
    
    def __init__(
        self,
        env: CustomerServiceEnvironment,
        obs_dim: int = 81,
        action_dim: int = 12,
        hidden_dims: List[int] = [256, 256],
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        auto_tune_alpha: bool = True,
        buffer_capacity: int = 100000,
        batch_size: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize SAC trainer.
        
        Args:
            env: Customer service environment
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
            lr: Learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            alpha: Entropy temperature
            auto_tune_alpha: Whether to auto-tune alpha
            buffer_capacity: Replay buffer capacity
            batch_size: Training batch size
            device: Device for training
            logger: Optional logger instance
        """
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.logger = logger or logging.getLogger(__name__)
        
        # Networks
        self.actor = ActorNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic = TwinCriticNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic_target = TwinCriticNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=lr)
        
        # Entropy temperature
        self.auto_tune_alpha = auto_tune_alpha
        if auto_tune_alpha:
            self.target_entropy = -action_dim  # Heuristic
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = Adam([self.log_alpha], lr=lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(obs_dim, action_dim, buffer_capacity)
        
        # Metrics
        self.total_steps = 0
        self.episode_count = 0
        
        self.logger.info(
            f"SAC Trainer initialized on {self.device}",
            extra={
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "buffer_capacity": buffer_capacity
            }
        )
    
    def collect_episode(self) -> Dict:
        """
        Collect one episode of experience.
        
        Returns:
            Episode metrics dictionary
        """
        obs = self.env.reset()
        obs_np = obs.to_numpy()
        
        episode_reward = 0.0
        episode_steps = 0
        
        while True:
            # Select action
            action_logits, _ = self.actor.sample(
                torch.FloatTensor(obs_np).unsqueeze(0).to(self.device),
                deterministic=False
            )
            action_logits_np = action_logits.squeeze(0).cpu().numpy()
            
            # Convert to discrete action
            action_id = np.argmax(F.softmax(torch.FloatTensor(action_logits_np), dim=-1).numpy())
            
            # Step environment
            next_obs = self.env.step(CustomerServiceAction(action_id=action_id))
            next_obs_np = next_obs.to_numpy()
            
            # Store transition
            self.replay_buffer.add(
                obs_np,
                action_logits_np,
                next_obs.reward,
                next_obs_np,
                next_obs.done
            )
            
            episode_reward += next_obs.reward
            episode_steps += 1
            self.total_steps += 1
            
            if next_obs.done:
                break
            
            obs_np = next_obs_np
        
        self.episode_count += 1
        
        return {
            "episode_reward": episode_reward,
            "episode_steps": episode_steps,
            "episode_number": self.episode_count
        }
    
    def update_networks(self) -> Dict:
        """
        Update actor and critic networks.
        
        Returns:
            Training metrics dictionary
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(
            self.batch_size,
            self.device
        )
        
        # Update critic
        with torch.no_grad():
            next_action_logits, next_log_probs = self.actor.sample(next_obs)
            next_q1, next_q2 = self.critic_target(next_obs, next_action_logits)
            next_q = torch.min(next_q1, next_q2) - self.alpha * next_log_probs.unsqueeze(-1)
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Update actor
        new_action_logits, new_log_probs = self.actor.sample(obs)
        q1_new = self.critic.q1_forward(obs, new_action_logits)
        actor_loss = (self.alpha * new_log_probs.unsqueeze(-1) - q1_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update alpha
        if self.auto_tune_alpha:
            alpha_loss = -(self.log_alpha * (new_log_probs + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().item()
        
        # Soft update target networks
        self._soft_update_target()
        
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha,
            "mean_q": current_q1.mean().item()
        }
    
    def _soft_update_target(self) -> None:
        """Soft update target networks."""
        for param, target_param in zip(
            self.critic.parameters(),
            self.critic_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def train(
        self,
        total_episodes: int,
        update_frequency: int = 1,
        eval_frequency: int = 100,
        checkpoint_frequency: int = 500
    ) -> None:
        """
        Main training loop.
        
        Args:
            total_episodes: Total episodes to train
            update_frequency: Network update frequency (episodes)
            eval_frequency: Evaluation frequency (episodes)
            checkpoint_frequency: Checkpoint save frequency (episodes)
        """
        self.logger.info(f"Starting SAC training for {total_episodes} episodes")
        
        for episode in range(total_episodes):
            # Collect episode
            episode_metrics = self.collect_episode()
            
            # Update networks
            if episode % update_frequency == 0:
                update_metrics = self.update_networks()
                episode_metrics.update(update_metrics)
            
            # Log metrics
            if episode % 10 == 0:
                self.logger.info(
                    f"Episode {episode}/{total_episodes}",
                    extra=episode_metrics
                )
            
            # Evaluate
            if episode % eval_frequency == 0 and episode > 0:
                eval_metrics = self.evaluate(num_episodes=10)
                self.logger.info(
                    f"Evaluation at episode {episode}",
                    extra=eval_metrics
                )
            
            # Save checkpoint
            if episode % checkpoint_frequency == 0 and episode > 0:
                self.save_checkpoint(f"checkpoint_episode_{episode}.pt")
        
        self.logger.info("Training completed")
    
    def evaluate(self, num_episodes: int = 10) -> Dict:
        """
        Evaluate policy.
        
        Args:
            num_episodes: Number of evaluation episodes
        
        Returns:
            Evaluation metrics dictionary
        """
        self.actor.eval()
        
        total_reward = 0.0
        total_steps = 0
        
        with torch.no_grad():
            for _ in range(num_episodes):
                obs = self.env.reset()
                obs_np = obs.to_numpy()
                episode_reward = 0.0
                episode_steps = 0
                
                while True:
                    action_logits, _ = self.actor.sample(
                        torch.FloatTensor(obs_np).unsqueeze(0).to(self.device),
                        deterministic=True
                    )
                    action_id = action_logits.argmax(dim=-1).item()
                    
                    next_obs = self.env.step(CustomerServiceAction(action_id=action_id))
                    
                    episode_reward += next_obs.reward
                    episode_steps += 1
                    
                    if next_obs.done:
                        break
                    
                    obs_np = next_obs.to_numpy()
                
                total_reward += episode_reward
                total_steps += episode_steps
        
        self.actor.train()
        
        return {
            "eval_mean_reward": total_reward / num_episodes,
            "eval_mean_steps": total_steps / num_episodes
        }
    
    def save_checkpoint(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.critic_target.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "episode_count": self.episode_count,
            "alpha": self.alpha
        }, path)
        self.logger.info(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        self.total_steps = checkpoint["total_steps"]
        self.episode_count = checkpoint["episode_count"]
        self.alpha = checkpoint["alpha"]
        self.logger.info(f"Checkpoint loaded: {path}")
```

**Success Criteria**:
- Collects episodes and stores in replay buffer
- Updates networks correctly
- Soft updates target networks
- Evaluates policy deterministically
- Saves and loads checkpoints

---

## 4. Implementation Sequence

### Phase 1: Foundation (Days 1-2)
**Goal**: Set up project structure and core dependencies

**Tasks**:
1. Create project directory structure
2. Set up virtual environment and install dependencies
3. Create configuration files (production.yaml, training.yaml)
4. Implement settings.py with Pydantic settings
5. Set up logging infrastructure
6. Create .env file with API keys

**Success Criteria**:
- Project structure matches specification
- All dependencies install without errors
- Configuration loads correctly
- Logging works

**Coding Agent Instructions**:
```
1. Create directory structure exactly as specified in section 2.2
2. Create pyproject.toml with dependencies from section 2.1
3. Run: python -m venv venv && source venv/bin/activate && pip install -e .
4. Create src/config/settings.py with Pydantic BaseSettings
5. Create configs/production.yaml with all configuration parameters
6. Test: python -c "from src.config.settings import settings; print(settings)"
```

---

### Phase 2: Data Layer (Days 3-4)
**Goal**: Generate synthetic data and build knowledge base

**Tasks**:
1. Implement query_schema.py and kb_schema.py
2. Implement query_generator.py with 8 intent types
3. Implement kb_generator.py with 90 articles
4. Implement query_repository.py with sampling logic
5. Implement knowledge_base.py with BM25 search
6. Run data generation scripts

**Success Criteria**:
- 1000 training queries generated
- 100 evaluation queries generated
- 90 KB articles created
- BM25 index built
- Query sampling works

**Coding Agent Instructions**:
```
1. Implement src/data/schemas/query_schema.py with QueryData Pydantic model
2. Implement src/data/generators/query_generator.py:
   - 8 intent types: order_status, refund, account, auth, shipping, inventory, policy, complex
   - 25 templates per intent type
   - Use Faker for realistic data
   - Output to data/queries/training_queries.json
3. Implement src/data/query_repository.py:
   - Load queries from JSON
   - sample_random_query() method
   - get_training_queries() method
4. Run: python scripts/setup_environment.py
5. Test: Verify 1000 queries in data/queries/training_queries.json
```

---

### Phase 3: Environment Core (Days 5-7)
**Goal**: Implement RL environment with OpenEnv interface

**Tasks**:
1. Implement models.py (CustomerServiceAction, CustomerServiceObservation, CustomerServiceState)
2. Implement state_manager.py
3. Implement episode_manager.py with TF-IDF encoding
4. Implement reward_calculator.py with 7-signal reward
5. Implement observation_builder.py
6. Implement customer_service_env.py
7. Write unit tests for environment

**Success Criteria**:
- All models validate correctly
- Environment reset() works
- Environment step() works
- Rewards compute correctly
- Observations have correct shape (81-dim)
- Unit tests pass

**Coding Agent Instructions**:
```
1. Implement src/environment/models.py exactly as specified in section 3.1.1
   - Inherit from openenv.core base classes
   - Add all validation rules
   - Implement to_numpy() method
2. Implement src/environment/state_manager.py as specified in section 3.1.4
3. Implement src/environment/episode_manager.py:
   - Initialize TfidfVectorizer with max_features=64
   - Fit on training corpus
   - encode_query() returns 64-dim vector
4. Implement src/environment/reward_calculator.py:
   - All 7 reward components as specified
   - compute() method returns float
5. Implement src/environment/observation_builder.py:
   - build() returns CustomerServiceObservation
   - All 81 dimensions populated correctly
6. Implement src/environment/customer_service_env.py:
   - Inherit from Environment[CustomerServiceAction, CustomerServiceObservation, CustomerServiceState]
   - reset() returns CustomerServiceObservation
   - step() returns CustomerServiceObservation
   - Reward set on observation.reward
7. Write tests/unit/test_environment.py:
   - Test reset()
   - Test step() with tool action
   - Test step() with terminal action
   - Test truncation at MAX_STEPS
   - Test observation shape
8. Run: pytest tests/unit/test_environment.py -v
```

---

### Phase 4: Business Tools (Days 8-9)
**Goal**: Implement business service integrations

**Tasks**:
1. Implement base_tool.py (BaseTool, ToolRequest, ToolResponse)
2. Implement tool_executor.py with retry logic
3. Implement 7 individual tool services
4. Write unit tests for tools

**Success Criteria**:
- All tools implement BaseTool interface
- ToolExecutor registers and executes tools
- Retries work correctly
- Mock API endpoints respond
- Unit tests pass

**Coding Agent Instructions**:
```
1. Implement src/business_tools/base_tool.py as specified in section 3.2.1
2. Implement src/business_tools/tool_executor.py:
   - register_tool() method
   - execute() method with @retry decorator
   - HTTP client with connection pooling
3. Implement 7 tool services following pattern in section 3.2.3:
   - order_service.py → GET /mock/orders/{order_id}
   - refund_service.py → POST /mock/refunds/
   - customer_service.py → GET /mock/customers/{customer_id}
   - auth_service.py → POST /mock/auth/reset
   - logistics_service.py → GET /mock/shipments/{tracking_id}
   - inventory_service.py → GET /mock/products/{product_id}/stock
   - knowledge_base_service.py → POST /mock/kb/search
4. Each tool must:
   - Inherit from BaseTool
   - Implement validate_context()
   - Implement execute()
   - Return ToolResponse
5. Write tests/unit/test_tools.py:
   - Test each tool individually
   - Test ToolExecutor registration
   - Test retry logic
6. Run: pytest tests/unit/test_tools.py -v
```

---

### Phase 5: Orchestration Services (Days 10-12)
**Goal**: Implement LangGraph orchestration

**Tasks**:
1. Implement process_state.py
2. Implement decision_engine/gemini_engine.py
3. Implement services/base_service.py
4. Implement services/triage_service.py
5. Implement services/resolution_service.py
6. Implement services/escalation_service.py
7. Implement process_graph.py
8. Write integration tests

**Success Criteria**:
- All services implement BaseOrchestrationService
- Gemini engine connects and returns valid actions
- LangGraph compiles without errors
- Full process executes end-to-end
- Integration tests pass

**Coding Agent Instructions**:
```
1. Implement src/orchestration/process_state.py as specified in section 3.3.1
2. Implement src/orchestration/decision_engine/gemini_engine.py:
   - Initialize with API key from settings
   - choose_action() method with JSON schema
   - Heuristic fallback for invalid responses
3. Implement src/orchestration/services/base_service.py
4. Implement src/orchestration/services/triage_service.py:
   - Available actions: 0-6
   - Role prompt as specified
   - decide() returns (action_id, reasoning)
5. Implement src/orchestration/services/resolution_service.py:
   - Available actions: 0-11 (filtered by state)
   - Cannot repeat tools
   - Force terminal after 6 tools
6. Implement src/orchestration/services/escalation_service.py:
   - Available actions: 7-11
   - Final quality gate
7. Implement src/orchestration/process_graph.py:
   - Build StateGraph with 4 nodes
   - Add conditional edges
   - invoke() method
8. Write tests/integration/test_orchestration.py:
   - Test full process execution
   - Test routing logic
   - Test with Gemini API
9. Run: pytest tests/integration/test_orchestration.py -v
```

---

### Phase 6: SAC Training (Days 13-15)
**Goal**: Implement SAC training pipeline

**Tasks**:
1. Implement networks/actor_network.py
2. Implement networks/critic_network.py
3. Implement replay_buffer.py
4. Implement sac_trainer.py
5. Implement training_loop.py
6. Implement checkpoint_manager.py
7. Implement metrics_tracker.py
8. Write training tests

**Success Criteria**:
- Networks initialize correctly
- Replay buffer stores and samples transitions
- SAC trainer collects episodes
- Network updates work
- Checkpoints save and load
- Training runs for 100 episodes without errors

**Coding Agent Instructions**:
```
1. Implement src/training/networks/actor_network.py as specified in section 3.4.2
   - Forward pass returns (mean, log_std)
   - sample() method with reparameterization trick
   - get_action() returns discrete action
2. Implement src/training/networks/critic_network.py:
   - CriticNetwork takes obs + action_logits
   - TwinCriticNetwork has q1 and q2
3. Implement src/training/replay_buffer.py:
   - Preallocate numpy arrays
   - add() method
   - sample() method returns torch tensors
4. Implement src/training/sac_trainer.py as specified in section 3.4.5:
   - Initialize actor, twin critics, target critics
   - collect_episode() method
   - update_networks() method with SAC loss
   - Soft update target networks
   - Auto-tune alpha
   - train() main loop
   - evaluate() method
   - save_checkpoint() and load_checkpoint()
5. Write tests/unit/test_training.py:
   - Test network forward passes
   - Test replay buffer
   - Test SAC trainer initialization
6. Run small training test:
   python -c "
   from src.training.sac_trainer import SACTrainer
   from src.environment.customer_service_env import CustomerServiceEnvironment
   # Initialize env and trainer
   # Run 10 episodes
   "
7. Run: pytest tests/unit/test_training.py -v
```

---

### Phase 7: API Layer (Days 16-17)
**Goal**: Implement FastAPI endpoints

**Tasks**:
1. Implement api/routers/inference.py (production inference)
2. Implement api/routers/evaluation.py (model evaluation)
3. Implement api/routers/training.py (training control)
4. Update api/routers/business_services.py (mock services)
5. Implement api/middleware/logging.py
6. Implement api/middleware/error_handling.py
7. Update api/server.py to include all routers
8. Write API tests

**Success Criteria**:
- All endpoints respond correctly
- Inference endpoint uses trained policy
- Training control endpoints work
- Mock services still functional
- API tests pass

**Coding Agent Instructions**:
```
1. Implement src/api/routers/inference.py:
   POST /api/v1/inference/query
   - Load trained actor network
   - Execute business process graph
   - Return resolution result
   
   POST /api/v1/inference/query/stream
   - Stream process events via SSE

2. Implement src/api/routers/evaluation.py:
   POST /api/v1/evaluation/run
   - Run evaluation on test set
   - Return metrics

3. Implement src/api/routers/training.py:
   POST /api/v1/training/start
   - Start SAC training in background
   
   GET /api/v1/training/status
   - Return training progress
   
   GET /api/v1/training/metrics
   - Return training metrics

4. Implement src/api/middleware/logging.py:
   - Log all requests/responses
   - Structured logging with context

5. Implement src/api/middleware/error_handling.py:
   - Catch and format exceptions
   - Return consistent error responses

6. Update src/api/server.py:
   - Include all routers
   - Add middleware
   - Configure CORS

7. Write tests/e2e/test_api.py:
   - Test all endpoints
   - Test error handling

8. Run: pytest tests/e2e/test_api.py -v
```

---

### Phase 8: Integration & Testing (Days 18-19)
**Goal**: End-to-end integration and testing

**Tasks**:
1. Run full training pipeline (500 episodes)
2. Evaluate trained policy
3. Test production inference endpoint
4. Load testing
5. Fix bugs and edge cases
6. Documentation

**Success Criteria**:
- Training completes successfully
- Policy improves over time
- Inference endpoint responds in <3s
- All tests pass
- Documentation complete

**Coding Agent Instructions**:
```
1. Run full training:
   python scripts/run_training.py --episodes 500 --checkpoint-freq 100

2. Monitor training:
   - Check logs/training.log
   - Check metrics/training_metrics.json
   - Verify checkpoints saved

3. Evaluate trained policy:
   python scripts/evaluate_policy.py --checkpoint checkpoints/checkpoint_episode_500.pt

4. Test inference endpoint:
   curl -X POST http://localhost:8080/api/v1/inference/query \
     -H "Content-Type: application/json" \
     -d '{"query_text": "Where is my order ORD-12345?"}'

5. Run full test suite:
   pytest tests/ -v --cov=src --cov-report=html

6. Load testing:
   - Use locust or similar tool
   - Test 100 concurrent requests
   - Verify response times

7. Fix any failing tests or bugs

8. Update README.md with:
   - Setup instructions
   - Training instructions
   - API documentation
   - Architecture overview
```

---

## 5. API Contracts

### 5.1 Production Inference Endpoint

**Endpoint**: `POST /api/v1/inference/query`

**Request**:
```json
{
  "query_text": "Where is my order ORD-12345?",
  "customer_tier": "gold",
  "urgency_score": 0.8
}
```

**Response**:
```json
{
  "query_id": "uuid-here",
  "resolution_status": "resolved",
  "resolution_text": "Your order ORD-12345 is currently in transit...",
  "tools_invoked": [
    "invoke_order_service",
    "invoke_logistics_service"
  ],
  "decision_trace": [
    {
      "service": "triage",
      "action": "invoke_order_service",
      "reasoning": "Need to look up order details"
    },
    {
      "service": "resolution",
      "action": "invoke_logistics_service",
      "reasoning": "Need tracking information"
    },
    {
      "service": "escalation",
      "action": "resolve_query",
      "reasoning": "Have all necessary information"
    }
  ],
  "execution_time_ms": 2847,
  "confidence_score": 0.92
}
```

---

### 5.2 Training Control Endpoints

**Start Training**: `POST /api/v1/training/start`

**Request**:
```json
{
  "total_episodes": 5000,
  "checkpoint_frequency": 500,
  "eval_frequency": 100
}
```

**Response**:
```json
{
  "training_id": "uuid-here",
  "status": "started",
  "estimated_duration_hours": 12
}
```

**Get Training Status**: `GET /api/v1/training/status/{training_id}`

**Response**:
```json
{
  "training_id": "uuid-here",
  "status": "running",
  "current_episode": 2347,
  "total_episodes": 5000,
  "progress_percent": 46.94,
  "current_metrics": {
    "mean_episode_reward": 8.42,
    "mean_episode_steps": 4.2,
    "actor_loss": 0.234,
    "critic_loss": 1.456,
    "alpha": 0.18
  },
  "estimated_time_remaining_minutes": 342
}
```

---

## 6. Testing Strategy

### 6.1 Unit Tests

**Coverage Target**: 80%+

**Test Files**:
- `tests/unit/test_environment.py`: Environment reset, step, rewards, observations
- `tests/unit/test_tools.py`: Tool execution, validation, retries
- `tests/unit/test_training.py`: Networks, replay buffer, SAC updates
- `tests/unit/test_data.py`: Query generation, KB search

**Run**: `pytest tests/unit/ -v --cov=src`

---

### 6.2 Integration Tests

**Test Files**:
- `tests/integration/test_orchestration.py`: Full LangGraph process
- `tests/integration/test_training_loop.py`: Episode collection and updates
- `tests/integration/test_environment_tools.py`: Environment + tools integration

**Run**: `pytest tests/integration/ -v`

---

### 6.3 End-to-End Tests

**Test Files**:
- `tests/e2e/test_api.py`: All API endpoints
- `tests/e2e/test_full_pipeline.py`: Training → evaluation → inference

**Run**: `pytest tests/e2e/ -v`

---

## 7. Deployment Guide

### 7.1 Environment Setup

```bash
# Clone repository
git clone <repo-url>
cd rl-customer-service

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys

# Generate data
python scripts/setup_environment.py
```

---

### 7.2 Training

```bash
# Start training
python scripts/run_training.py \
  --episodes 5000 \
  --checkpoint-freq 500 \
  --eval-freq 100 \
  --device cuda

# Monitor training
tail -f logs/training.log

# View metrics
python scripts/plot_metrics.py metrics/training_metrics.json
```

---

### 7.3 Production Deployment

```bash
# Start API server
uvicorn src.api.server:app \
  --host 0.0.0.0 \
  --port 8080 \
  --workers 4 \
  --log-config configs/logging.yaml

# Health check
curl http://localhost:8080/health

# Test inference
curl -X POST http://localhost:8080/api/v1/inference/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "Where is my order?"}'
```

---

## Appendix A: Configuration Reference

### production.yaml

```yaml
# Environment
environment:
  max_steps: 15
  observation_dim: 81
  action_dim: 12

# Business Tools
business_tools:
  api_base_url: "http://localhost:8080/mock"
  timeout_seconds: 5.0
  max_retries: 3

# LLM
llm:
  provider: "gemini"
  model: "gemini-2.0-flash-exp"
  temperature: 0.3
  max_tokens: 256

# Orchestration
orchestration:
  max_tool_invocations: 6
  enable_streaming: true

# Data
data:
  queries_path: "data/queries"
  knowledge_base_path: "data/knowledge_base"
  embedding_dim: 64

# Logging
logging:
  level: "INFO"
  format: "json"
  output: "logs/application.log"
```

### training.yaml

```yaml
# SAC Hyperparameters
sac:
  learning_rate: 3.0e-4
  gamma: 0.99
  tau: 0.005
  alpha: 0.2
  auto_tune_alpha: true
  batch_size: 256
  buffer_capacity: 100000

# Network Architecture
networks:
  hidden_dims: [256, 256]
  activation: "relu"
  use_layer_norm: true

# Training
training:
  total_episodes: 5000
  update_frequency: 1
  eval_frequency: 100
  checkpoint_frequency: 500
  device: "cuda"

# Evaluation
evaluation:
  num_episodes: 10
  deterministic: true
```

---

## Appendix B: Naming Conventions

### Business Domain Terms

| Old Term (v1.0) | New Term (v2.0) | Rationale |
|:---|:---|:---|
| demo | production_inference | Business-centric |
| agent | service | Clearer separation from RL agent |
| tool | business_tool | Explicit domain |
| episode | customer_interaction | Business terminology |
| action | business_action | Domain-specific |

### Code Style

- **Classes**: PascalCase (e.g., `CustomerServiceEnvironment`)
- **Functions/Methods**: snake_case (e.g., `collect_episode`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `MAX_STEPS`)
- **Private Methods**: _leading_underscore (e.g., `_soft_update_target`)
- **Module Names**: snake_case (e.g., `customer_service_env.py`)

---

## Appendix C: Success Metrics

### Training Metrics

- **Mean Episode Reward**: Target >8.0 after 5000 episodes
- **Mean Episode Steps**: Target <5.0 (efficient resolution)
- **Resolution Rate**: Target >85% (resolved without escalation)
- **Tool Efficiency**: Target <3.5 tools per episode

### Production Metrics

- **Response Time**: Target <3s (p95)
- **Resolution Accuracy**: Target >90%
- **Customer Satisfaction**: Target >4.5/5.0
- **Escalation Rate**: Target <15%

---

## Document Control

**Version**: 2.0  
**Last Updated**: 2026-04-05  
**Author**: RL Backend Team  
**Status**: Ready for Implementation

**Change Log**:
- v2.0: Complete rewrite with SAC, modular architecture, business naming
- v1.0: Initial PPO-based implementation plan
