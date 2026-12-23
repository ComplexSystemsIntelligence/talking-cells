"""Agents: state, observation, action, population bookkeeping."""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from .config import Config, DIRS
from .text_budget import limit_text


@dataclass
class AgentState:
    aid: int
    i: int
    j: int
    e: float
    age: int = 0
    W: str = ""                      # working memory (learning, ontogeny)
    G: str = ""                      # inherited note (vertical inheritance)
    theta: str = "standard"          # exogenous type
    parent: int = -1
    gen: int = 0
    born_t: int = 0
    inbox: Dict[str, tuple] = field(default_factory=dict)   # dir -> message tuple
    teach_in: Dict[str, str] = field(default_factory=dict)  # dir -> teaching text
    received: Dict[str, float] = field(default_factory=dict)  # dir -> energy got
    shelter_in: float = 0.0
    shelter_pending: float = 0.0
    shelter_hist: list = field(default_factory=list)
    last_outcome: dict = field(default_factory=dict)
    # per-step accounting for role profiles
    spent: Dict[str, float] = field(default_factory=dict)


@dataclass
class Observation:
    e: float
    age: int
    R_self: float
    R_neigh: Dict[str, float]
    occ_neigh: Dict[str, int]        # 1 alive, 0 empty
    hazard_self_next: bool
    hazard_neigh_next: Dict[str, bool]
    hazard_far: Optional[int]        # sentinel: steps until strike, else None
    messages: Dict[str, tuple]
    received: Dict[str, float]
    teach_in: Dict[str, str]
    shelter_in: float
    last_outcome: dict
    W: str
    G: str
    n_live: int


@dataclass
class Action:
    harvest: float = 0.0
    give: Dict[str, float] = field(default_factory=dict)
    shelter: Dict[str, float] = field(default_factory=dict)
    spawn: Optional[str] = None
    child_note: str = ""
    message: tuple = ()
    teach: Dict[str, str] = field(default_factory=dict)
    memory: Optional[str] = None
    rationale: str = ""

    def clean(self, cfg: Config, e: float, obs=None):
        """Project onto the feasible set. Returns (action, scaled_flag).

        Two kinds of infeasibility are handled, and they are different.

        *Budget* infeasibility (you cannot afford what you asked for) drops
        discretionary items in a fixed order and then scales the flows.

        *Addressee* infeasibility (there is nobody at the address you named, or
        the site you want to spawn into is taken) is removed here rather than
        being charged for, when ``cfg.strict_feasibility`` is set. Without this
        an addressed act without a recipient would consume energy without
        delivering a benefit. Every removal is recorded in ``self.refused``;
        complete requests and projections remain in the decision table.
        """
        requested = asdict(self)
        self.refused = {}
        occ_all = (getattr(obs, "occ_neigh", None)
                   if obs is not None and cfg.topology != "wellmixed" else None)
        # A birth into an occupied cell is impossible, as in the Game of Life.
        # This is a rule of the world, not a priced option, so it holds whatever
        # `strict_feasibility` says.
        occ = occ_all if getattr(cfg, "strict_feasibility", True) else None

        self.harvest = float(np.clip(self.harvest, 0.0, cfg.h_max))
        self.give = {d: max(0.0, float(v)) for d, v in self.give.items()
                     if d in DIRS and float(v) > 0}
        self.shelter = {d: max(0.0, float(v)) for d, v in self.shelter.items()
                        if d in DIRS and float(v) > 0}
        if self.spawn not in DIRS:
            self.spawn = None
        if cfg.channel == "natural":
            # one sentence, charged once whatever its length
            txt = self.message
            if isinstance(txt, (tuple, list)):
                txt = " ".join(str(x) for x in txt)
            txt = str(txt or "").strip()[:cfg.natural_message_chars]
            self.message = (txt,) if txt else ()
        else:
            msg = tuple(int(g) for g in self.message
                        if str(g).lstrip("-").isdigit()
                        and 0 <= int(g) < cfg.alphabet)
            self.message = msg[:cfg.L]
        self.teach = {d: str(v) for d, v in self.teach.items()
                      if d in DIRS and str(v).strip()}

        # ---- channels that are switched off do not exist, and are not charged
        if cfg.channel == "none" and self.message:
            self.refused["message_no_channel"] = len(self.message)
            self.message = ()
        if not cfg.teaching and self.teach:
            self.refused["teach_disabled"] = len(self.teach)
            self.teach = {}
        if not cfg.vertical:
            self.child_note = ""
        if not cfg.learning:
            if self.memory is not None:
                self.refused["memory_disabled"] = 1
            self.memory = None
        if not cfg.hazard_on and self.shelter:
            # there is nothing to shelter against, so the action does not exist
            self.refused["shelter_no_hazard"] = sum(self.shelter.values())
            self.shelter = {}

        # ---- an address with nobody at it is not a feasible address
        if occ is not None:
            empty = [d for d in self.give if not occ.get(d, 0)]
            if empty:
                self.refused["give_to_empty"] = sum(self.give[d] for d in empty)
                self.give = {d: v for d, v in self.give.items() if occ.get(d, 0)}
            empty = [d for d in self.shelter if not occ.get(d, 0)]
            if empty:
                self.refused["shelter_to_empty"] = sum(self.shelter[d] for d in empty)
                self.shelter = {d: v for d, v in self.shelter.items() if occ.get(d, 0)}
            empty = [d for d in self.teach if not occ.get(d, 0)]
            if empty:
                self.refused["teach_to_empty"] = len(empty)
                self.teach = {d: v for d, v in self.teach.items() if occ.get(d, 0)}
        if (occ_all is not None and self.spawn is not None
                and occ_all.get(self.spawn, 0)):
            self.refused["spawn_into_occupied"] = 1
            self.spawn = None
        cost_fixed = (cfg.c_m * len(self.message)
                      + cfg.c_teach * len(self.teach)
                      + (cfg.c_s if self.spawn else 0.0))
        flow = sum(self.give.values()) + sum(self.shelter.values())
        scaled = False
        if cost_fixed > e:
            # drop discretionary items in order: teaching, message, spawn
            if self.teach:
                self.refused["teach_budget"] = len(self.teach)
                self.teach = {}
                scaled = True
            cost_fixed = cfg.c_m * len(self.message) + (cfg.c_s if self.spawn else 0.0)
            if cost_fixed > e:
                if self.message:
                    self.refused["message_budget"] = len(self.message)
                self.message = ()
                cost_fixed = cfg.c_s if self.spawn else 0.0
                scaled = True
            if cost_fixed > e:
                if self.spawn:
                    self.refused["spawn_budget"] = 1
                self.spawn = None
                cost_fixed = 0.0
                scaled = True
        budget = e - cost_fixed
        if flow > budget + 1e-12:
            f = budget / flow if flow > 0 else 0.0
            self.give = {d: v * f for d, v in self.give.items()}
            self.shelter = {d: v * f for d, v in self.shelter.items()}
            self.refused["flow_budget_removed"] = flow * (1.0 - f)
            scaled = True
        # Apply text capacities only after disabled/unaffordable acts are gone.
        for d, text in list(self.teach.items()):
            bounded = limit_text(text, cfg.B_T, cfg.tokenizer_model)
            if bounded != text:
                self.refused[f"teach_tokens_{d}"] = 1
            self.teach[d] = bounded
        if cfg.vertical:
            bounded = limit_text(self.child_note, cfg.B_G, cfg.tokenizer_model)
            if bounded != self.child_note:
                self.refused["child_note_tokens"] = 1
            self.child_note = bounded
        if cfg.learning and self.memory is not None:
            bounded = limit_text(self.memory, cfg.B_W, cfg.tokenizer_model)
            if bounded != self.memory:
                self.refused["memory_tokens"] = 1
            self.memory = bounded
        projected = asdict(self)
        for component, before in requested.items():
            after = projected[component]
            if before != after:
                # Raw requests/projections are retained in decision logs. The
                # agent's next observation must not recover discarded text.
                self.refused[f"projection_{component}"] = {"changed": True}
        return self, scaled


class Population:
    def __init__(self):
        self.agents: Dict[int, AgentState] = {}
        self._next = 0

    def new_id(self):
        self._next += 1
        return self._next - 1

    def add(self, a: AgentState):
        self.agents[a.aid] = a

    def remove(self, aid):
        self.agents.pop(aid, None)

    def alive(self) -> List[AgentState]:
        return list(self.agents.values())

    def __len__(self):
        return len(self.agents)

    def total_energy(self):
        return sum(a.e for a in self.agents.values())
