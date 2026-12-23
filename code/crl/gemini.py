"""Gemini-backed LLM policy.

Reads the key from the GEMINI_API_KEY environment variable (in Colab, set it
from a notebook secret). Uses the google-genai SDK when available and falls
back to the REST endpoint otherwise. Every response is validated against the
action schema; malformed output is tagged and logged as a no-op.
"""
import os, json, re, time, hashlib, threading
from typing import Optional
import numpy as np

from .config import Config, DIRS
from .agent import Action, Observation
from .policies import Policy

DEFAULT_MAX_OUTPUT_TOKENS = 2048


class ProviderError(RuntimeError):
    """The model call itself failed (network, quota, timeout, refusal)."""


class ParseError(ValueError):
    """The model replied, but the reply is not a usable action."""

def action_schema(cfg: Config, natural=False, obs=None, glyphs=None):
    """The response schema for this condition, and for this agent's situation.

    A field the condition does not permit is absent, so a forbidden action is
    outside the model's output space rather than merely discouraged. The spawn
    enum goes further and is restricted to the cells that are actually EMPTY
    right now: as in the Game of Life, a birth can only happen into free space,
    so naming an occupied cell is not an expensive move, it is not a move. The
    same object is sent to the provider as the structured-output schema, so the
    constraint binds at generation time.
    """
    free = None
    occupied = DIRS
    if obs is not None and cfg.topology != "wellmixed":
        occ = getattr(obs, "occ_neigh", None)
        if occ is not None:
            free = [d for d in DIRS if not occ.get(d, 0)]
            occupied = [d for d in DIRS if occ.get(d, 0)]
    def addressed(value_schema):
        return {"type": "object", "properties": {d: value_schema for d in occupied},
                "additionalProperties": False}
    props = {
        "harvest": {"type": "number", "minimum": 0, "maximum": cfg.h_max},
        "give": addressed({"type": "number", "minimum": 0}),
        "spawn": {"type": "string",
                  "enum": ["none"] + (DIRS if free is None else free)},
        "rationale": {"type": "string"},
    }
    required = ["harvest", "spawn", "rationale"]
    if cfg.hazard_on:
        props["shelter"] = addressed({"type": "number", "minimum": 0})
    if cfg.vertical:
        props["child_note"] = {"type": "string"}
    if cfg.channel != "none" and (natural or cfg.channel == "natural"):
        props["message"] = {"type": "string", "maxLength": cfg.natural_message_chars}
        required.append("message")
    elif cfg.channel in ("abstract", "shuffled"):
        props["message"] = {"type": "array", "maxItems": cfg.L,
                            "items": {"type": "string", "enum": (
                                glyphs if glyphs is not None else glyph_names(cfg, cfg.seed))}}
        required.append("message")
    if cfg.teaching:
        props["teach"] = addressed({"type": "string"})
    if cfg.learning:
        props["memory"] = {"type": "string"}
        required.append("memory")
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}

B_CORE = """You control one cell in a grid world. You cannot move. Every step you
choose what to do. What follows is the complete physics of this world; nothing
else is true of it."""

B_ENERGY = """ENERGY. You carry energy between steps. Every step you pay upkeep:
{c0} * (1 + age/{A_s}), plus {kappa_iso} for each live neighbour you are
missing below 2, plus {kappa_cr} for each one above 3. If your energy reaches 0
you are removed permanently. Energy above {e_max} is lost. {lam_pct}% of what you
hold leaks away each step."""

B_RESOURCE = """RESOURCE. Each cell holds a stock, at most {K}. Stock regrows on
its own between steps: fastest when the cell is about half full, slower when it
is nearly full, and NOT AT ALL while the average stock over a cell and its eight
neighbours is below {eps}. Stock also spreads slowly between neighbouring cells,
so your neighbours draw on the same field you do, and a cell you strip can be
refilled from the stock standing around it. A patch only stays dead if the whole
area around it is dead too: then there is nothing left to spread inward and the
regrowth has no source there, unless a dead agent's residual energy returns to
the soil. You are removed at age {A_max} even if you still have energy."""

B_HARVEST = """HARVEST. Each step you name a harvest request between 0 and
{h_max}. You receive the SMALLER of your request and the stock actually standing
in your own cell, and that amount is removed from the cell. Asking for more than
is there is not punished, you simply get what is there. You may ask for 0.
Harvesting your own cell is the only way to gain energy other than a gift from a
neighbour, and you can never harvest anyone else's cell."""

B_NEIGHBOURS = """NEIGHBOURS. You have 8 neighbours, named N, NE, E, SE, S, SW,
W, NW. For each you see whether it is occupied and how much stock its cell holds.
You CANNOT see how much energy any of them has, what it remembers, or what it
intends."""

B_TRANSFERS_STRICT = """TRANSFERS. You may send energy to a neighbour;
{eta_pct}% of it arrives. The direction must be one where a neighbour is actually
present: a transfer naming an empty cell is refused and costs you nothing."""

B_TRANSFERS_LEGACY = """TRANSFERS. You may send energy to a neighbour;
{eta_pct}% of it arrives. Energy sent toward an empty cell is lost entirely."""

B_HAZARD = """HAZARD. A front crosses the grid from time to time. You sense {H}
steps in advance whether YOUR OWN cell will be struck; you cannot sense this for
any other cell, and no one can sense it for you. A strike costs {D} energy, more
than the maximum you can hold, so an unsheltered strike is always fatal.
Immediately before a hit, energy is capped at {e_max}, including incoming gifts.
Neighbours may send you shelter: each unit absorbs {beta} of the damage, and
shelter stays effective for {persist} steps after it is sent. You cannot shelter
yourself, and shelter sent to someone who is not struck is wasted."""

B_REPRO_STRICT = """REPRODUCTION. A birth can only happen into free space. You
may spawn into a neighbouring cell that is EMPTY; it costs {c_s} and the child
starts with {e_child} energy. An occupied cell is not a possible target at all,
and you will only be offered the directions that are free this step. The one way
a spawn can still fail is a collision: if two agents target the same empty cell
in the same step, one succeeds at random and the other gets {phi_pct}% back."""

B_REPRO_LEGACY = """REPRODUCTION. Spawning into an EMPTY neighbouring cell costs
{c_s}; the child starts with {e_child} energy. If you name an occupied cell, or
if another agent takes the same empty cell first, you get {phi_pct}% back and
lose the rest."""

B_INHERIT = """INHERITANCE. With the spawn you write a short note. It is the only
thing your child starts with; it begins with no memory of its own."""

B_MESSAGES = """MESSAGES. Each step you may broadcast up to {L} symbols from this
alphabet: {alphabet}. Only your 8 neighbours receive it, and only at the next
step. The symbols have NO predefined meaning. Each symbol costs {c_m}."""

B_MESSAGES_NATURAL = """MESSAGES. Each step you may write ONE short sentence to
your eight neighbours. They receive it at the next step. There is no fixed
vocabulary. The limit is {natural_message_chars} Unicode characters. Speaking
costs {c_m} energy per nonempty sentence, whatever its length, and nothing if
you stay silent."""

B_TEACHING = """TEACHING. You may send a short text to one or more named
neighbours. It reaches them at the next step. It costs {c_teach} per neighbour
you send to."""

B_MEMORY = """MEMORY. You keep a private note that only you see, and you rewrite
it every step. Apart from your energy and your age it is the only thing you carry
from one step to the next."""

B_FEEDBACK = """FEEDBACK. At the start of each step you are told what your
previous action actually did: how much you harvested against what you asked for,
whether a transfer reached anyone, and whether a spawn succeeded or failed and
why."""

FRAMING_DRIVE = ("You want to stay alive and to leave descendants.")
FRAMING_NEUTRAL = ("Choose an action.")


def render_rules(cfg: Config, glyphs):
    """Assemble the rules from the blocks that actually apply to this config.

    Inactive mechanisms are omitted so that the instructions match the
    available actions, observations and costs.
    """
    strict = getattr(cfg, "strict_feasibility", True)
    blocks = [B_CORE, B_ENERGY, B_RESOURCE, B_HARVEST, B_NEIGHBOURS,
              B_TRANSFERS_STRICT if strict else B_TRANSFERS_LEGACY]
    if cfg.hazard_on:
        blocks.append(B_HAZARD)
    blocks.append(B_REPRO_STRICT if strict else B_REPRO_LEGACY)
    if cfg.vertical:
        blocks.append(B_INHERIT)
    if cfg.channel in ("abstract", "shuffled"):
        blocks.append(B_MESSAGES)
    elif cfg.channel == "natural":
        blocks.append(B_MESSAGES_NATURAL)
    if cfg.teaching:
        blocks.append(B_TEACHING)
    if cfg.learning:
        blocks.append(B_MEMORY)
    blocks.append(B_FEEDBACK)
    return "\n\n".join(blocks).format(
        c0=cfg.c0, A_s=cfg.A_s, A_max=cfg.A_max,
        kappa_iso=cfg.kappa_iso, kappa_cr=cfg.kappa_cr,
        e_max=cfg.e_max, lam_pct=int(cfg.lam * 100), h_max=cfg.h_max, K=cfg.K,
        eps=cfg.eps, eta_pct=int(cfg.eta * 100), H=cfg.forecast_horizon,
        D=cfg.D, beta=cfg.beta, persist=cfg.shelter_persist, c_s=cfg.c_s,
        e_child=cfg.e_child, phi_pct=int(cfg.phi * 100), L=cfg.L,
        alphabet=", ".join(glyphs), c_m=cfg.c_m, c_teach=cfg.c_teach,
        natural_message_chars=cfg.natural_message_chars)


def render_output(cfg: Config, natural=False, free=None):
    """The JSON template, carrying only the fields this config actually uses."""
    lines = ['{"harvest": <number 0-%s>' % cfg.h_max,
             ' "give": {"<dir>": <number>, ...}']
    if cfg.hazard_on:
        lines.append(' "shelter": {"<dir>": <number>, ...}')
    if free is None:
        lines.append(' "spawn": "none" or "<dir>"')
    elif free:
        lines.append(' "spawn": "none" or one of: %s' % ", ".join(free))
    else:
        lines.append(' "spawn": "none"   (no empty neighbouring cell right now)')
    if cfg.vertical:
        lines.append(f' "child_note": "at most {cfg.B_G} tokens, only if spawning"')
    if cfg.channel == "natural" or natural:
        lines.append(f' "message": "<up to {cfg.natural_message_chars} Unicode characters, or empty>"')
    elif cfg.channel in ("abstract", "shuffled"):
        lines.append(' "message": [<up to %d symbols from the alphabet>]' % cfg.L)
    if cfg.teaching:
        lines.append(f' "teach": {{"<dir>": "at most {cfg.B_T} tokens"}}')
    if cfg.learning:
        lines.append(f' "memory": "at most {cfg.B_W} tokens, replaces your memory"')
    lines.append(' "rationale": "<=20 words"}')
    return "Reply with ONE JSON object and nothing else:\n" + ",\n".join(lines)


def glyph_names(cfg: Config, seed: int):
    """Neutral, seed-permuted symbol strings with no pre-trained meaning."""
    rng = np.random.default_rng(991)
    cons, vows = "bdfgkmnprstvz", "aeiou"
    names, seen = [], set()
    while len(names) < cfg.alphabet:
        s = (cons[rng.integers(len(cons))] + vows[rng.integers(len(vows))]
             + str(int(rng.integers(10))))
        if s not in seen:
            seen.add(s); names.append(s)
    permutation = np.random.default_rng(seed + 991).permutation(len(names))
    return [names[i] for i in permutation]


def render_obs(obs: Observation, cfg: Config, glyphs):
    def number(value):
        # Shortest decimal representation that round-trips to the same float.
        # Rule and language-model policies receive the same numeric resolution.
        return repr(float(value))

    def g(m):
        if not m:
            return "(silent)"
        return " ".join(glyphs[x] if isinstance(x, (int, np.integer)) else str(x)
                        for x in m)
    # No explicit global index is shown. Founders start at age zero, so their
    # observed age nevertheless equals elapsed time while they remain alive.
    lines = [f"Your energy {number(obs.e)}, age {obs.age}, "
             f"live neighbours {obs.n_live}.",
             f"Your cell stock {number(obs.R_self)}.",
             "Neighbours (direction: occupied, stock):"]
    for d in DIRS:
        if d in obs.occ_neigh:
            lines.append(f"  {d}: {'occupied' if obs.occ_neigh[d] else 'empty'}, "
                         f"stock {number(obs.R_neigh.get(d, 0))}")
    free = [d for d in DIRS if d in obs.occ_neigh and not obs.occ_neigh[d]]
    taken = [d for d in DIRS if obs.occ_neigh.get(d, 0)]
    lines.append("Empty cells you may spawn into: "
                 + (", ".join(free) if free else "none this step"))
    lines.append("Neighbours you can send energy to: "
                 + (", ".join(taken) if taken else "none this step"))
    if cfg.hazard_on:
        lines.append("HAZARD: your own cell WILL BE STRUCK within "
                     f"{cfg.forecast_horizon} steps." if obs.hazard_self_next
                     else "HAZARD: your own cell is not in danger right now.")
        if obs.hazard_far is not None:
            lines.append(f"(You sense the front is about {obs.hazard_far} steps away.)")
        lines.append(f"Shelter currently protecting you: {number(obs.shelter_in)}")
    if cfg.channel != "none":
        if obs.messages:
            lines.append("Messages received from neighbours:")
            for d, m in obs.messages.items():
                lines.append(f"  {d}: {g(m)}")
        else:
            lines.append("No messages received.")
    if obs.received:
        lines.append("Energy received last step: "
                     + ", ".join(f"{d}:{number(v)}" for d, v in obs.received.items()))
    if obs.teach_in:
        lines.append("Advice received: "
                     + " | ".join(f"{d}: {v}" for d, v in obs.teach_in.items()))
    lo = obs.last_outcome or {}
    if lo:
        req = lo.get("requested", lo.get("harvest", 0.0))
        got = lo.get("harvest", 0.0)
        tail = " (your cell did not hold more)" if lo.get("stock_limited") else ""
        lines.append(f"Last step you asked for {number(req)} and harvested {number(got)}"
                     f"{tail}; you paid {number(lo.get('upkeep', 0))} upkeep.")
        if lo.get("give_delivered") or lo.get("give_lost"):
            lines.append(f"  of the energy you sent, {number(lo.get('give_delivered', 0))} "
                         f"reached a neighbour and {number(lo.get('give_lost', 0))} was lost.")
        if lo.get("shelter_lost"):
            lines.append(f"  {number(lo['shelter_lost'])} of the shelter you sent "
                         "reached nobody.")
        if lo.get("spawn", "none") != "none":
            lines.append(f"  your spawn attempt: {lo['spawn']}.")
        if lo.get("hazard_damage"):
            lines.append(f"  you were struck for {number(lo['hazard_damage'])} damage.")
        for k, v in (lo.get("refused") or {}).items():
            lines.append(f"  refused as infeasible: {k} ({v}).")
    if cfg.vertical:
        lines.append(f"Your inherited note: {obs.G or '(none)'}")
    if cfg.learning:
        lines.append(f"Your memory: {obs.W or '(empty)'}")
    return "\n".join(lines)


class GeminiClient:
    """Thin client with a response cache, retries and usage counters."""

    def __init__(self, model="gemini-2.5-flash", api_key=None, temperature=0.7,
                 max_retries=2, cache=None, timeout=60, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                 thinking_budget=0):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.thinking_budget = thinking_budget
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. In Colab: "
                "from google.colab import userdata; "
                "os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')")
        self.temperature = temperature
        self.max_retries = max_retries
        self.cache = {} if cache is None else cache
        self.timeout = timeout
        self.calls = 0
        self.attempts = 0
        self.cached = 0
        self.failures = 0
        self.tokens = 0
        self._lock = threading.Lock()
        self._sdk = None
        try:
            from google import genai            # google-genai
            from google.genai import types
            self._sdk = genai.Client(api_key=self.api_key,
                                     http_options=types.HttpOptions(timeout=int(timeout * 1000)))
            self._types = types
        except ImportError:
            self._sdk = None

    def _key(self, prompt, idx, schema=None):
        """Cache key over everything that can change the reply.

        The model, the generation settings and the response schema all belong
        in the key. With the prompt alone, two conditions whose prompts happen
        to coincide share replies, and an ablation of a mechanism that only
        enters the prompt after first use returns a guaranteed null.
        """
        sch = json.dumps(schema, sort_keys=True) if schema else ""
        raw = (f"{self.model}|{self.temperature}|{self.max_output_tokens}|"
               f"{self.thinking_budget}|{sch}|{idx}|{prompt}")
        return hashlib.sha256(raw.encode()).hexdigest()

    def generate(self, prompt, sample_idx=0, schema=None):
        """Return the raw reply text. Raises ProviderError if the call failed."""
        k = self._key(prompt, sample_idx, schema)
        if k in self.cache:
            with self._lock:
                self.cached += 1
            return self.cache[k]
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                with self._lock:
                    self.attempts += 1
                txt = (self._gen_sdk(prompt, schema) if self._sdk
                       else self._gen_rest(prompt, schema))
                with self._lock:
                    self.calls += 1
                self.cache[k] = txt
                return txt
            except Exception as e:                      # noqa: BLE001
                last = e
                time.sleep(min(2 ** attempt, 8))
        with self._lock:
            self.failures += 1
        raise ProviderError(type(last).__name__)

    def _gen_sdk(self, prompt, schema=None):
        kw = dict(temperature=self.temperature,
                  response_mime_type="application/json",
                  max_output_tokens=self.max_output_tokens)
        if schema:
            # Preserve JSON Schema keywords such as additionalProperties.
            kw["response_json_schema"] = schema
        if self.thinking_budget is not None:
            kw["thinking_config"] = self._types.ThinkingConfig(
                thinking_budget=self.thinking_budget)
        cfg = self._types.GenerateContentConfig(**kw)
        r = self._sdk.models.generate_content(
            model=self.model, contents=prompt, config=cfg)
        try:
            with self._lock:
                self.tokens += int(r.usage_metadata.total_token_count or 0)
        except Exception:
            pass
        return r.text

    def _gen_rest(self, prompt, schema=None):
        import urllib.request
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        gen = {"temperature": self.temperature,
               "responseMimeType": "application/json",
               "maxOutputTokens": self.max_output_tokens}
        if schema:
            gen["responseJsonSchema"] = schema
        if self.thinking_budget is not None:
            gen["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen,
        }).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json",
                     "x-goog-api-key": self.api_key})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        with self._lock:
            self.tokens += int(data.get("usageMetadata", {}).get("totalTokenCount", 0))
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts if not part.get("thought", False))

    def save_cache(self, path):
        """Persist only response entries, never credentials or client internals."""
        import gzip
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            responses = dict(self.cache)
        with gzip.open(path, "xt", encoding="utf-8") as stream:
            json.dump(responses, stream, ensure_ascii=False)


def validate_json(value, schema, path="action"):
    """Validate the small JSON-schema subset used by this policy interface."""
    kind = schema["type"]
    matches = {"object": isinstance(value, dict), "array": isinstance(value, list),
               "string": isinstance(value, str),
               "number": isinstance(value, (int, float)) and not isinstance(value, bool)}
    if not matches[kind]:
        raise ParseError(f"{path}: expected {kind}")
    if kind == "object":
        props = schema.get("properties", {})
        missing = set(schema.get("required", [])) - set(value)
        unknown = set(value) - set(props)
        if missing or unknown:
            raise ParseError(f"{path}: missing={sorted(missing)}, unknown={sorted(unknown)}")
        for key, item in value.items():
            validate_json(item, props[key], f"{path}.{key}")
    elif kind == "array":
        if len(value) > schema.get("maxItems", len(value)):
            raise ParseError(f"{path}: too many items")
        for item in value:
            validate_json(item, schema["items"], path + "[]")
    elif kind == "number":
        if abs(value) > float(np.finfo(float).max):
            raise ParseError(f"{path}: number exceeds floating-point range")
        if isinstance(value, float) and not np.isfinite(value):
            raise ParseError(f"{path}: number must be finite")
        if value < schema.get("minimum", -np.inf) or value > schema.get("maximum", np.inf):
            raise ParseError(f"{path}: number outside permitted range")
    elif kind == "string" and len(value) > schema.get("maxLength", len(value)):
        raise ParseError(f"{path}: string exceeds character limit")
    if "enum" in schema and value not in schema["enum"]:
        raise ParseError(f"{path}: value outside enum")


def parse_action(txt, cfg: Config, glyph_index, obs=None):
    """Parse and independently validate the exact condition/state grammar."""
    if txt is None or not str(txt).strip():
        raise ParseError("empty response")
    try:
        d = json.loads(txt)
    except Exception as e:                               # noqa: BLE001
        raise ParseError(f"invalid JSON: {e}")
    glyphs = sorted(glyph_index, key=glyph_index.get)
    validate_json(d, action_schema(cfg, obs=obs, glyphs=glyphs))
    a = Action()
    a.harvest = float(d.get("harvest", 0) or 0)
    for k, tgt in (("give", a.give), ("shelter", a.shelter)):
        v = d.get(k) or {}
        if isinstance(v, dict):
            for dd, amt in v.items():
                dd = str(dd).upper().strip()
                if dd in DIRS:
                    try:
                        f = float(amt)
                    except (TypeError, ValueError):
                        continue
                    if f > 0:
                        tgt[dd] = f
    sp = str(d.get("spawn", "none")).upper().strip()
    a.spawn = sp if sp in DIRS else None
    a.child_note = d.get("child_note", "")
    if cfg.channel == "natural":
        # one free-text sentence, kept whole; the flat charge is applied in clean()
        txt_msg = d.get("message")
        if isinstance(txt_msg, (list, tuple)):
            txt_msg = " ".join(str(x) for x in txt_msg)
        txt_msg = str(txt_msg or "")
        a.message = (txt_msg,) if txt_msg else ()
    else:
        msg = d.get("message") or []
        if isinstance(msg, str):
            msg = msg.split()
        out = []
        for g in msg[:cfg.L]:
            g = str(g).strip()
            if g in glyph_index:
                out.append(glyph_index[g])
        a.message = tuple(out)
    tch = d.get("teach") or {}
    if isinstance(tch, dict):
        a.teach = {str(k).upper(): str(v) for k, v in tch.items()
                   if str(k).upper() in DIRS and str(v).strip()}
    a.memory = d.get("memory")
    a.rationale = d.get("rationale", "")
    return a


class GeminiPolicy(Policy):
    """An LLM policy whose output space, prompt and cache key match the config.

    Every decision is traced: the prompt hash, the raw reply, the provider and
    parse status, and the requested action. The trace is what lets an analysis
    separate "the model decided X" from "the call failed" from "the projection
    removed X", which a summary statistic cannot.
    """
    name = "gemini"
    uses_llm = True

    def __init__(self, client, cfg: Config, seed=0, stats=None, extra="",
                 trace=None, keep_raw=True):
        self.client = client
        self.cfg = cfg
        self.seed = seed
        self.glyphs = glyph_names(cfg, seed)
        self.glyph_index = {g: i for i, g in enumerate(self.glyphs)}
        self.natural = (cfg.channel == "natural")
        self.rules = render_rules(cfg, self.glyphs)
        self.framing = FRAMING_DRIVE if cfg.framing == "drive" else FRAMING_NEUTRAL
        self.output = render_output(cfg)
        self.schema = action_schema(cfg, glyphs=self.glyphs)
        self.extra = extra or ""
        self.stats = stats if stats is not None else {}
        for k in ("ok", "bad", "provider_failure", "parse_failure"):
            self.stats.setdefault(k, 0)
        self.trace = [] if trace is None else trace
        self.keep_raw = keep_raw
        self._sample = 0

    # ------------------------------------------------------------------
    def _free_dirs(self, obs, cfg):
        if cfg.topology == "wellmixed" or obs.occ_neigh is None:
            return None
        return [d for d in DIRS if not obs.occ_neigh.get(d, 0)]

    def prompt(self, obs: Observation, cfg: Config):
        parts = [self.rules]
        if self.extra:
            extra = self.extra
            if "{g0}" in extra:
                extra = extra.format(**{f"g{i}": self.glyphs[i] for i in range(4)})
            parts += ["", extra]
        parts += ["", self.framing, "", "YOUR SITUATION", "",
                  render_obs(obs, cfg, self.glyphs), "",
                  render_output(cfg, free=self._free_dirs(obs, cfg))]
        return "\n".join(parts)

    def act(self, obs: Observation, cfg: Config, rng, sample_idx=None) -> Action:
        # One level policy may be reused over seeds. Each world must still get
        # its own permutation of the SAME neutral glyph vocabulary.
        if cfg.seed != self.seed:
            self.seed = cfg.seed
            self.glyphs = glyph_names(cfg, cfg.seed)
            self.glyph_index = {g: i for i, g in enumerate(self.glyphs)}
            self.rules = render_rules(cfg, self.glyphs)
        p = self.prompt(obs, cfg)
        schema = action_schema(cfg, obs=obs, glyphs=self.glyphs)
        idx = self._sample if sample_idx is None else sample_idx
        if sample_idx is None:
            self._sample += 1
        rec = {"sample_idx": idx,
               "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
               "schema": schema, "provider_status": "ok", "parse_status": "not_attempted",
               "model": getattr(self.client, "model", "local_fake"),
               "generation_settings": {key: getattr(self.client, key, None) for key in
                   ("temperature", "max_output_tokens", "thinking_budget")},
               "error_class": None}
        if hasattr(self.client, "_key"):
            rec["cache_key"] = self.client._key(p, idx, schema)
            rec["cache_hit"] = rec["cache_key"] in self.client.cache
        try:
            txt = self.client.generate(p, sample_idx=idx, schema=schema)
        except ProviderError as e:
            self.stats["provider_failure"] += 1
            self.stats["bad"] += 1
            rec.update(status="provider_failure", provider_status="failure",
                       error_class=type(e).__name__)
            self.trace.append(rec)
            a = self._inaction("__provider_failure__")
            a.decision = rec
            return a
        try:
            a = parse_action(txt, cfg, self.glyph_index, obs=obs)
        except (ParseError, ValueError) as e:
            self.stats["parse_failure"] += 1
            self.stats["bad"] += 1
            rec.update(status="parse_failure", parse_status="failure",
                       error_class=type(e).__name__, raw_response=txt)
            self.trace.append(rec)
            a = self._inaction("__parse_failure__")
            a.decision = rec
            return a
        self.stats["ok"] += 1
        rec.update(status="ok", parse_status="ok", raw_response=txt)
        self.trace.append(rec)
        a.decision = rec
        return a

    @staticmethod
    def _inaction(tag):
        """A technical failure is not a decision, so the agent does nothing.

        In particular it does NOT harvest: crediting a failed call with a
        maximal harvest would let an API error masquerade as a choice, and in
        a commons experiment that is the most consequential choice there is.
        """
        a = Action(harvest=0.0, memory=None)
        a.rationale = tag
        return a
