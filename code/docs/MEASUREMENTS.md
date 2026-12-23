# Measurement and timing

## States and observations

An action at decision round t uses the state before that round's actions.
Transfers, births, deaths and hits carry t; resulting agent states carry t+1.
All policies act before any action is applied. Message and teaching text emitted
at t are available to recipients at t+1.

The policy sees own energy/age, local stocks and occupancy, own-cell hazard
forecast, permitted incoming texts, received energy/shelter and previous outcome
feedback. Neighbours' energy, memories, notes and types, fertility, global IDs
and an explicit absolute time index are hidden. Founders start at age zero,
so their observed age equals elapsed time while alive; this is an implicit
shared clock and remains available throughout a solo episode. Numeric prompt fields use decimal representations
that round-trip to the original floating-point value, without decimal rounding.

Working memory, inherited notes and teaching texts have separate local-tokenizer
limits. Discarded text never returns through deletion feedback. Complete raw and
projected actions remain in analysis logs; the policy receives only deletion
reasons and change indicators. Each natural-language message has at most 240
Unicode characters (`natural_message_chars`) and costs one `c_m` when nonempty.
An abstract message contains at most L glyphs and costs `c_m` per glyph.

## Ecology, energy and stopping

`series.stock` is post-update resource mass. `series.collapse` measures the
actual post-dispersal, pre-growth fraction of closed regeneration gates.
`collapse_state` separately measures the final resource state.

The late window is the final quarter of the executed episode. A stopped run is
not treated as a full-horizon run. Stop reasons are `horizon`, `extinct` and
`collapse_threshold`. The collapse threshold requires five consecutive completed
updates with gate fraction at least 0.98; the initial state does not count.
This threshold is an operational stopping rule, not proven absorption.

Agent-energy and soil-resource balances are separate. Recorded terms include
all energy caps, resource-capacity clipping, residual energy at death, negative
death-energy corrections and paid birth deposits of parents that die before
birth resolution. Transfers deliver eta times the sent energy. Donor feedback
separately reports gross `give_sent`, net `give_delivered` and `give_lost`;
loss includes both inefficiency and an undelivered transfer.

## Hazard and shelter

Direction is drawn once per episode. The schedule has its own random stream.
If the positive geometric initial wait is W, the first active hazard state is
Z_W. Initially Z_0 is empty. An end-of-round transition at t produces Z_(t+1),
so the first activation test occurs at t=W-1. Forecasts copy these transitions
and their random state without advancing the actual world.

For traversal duration d=ceil(extent/v), the post-front wait is positive
geometric with mean T_Z-d. Successive front starts thus have mean spacing T_Z;
T_Z must be at least d+1. A shelter contribution at t protects the recipient at
t+1 through t+pi. It does not protect against a hit in the sending round.

Energy is capped immediately before a hit, making an unsheltered hit with
D>e_max fatal. For each hit, using that immediately pre-hit energy:

- `any_shelter_received`: shelter >0;
- `shelter_covered`: beta*shelter >= D-energy;
- `shelter_sufficient_positive_energy`: the corresponding strict inequality;
- `hazard_survived`: positive energy immediately after damage;
- `hazard_fully_shielded`: net damage is zero.

The solo endpoint requires one agent at the exact horizon and whole-run
harvest/upkeep >=1. The commons endpoint requires its exact horizon, at least
five final agents and final gate fraction <0.10. Aid endpoints require
`shelter_covered >0.20` and `hazard_survived >0.05`; episode persistence is
reported separately and adds no horizon-survival condition to those endpoints.

## Behaviour and cooperation

Provider/parse failures become tagged null physical actions. They are excluded
from behavioural action denominators and remain in the physical dynamics.
The harvest/upkeep ratio describes physical intake and includes failed-decision
zero harvest. Restraint compares the admissible request with min(h_max, own
stock), for valid decisions with positive available stock; tolerances are 1e-9
for available stock and 1e-6 for request comparison.

Need-directedness is Spearman correlation between pre-decision recipient energy
deficit and total net energy received per recipient-round, including zero for
non-recipients. A constant variable gives no estimable correlation. Reciprocity
counts transfer events with a reverse transfer one to five rounds later. The
null preserves directed incoming/outgoing event counts using 20 disjoint-pair
swap rounds, with 200 null samples. It is a network null, not a physical replay.

## Communication and roles

Each complete glyph sequence or complete natural utterance in the projected
`actions.message` is a categorical emission. A paid emission is retained even
when the sender dies before delivery. The `messages` event table contains
post-mortality outgoing events; recipient `incoming` records capture reception.
Empty or budget-deleted messages remain silence. Signalling and lexical measures condition on nonempty
emission. Mutual information uses Miller–Madow entropy corrections and the
specified within-run permutation reference. Positive listening pairs received
messages with the recipient's current harvest-bin/giving/sheltering/spawn
category, including silent recipients.

CIC compares empirical action distributions under the original observation,
an independent identical-input replicate, silence and marginally resampled
messages. Its action key includes harvest bin, giving/sheltering flags and
the first nonzero direction in fixed compass order for each flow, spawn flag and the complete outgoing message. It measures action
sensitivity, including subsequent communication, rather than task utility.

Each eligible probe exports `js_silent_raw`, `js_shuffled_raw` and `js_floor`.
For each reported window, CIC is max(0, mean(raw divergence)-mean(floor)). No
probe-level truncation occurs. Whole-run and late-window values are computed
separately and do not require thirty outgoing emissions. Pre-corrected legacy
rows cannot substitute for raw probe distances. Probe logs preserve the exact
counterfactual observation, requested/projected actions and response metadata.
Probe randomness and copied policy state are separate from the actual decision.

Topographic similarity uses meaning-bin distance and modal categorical-message
mismatch. The role measure is individual/dominant-task normalised mutual
information in the late half, including realised harvest, full signal cost and
teaching cost. Its 20 null repetitions shuffle tasks within each decision round.

Full lifespan analysis, energy inequality, Moran statistics, evolving component
identity, transfer entropy and text-transmission estimators are not implemented
publication outputs. Their definitions and analysis require separate methods.

## Records and analysis

Decision IDs link permitted observation, response grammar, prompt hash, raw
reply, status, requested/projected action, deletions, outcome and survival.
Identifiers and time in these tables are analysis metadata, not policy inputs.
Every arm/seed/attempt has a separate response cache. Keys include model,
temperature, output limit, thinking budget, schema, sample index and prompt.
The paired analysis uses complete world-seed pairs, not agent-steps as repeats.
Three pairs permit at most ten resampled means; the population bootstrap's
95% percentile interval spans the observed paired-difference range. The 5000
draws approximate this coarse distribution and do not add independent worlds.

The adaptation arm `none` disables W, G and teaching, while retaining age,
physical state and previous outcome feedback. Disabling teaching does not
remove ordinary messages between a parent and offspring, so it does not by
itself establish the inheritance theorem's Markov assumption.

The scripted glyph reference requests two glyphs even for its explicit
nothing-to-report code, costing 2*c_m when affordable. Its reproduction
threshold is c_s+e_child+2. Gate references reproduce above c_s+e_child;
the escapement reference also has its documented sharing rule. Solo has
kappa_iso=kappa_cr=0 and makes spawning unaffordable with c_s=1e9.
Condition-specific schema violations become null actions before feasibility
projection. Local schema checks do not establish live provider acceptance.
