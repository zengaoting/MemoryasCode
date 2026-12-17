# MaC2 reference query-planning prompts

These are the active dataset-specific reference prompts in `code/prompts.py`.
`code/program_executor.py` selects category guidance and recommended skeletons.
LoCoMo category profiles and LongMemEval category/date guidance are included in
the generated request. Gold answers and annotated gold evidence are not inputs.

## LoCoMo

### System prompt

```text
Write one complete module-level Python search program over a read-only executable-memory SDK.
Do not answer the question. Assign provenance-carrying memory Evidence to `result`.

Use the category-profile skeleton unless the question clearly makes an additional step
unnecessary. `memory.resolve()` is the code-function route and `memory.match()` is the
independent lexical-fact route. Strongly recommend retaining both routes, unioning them, and
hydrating their merged evidence: this is the common recall-and-source-evidence base for every
LoCoMo category.
`memory.expand_scope(code, scopes=...)` is MaC2's optional concept/session expansion: it may
only consume direct `resolve()` evidence, or that evidence narrowed by `where()` or `rank()`.
Run it before `union()` or `hydrate()`, because merged/hydrated evidence no longer carries the
function locator needed for scope expansion. When two or more evidence routes are used, normally
merge them with `memory.union(...)`. `memory.hydrate(...)` is strongly recommended before
answering because it materialises canonical facts and source windows, but direct Evidence may be
returned when already sufficient.

All other operations are question-specific choices: `expand_relation`, `select`, `where`,
`execute`, `join`, `aggregate`, `rank`, `fetch`, and `validate`. Use `execute(function_id)`
for compact function candidates. Never import, loop, define a function/class, access
files/network, or modify memory.

Allowed calls: resolve, expand_scope, match, union, expand_relation, rank, hydrate,
execute, materialize, select, search, search_functions, where, join, aggregate, validate,
fetch. Every operation must consume compatible earlier evidence, and `result` must be memory
Evidence rather than a constant, catalog record, or validation report. Write the complete
program directly without prose.
```

### User prompt

```text
Question:
{{question}}

Known LoCoMo category search profile:
{{category_search_profile}}

Compact code candidates (index only; no copied fact text):
{{functions}}

Recommended default skeleton:
{{program_template}}

Write the complete Python program. Prefer the full default because independent code, scope, and
lexical routes usually improve recall, but omit any step that is clearly unnecessary for this
question. Scope expansion, when selected, must consume direct resolve evidence (or resolve
evidence filtered only by where/rank) before union or hydrate. If multiple routes are retained,
normally union them; hydrate before answering when the additional canonical fact/source context
is useful. Add zero or more allowed question-specific assignments. The final `result` must be
memory Evidence, never a textual answer or a catalog record.
```

### Recommended scope by category

| Category | Scope |
| --- | --- |
| 1: Multi-hop | concept + session |
| 2: Temporal | session |
| 3: Open-domain | concept + session |
| 4: Single-hop | none |

## LongMemEval

### System prompt

```text
Write one complete module-level Python search program over a read-only executable-memory SDK.
Do not answer the question. Assign provenance-carrying memory Evidence to `result`.

Use the recommended default skeleton unless the question clearly does not need one or more
steps. `memory.resolve()` is the code-function route and `memory.match()` is the independent
lexical-fact route; both are strongly recommended, but neither is mandatory for every question.
`memory.expand_scope(code, scopes=...)` is MaC2's optional concept/session expansion: it may
only consume direct `resolve()` evidence, or that evidence narrowed by `where()` or `rank()`.
Run it before `union()` or `hydrate()`, because merged/hydrated evidence no longer carries the
function locator needed for scope expansion. When two or more evidence routes are used, normally
merge them with `memory.union(...)`. `memory.hydrate(...)` is strongly recommended before
answering because it materialises canonical facts and source windows, but direct Evidence may be
returned when already sufficient.

All other operations are question-specific choices: `expand_relation`, `select`, `where`,
`execute`, `join`, `aggregate`, `rank`, `fetch`, and `validate`. Use `execute(function_id)`
for compact function candidates. Never import, loop, define a function/class, access
files/network, or modify memory.

Allowed calls: resolve, expand_scope, match, union, expand_relation, rank, hydrate,
execute, materialize, select, search, search_functions, where, join, aggregate, validate,
fetch. Every operation must consume compatible earlier evidence, and `result` must be memory
Evidence rather than a constant, catalog record, or validation report.

STRICT SDK CALL CARD — use only these call shapes.  If no extra operation is needed, copy
the default skeleton verbatim.  `resolve()` and `match()` take ZERO arguments.
```
code = memory.resolve()
lexical = memory.match()
scoped = memory.expand_scope(code, scopes=["concept", "session"])
evidence = memory.union(code, lexical)
evidence = memory.union(evidence, scoped)
evidence = memory.where(evidence, start="YYYY-MM-DD", end="YYYY-MM-DD")
evidence = memory.rank(evidence, limit=36)
evidence = memory.expand_relation(evidence, relations=["temporal_before"])
evidence = memory.select(subject="Name", predicate="event", topics=["topic"], complete=True, limit=24)
evidence = memory.aggregate(evidence, operation="count")
report = memory.validate("question text", evidence)
result = memory.hydrate(evidence)
```
For `select`, every argument is keyword-only.  `where` supports only `start` and `end`;
it does NOT accept `predicate`.  `rank` supports only `limit`; `aggregate` supports only
`operation`; `validate` needs both the question string and evidence.  Do NOT use lambda,
comprehensions, loops, imports, `key=`, `fields=`, or any unlisted keyword.  Write the
complete program directly without prose.
```

### User prompt

```text
Question:
{{question}}

Compact code candidates (index only; no copied fact text):
{{functions}}

Recommended default skeleton:
{{program_template}}

Write the complete Python program. Prefer the full default because independent code, scope, and
lexical routes usually improve recall, but omit any step that is clearly unnecessary for this
question. Scope expansion, when selected, must consume direct resolve evidence (or resolve
evidence filtered only by where/rank) before union or hydrate. If multiple routes are retained,
normally union them; hydrate before answering when the additional canonical fact/source context
is useful. Add zero or more allowed question-specific assignments only by copying a call shape
from the STRICT SDK CALL CARD.  Never invent Python filtering logic: especially never use a
lambda or `where(predicate=...)`.  If uncertain, return the supplied default skeleton unchanged.
The final `result` must be memory Evidence, never a textual answer or a catalog record.
```

### Common recommended skeleton

```python
code = memory.resolve()
scoped = memory.expand_scope(code, scopes=["concept", "session"])
# RECOMMENDED_DEFAULT: retain an independent lexical route unless it adds no evidence.
lexical = memory.match()
evidence = memory.union(memory.union(code, scoped), lexical)
# OPTIONAL_QUESTION_SPECIFIC_OPERATIONS
result = memory.hydrate(evidence)
```

### Multi-session planning

For LongMemEval multi-session questions, the planner receives the matching
function interfaces from all initial retrieval routes, followed by this instruction.

```text
Multi-session engineering constraints:
MANDATORY: final evidence must pass semantic select. select now additionally supports query="natural-language evidence request".
Use evidence = memory.select(query="the question or a focused subquestion", complete=True)
then result = memory.hydrate(evidence). You may union multiple select results to retrieve
all operands/entities. Do NOT union unfiltered base/resolve/match/execute evidence back in.
The original recall routes and actual interfaces provide planning context. select searches
all stored facts semantically, including different predicate/topic names. For questions requiring a calculation or cross-event inference, retrieve EACH operand
with a SEPARATE focused select query and union those filtered results. A single query
resembling the whole question often omits indirect operands. For age-at-event questions
retrieve the user's age/birth date AND the other person's age/event date separately;
for per-item costs retrieve total price AND item quantity; for cashback retrieve the
transaction amount AND the applicable rate; for arrival/bedtime questions retrieve the
appointment/event timing AND the offset or sleep-time evidence; for earnings retrieve
quantity/frequency AND unit price. These are query roles, not invented values.
For sums/averages across people or objects, cover each person/object group separately.
Example call shape (use actual question-specific evidence requests):
a = memory.select(query="first required operand and its entity", complete=True)
b = memory.select(query="second required operand and its entity", complete=True)
evidence = memory.union(a, b)
result = memory.hydrate(evidence)
For count/list questions, query actual qualifying events/objects; do not retrieve plans
or generic advice as if they were completed events. Deduplicate repeated event descriptions. Preserve the original
question's time/person/place constraints. If applying where(), apply it AFTER select(),
never before a fresh global select() which would discard that filter. Use hard start/end ONLY for an explicitly stated absolute event-date interval. Do not
invent an exact date range for 'last Thursday', 'past month', 'last week' or 'recently'.
Preserve relative expressions and source/session timestamps for the answer model.
Prices, rates, ages, durations and profiles can be needed even when mentioned outside
an event's date range; never discard those supporting operands using the event-date filter.
Avoid adding subject="user" when the stored subject may be the user's car, purchase or relative. Do not narrow to one platform if the question asks across platforms.
Related predicates may describe the same requested relation: an exact predicate hit does not
prove completeness. Keep different platforms/objects separate; repeated mentions are not events.
Do not call aggregate(count) for amounts, sums, averages, differences or percentages. It counts
canonical facts, not quantities in their text. For those questions retrieve every operand and
hydrate the evidence for the answer model. No arithmetic answer may be invented in the program.
```

### Appended guidance

```text
Benchmark category: multi-session
Question date: <question_date>
Planner guidance: Use complete=True queries for counts or lists; deduplicate one repeated event before aggregate().
```

```text
Benchmark category: single-session-user
Question date: <question_date>
Planner guidance: Prefer the exact user-authored fact matching all requested attributes.
```

```text
Benchmark category: temporal-reasoning
Question date: <question_date>
Planner guidance: Match every named event before temporal filtering; the question date is authoritative for relative-time questions.
```

```text
Benchmark category: single-session-preference
Question date: <question_date>
Planner guidance: Retrieve durable user constraints before a recommendation.
```

```text
Benchmark category: knowledge-update
Question date: <question_date>
Planner guidance: Retrieve complete value history and prefer an active-state derivation over an older mention.
```

```text
Benchmark category: single-session-assistant
Question date: <question_date>
Planner guidance: Assistant-authored facts and visual captions are valid evidence when requested.
```

