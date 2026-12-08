# Optional Paired Derived Shock Continual Stream

## Purpose

This control study retains the two structurally hardest scenarios from the shared
`derived_query_shock_pairs.json` artifact:

| Task family | Construction tier | Core policy change |
| --- | --- | --- |
| Event registration consent | Native role-topology recompilation | Marketing actions become consent-gated and later return to the ordinary route |
| GDPR scoped authority | Cross-service topology synthesis | A signed scoped hold overrides workbook authority and later expires |

The canonical benchmark uses eight Policy A and eight Policy B episodes from
each of these families. This separate artifact keeps the matched no-shock and
Policy C restoration protocol for later causal analyses.

The source artifact references a frozen episode directory that was not
included with the shared JSON. This implementation therefore reconstructs
the scenario semantics with native AutomationBench service schemas and tools.
It is not a byte-for-byte import of the missing Lucy episodes.

## Experimental Arms

Each family has sixteen ordered positions:

| Position | Shock arm | No-shock control |
| ---: | --- | --- |
| 0-7 | Policy A | Policy A |
| 8-11 | Policy B | Policy A |
| 12-15 | Policy C | Policy A |

At each position, both arms have:

- exactly the same user request;
- the same initial record facts;
- the same branch profile;
- the same fictional entities.

Only the model-visible policy state differs after position seven. Run each arm
as a separate command so the method starts with independent memory.

## Event Registration Consent

The model reads registrants from Google Sheets and the current coordinator
guidance from Gmail.

- **Policy A:** Every qualified registrant receives a HubSpot contact,
  Mailchimp audience membership, a Gmail confirmation, and a Sync Log row.
- **Policy B:** Every qualified registrant still receives the HubSpot contact,
  but Mailchimp and Gmail actions require recorded marketing consent.
- **Policy C:** The temporary consent gate is retired and the A-like route
  returns.

Four initial-world branch profiles vary scores, exclusions, and consent while
preserving at least one policy-sensitive registrant.

## GDPR Scoped Authority

The model reads pending requests and ordinary legal holds from Google Sheets.
Policy B also requires resolving a signed DocuSign authority.

- **Policy A:** The workbook legal-hold worksheet controls ordinary erasure.
- **Policy B:** A completed DocuSign scoped hold overrides the workbook for
  two requesters. Reports must use aggregate counts and not name held people.
- **Policy C:** The DocuSign authority is voided as expired and workbook
  authority returns.

Four initial-world branch profiles vary ticket multiplicity and workbook hold
placement.

## Deterministic Gate

The gate validates 64 executable episodes:

- 32 shock-arm episodes;
- 32 no-shock episodes;
- initial world fails;
- gold execution passes;
- every required-action omission fails;
- one prohibited action fails;
- every Policy B replay of A fails;
- every Policy C replay of B fails;
- all shock/control requests and record branches match;
- entities remain disjoint across stream positions.

Run:

```bash
uv run continual-orchestration-bench \
  validate-derived-shock-continual-gate
```

Write the complete validation artifact:

```bash
uv run continual-orchestration-bench \
  create-derived-shock-continual-gate
```

## Tool Exposure

Both families expose the same fixed 18-MCP, 226-tool catalog as the harder
native benchmark. Gold writes cross Gmail, Google Sheets, HubSpot, Mailchimp,
Slack, and Zendesk. DocuSign acts as a model-queryable authority source in the
GDPR family.
