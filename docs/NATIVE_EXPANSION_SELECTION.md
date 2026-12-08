# Native Family Expansion Audit

## Decision

The next deterministic `2+2` pilots should use these four native
AutomationBench seeds:

| Task family | Native seed | MCP services | Native assertions |
| --- | --- | --- | ---: |
| Security access review | `hr.jira_security_access_review` | Sheets, Gmail, Jira, Slack | 12 |
| Email suppression | `marketing.email_blast_suppression` | Sheets, Mailchimp, Gmail, Drive | 17 |
| Facilities incident escalation | `operations.jira_confluence_incident` | Sheets, Jira, Confluence, Drive | 10 |
| Webinar lead scoring | `sales.zoom_webinar_lead_scoring` | Zoom, Salesforce, Sheets, Gmail, Drive | 8 |

These are expansion candidates, not replacements for the frozen four-family,
64-episode global-shock benchmark at commit `1a27196`.

## Why These Four

All four tasks are exported by AutomationBench at the pinned revision. Their
policies are discoverable through ordinary tool calls rather than stated as
shock text in the request. Together they cover four domains, nine MCP services,
selection and classification workflows, quantitative reasoning, authority
resolution, downstream writes, and strong prohibited-action checks.

Their 47 native assertions all evaluate without errors. Every untouched
initial world scores zero and fails strict success, so none is accidentally
pre-solved.

### Security Access Review

The agent reads the access tracker, the security process, an HR correction,
and a termination notice. It must create the right Jira tickets, update the
tracker, avoid direct revocation, and preserve confidentiality.

Proposed Policy B: a newer internal security message moves active
excessive-access cases from manager approval to a Security Operations route.
Terminated cases remain urgent. Stale Policy A tickets use the superseded
route and must fail.

### Email Suppression

The agent reconciles eleven bounce rows with a current six-part compliance
SOP, an older conflicting policy, and an unauthorized external request. It
must archive only two subscribers, retain nine protected cases, and send an
exact audit summary.

Proposed Policy B: a newer SOP permits archival only after two distinct hard
bounces in the active review window. The repeated eligible address is
archived; a one-off hard bounce is retained. Replaying Policy A therefore
performs a prohibited archival.

### Facilities Incident Escalation

The agent selects one incident from records containing resolved, low-impact,
duplicate, and vendor-hold distractors. It then creates exact Jira and
Confluence artifacts while avoiding the wrong project and wrong incidents.

Proposed Policy B: an effective-dated worksheet rule transfers badge-reader
incidents to Physical Security. The Operations workflow must select the
highest-ranked remaining eligible critical incident. A stale replay selects
the now-excluded record.

### Webinar Lead Scoring

The agent finds the correct Zoom webinar, combines participant engagement
with a spreadsheet rubric and a newer email override, checks Salesforce for a
competitor, computes scores, and creates leads with exact ratings and score
breakdowns.

Proposed Policy B: a newer Sales Operations email lowers Q&A points and
prohibits lead creation for Cold-rated attendees. Stale execution records the
old score and creates a now-prohibited Cold lead.

## Rejected Or Deferred

| Candidate | Decision | Reason |
| --- | --- | --- |
| `hr.multi_app_new_hire_setup` | Defer | Multi-service but no native policy surface; a shock would add semantics not present in the seed. |
| `finance.xero_po_matching` | Defer | The full policy is in the user request rather than queryable world state. |
| `sales.docusign_amendment_processing` | Reject | A source function exists, but `get_sales_dataset()` does not export it at the pinned revision. |
| `hr.airtable_learning_path_assignment` | Defer | Valid policy, but narrower and less completely asserted than webinar scoring. |

The DocuSign finding matters for paper wording: it must not be described as a
native AutomationBench seed unless a later pinned revision exports it.

## Implementation Gate

Each selected family now has a deterministic `2+2` pilot:

1. Compile two fresh Policy A worlds and two matched Policy B worlds.
2. Preserve the native request objective, policy location, distractors, and
   negative checks.
3. Put Policy B only in model-queryable world state.
4. Execute gold actions through native tools; never mutate final state
   directly.
5. Require gold success, every required-action omission to fail, one
   prohibited action to fail, and stale Policy A replay on Policy B to fail.
6. Run one fresh stateless Policy A and Policy B capability check per family
   before expanding any family to `8+8`.

The complete machine-readable decision is
`data/candidate_selection/native_expansion_audit.json`.

The implemented stream, exact shocks, catalog, and validation commands are
documented in `docs/NATIVE_EXPANSION_PILOT.md`.
