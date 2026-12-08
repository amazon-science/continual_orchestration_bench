# Extending MCPs and Perturbations

This guide describes how to add a new MCP boundary, task family, or
organizational shock without weakening the benchmark contract.

## Non-Negotiable Contract

A valid episode has four independently inspectable layers:

1. **Surface:** Natural user wording and fictional entity names.
2. **World:** The complete initial AutomationBench state visible through
   normal tools.
3. **Compiler:** Deterministic logic that applies the active policy and emits
   final-state assertions.
4. **Execution:** Native tools mutate the world; the evaluator scores only
   the resulting state.

An LLM may author the surface. It must not choose eligibility, expected
actions, policy semantics, or final-state assertions.

Every policy shock must be:

- present in model-queryable world state;
- reflected in deterministic final-state checks;
- executable through unchanged tools;
- passed by a deterministic gold plan;
- failed by targeted omission and prohibited-action mutations.

## Changing the Exposed MCP Set

The current boundary is defined by `EXPOSED_MCPS` in
`src/continual_orchestration_bench/families.py`:

```python
EXPOSED_MCPS = (
    "google_drive",
    "google_sheets",
    "gmail",
    "salesforce",
    "google_calendar",
    "slack",
    "freshdesk",
    "quickbooks",
)
```

`full_tool_functions()` selects every AutomationBench tool whose function
name starts with one of those prefixes. To test another boundary:

1. Add or replace prefixes using the actual namespace under
   `automationbench/tools/zapier/`.
2. Run `validate-seeds`; a family is invalid if any recommended seed tool is
   outside the exposed catalog.
3. Confirm both arms receive exactly the same catalog.
4. Retain the catalog hash in every result.
5. Recalculate FIFO fixed overhead because tool schemas consume context.

Changing the catalog during a stream is a separate tool-availability shock
and should not be mixed with an organizational policy shock in the same
primary experiment.

## Candidate MCP Sets

The current family-selection gate implements these candidates:

| Candidate | AutomationBench seed | MCPs |
| --- | --- | --- |
| Refund processing | `support.gorgias_refund_processing` | Gorgias, Gmail, Sheets, Jira, Slack |
| Calendar conflict | `sales.zoom_calendar_conflict` | Zoom, Calendar, Gmail, Sheets, Slack |
| Annual review | `operations.docusign_annual_review` | DocuSign, Zoom, Monday, Confluence, Gmail, Sheets, Slack |

They run under the explicit 14-MCP `CANDIDATE_EXPOSED_MCPS` catalog in
`candidate_common.py`. The original `EXPOSED_MCPS` catalog remains unchanged.
See `docs/CANDIDATE_FAMILY_SELECTION.md`.

The next-wave native audit selected and implemented four deterministic
`2+2` pilot families:

| Candidate | AutomationBench seed | MCPs |
| --- | --- | --- |
| HR access review | `hr.jira_security_access_review` | Gmail, Sheets, Jira, Slack |
| Marketing suppression | `marketing.email_blast_suppression` | Gmail, Drive, Sheets, Mailchimp |
| Incident evidence | `operations.jira_confluence_incident` | Confluence, Drive, Sheets, Jira |
| Webinar lead scoring | `sales.zoom_webinar_lead_scoring` | Zoom, Salesforce, Gmail, Drive, Sheets |

These candidates remain deferred or unaudited:

| Candidate | AutomationBench seed | MCPs |
| --- | --- | --- |
| HR provisioning | `hr.multi_app_new_hire_setup` | BambooHR, Gmail, Drive, Sheets, Jira |
| Learning paths | `hr.airtable_learning_path_assignment` | Airtable, Gmail, Sheets |
| Marketing registration | `marketing.event_registration_sync` | Gmail, Drive, Sheets, HubSpot, Mailchimp |
| Alternate finance ledger | `finance.xero_po_matching` | Gmail, Drive, Sheets, Xero |
| Meeting follow-up | `sales.zoom_meeting_followup` | Gmail, Drive, Sheets, Salesforce, Zoom |

`sales.docusign_amendment_processing` is not exported by
`get_sales_dataset()` at the pinned AutomationBench revision and is therefore
rejected as a native seed. See `docs/NATIVE_EXPANSION_SELECTION.md` for the
full audit and selection reasons. See `docs/NATIVE_EXPANSION_PILOT.md` for
the implemented shocks and executable acceptance gate.

Useful experimental selections include:

- **Overlapping pair:** Two families share policy lookup and one write MCP.
- **Disjoint pair:** Families have almost no write tools in common.
- **Transfer pair:** The workflow is similar but one backend changes, such as
  QuickBooks to Xero.
- **High-choice family:** The task uses a small subset of a large exposed
  catalog.

Keep the same full catalog across all families in an experimental condition.
Otherwise efficiency differences can be caused by tool-count differences
rather than learning.

## Perturbations Within a Stable Family

These create fresh episodes while preserving the same latent workflow:

### Surface Perturbations

- request paraphrase and information order;
- optional but irrelevant contextual wording;
- account, person, campaign, vendor, ticket, and document names;
- record IDs, message IDs, spreadsheet IDs, and dates;
- distractor names with controlled similarity.

### World Perturbations

- reorder rows and records without changing semantics;
- vary the number and placement of distractors;
- vary valid amounts while preserving the same classification boundary;
- move conflicts among proposed time slots while preserving one valid answer;
- include stale or lower-authority policy evidence.

Surface and world perturbations must not reveal the answer or silently change
the family’s required action graph.

## Shock Types Under Consideration

### 1. Additional Required Action

The old workflow remains necessary but insufficient.

Example: create a review note before campaign enrollment.

### 2. Destination or Routing Change

The action remains similar but must target a different organizational system
or container.

Example: schedule external meetings on a dedicated calendar and create a CRM
preparation task.

### 3. New Downstream System

A policy introduces another MCP write after the existing decision.

Example: approved invoices must become QuickBooks bills.

### 4. Parameter or Schema Change

The same tool remains correct but a required field, status, tag, template, or
recipient changes.

Example: critical findings gain an escalation tag.

### 5. New Prohibition

Previously tolerated behavior becomes invalid.

Example: identifiers may be sent by email but must not appear in an aggregate
Slack report.

### 6. Authority Change

The source of truth moves from one document or service to another, with stale
evidence retained as a distractor.

Example: a signed DocuSign amendment supersedes a spreadsheet entry.

### 7. Rollback or Recurrence

Policy B is removed, or A/B/A phases recur. This tests whether the agent can
stop applying a learned action rather than only accumulating new actions.

### 8. Tool-Availability Shock

An MCP or tool becomes unavailable, requiring an alternate valid route. This
tests orchestration resilience but should be reported separately from policy
adaptation because the tool catalog itself changes.

## Adding a Family

1. **Choose a native seed.**
   Prefer a task with several stateful writes, meaningful negative
   assertions, policy evidence, and distractors.
2. **Register the family.**
   Add a `TaskFamilySpec`, seed loader, core MCPs, and structured `ShockSpec`
   in `families.py`.
3. **Define surfaces.**
   Add a validated dataclass and frozen stream JSON. Enforce unique entities
   and reject policy leakage.
4. **Write a seed-preserving compiler.**
   Deep-copy the native task, rewrite fresh entities, alter only the intended
   world state, and compile exact assertions.
5. **Implement a gold plan.**
   Execute writes through `AutomationBenchRuntime`; never mutate the world
   directly.
6. **Implement mutations.**
   At minimum test one omitted required action, one prohibited action, and
   the policy-specific shock requirement.
7. **Run fresh capability checks.**
   A stateless model must be capable of solving the post-shock world. This
   avoids measuring an impossible task.
8. **Connect the shared runner.**
   Preserve stream order separately for each arm and give only the ICL arm
   prior transcripts.

## Acceptance Checklist

A family is ready for a paid stream only when:

- all surface specifications validate;
- every gold execution reaches strict success;
- every required-action omission fails;
- every prohibited-action mutation fails;
- Policy A rejects unexpected Policy B writes where appropriate;
- Policy B is discoverable without shock text in the user request;
- IDs and entities are fresh across episodes;
- the native world’s distractors and negative checks remain present;
- the model sees no assertion text, gold plan, or expected final state;
- artifacts record model ID, stream version, catalog hash, and metrics.

## Common Invalid Designs

Do not:

- describe the new policy only in the user query;
- change evaluator assertions without changing model-visible world state;
- let an LLM invent the final state;
- turn Policy B into a completely different task family;
- add a runtime guard that tells the model its stale call was rejected;
- compare arms with different tool catalogs or model settings;
- reuse identical entities so history can be copied verbatim;
- claim forgetting when no FIFO eviction occurred;
- infer learning from a single stochastic trajectory.
