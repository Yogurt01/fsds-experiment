# Deviation — E2b and Option A sheets issued before their locks were committed

**Status: acknowledged project-owner deviation, signed off by the project lead (PI) on
2026-10-01.** This record supersedes the statement in `results/ex9_rq2_backlog/e2b_prereg.ADDENDUM1.json`
that the addendum was "created before any E2b sheet was issued". That file is committed and is
left unchanged, so this note is the correction.

## 1. PI attestation (recorded as given)

> "Due to an oversight, I distributed the annotation sheets to annotators prior to committing
> them, and only committed the files recently."

The attestation covers the E2b sheets (`e2b_q2_sheet.csv`, `e2b_q1_sheet.csv`) and the Option A
worksheet (`e2_q2_reconcile_worksheet.csv`).

## 2. What is verified from the repository

| Fact | Evidence |
|---|---|
| Sheets generated and hash-recorded | 2026-09-29, 11:11–11:24 +0700 (file mtimes; the E2b sheet and pre-registration locks were written then) |
| Locks and sheets committed | 2026-10-01 23:29:03 +0700, commits `11a0fc1` (E2b locks, sheets, guide, Q1 excerpt) and `34c5810` (E2 and Option A materials) |
| Committed contents match the recorded hashes | All PASS: E2b pre-registration (8 files), E2b sheets (3), ADDENDUM1 (2), E1 (4), E2 sheets (3), E2/E3 + amendment 1 (7 + 4). The worksheet matches the hash in `e2_reconciliation_protocol.md` (`e28d72f5…`) |
| Q1-rules excerpt and ADDENDUM1 | Created 2026-10-01 23:22 +0700, after the sheets were issued |
| Returned labels at commit time | No returned E2b or Option A file in the repository. No output of `e2_reconcile.py`, `e2b_analysis.py` or `e3_after_e2b.py` exists |

## 3. Waived by PI sign-off (not verified)

| Item | Disposition |
|---|---|
| Exact issue date and time | **Waived.** The PI attests only that issue came before the commit. No date is on record |
| Identity of the copies sent to annotators with the committed files | **Waived** as a pre-return check. No hash of the dispatched copies was recorded. It will be **checked at return** (§4) |
| `e2b_prereg.LOCK.json` field `e2b_sheets_issued_at_lock_time: false` | **Plausible but not verified.** The lock was written on 2026-09-29 at 11:24, and the issue time is unknown |

## 4. Remaining safeguard

When each sheet is returned, before any scoring, its frozen columns (`item_id`, `question`,
options, `passage`, row order) are compared with the committed sheet. This is the same check
applied to annotator 3's E2 return. A match confirms after the fact that the annotator worked on
the locked content. Any mismatch is reported before analysis.

## 5. What this does and does not affect

- The pre-registered rules, thresholds and analysis code are unchanged and were fixed before
  issue, as their mtimes show. Only the **commit timestamp** as proof of pre-registration is
  lost.
- E2b's gate and the E3 gating apply exactly as pre-registered. E3 stays blocked until E2b's
  gate is computed on returned labels.
