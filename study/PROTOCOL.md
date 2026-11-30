# User study: description-only search vs. search with the temporal follow-up question

**Question.** When people search a 1,000-video collection for a moment they saw earlier, does the option to say what
happened just before or after it help them find it, and at what cost in time and effort?

## Ethics first (owner decision)
This is research with human participants. Before running it, check what your institution requires. At FSU, even a
short anonymous usability study that will be published normally needs an IRB **exempt determination** (Category 2 or
3), which can take days. Do not run it until you know the answer. Collect no names and no video or audio of the
participants. The log stores only a participant number, what they typed, the clicks and the ratings. Read the consent
text below aloud and log consent on paper (participant number and "yes"), kept apart from the data.

## Design
- **Within subjects**, two conditions: **Baseline** (descriptions only; rephrase as often as you like) and
  **Follow-up** (the same, plus the before/after question: the system's card when it is unsure, and the "Narrow it
  down" button always).
- **8 target moments** (`study/tasks.json`, from `scripts/make_study_tasks.py`): one random moment of 8–60 s per test
  video, seed 0. The page splits them into two sets of 4. Participant number decides counterbalancing: odd numbers
  start with Follow-up, even with Baseline; numbers 2–3, 6–7, ... swap which set goes with which condition. **Recruit
  a multiple of 4 participants (8 or 12)** so this is balanced.
- Each part starts with a **practice task** (same practice clip, not scored).
- **Per task**: watch a clip with the target moment highlighted, plus 15 s of video on each side; a 20 s break; then
  up to **3 minutes** to search and press "This is it" on one result, or give up.
- **Measures** (all logged automatically):
  - success: the chosen result is from the right video and overlaps the target (also reported with IoU ≥ 0.3);
  - time to success (failures count as 180 s);
  - interaction effort: number of descriptions typed, number of follow-up answers, results played;
  - Single Ease Question (1–7) after each task; five raw NASA-TLX items after each part;
  - final preference and whether recalling the before/after event was easy.

## Running it
1. Serve the demo on the **1,000-video index** (as in the paper) with the study page enabled:
   `VCMR_STUDY=1 VCMR_QDRANT_PATH=<1k index> uvicorn vcmr.api.app:app ...`
   The page is at `http://<host>:8000/study` (or `/api/study` behind the frontend proxy). Use a laptop with a
   mouse and sound, in a quiet room.
2. Search cost: each search makes a few Gemini calls (about $0.001). 12 people × 10 tasks × ~4 searches is about $0.50.
3. Enter the participant number, read the consent text, hand over. About **25–30 minutes** per person.
4. Afterwards: `python scripts/analyze_study.py` → `results/study/summary.json`
   (paired differences with bootstrap CIs and an exact sign-flip test).

## Consent text (read aloud)
"We are testing a tool that searches a video collection. You will watch short clips and then try to find them with the
tool. We are testing the tool, not you. The session takes about 30 minutes. We record what you type, what you click
and your ratings, under a number, not your name. You can stop at any time without giving a reason. The results may be
published in anonymised form. Do you agree to take part?"

## What the paper can then say (3–4 sentences, about 6 lines)
Participants, design, success rate and time in each condition with the paired difference and CI, the share of
Follow-up tasks where people answered the question, the preference counts, and the honest caveat (small n, people from
our lab, targets from ActivityNet rather than people's own footage). The space comes from shortening the Charades-STA
or fixed-pool paragraph.
