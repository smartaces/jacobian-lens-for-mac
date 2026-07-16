# Shared Page Text

Copy for page furniture shared across tabs. Written for a 12-year-old reading level.

## Eyebrow scheme

The intro-band eyebrow no longer repeats the test name (which already appears in the
nav tab and the title directly below it). It now shows position, for orientation:

- Example mode: `Test 1 of 4` … `Test 4 of 4`
- Custom mode: `Test 2 of 4 · Custom` (and so on)

## Run it yourself bar

The Example | Custom switch and the "Run it live" button live in their own
centered action bar (`#runBand`) directly below the intro cards and above whatever
comes next (the custom form, the cause-and-effect panel on Missing Step, or the
"What Qwen saw and wrote" workspace). It has a small-caps title and a one-line
instruction that changes with the mode:

**Title:** Run it yourself

**Caption, Example mode:**
The result below is a saved example from Qwen. Press Run it live to compute it fresh
on this computer, or switch to Custom to test your own idea.

**Caption, Custom mode:**
Build your own version in the form below, then press Compute custom result. Switch
back to Example any time.

The bar hides on the How it works tab. In Custom mode the "Run it live" button
and its status hide, because the custom form below has its own compute button.

## Download consent dialog

Shown the first time any live action (Run it live, custom compute, Run both
versions) is pressed while the model is not yet in the local Hugging Face cache.
The server reports cache state via `/health` (`model_cached`); the page never
starts the download without this consent.

**Title:** One-time download needed

**Body:**
Running live needs the Qwen model (about 9 GB) and its lens (about 0.4 GB). They
are saved to this computer once and never downloaded again.

**Note line:**
The download can take a while. You can watch its progress right here.

**Buttons:** Download and run · Not now

**Progress mode** (after pressing Download and run): the dialog stays open and
shows a live progress bar fed by `/health` (`download_bytes` /
`download_total`): "Downloading... 3.2 GB of 9.7 GB (33%)". The secondary
button becomes "Hide (keeps downloading)". The dialog closes itself when the
download completes and the run continues automatically.

**Offline-server mode**: if the server was started with `--offline` and the
model is not cached, the dialog explains instead of failing:

Title: Downloads are switched off on this server
Body: This server was started with --offline, which blocks all downloads. Stop
it (press Ctrl+C in its terminal), then start it again without the flag:
python qwen_visualizer_app.py
Button: Close

**Status lines while downloading** (instead of the usual running text):
- Example: Downloading the model (~9 GB, one time) — progress shows in the
  terminal. It runs automatically when ready...
- Custom: Downloading the model (~9 GB, one time) — progress shows in the
  terminal. Your result computes when it finishes...
- Cause-and-effect: Downloading the model (~9 GB, one time) — progress shows in
  the terminal. Both versions run when it finishes...

## Global caveat (bottom of page)

Remember: word clues are evidence, not mind reading. A clue can show up without being used.
The spider-to-ant swap is the strongest test here — it changes a clue and checks whether the answer changes too.

## Rendering note

Summary, "This shows", and "Look for" copy may contain `\n` line breaks for visual
clarity. The intro band renders structure from the copy (see `renderIntro` and
`renderLines` in `qwen_visualizer.html`):

- The first paragraph of the summary (before the first blank line) becomes the
  **lede** — the big question under the title.
- The remaining summary lines become rows inside a collapsible **"How this test
  works"** card, collapsed by default with a "(click to expand)" hint that swaps
  to "(click to close)" when open. Lines that are fully wrapped in double quotes,
  or that start with `return`/`def`, render as highlighted quote/code rows.
- "This shows" and "Look for" render as two side-by-side cards (stacked on
  mobile), with each `\n` line as its own short paragraph.
- Custom-mode summaries have no blank line, so they render as a lede only and the
  setup card hides itself.
