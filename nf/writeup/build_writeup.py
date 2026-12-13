"""Build nf/writeup/index.html: text plus inline SVG figures generated from the numbers below."""
import math
import sys

OUT = sys.argv[1]

# Five scores, 0-100. Base: seed 0 only. Phase 1 = EXP-005 checkpoint-66, phase 2 = EXP-010 checkpoint-106,
# both 3 seeds, re-scored with the fixed scorer (EXP-010.md, last table).
SCORES = [
    ("Write a module", "module", 45, 2.0, 83.2, 85.6),
    ("Workflow from registry modules", "workflow_retrieve", 16, 5.9, 47.4, 49.8),
    ("Workflow that needs new modules", "workflow_write", 16, 0.0, 26.3, 30.4),
    ("Pipeline around a registry workflow", "pipeline_retrieve", 16, 0.0, 93.4, 99.4),
    ("Pipeline whose workflow is missing", "pipeline_write", 16, 0.0, 30.5, 39.2),
]
# Real runs: passes / tasks. Base seed 0; ours seeds 0-2 (check3 in the eval scratch).
REAL = [
    ("bam_methyldackel", "methylation calls on a SARS-CoV-2 BAM (MethylDackel)", 0, 2, 6, 6),
    ("bedgraph_bedclip_bedgraphtobigwig", "clip a bedGraph and convert it to bigWig (UCSC tools)", 0, 2, 6, 6),
    ("bed_scatter_bedtools", "split a BED file into interval chunks (bedtools)", 0, 2, 5, 6),
    ("bam_applybqsr", "base-quality recalibration of a human BAM (GATK4)", 0, 2, 3, 6),
    ("gtf_hybridmerge_gffcompare", "merge GTF annotations and compare them to a reference (gffcompare)", 0, 2, 3, 6),
]
RUBRIC = [
    ("Outputs match the reference", 50, "#257de0"),
    ("Lint", 15, "#f47230"),
    ("Conventions", 15, "#00b894"),
    ("Reuse", 10, "#f2a600"),
    ("Interface", 10, "#ee7fac"),
]
C_BASE, C_P1, C_P2 = "#b8b8b8", "#9fc4ef", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar(x, y, w, h, fill, tip):
    """A horizontal bar with a 4px rounded right end anchored on the baseline at x."""
    if w <= 0.5:
        return f'<rect x="{x}" y="{y}" width="1.5" height="{h}" fill="{fill}"><title>{esc(tip)}</title></rect>'
    r = min(4, w / 2, h / 2)
    d = (f"M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} Q{x + w},{y + h} {x + w - r},{y + h} "
         f"H{x} Z")
    return f'<path d="{d}" fill="{fill}"><title>{esc(tip)}</title></path>'


def fig_scores():
    W, L, R = 680, 250, 50
    pw = W - L - R
    bh, gap, group = 11, 2, 22
    rows_h = len(SCORES) * (3 * bh + 2 * gap + group)
    top = 34
    H = top + rows_h + 10
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Score per task kind: base, after phase 1, after '
           f'phase 2">']
    # legend
    lx = L
    for name, c in (("Base", C_BASE), ("After phase 1", C_P1), ("After phase 2 (submitted)", C_P2)):
        out.append(f'<rect x="{lx}" y="6" width="10" height="10" rx="2" fill="{c}"/>'
                   f'<text x="{lx + 15}" y="15" class="lg">{name}</text>')
        lx += 15 + len(name) * 6.6 + 22
    # grid
    for v in (0, 25, 50, 75, 100):
        gx = L + pw * v / 100
        out.append(f'<line x1="{gx}" y1="{top - 6}" x2="{gx}" y2="{top + rows_h - group + 4}" stroke="{GRID}"/>'
                   f'<text x="{gx}" y="{top + rows_h - group + 18}" class="ax" text-anchor="middle">{v}</text>')
    y = top
    for label, key, n, b, p1, p2 in SCORES:
        out.append(f'<text x="{L - 12}" y="{y + 1.5 * bh + gap + 4}" class="rl" text-anchor="end">{label}</text>'
                   f'<text x="{L - 12}" y="{y + 1.5 * bh + gap + 19}" class="rs" text-anchor="end">{n} tasks</text>')
        for i, (v, c, nm) in enumerate(((b, C_BASE, "base"), (p1, C_P1, "phase 1"), (p2, C_P2, "phase 2"))):
            yy = y + i * (bh + gap)
            out.append(bar(L, yy, pw * v / 100, bh, c, f"{label}, {nm}: {v:.1f}"))
            if i != 1:
                out.append(f'<text x="{L + pw * v / 100 + 6}" y="{yy + bh - 1.5}" class="vl{" b" if i == 2 else ""}">'
                           f'{v:.1f}</text>')
        y += 3 * bh + 2 * gap + group
    out.append("</svg>")
    return "".join(out)


def fig_pipeline():
    W, H = 680, 300
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Training pipeline">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>']

    def box(x, y, w, h, title, lines, fill="#f4f8fd", stroke="#257de0", num=None):
        s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" '
             f'stroke-width="1.5"/>']
        tx = x + 12
        if num is not None:
            s.append(f'<circle cx="{x + 18}" cy="{y + 19}" r="10" fill="{stroke}"/>'
                     f'<text x="{x + 18}" y="{y + 23}" class="num" text-anchor="middle">{num}</text>')
            tx = x + 34
        s.append(f'<text x="{tx}" y="{y + 24}" class="bt">{title}</text>')
        for i, ln in enumerate(lines):
            s.append(f'<text x="{x + 12}" y="{y + 44 + i * 16}" class="bx">{ln}</text>')
        return "".join(s)

    def arrow(x1, y1, x2, y2):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.5" '
                f'marker-end="url(#ah)"/>')

    bw, bh = 214, 100
    xs = (2, 233, 464)
    out.append(box(xs[0], 10, bw, bh, "Migrate nf-core", ["to static types and records:", "2,040 modules, 116 workflows,",
                                                          "then split by tool family"], num=1))
    out.append(box(xs[1], 10, bw, bh, "Build gold episodes", ["reference code as agent episodes,",
                                                              "every tool really run", "1,351 rows"], num=2))
    out.append(box(xs[2], 10, bw, bh, "SFT phase 1", ["LoRA on Devstral Small 2", "4×H100, under 1 h"], num=3))
    out.append(arrow(xs[0] + bw, 60, xs[1] - 4, 60))
    out.append(arrow(xs[1] + bw, 60, xs[2] - 4, 60))
    y2 = 170
    out.append(box(xs[2], y2, bw, bh, "Sample its own episodes", ["124 held-out pool tasks,",
                                                                  "keep only verified successes,",
                                                                  "restart where it got stuck"], num=4))
    out.append(box(xs[1], y2, bw, bh, "SFT phase 2", ["from base again, on 1,683 rows:",
                                                      "phase 1 + 332 new rows"], num=5))
    out.append(box(xs[0], y2, bw, bh, "Evaluate", ["109 tasks the model never saw,",
                                                   "stub runs and real runs"], fill="#ffffff", stroke=INK2))
    out.append(arrow(xs[2] + bw / 2, 10 + bh, xs[2] + bw / 2, y2 - 4))
    out.append(arrow(xs[2], y2 + 50, xs[1] + bw + 4, y2 + 50))
    out.append(arrow(xs[1], y2 + 50, xs[0] + bw + 4, y2 + 50))
    # eval split comes off step 1
    out.append(f'<path d="M{xs[0] + 40},{10 + bh} V{y2 - 4}" stroke="{INK2}" stroke-width="1.5" '
               f'stroke-dasharray="4 4" fill="none" marker-end="url(#ah)"/>'
               f'<text x="{xs[0] + 50}" y="{(10 + bh + y2) / 2 + 4}" class="bx">held-out split</text>')
    out.append("</svg>")
    return "".join(out)


def fig_rubric():
    W, H = 680, 230
    cx, cy, ro, ri = 120, 115, 100, 60
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Points per check in one task score">']
    a = -math.pi / 2
    total = sum(p for _, p, _ in RUBRIC)
    for name, p, c in RUBRIC:
        a2 = a + 2 * math.pi * p / total
        large = 1 if a2 - a > math.pi else 0
        pts = [(cx + ro * math.cos(a), cy + ro * math.sin(a)), (cx + ro * math.cos(a2), cy + ro * math.sin(a2)),
               (cx + ri * math.cos(a2), cy + ri * math.sin(a2)), (cx + ri * math.cos(a), cy + ri * math.sin(a))]
        d = (f"M{pts[0][0]:.1f},{pts[0][1]:.1f} A{ro},{ro} 0 {large} 1 {pts[1][0]:.1f},{pts[1][1]:.1f} "
             f"L{pts[2][0]:.1f},{pts[2][1]:.1f} A{ri},{ri} 0 {large} 0 {pts[3][0]:.1f},{pts[3][1]:.1f} Z")
        out.append(f'<path d="{d}" fill="{c}" stroke="#fff" stroke-width="2"><title>{name}: {p} points</title>'
                   f'</path>')
        a = a2
    out.append(f'<text x="{cx}" y="{cy - 2}" class="hero" text-anchor="middle">100</text>'
               f'<text x="{cx}" y="{cy + 16}" class="ax" text-anchor="middle">points per task</text>')
    desc = {
        "Outputs match the reference": "the gate: below it, the task scores 0",
        "Lint": "nextflow lint finds no errors (10) and no warnings (5)",
        "Conventions": "the corpus's own style and layout checkers",
        "Reuse": "imports the registry modules it should, defines none it shouldn't",
        "Interface": "inputs and outputs of new modules match the reference",
    }
    y = 30
    for name, p, c in RUBRIC:
        out.append(f'<rect x="260" y="{y - 11}" width="12" height="12" rx="2" fill="{c}"/>'
                   f'<text x="282" y="{y}" class="rl">{name}</text>'
                   f'<text x="{W - 10}" y="{y}" class="rl b" text-anchor="end">{p}</text>'
                   f'<text x="282" y="{y + 16}" class="rs">{desc[name]}</text>')
        y += 42
    out.append("</svg>")
    return "".join(out)


def fig_real():
    W, L, R = 680, 270, 50
    pw = W - L - R
    bh, gap, group = 11, 2, 26
    top = 30
    H = top + len(REAL) * (2 * bh + gap + group) + 14
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Real runs passed per pipeline">']
    lx = L
    for name, c in (("Base", C_BASE), ("Ours", C_P2)):
        out.append(f'<rect x="{lx}" y="4" width="10" height="10" rx="2" fill="{c}"/>'
                   f'<text x="{lx + 15}" y="13" class="lg">{name}</text>')
        lx += 15 + len(name) * 6.6 + 22
    y = top
    for key, what, bp, bn, op, on in REAL:
        out.append(f'<text x="{L - 12}" y="{y + bh + 2}" class="rl mono" text-anchor="end">{key}</text>')
        for i, (p, n, c, nm) in enumerate(((bp, bn, C_BASE, "base, seed 0"), (op, on, C_P2, "ours, seeds 0-2"))):
            yy = y + i * (bh + gap)
            out.append(f'<rect x="{L}" y="{yy}" width="{pw}" height="{bh}" rx="3" fill="#f2f2f2"/>')
            out.append(bar(L, yy, pw * p / n, bh, c, f"{key}, {nm}: {p} of {n} passed"))
            out.append(f'<text x="{L + pw + 8}" y="{yy + bh - 1.5}" class="vl{" b" if i else ""}">{p} / {n}</text>')
        y += 2 * bh + gap + group
    out.append("</svg>")
    return "".join(out)


CSS = f"""
:root {{ --ink:{INK}; --ink2:{INK2}; --rule:#e2e2e2; --accent:#257de0; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#fff; color:var(--ink); font:17px/1.62 Inter, system-ui, -apple-system, "Segoe UI",
  sans-serif; }}
main {{ max-width:740px; margin:0 auto; padding:56px 22px 90px; }}
h1, h2 {{ font-family:Newsreader, Georgia, "Times New Roman", serif; font-weight:600; letter-spacing:-0.01em; }}
h1 {{ font-size:36px; line-height:1.18; margin:0 0 14px; }}
h2 {{ font-size:25px; margin:48px 0 10px; counter-increment:sec; }}
h2::before {{ content:counter(sec) ". "; color:var(--ink2); }}
h2.nonum::before {{ content:none; }}
h3 {{ font-size:17px; margin:28px 0 6px; }}
.byline {{ color:var(--ink2); font-size:15px; margin-bottom:28px; }}
.tldr {{ border-left:3px solid var(--accent); padding:4px 0 4px 16px; margin:24px 0; }}
figure {{ margin:30px 0; }}
figure svg {{ width:100%; height:auto; display:block; }}
figcaption {{ font-size:14.5px; color:var(--ink2); margin-top:10px; line-height:1.5; }}
figcaption b {{ color:var(--ink); }}
table {{ border-collapse:collapse; width:100%; font-size:15px; margin:18px 0 6px; }}
th, td {{ text-align:left; padding:6px 10px 6px 0; border-bottom:1px solid var(--rule); vertical-align:top; }}
th {{ font-weight:600; border-bottom:1.5px solid var(--ink); }}
td.n, th.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
.tcap {{ font-size:14.5px; color:var(--ink2); margin-bottom:24px; }}
code {{ font:14px/1.4 ui-monospace, "SF Mono", Menlo, monospace; background:#f4f4f4; padding:1px 4px;
  border-radius:3px; }}
pre {{ background:#f6f6f6; padding:14px 16px; border-radius:6px; overflow-x:auto; font-size:13.5px; }}
pre code {{ background:none; padding:0; }}
a {{ color:var(--accent); }}
svg text {{ font-family:Inter, system-ui, -apple-system, sans-serif; fill:var(--ink); }}
svg .lg {{ font-size:12.5px; fill:var(--ink2); }}
svg .ax {{ font-size:11.5px; fill:var(--ink2); }}
svg .rl {{ font-size:13.5px; }}
svg .rs {{ font-size:12px; fill:var(--ink2); }}
svg .vl {{ font-size:12px; fill:var(--ink2); }}
svg .b {{ font-weight:600; fill:var(--ink); }}
svg .bt {{ font-size:14px; font-weight:600; }}
svg .bx {{ font-size:12px; fill:var(--ink2); }}
svg .num {{ font-size:12px; font-weight:700; fill:#fff; }}
svg .hero {{ font-size:30px; font-weight:600; }}
svg .mono {{ font-family:ui-monospace, "SF Mono", Menlo, monospace; font-size:11.5px; }}
"""

score_rows = "".join(
    f"<tr><td>{label}</td><td>{n}</td><td class=n>{b:.1f}</td><td class=n>{p1:.1f}</td><td class=n><b>{p2:.1f}</b></td></tr>"
    for label, key, n, b, p1, p2 in SCORES)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teaching Devstral Small 2 to write typed Nextflow</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Newsreader:opsz,wght@6..72,600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<main>
<!-- TODO before publishing: fork link, X post, base seeds 1-2. -->
<h1>Teaching Devstral Small 2 to write typed Nextflow</h1>
<div class="byline">Seqera · @michele1993, @bentsherman, @mathysgrapotte, @NicoDeVeaux · White Circle Halo Competition,
track <code>ft-mistral</code> · December 2026<br>Team lead: @michele1993</div>

<p class="tldr">We are a team at Seqera, the company that created Nextflow. We fine-tuned
<code>Devstral-Small-2-24B-Instruct-2512</code> with Halo to work as a Nextflow coding agent that writes the new
statically typed Nextflow, following nf-core's latest guidelines. On 109 tasks it never saw, the base model scores between 0 and 6 out of 100; ours scores between 30
and 99, depending on the task. When we ran five of the pipelines it wrote on real nf-core test data, 23 of 30 runs
produced the right files. The base model's runs: 0 of 10. The model is public on Hugging Face as
<a href="https://huggingface.co/halo-nf-org/devstral-small-2-nextflow-agent">halo-nf-org/devstral-small-2-nextflow-agent</a>.</p>

<figure>
{fig_scores()}
<figcaption><b>Figure 1.</b> Mean score per task kind, 0 to 100, on 109 held-out tasks. Phase 1 and phase 2 are
averaged over 3 seeds; the base over seed 0. One task flipping moves a 16-task score by about 6 points.</figcaption>
</figure>

<h2>Why Nextflow</h2>
<p>Nextflow is the workflow language behind much of bioinformatics, and nf-core is its community library of
modules, each wrapping one tool such as <code>samtools</code> or <code>bedtools</code>. Nextflow now has
<a href="https://nf-co.re/blog/2026/types-and-records">static types and records</a>: typed process inputs and
outputs, one record in and one record out per module, and static checks in <code>nextflow lint</code>. The syntax
has been stable since Nextflow 26.04, in April 2026, four months after Devstral Small 2 was released, so the model
has never seen it. The public nf-core modules are not migrated yet either, so there is almost no typed Nextflow to
learn from anywhere. Base Devstral Small 2 scores 6 or less out of 100 on every kind of task in our eval.</p>
<p>We wanted a model that another agent can hand a request to, such as "write a module for this tool" or "build a
pipeline that does these three steps", and get back code that lints, runs and follows nf-core's conventions. It
should also reuse what already exists: most steps of a new pipeline are modules someone has already written.</p>

<h2>The task</h2>
<p>The model works in a sandbox with 8 tools. It can read and write files, run shell commands, search a registry of
2,040 typed nf-core modules, and call <code>nextflow lint</code> and <code>nextflow run</code>. Each episode starts
from one request written the way an orchestrating agent would phrase it: the tool, its inputs and outputs, its
options and the software version. The model has 24 turns.</p>
<p>Each of the five scores in Figure 1 covers one kind of request:</p>
<ul>
<li>write a single module for a tool;</li>
<li>build a reusable workflow out of registry modules;</li>
<li>build the same workflow with one or two of its modules removed from the registry, so the model writes them;</li>
<li>build a runnable pipeline around a workflow that is in the registry;</li>
<li>build that pipeline when the workflow is missing, so the model writes it and sometimes a module too.</li>
</ul>

<h2>Training</h2>
<figure>
{fig_pipeline()}
<figcaption><b>Figure 2.</b> The training pipeline. Steps 4 and 5 use the phase 1 model to make new training rows
from tasks held out of phase 1, never from eval tasks.</figcaption>
</figure>
<p>The first step was making the data. We migrated 2,040 nf-core modules and 116 workflows, with their stub
tests, to static types and records, following nf-core's current guidelines and Nextflow's current good practice.
That migrated corpus is the source of every answer the model trains on, and no model wrote any of its code.</p>
<p>Many nf-core modules are near-copies of each other, such as the many subcommands of one tool. Training on all of
them would mostly repeat the same lesson, so we de-duplicated the modules and kept the 436 most diverse as
standalone module tasks, beside the workflows, which bring their own modules.</p>

<h3>Keeping train and eval apart</h3>
<p>We split the corpus before building any training data, into a training side, a sampling pool for phase 2 and the
eval:</p>
<table>
<tr><th></th><th class=n>train</th><th class=n>sampling pool</th><th class=n>eval</th></tr>
<tr><td>workflows</td><td class=n>75</td><td class=n>16</td><td class=n>16</td></tr>
<tr><td>standalone modules</td><td class=n>346</td><td class=n>45</td><td class=n>45</td></tr>
</table>
<div class="tcap"><b>Table 1.</b> The split. The pool is on the training side: phase 2 trains on episodes sampled
from it.</div>
<p>A held-out task is only useful if nothing like it is in training, so the split follows four rules, and its build
fails if any is broken:</p>
<ul>
<li>Workflows that overlap (one nested in another, near-twin names, or half their modules shared) form a cluster,
and a cluster never splits across sides.</li>
<li>An eval workflow shares no module with any training workflow.</li>
<li>Standalone modules are split by tool family, so no eval tool appears anywhere in training.</li>
<li>No eval module's code is close to a training module's: the highest 5-gram overlap left is 0.60, under our 0.7
limit.</li>
</ul>
<p>When we drew the eval split, we favoured items that are not in Devstral's pretraining data even in their untyped
form: all 45 eval modules and 8 of the 16 eval workflows were first added to nf-core in or after December 2025, the
month Devstral Small 2 was released.</p>
<p>We also checked the text the model reads. The eval requests share a median 7% of their 8-word phrases with the
closest training request. Halo's own <code>deduplicate_dataset.py</code> found no training row within 0.95
similarity of an eval row; the closest was 0.90, two different FASTQ tools.</p>
<h3>Two rounds of SFT</h3>
<p>From the training side we built 1,351 gold episodes: a request (written by Claude, from a card that lists the
tool's facts), then the tool calls an agent would make to reach the reference solution, with every tool result
coming from actually running the tool. Phase 1 trains Devstral on these with LoRA (rank 64), one epoch at 32k
tokens, on 4 H100s in under an hour with Halo's FSDP2 SFT.</p>
<p>The phase 1 model was good at clean tasks and bad at recovering. When its first fix to a lint error failed, it
tended to repeat the same edit until it ran out of turns. So in phase 2 we let it teach itself. We sampled it many
times on 124 tasks held out of phase 1 and kept 170 episodes that passed our scorer. We also took 245 points where
it was stuck on a lint error it had already tried to fix, restarted it from there at higher temperature, and kept
43 continuations that recovered and finished correctly. With 119 gold rows for the same tasks, that is 332 new
rows. Phase 2 retrains from the base model on all 1,683 rows, with the same recipe.</p>

<h2>How we score an episode</h2>
<p>We don't use an LLM judge. After an episode we rebuild a clean workspace with only the files the model wrote,
throw away any edits it made to the registry and any tests it wrote for itself, and run the code. A stub run
executes each process's <code>stub:</code> block in place of the real command, which checks that the code parses,
the channels are wired right and the outputs are named and published as the reference publishes them.</p>

<figure>
{fig_rubric()}
<figcaption><b>Figure 3.</b> Points per check in one task's score. Half the points are for outputs that match the
reference solution, and none of the other checks count unless the outputs match.</figcaption>
</figure>

<p>For a module or workflow, the corpus's own stub test runs against the model's code and every record it prints
(ids, field names, file names) must equal the reference's. For a pipeline, every published file must match by path
and content. Only then do the other 50 points count: lint, the corpus's convention checker, whether the model
reused the registry modules it should have, and whether the modules it wrote expose the same inputs and outputs as
the reference. The reference solution scores 100 on all 109 tasks.</p>

<h2>Eval results</h2>
<table>
<tr><th>eval task</th><th>tasks</th><th class=n>base</th><th class=n>phase 1</th><th class=n>phase 2</th></tr>
{score_rows}
</table>
<div class="tcap"><b>Table 2.</b> The numbers behind Figure 1. Temperature 0.15, three seeds for phase 1 and 2,
seed 0 for the base.</div>

<p>The base model almost never finishes. It ran out of turns on 107 of 109 tasks. Ours scores 85.6 on modules and 99.4 on wrapping a registry
workflow into a pipeline.</p>
<p>Phase 2 improved all five scores over phase 1, by 2 to 9 points. Each gain is inside its 95% confidence interval
(paired bootstrap over tasks), so we read phase 2 as a small improvement, not a proven one. It cut repeated edits by
15% and context overflows by 28%, but hit the 24-turn limit twice as often (23 episodes against 11 of 327): episodes
that used to overflow now run out of turns.</p>
<p>The hard cases are the ones where the model has to write modules and wire them together in the same episode:
30 and 39 points.</p>

<h3>Real eval runs</h3>
<p>A stub run never executes the tools, so we also ran five of the eval pipelines for real. Each process runs in
the container that matches the software versions its module declares, pinned by digest, on small inputs from
nf-core/test-datasets. A run passes when it exits cleanly and publishes the reference's files with the reference's
content.</p>

<figure>
{fig_real()}
<figcaption><b>Figure 4.</b> Real eval runs that produced the reference's files, per pipeline. Each pipeline is two
tasks (workflow in the registry, workflow missing); ours ran 3 seeds, the base seed 0.</figcaption>
</figure>

<table>
<tr><th>pipeline</th><th>what it does</th></tr>
{"".join(f"<tr><td><code>{k}</code></td><td>{w}</td></tr>" for k, w, *_ in REAL)}
</table>
<div class="tcap"><b>Table 3.</b> The five pipelines run for real.</div>

<p>Ours passed 23 of 30: 14 of 15 when the workflow was in the registry, 9 of 15 when it had to write it. In one
failure, the model called the same GATK process twice in one workflow without an alias, which Nextflow refuses.</p>

<h2>Limits</h2>
<ul>
<li>Most scores rest on 16 tasks and three seeds, so their confidence intervals are about ±10 points.</li>
<li>Stub runs check structure, not the tool commands. The real runs cover five pipelines only.</li>
<li>The base model's score is from one seed so far.</li>
<li>nf-core is public, so Devstral may have seen the untyped originals of the 8 eval workflows added before its
release. It cannot have seen their typed form.</li>
</ul>

<h2 class="nonum">Acknowledgments</h2>
<p>This work was done at <a href="https://seqera.io">Seqera</a>. The typed nf-core
corpus that the training data and the eval are built on is Seqera's. We thank the nf-core community, whose modules
and test data the corpus and the real runs come from.</p>

<h2 class="nonum">How to reproduce</h2>
<p>The eval is one command per model, on one 80 GB GPU, with no token. Each command serves the model with vLLM,
runs the 109 tasks on 3 seeds and writes the five scores to its <code>--out</code> folder.</p>
<p>This command scores our model:</p>
<pre><code>python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-nextflow-agent --out /tmp/nf-eval/tuned</code></pre>
<p>Add the flag <code>--real-runs</code> to also run the five pipelines for real. This flag needs docker on the
host, because each process runs in its own pinned container.</p>
<p><b>Run baseline.</b> The same command on the base model, Mistral's release converted to BF16:</p>
<pre><code>python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16 --out /tmp/nf-eval/base</code></pre>
<p>Then this compares the two runs, with 95% confidence intervals on each difference:</p>
<pre><code>python3 -I nf/eval/run_eval.py summary --out /tmp/nf-eval/tuned --base /tmp/nf-eval/base</code></pre>
<p>Training uses the Halo config <code>nf/configs/devstral-full-phase2b-lora.yaml</code> on
<code>halo-nf-org/nf-sft-full-phase2b</code>, seed 42. The scorer, task split and contamination checks are described
in <code>nf/eval/README.md</code>, and each experiment in <code>nf/experiments/</code>.</p>

<h2 class="nonum">Third-party materials</h2>
<ul>
<li><code>mistralai/Devstral-Small-2-24B-Instruct-2512</code> (Apache-2.0), the base model</li>
<li>nf-core/modules (MIT), the source of our typed modules and workflows</li>
<li>nf-core/test-datasets, the inputs for the real runs</li>
<li>Nextflow 26.10.7, Halo 1.3.0, vLLM 0.32.0</li>
</ul>

<h2 class="nonum">Platforms used</h2>
<table>
<tr><th>platform</th><th>what we used it for</th></tr>
<tr><td>Modal</td><td>All GPU work on H100s: training (about 3.5 GPU-hours per run), sampling the model's own
episodes, and eval serving</td></tr>
<tr><td>Hugging Face</td><td>Datasets, eval corpus, model and this writeup</td></tr>
<tr><td>Weights &amp; Biases</td><td>Training and eval tracking</td></tr>
<tr><td>Anthropic (Claude Code)</td><td>Coding agent and task-request writing</td></tr>
</table>
</main>
</body>
</html>
"""

with open(OUT, "w") as f:
    f.write(HTML)
