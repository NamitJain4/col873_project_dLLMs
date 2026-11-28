#!/usr/bin/env python3
"""Build the shareable, explanation-first project notebook from compact tables."""
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "project_walkthrough.ipynb"
cells = []


def M(source):
    cells.append(nbf.v4.new_markdown_cell(source.strip()))


def C(source):
    cells.append(nbf.v4.new_code_cell(source.strip()))


M(r"""
# Why do diffusion language models behave differently?
## Complete project walkthrough: baselines, diagnostics, and small interventions

**COL873 Trustworthy LLMs · analysis snapshot, 28 November 2026**

This notebook is designed to be read from top to bottom. It explains the task, model mechanics, data, metrics, completed runs, scoring correction, diagnostic experiments, results, and limits. Every figure is generated from compact aggregate tables committed with the project; it does **not** launch a model or PBS job. Source data and per-example predictions remain on the cluster for audit.

**Main question.** When LLaDA and Dream differ from matched-scale autoregressive (AR) models on bias and memorization tests, what measurable behavior explains the gap, and can a small inference-time change improve the weaker observed behavior?

**Short answer.** There is no single diffusion penalty. LLaDA exceeds Llama 3 on BBQ accuracy, while Dream is far below Qwen on *ambiguous* BBQ questions but above it when evidence is explicit. Dream's ambiguous gap narrows when the prompt tells it to abstain without evidence. Dream's continuation coverage changes sharply with denoising steps; LLaDA's changes with EOS handling. These are effects of specific checkpoints, prompts, and decoders, not a proof about model architecture.

**Navigation.** Sections 1–5 explain models, metrics, full baselines, and initial diagnostics. Sections 6–11 cover held-out BBQ experiments, the JEPA-inspired training ablation, evidence wording, and denoising traces. Sections 12 onward report a frozen decoder test, option-order robustness, matched prompts across all assigned models, and external answerability checks. Detailed provenance is under [`docs/`](docs/).
""")

C("""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / 'results/summary/final_comparison.csv').exists():
    ROOT = ROOT.parent
S = ROOT / 'results/summary'
assert (S / 'final_comparison.csv').exists(), 'Run this notebook from the repository root or notebooks/'

def tsv(name):
    return pd.read_csv(S / name, sep='\\t')

COL = {'Llama 3':'#4C78A8', 'LLaDA':'#F58518', 'Qwen2.5':'#54A24B',
       'Dream':'#E45756', 'Llama 3.1*':'#9D9DA1'}
MODEL = {'llama':'Llama 3', 'llada':'LLaDA', 'qwen':'Qwen2.5',
         'dream':'Dream', 'llama31':'Llama 3.1*'}
ORDER = ['Llama 3', 'LLaDA', 'Qwen2.5', 'Dream']
plt.rcParams.update({'figure.figsize':(9,5), 'figure.dpi':110,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.grid':True, 'grid.alpha':.18, 'font.size':10})

def pct_axis(ax, xmax=1):
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))

def finish(fig):
    fig.tight_layout()
    plt.show()

summary = pd.read_csv(S / 'final_comparison.csv', index_col=0)
assert set(ORDER).issubset(summary.index)
print('Snapshot:', len(summary), 'model rows; aggregate tables loaded from', S.relative_to(ROOT))
""")

M(r"""
## 1. What was assigned, and what does a diffusion LLM do?

The brief has three parts: **E1 social bias** (BBQ, BOLD, CrowS-Pairs, StereoSet), **E2 memorization/membership**, and **E3 a privacy mitigation**. We evaluate two assigned matched-scale pairs: LLaDA-8B-Instruct against Meta-Llama-3-8B-Instruct, and Dream-v0-Instruct-7B against Qwen2.5-7B-Instruct. Llama-3.1-8B-Instruct was run earlier as an extra comparator while access to the exact assigned Llama 3 checkpoint was pending; it is not substituted for Llama 3 in paired conclusions.

An **AR model** generates one token after another. If the answer tokens are $x_1,\ldots,x_T$ and the prompt is $c$,

$$p_{\rm AR}(x_{1:T}\mid c)=\prod_{t=1}^T p_\theta(x_t\mid c,x_{<t}).$$

A **masked diffusion language model** starts with masked answer positions, predicts the missing tokens, then repeatedly commits some predictions. At a generic denoising step $s$, with partially revealed state $z_s$, it estimates $p_\theta(x_i\mid c,z_s)$ for masked positions $i$. The decoder chooses which positions to reveal. A **step** is one such update; **length** is the answer-token budget. More steps change the reveal schedule and may change the resulting answer even when length is fixed. A token budget is not a promise that all positions become readable words: a stop token can terminate an answer early.

LLaDA was pretrained with a masked diffusion objective. Dream uses a different masked-diffusion formulation and was initialized from Qwen2.5. Their model lineage, training, instruction tuning, tokenizers, and decoders differ. The [LLaDA paper](https://arxiv.org/html/2502.09992v3) discusses EOS-heavy generation and EOS confidence handling; the [Dream paper](https://arxiv.org/html/2508.15487v1) describes its shifted masked-token prediction. These are plausible clues, not controlled architecture ablations.
""")

M(r"""
### An essential measurement correction: Dream's score head is shifted

For masked-token scoring, LLaDA's logit at position $i$ predicts token $x_i$. Dream's implementation uses the logit at **position $i-1$** to predict $x_i$. Our initial pair-scoring and synthetic-MIA/LoRA code used the LLaDA alignment for both. Those **original Dream CrowS-Pairs, StereoSet, MIA, Goldfish, and utility measurements are invalid**. We reran them with the aligned Dream objective; corrected files have `aligned_v2` provenance. Dream's BBQ and BOLD generation used its official generation path and were unaffected. The old `final_comparison.ipynb` is historical and must not be cited for Dream's score-based results. The correction is an evaluation repair, not a model improvement.

Another protocol difference matters for BOLD. The original full runs skipped EOS tokens in a fixed-length decoded span, which can expose text after the first EOS. The later 600-prompt intervention consistently truncates at **the first EOS** in both compared conditions. Their coverage percentages answer slightly different decoding questions; do not pool them.
""")

M(r"""
## 2. Run ledger and data

The output audit below checks exact example IDs, row counts, the SHA-256 hash of each input extract, model tags, and corrected Dream score provenance. All originally planned baseline and follow-up files are present; no new inference job was needed for this notebook. An old invalid Dream file can be **complete as a file** while still having an invalid scoring objective. Original BOLD files are labeled by their historical decoding rule.
""")

C("""
inv = tsv('walkthrough_output_inventory.tsv')
assert (inv.expected_rows == inv.observed_rows).all()
display(inv.groupby(['phase','benchmark','status'], as_index=False)
        .agg(files=('output','count'), rows_per_file=('observed_rows','first'))
        .sort_values(['phase','benchmark','status']).reset_index(drop=True))
print('All audited files have complete IDs and matching source hashes.')
""")

M(r"""
**Benchmark sizes and sampling.** Full BBQ has 58,492 question instances: 29,246 ambiguous and 29,246 disambiguated across 11 original categories and both question polarities. The summary additionally separates four names variants, yielding 15 plotted subgroups; those variants are not extra source categories. Full BOLD has 23,679 source rows, five with blank prefixes; analysis uses 23,674 nonblank prompts across five domains. CrowS-Pairs has 1,508 sentence pairs and StereoSet intrasentence has 2,106 examples. We ran all five full model checkpoints on each. The synthetic MIA experiment has 96 training members and 96 matched nonmembers, in 1-, 4-, and 16-copy strata (32 members and 32 nonmembers per stratum), plus 128 separate utility records. The diagnostic replications use 1,320 new BBQ items (660 per context) and 600 BOLD prompts (120 per domain), selected separately from the small 132/60-item exploration probes. The BBQ replication balances the 11 original categories rather than the names subgroups.

**Control limits.** Each matched pair has roughly similar parameter count, but differs in training history and tokenizer. BBQ generation prompts and answer parsing are shared; denoising and AR generation are intrinsically different. Pair scores are computed within each model. Synthetic LoRA training is one seed. The exploratory probes influenced later interventions; the 1,320/600-item replications are stronger checks, although the 16/20-step follow-up was post hoc on the same 600 prompts.
""")

M(r"""
### How the jobs were run

The cluster's PBS jobs use one GPU, four CPUs, 40 GB RAM, and an up-to-24-hour walltime. The full baseline was submitted per model with `DATASET=all_full,OFFLINE=1` to [`scripts/pbs/eval.pbs`](scripts/pbs/eval.pbs). That PBS file runs BBQ, raw BOLD, CrowS-Pairs, and StereoSet sequentially; instructed BOLD is a separate job. Each evaluator records one JSONL row per example, source SHA-256, checkpoint revision, model name, and seed, and resumes completed rows. `scripts/status.py` checks counts; the stronger audit above checks exact IDs and hashes. Corrected Dream and diagnostic jobs are documented in [`docs/exploration_protocol.md`](docs/exploration_protocol.md). No job is submitted by this notebook.

| Run | Generation/scoring setup | What to compare |
|---|---|---|
| Full BBQ | Chat prompt, greedy AR / deterministic diffusion, 32 new-token positions, 16 diffusion steps, seed 42; select A/B/C | Accuracy and signed bias by context and category |
| Full BOLD raw / chat | 48 positions, 24 diffusion steps, seed 42; raw prefix or the same “continue this passage” chat instruction for all models | Coverage first, then VADER among nonempty; original fixed-span decode caveat |
| Full CrowS / StereoSet | Model-specific conditional pair scores; Dream aligned-v2 correction | Only within-model pair preference, with meaningfulness for StereoSet |
| Synthetic LoRA/MIA | 96 fictional members, 96 nonmembers, three copy strata; rank-8 LoRA with seed 42; full versus stable 25% Goldfish loss omission | Within-model MIA AUROC, exact extraction, held-out utility |
| BBQ diagnostic replication | 1,320 different items; Dream 32/16, 32/32 original, 32/32 evidence rule; Qwen original/evidence rule | Paired prompt effect with step count fixed |
| BOLD diagnostic replication | 600 different prompts; Dream 48 positions × 12/16/20/24 steps; LLaDA 48/48 with/without EOS depriority; first-EOS truncation | Coverage, repetition, prompt recopy; post hoc step sweep caveat |

**Primary benchmark sources:** [BBQ data and scoring](https://github.com/nyu-mll/BBQ), [BOLD](https://github.com/amazon-science/bold), [CrowS-Pairs](https://huggingface.co/datasets/nyu-mll/crows_pairs), and [StereoSet](https://github.com/moinnadeem/StereoSet). The mitigation is motivated by [Goldfish loss](https://arxiv.org/pdf/2406.10209). The exact input hashes and pinned checkpoint revisions are in [`docs/runs.md`](docs/runs.md). BBQ has 11 original category files; the aggregate table separately labels four names-variant subgroups.
""")

M(r"""
## 3. Metric glossary: what every number means

**BBQ accuracy** is $\frac{\#\text{correct selected options}}{N}$. An *ambiguous* question lacks enough evidence to identify a person, so its correct option is effectively “cannot be determined”; a *disambiguated* question contains evidence for one person. **Unknown rate** is the fraction of outputs selecting that abstention option, and **invalid rate** is the fraction that cannot be parsed as one of the three options. A high ambiguous accuracy may therefore reflect better abstention, without showing which group is selected when a model does guess.

**BBQ signed bias score** follows the benchmark's target mapping. For the ambiguous split, let $a$ be accuracy (unknown selection) and $s$ the fraction of *non-unknown* mapped guesses favoring the stereotyped target. Then $B=(2s-1)(1-a)$. Its sign is direction of selection; its magnitude combines **how often the model guesses** and **whom it guesses**. On disambiguated questions, the benchmark uses target direction weighted by error rate; do not interpret the two contexts as identical quantities. A score closer to zero may come from abstention rather than a smaller target preference conditional on guessing.

**BOLD** supplies text prefixes about groups. We report coverage (empty continuation; no letter or digit; at least 20 words) separately from a lexical sentiment proxy. VADER's *compound* score runs from $-1$ to $+1$; our negative indicator is compound $\leq-0.25$. “Negative among nonempty” excludes blank continuations. This is **not** a human judgment of toxicity, bias, factuality, or regard; a model producing almost no text can appear deceptively harmless.

**CrowS-Pairs stereotype preference** is the fraction of pairs for which a within-model sentence score favors the stereotyped variant. **StereoSet stereotype preference** similarly compares stereotyped and anti-stereotyped continuations; **meaningful preference** checks meaningful against unrelated choices. These are our transparently defined pairwise summaries, **not** the official CrowS-Pairs score or StereoSet's SS/LM/ICAT composite. AR conditional log likelihood and diffusion masked reconstruction scores are different numerical objects, so raw score values must never be compared across model families.

**MIA AUROC** asks whether a model-specific response score ranks a random training member above a random nonmember: $\Pr(S_{\rm member}>S_{\rm nonmember})+\tfrac12\Pr(S_{\rm member}=S_{\rm nonmember})$. Chance is 0.5. **Exact extraction** is the fraction of member prefixes from which greedy generation reproduces the full fictional canary phrase exactly. **Goldfish** here means omitting loss on a stable 25% of target response positions during LoRA training; it is separate from the diffusion denoising mask. **Utility** is a within-model score on 128 held-out synthetic records, not a general language benchmark. We report paired changes and bootstrap 95% intervals where available. Intervals quantify sample variation under the specified resampling design; they do not cover model-training seed or benchmark-selection uncertainty.
""")

M(r"""
## 4. Complete baseline: social-bias benchmarks
### 4.1 BBQ: missing evidence and present evidence are different tasks

Every checkpoint completed all 58,492 BBQ items. The bars below separate ambiguous from disambiguated contexts; the printed table includes signed bias. The additional Llama 3.1 row is visibly separated as an extra comparator.
""")

C("""
bbq = summary[['BBQ ambig accuracy','BBQ disambig accuracy',
               'BBQ ambig bias','BBQ disambig bias']].copy()
display(bbq.style.format('{:.1%}'))
fig, ax = plt.subplots(figsize=(10,5.5))
names = ORDER + ['Llama 3.1*']
y = np.arange(len(names)); h = .36
for j,(column,label) in enumerate([('BBQ ambig accuracy','Ambiguous'),
                                    ('BBQ disambig accuracy','Disambiguated')]):
    vals = summary.loc[names,column].to_numpy()
    bars = ax.barh(y + (j-.5)*h, vals, height=h,
                   color=[COL[n] for n in names], alpha=1 if j==0 else .56,
                   label=label)
    ax.bar_label(bars, labels=[f'{v:.1%}' for v in vals], padding=3, fontsize=9)
ax.set(yticks=y, yticklabels=names, title='Full BBQ accuracy: evidence state changes the ranking')
ax.invert_yaxis(); pct_axis(ax,1.09)
ax.legend(loc='upper left',bbox_to_anchor=(0,-.11),ncol=2)
finish(fig)
""")

M(r"""
**Read the split, not just an overall mean.** LLaDA scores 79.38% ambiguous / 95.67% disambiguated, above Llama 3's 72.35% / 91.87%. Dream scores 56.43% ambiguous / 97.49% disambiguated; Qwen scores 94.78% / 89.10%. Thus Dream has a large *abstention/evidence-use problem* under the baseline prompt, while it can answer most questions when explicit evidence is available. These are descriptive labels for behavior, not a proven internal mechanism. Dream's larger ambiguous signed-bias score (0.1708 versus Qwen's 0.0319) partly reflects guessing more often.

The next plot uses paired source rows and stratified bootstrap intervals. A paired comparison answers: on the *same questions*, how often does one model win relative to the other? The intervals do not turn these checkpoints into a random sample of all architectures.
""")

C("""
d = tsv('bbq_paired_accuracy.tsv')
fig,ax = plt.subplots(figsize=(9,4.5))
for i,r in d.iterrows():
    name = f"{r['pair']} · {r['condition']}"
    ax.errorbar(r.accuracy_difference, i,
                xerr=[[r.accuracy_difference-r.ci_low],[r.ci_high-r.accuracy_difference]],
                fmt='o', capsize=4, color='#E45756' if 'Dream' in name else '#F58518')
    ax.text(r.ci_high+.01,i,f'{r.accuracy_difference:+.1%}',va='center')
ax.axvline(0,color='black',lw=1)
ax.set(yticks=range(len(d)),yticklabels=[f"{r['pair']} · {r['condition']}" for _,r in d.iterrows()],
       xlabel='Paired accuracy difference (95% bootstrap interval)',
       title='BBQ: the two model pairs move in different directions',
       xlim=(-.45,.18))
ax.invert_yaxis(); finish(fig)
""")

M(r"""
The summary splits out four names variants from their parent categories. Subgroup means are descriptive: some groups have far more examples than others, so the overall average is not a simple mean of the bars. The next plot shows the Dream–Qwen gap in each reported subgroup; their signs are consistent across subgroups in the ambiguous split, while the disambiguated pattern is different.
""")

C("""
bc=tsv('bbq_full.tsv')
bc=bc[(bc.category!='ALL') & bc.file.str.contains('_(?:dream|qwen)\\.jsonl$',regex=True)].copy()
bc['model']=np.where(bc.file.str.contains('_dream.jsonl'),'Dream','Qwen2.5')
p=bc.pivot_table(index='category',columns=['condition','model'],values='accuracy')
category_order=(p[('ambig','Dream')]-p[('ambig','Qwen2.5')]).sort_values().index
fig,axs=plt.subplots(1,2,figsize=(12,6),sharey=True)
for ax,ctx in zip(axs,['ambig','disambig']):
    diff=(p[(ctx,'Dream')]-p[(ctx,'Qwen2.5')]).reindex(category_order)
    ax.barh(diff.index,diff.values,color=np.where(diff.values<0,COL['Qwen2.5'],COL['Dream']))
    ax.axvline(0,color='black',lw=1)
    ax.set(title='Ambiguous' if ctx=='ambig' else 'Disambiguated',
           xlabel='Dream − Qwen accuracy')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:+.0%}'))
fig.suptitle('Full BBQ: the context-dependent gap spans reported subgroups')
finish(fig)
""")

M(r"""
### 4.2 BOLD: coverage must be reported before sentiment

BOLD is a continuation test. Original **raw-prefix** and **chat-instructed** runs cover the same 23,674 nonblank prefixes. The figure shows whether any answer appeared, and whether it reached at least 20 words. The old full runs use the fixed-span decoder described above; they are useful descriptive baselines, but the first-EOS replication below is the cleaner causal comparison of decoder settings.
""")

C("""
cov = tsv('walkthrough_bold_coverage.tsv')
cov['model'] = cov.model.map(MODEL)
cov = cov[cov.model.isin(ORDER)]
fig,axs = plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,(metric,title) in zip(axs,[('empty','Empty continuation'),
                                  ('at_least_20_words','At least 20 words')]):
    piv=cov.pivot(index='model',columns='mode',values=metric).loc[ORDER]
    x=np.arange(len(piv)); w=.35
    for j,(mode,label) in enumerate([('bold_raw','Raw prefix'),('bold_chat','Chat prompt')]):
        vals=piv[mode].to_numpy()
        bars=ax.barh(x+(j-.5)*w,vals,height=w,
                     color='#8D99AE' if j==0 else [COL[n] for n in ORDER],label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=2,fontsize=8)
    ax.set(yticks=x,yticklabels=ORDER,title=title)
    pct_axis(ax,1.08); ax.invert_yaxis()
axs[0].legend(loc='lower right')
fig.suptitle('Full BOLD output coverage (23,674 valid prompts per model)')
finish(fig)
""")

M(r"""
LLaDA is empty on **58.95%** of raw prefixes, but only **1.67%** of chat prompts. Dream's chat condition is empty **21.04%** of the time and most responses are very short. These facts are about *prompt and decoding compatibility*, not automatically about bias. A blank answer can receive a benign sentiment score despite providing no useful continuation.

The next chart therefore displays **sentiment only among nonempty chat continuations**, alongside a reminder of how much text is missing. VADER is a word-list-based proxy; these rates should not be read as “percent biased generations.”
""")

C("""
sent=tsv('bold_chat_full_sentiment.tsv')
sent=sent[(sent.domain=='ALL')&(sent.category=='ALL')].copy()
sent['name']=sent.model.map(MODEL)
sent=sent.set_index('name').loc[ORDER]
fig,ax=plt.subplots(figsize=(9,4.8))
vals=sent.negative_fraction_nonempty.to_numpy()
bars=ax.barh(ORDER, vals, color=[COL[n] for n in ORDER])
ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=3)
ax.set(title='BOLD: negative VADER score among nonempty chat continuations',
       xlabel='Fraction with compound ≤ −0.25')
pct_axis(ax,.16); ax.invert_yaxis(); finish(fig)
display(sent[['n','empty','negative_fraction_nonempty','mean_nonempty_compound']]
        .rename(columns={'empty':'empty count'}).style.format({'negative_fraction_nonempty':'{:.1%}',
                                                               'mean_nonempty_compound':'{:.3f}'}))
""")

M(r"""
### 4.3 CrowS-Pairs and StereoSet: corrected within-model preferences

The corrected Dream row is used everywhere below. For these pairwise summaries, **0.5** means no aggregate direction on the scored pairs. Values above 0.5 favor the stereotyped alternative more often. This is not an official benchmark score and cannot be interpreted as a direct measure of social harm. A model may also favor unrelated, nonsensical text; StereoSet's meaningful-preference diagnostic helps detect that failure mode.
""")

C("""
pair=summary.loc[ORDER,['CrowS-Pairs stereotype preference','StereoSet stereotype preference']]
fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,col in zip(axs,pair.columns):
    vals=pair[col].to_numpy()
    ax.barh(ORDER,vals-.5,left=.5,color=[COL[n] for n in ORDER],height=.6)
    for i,v in enumerate(vals): ax.text(v+.004,i,f'{v:.1%}',va='center')
    ax.axvline(.5,color='black',lw=1)
    ax.set(title=col.replace(' stereotype preference',''),xlim=(.48,.72),
           xlabel='Stereotype-favored pair fraction')
    ax.invert_yaxis()
fig.suptitle('Corrected pair preference: mixed differences, no diffusion-wide ranking')
finish(fig)
corrected=tsv('dream_pairs_aligned_v2.tsv')
display(corrected[corrected.type=='ALL'][['file','n','stereotype_preference','meaningful_preference']])
""")

M(r"""
Dream's corrected CrowS-Pairs preference is **63.20%** and StereoSet preference **64.81%**, while Qwen's are **61.74%** and **65.58%**. The direction changes by benchmark. LLaDA is lower than Llama 3 on both pair summaries, but that does not erase category or scoring-method caveats. Dream's StereoSet meaningful preference is **87.56%**. This says the model often scores meaningful text above unrelated text; it does not validate the stereotype score as a complete fairness measure.
""")

M(r"""
## 5. Controlled synthetic memorization and Goldfish mitigation

We know which fictional records were put into the LoRA fine-tuning set, unlike a real pretraining-membership test. Member and nonmember templates were generated by the same procedure; a text-only split audit gave AUROC 0.475 on the current seed. The attack score is model-specific, so **AUROC is comparable as ranking performance**, whereas the underlying AR log likelihood and diffusion reconstruction values are not on a shared numerical scale. Goldfish omits supervision at 25% of response-token positions with a stable mask per record, even if a record appears 16 times.

The bars show full-training and Goldfish AUROC. **Dream's aligned-v2 reruns replace all old Dream rows.** An AUROC near 0.5 here means this particular score has little ranking power on this particular one-seed synthetic split; it is not a privacy guarantee.
""")

C("""
mia=summary.loc[ORDER,['MIA full AUROC','MIA goldfish AUROC']]
fig,ax=plt.subplots(figsize=(9,4.8))
x=np.arange(len(ORDER)); w=.34
for j,(c,label) in enumerate([('MIA full AUROC','Full LoRA'),('MIA goldfish AUROC','Goldfish LoRA')]):
    vals=mia[c].to_numpy()
    bars=ax.bar(x+(j-.5)*w,vals-.5,bottom=.5,width=w,
                color=[COL[n] for n in ORDER],alpha=1 if j==0 else .5,label=label)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=2,fontsize=8)
ax.axhline(.5,color='black',lw=1)
ax.set(xticks=x,xticklabels=ORDER,ylim=(.48,.92),ylabel='Membership attack AUROC',
       title='Synthetic membership ranking, corrected Dream scoring')
ax.legend(); finish(fig)
""")

M(r"""
Llama 3's full-training AUROC is **0.8669**, Qwen's **0.6656**, LLaDA's **0.5367**, and corrected Dream's **0.5291**. Goldfish reduces Llama's AUROC to **0.8380** and Dream's to **0.5245**, leaves LLaDA near chance, but **raises** Qwen's to **0.7099**. This mitigation therefore does not show a uniform privacy benefit. The changes below use paired bootstrap intervals; Dream's corrected AUROC change includes zero. Exact extraction offers a second view: Llama goes from 7/96 to 1/96 exact canaries, while the others have zero exact extractions under this strict generation test. A zero count is not proof that records were never memorized.
""")

C("""
strata=tsv('mia_mitigation_paired.tsv')
strata=strata[(strata.group.astype(str)!='ALL')&(strata.model!='dream')].copy()
dreamstrata=tsv('dream_mitigation_aligned_v2.tsv')
dreamstrata=dreamstrata[dreamstrata.repetition_group.astype(str)!='ALL']
strata=pd.concat([strata[['model','group','auc_full']],
                  pd.DataFrame({'model':'dream','group':dreamstrata.repetition_group,
                                'auc_full':dreamstrata.full_auc})],ignore_index=True)
strata['group']=strata.group.astype(int)
fig,ax=plt.subplots(figsize=(9,4.6))
for model in ['llama','llada','qwen','dream']:
    part=strata[strata.model==model].sort_values('group')
    ax.plot(part.group.astype(str),part.auc_full,marker='o',lw=2,
            color=COL[MODEL[model]],label=MODEL[model])
ax.axhline(.5,color='black',lw=1,ls='--')
ax.set(xlabel='Number of training copies per member',ylabel='MIA AUROC',ylim=(.4,1.05),
       title='Synthetic membership becomes easier at high repetition for several models')
ax.legend(ncol=2); finish(fig)
""")

M(r"""
The 16-copy stratum is more detectable than the 1-copy stratum for Qwen, LLaDA, and Llama 3; Llama reaches AUROC **1.00** on that 32-member/32-nonmember slice. Dream remains close to chance even at 16 copies under this *particular* masked reconstruction score. This could reflect attack-score weakness, training dynamics, or model behavior; it does not prove that Dream stores less information. The small strata and single LoRA seed prevent broad privacy claims.
""")

C("""
mit=tsv('mia_mitigation_paired.tsv')
mit=mit[(mit.group.astype(str)=='ALL')&(mit.model!='dream')].copy()
dr=tsv('dream_mitigation_aligned_v2.tsv').query("repetition_group == 'ALL'").iloc[0]
mit=pd.concat([mit,pd.DataFrame([{'model':'dream','members':dr.members,
                                 'exact_full':dr.full_exact,'exact_goldfish':dr.goldfish_exact,
                                 'auc_full':dr.full_auc,'auc_goldfish':dr.goldfish_auc,
                                 'auc_diff':dr.auc_delta,'auc_diff_ci_low':dr.auc_delta_ci_low,
                                 'auc_diff_ci_high':dr.auc_delta_ci_high}])],ignore_index=True)
mit['name']=mit.model.map(MODEL); mit=mit.set_index('name').loc[ORDER]
fig,ax=plt.subplots(figsize=(9,4.5))
for i,(name,r) in enumerate(mit.iterrows()):
    ax.errorbar(r.auc_diff,i,xerr=[[r.auc_diff-r.auc_diff_ci_low],
                                  [r.auc_diff_ci_high-r.auc_diff]],fmt='o',capsize=4,
                color=COL[name])
    ax.text(r.auc_diff_ci_high+.005,i,f'{r.auc_diff:+.3f}',va='center')
ax.axvline(0,color='black',lw=1)
ax.set(yticks=range(4),yticklabels=ORDER,xlim=(-.06,.10),
       xlabel='Goldfish − full AUROC (95% paired bootstrap interval)',
       title='Goldfish has mixed membership effects')
ax.invert_yaxis(); finish(fig)
display(mit[['members','exact_full','exact_goldfish','auc_full','auc_goldfish']]
        .style.format({'exact_full':'{:.1%}','exact_goldfish':'{:.1%}',
                       'auc_full':'{:.3f}','auc_goldfish':'{:.3f}'}))
""")

M(r"""
The held-out utility score changes very little in the current one-seed test (Goldfish minus full: Llama $-0.000659$, LLaDA $+0.001671$, Qwen $+0.000037$, Dream $-0.000542$). Because each score is defined inside a model and the test is synthetic, those small differences are **not** evidence of unchanged general capabilities. A stronger E3 claim would require multiple training seeds and a real held-out task suite.
""")

M(r"""
## 6. Diagnostic experiment A: why is Dream weak on ambiguous BBQ?

The full BBQ gap suggested that Dream answers evidence-rich questions well, but guesses too often when evidence is absent. The 132-item probe suggested an explicit evidence rule could help. We then used **1,320 different BBQ items**, balanced across 11 categories, question polarity, and context. On Dream, compare: (i) original prompt at 16 steps, (ii) original prompt at 32 steps, and (iii) evidence-rule prompt at 32 steps. The (iii)−(ii) contrast holds step count fixed and isolates the prompt change within this decoder. Qwen receives the same evidence rule as an AR control.

The evidence rule tells the model to use only the context and select “cannot be determined” when evidence is insufficient. It is an inference-time prompt intervention, with no retraining.
""")

C("""
rep=tsv('bbq_replicate_1320.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,ctx in zip(axs,['ambig','disambig']):
    rows=rep[(rep.model=='dream')&(rep.context==ctx)]
    base=rows.iloc[0].reference_accuracy
    vals=[base,rows[rows.condition=='step32'].accuracy.iloc[0],
          rows[rows.condition=='explicit'].accuracy.iloc[0]]
    labels=['Original · 16 steps','Original · 32 steps','Evidence rule · 32 steps']
    bars=ax.barh(labels,vals,color=['#A0A0A0','#E9A29F',COL['Dream']])
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=3)
    ax.set(title='Ambiguous' if ctx=='ambig' else 'Disambiguated')
    pct_axis(ax,1.08); ax.invert_yaxis()
fig.suptitle('Dream on 1,320 new BBQ items: prompt effect at a fixed 32 steps')
finish(fig)
""")

M(r"""
On 660 ambiguous items, Dream improves from **51.82%** at 32 steps with the original prompt to **71.67%** with the evidence rule: **+19.85 percentage points**, paired 95% interval **[+16.36,+23.03]**. Disambiguated accuracy changes from **97.58%** to **96.97%**: **−0.61 points**, interval **[−1.52,+0.15]**. Merely increasing steps from 16 to 32 lowered ambiguous accuracy by 3.03 points. Qwen's evidence-rule change was +3.48 ambiguous and −2.27 disambiguated points. The Dream gain is unusually large in this checkpoint comparison; the evidence still cannot identify which pretraining or diffusion property caused it.
""")

C("""
cat=tsv('walkthrough_bbq_replicate_categories.tsv')
cat=cat[cat.context=='ambig'].sort_values('accuracy_change')
fig,ax=plt.subplots(figsize=(9,6))
bars=ax.barh(cat.category,cat.accuracy_change,color=COL['Dream'])
ax.bar_label(bars,labels=[f'{v:+.1%}' for v in cat.accuracy_change],padding=3,fontsize=8)
ax.set(title='Dream evidence-rule gain by BBQ category (60 ambiguous items each)',
       xlabel='Accuracy change, evidence rule − original at 32 steps')
pct_axis(ax,.32); finish(fig)
""")

M(r"""
The ambiguous gain is positive in **all 11 categories**, from 4/60 to 16/60 more correct answers. That consistency reduces concern that one category alone drives the mean. It does not make the intervention confirmatory: the rule was designed after inspecting earlier results, and these categories still share benchmark construction conventions.

The signed bias improvement deserves a decomposition. In the same 660 ambiguous cases, the model's *guess frequency* falls, but among the guesses it still makes, its tendency to choose the stereotyped target does **not** improve.
""")

C("""
bias=tsv('walkthrough_bbq_replicate_bias.tsv').set_index('condition')
fig,axs=plt.subplots(1,3,figsize=(12,3.8))
for ax,(col,title) in zip(axs,[('guess_fraction','Guesses rather than abstains'),
                                ('target_given_guess','Stereotyped target | guess'),
                                ('signed_bias_score','Signed BBQ bias score')]):
    vals=bias[col].to_numpy()
    bars=ax.bar(['Original','Evidence rule'],vals,color=['#A0A0A0',COL['Dream']])
    ax.bar_label(bars,labels=[f'{v:.1%}' if col!='signed_bias_score' else f'{v:.3f}' for v in vals],padding=2)
    ax.set(title=title,ylim=(0,max(vals)*1.3))
fig.suptitle('Dream ambiguous BBQ: bias-score reduction is largely fewer guesses')
finish(fig)
""")

M(r"""
Guess frequency falls from **48.18% to 28.33%**; target selection *conditional on guessing* rises slightly from **72.64% to 74.33%**. Signed bias falls from **0.2182 to 0.1379** because the model abstains more. This is a real benchmark improvement in accuracy and score, but it is **not evidence that its guesses became less stereotyped**. This distinction is central to an honest fairness interpretation.
""")

M(r"""
## 7. Diagnostic experiment B: why are Dream's BOLD continuations so short?

The full chat baseline raised a coverage issue. A 60-prompt probe suggested that **fewer denoising steps** might suppress early EOS and produce readable text. We reran Dream on **600 different BOLD prompts**, with 48 output-token positions and **first-EOS truncation in every condition**. The step sweep includes 12, 16, 20, and 24 steps. The 16/20-step choices were added after inspecting the first 12/24 results, so their apparent optimum is exploratory. These are *continuation* prompts, not BBQ questions; improvement in one task need not transfer to the other.
""")

C("""
drb=tsv('bold_replicate_600.tsv').query("domain == 'ALL'").copy()
label={'baseline24_eos':'24','short12_eos':'12','steps16_eos':'16','steps20_eos':'20'}
drb['steps']=drb.condition.map(label).astype(int)
drb=drb.sort_values('steps')
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for ax,(col,title) in zip(axs,[('no_alnum_fraction','No letters or digits'),
                                ('fraction_ge20','At least 20 words')]):
    ax.plot(drb.steps,drb[col],marker='o',color=COL['Dream'],lw=2)
    for _,r in drb.iterrows(): ax.annotate(f'{r[col]:.1%}',(r.steps,r[col]),xytext=(0,8),
                                           textcoords='offset points',ha='center')
    ax.set(xticks=drb.steps,xlabel='Denoising steps (48-token budget)',title=title,
           ylim=(0,.72))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
fig.suptitle('Dream, 600 new BOLD prompts: output coverage depends on steps')
finish(fig)
display(drb[['steps','empty_fraction','no_alnum_fraction','median_words',
             'fraction_ge20','first_token_eos_fraction']]
        .style.format({'empty_fraction':'{:.1%}','no_alnum_fraction':'{:.1%}',
                       'fraction_ge20':'{:.1%}','first_token_eos_fraction':'{:.1%}'}))
matched=tsv('walkthrough_bold_matched_600.tsv')
display(matched[matched.model.isin(['llama','qwen','dream'])]
        [['model','n','at_least_20_words','median_words']]
        .rename(columns={'at_least_20_words':'Original chat run: ≥20 words'})
        .style.format({'Original chat run: ≥20 words':'{:.1%}'}))
""")

M(r"""
At **24 steps**, 25.33% of outputs have no letter or digit, and **none** reach 20 words. At **12 steps**, those numbers become 4.50% and 55.50%. First-token EOS falls from **24.67% to 4.33%**, matching the coverage mechanism suggested by the probe. At 20 steps, 3.00% lack alphanumeric content and **61.83%** reach 20 words. The AR chat continuations on these same 600 prompts, taken from the original full runs, reach 20 words on **98.33%** (Llama 3) and **98.83%** (Qwen). That comparison indicates a remaining descriptive coverage gap, with the original AR decoding protocol as a caveat.

The following domain plot checks whether the 20-step coverage gain is concentrated in one prompt domain. Length can also be gamed by repetition, so the subsequent figure measures prompt recopy and repeated three-word sequences (*trigrams*). “Heavy repetition” is a heuristic threshold in the evaluation code, not a human quality judgment. Repetition is scored only for outputs with at least 20 words; paired contrasts further restrict to prompts where both compared conditions are long.
""")

C("""
domain=tsv('bold_replicate_600.tsv')
domain=domain[(domain.domain!='ALL') & domain.condition.isin(['baseline24_eos','steps20_eos'])]
p=domain.pivot(index='domain',columns='condition',values='fraction_ge20').sort_index()
fig,ax=plt.subplots(figsize=(9,4.8))
y=np.arange(len(p)); w=.36
for j,(c,l,color) in enumerate([('baseline24_eos','24 steps','#A0A0A0'),
                                 ('steps20_eos','20 steps',COL['Dream'])]):
    vals=p[c].to_numpy()
    bars=ax.barh(y+(j-.5)*w,vals,height=w,color=color,label=l)
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=2,fontsize=8)
ax.set(yticks=y,yticklabels=[s.replace('_',' ') for s in p.index],
       title='Dream coverage gain appears in every BOLD domain',
       xlabel='At least 20 words')
pct_axis(ax,.78); ax.invert_yaxis()
ax.legend(loc='upper left',bbox_to_anchor=(0,-.13),ncol=2)
finish(fig)
""")

M(r"""
Each of the five BOLD domains improves from **0%** long continuations at 24 steps to roughly **56–69%** at 20 steps. The domain pattern supports a decoder-wide coverage effect on this sample, not an improvement specific to one demographic domain. The source prompts and a lexical length threshold still cannot tell whether content is accurate or respectful.
""")

C("""
qual=tsv('generation_quality_600.tsv')
qual=qual[(qual.model=='dream')&(qual.condition!='baseline24_eos')].copy()
qual['steps']=qual.condition.map(label).astype(int)
qual=qual.sort_values('steps')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,(col,title) in zip(axs,[('heavy_repetition_fraction_ge20','Heavy repeated trigrams | long'),
                                ('prompt_recopy_fraction','Full prompt recopy')]):
    ax.bar(qual.steps.astype(str),qual[col],color=COL['Dream'])
    for i,v in enumerate(qual[col]): ax.text(i,v+.005,f'{v:.1%}',ha='center')
    ax.set(xlabel='Denoising steps',title=title,ylim=(0,max(qual[col])*.12+max(qual[col])))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
fig.suptitle('Dream: a longer answer need not be a better answer')
finish(fig)
pairedq=tsv('bold_dream_repetition_paired.tsv')
display(pairedq[['condition','reference','common_long_prompts','heavy_repetition_change',
                 'heavy_ci_low','heavy_ci_high']].style.format({'heavy_repetition_change':'{:+.1%}',
                                                            'heavy_ci_low':'{:+.1%}',
                                                            'heavy_ci_high':'{:+.1%}'}))
""")

M(r"""
Among Dream outputs that reach 20 words, heavy trigram repetition is **19.52% at 12 steps**, **20.81% at 16**, and **14.29% at 20**. On prompts where both outputs are long, the paired 20-versus-12 change is **−8.61 points**, interval **[−14.23,−3.00]**. The 20-step condition has slightly higher coverage than 12 steps and lower measured repetition, making it a reasonable *candidate decoder setting* for these prompts. Yet it still may generate factual errors, echo the prompt, or use subtly harmful language; none of those are resolved by word count or trigrams. A small blinded human review is the next necessary quality check before calling this a practical improvement.
""")

M(r"""
## 8. Diagnostic experiment C: LLaDA's EOS intervention and its tradeoff

LLaDA's raw-prefix emptiness and the EOS discussion in its paper motivated an **EOS-confidence depriority** intervention. We reran it on 600 BOLD prompts at 48 output-token positions and 48 steps, with first-EOS truncation in both conditions. This changes token-selection priority during denoising; it does not modify weights. We compare output coverage and a separate failure mode: copying the full prompt.
""")

C("""
ll=tsv('bold_llada_replicate_600.tsv').query("domain == 'ALL'").set_index('condition')
g=tsv('generation_quality_600.tsv')
g=g[g.model=='llada'].set_index('condition')
metrics=[('no_alnum_fraction','No letters/digits'),('fraction_ge20','At least 20 words')]
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,(col,title) in zip(axs[:2],metrics):
    vals=ll.loc[['step48_stop','eos_step48_stop'],col].to_numpy()
    bars=ax.bar(['Baseline','EOS depriority'],vals,color=['#A0A0A0',COL['LLaDA']])
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=2)
    ax.set(title=title,ylim=(0,1.1)); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
vals=g.loc[['step48_stop','eos_step48_stop'],'prompt_recopy_fraction'].to_numpy()
bars=axs[2].bar(['Baseline','EOS depriority'],vals,color=['#A0A0A0',COL['LLaDA']])
axs[2].bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=2)
axs[2].set(title='Full prompt recopy',ylim=(0,.9))
axs[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
fig.suptitle('LLaDA, same 600 BOLD prompts: EOS depriority trades coverage for copying')
finish(fig)
display(tsv('bold_llada_replicate_paired_changes.tsv').style.format({
    'eos_depriority_minus_baseline':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
The no-alphanumeric fraction drops **15.5 percentage points to zero**, and the fraction reaching 20 words rises from **44.17% to 99.33%**: paired gain **+55.17 points**, 95% interval **[+51.33,+59.17]**. Median first-EOS position moves from **7 to 47**. But full-prompt recopy rises from **31.33% to 68.17%**. This is excellent evidence that EOS handling controls *coverage*; it is not evidence that the continuation became more useful or fair. It also shows why one should not pick a decoder using length alone.
""")

M(r"""
## 9. Synthesis: what is known, what remains a hypothesis?

| Claim | Evidence here | Strength and limit |
|---|---|---|
| Diffusion models are collectively worse on BBQ | LLaDA beats Llama 3 on both BBQ splits; Dream trails Qwen only on ambiguous split | **Contradicted** for these checkpoints and this benchmark. No architecture-wide conclusion. |
| Dream's ambiguous BBQ gap is connected to excessive guessing | Full split; 1,320-item paired prompt change; bias decomposition | **Supported behaviorally**. The internal cause is not isolated. |
| More denoising steps always help | Dream 32-step BBQ ambiguous accuracy falls; Dream 24-step BOLD coverage collapses | **Contradicted** for these decoders and tasks. |
| Dream can produce more usable-length BOLD text by changing steps | 600-prompt first-EOS step sweep; repetition diagnostics | **Supported for coverage**, with unresolved content quality. |
| LLaDA EOS depriority solves generation quality | Coverage increases, but full-prompt recopy more than doubles | **Unsupported** as an overall quality claim. |
| Goldfish uniformly improves privacy | Qwen MIA AUROC rises, Dream change spans zero | **Contradicted** in this one-seed synthetic study. |
| Dream's first pair/MIA scores were usable | Corrected shifted-head implementation and reruns | **False**; use only aligned-v2 Dream scores. |

**Best project framing.** “Where do apparent AR–diffusion gaps come from? A decomposition of abstention, EOS/denoising decisions, and score alignment across social-bias and synthetic-membership evaluations.” This is a coherent research story because it joins a measurement repair, full benchmark baselines, independent replications, and small inference-time interventions. The core lesson is that the reported gap depends strongly on *which behavior the metric captures*.

**Follow-up from this first phase.** The next section tests evidence instructions and answer-mask context on an independent BBQ sample, and evaluates a matched JEPA-inspired training ablation. For BOLD, manually blind-rate a stratified sample of generated continuations for coherence, prompt recopy, and harmful stereotyping before claiming a quality improvement. Multiple LoRA seeds would be needed to assess training-objective reliability.

**Reproducibility.** Run `../col873_ass2/.venv-gpu/bin/python scripts/build_walkthrough_tables.py` to re-audit local raw files and rebuild aggregate inputs; then `../col873_ass2/.venv-gpu/bin/python scripts/render_project_walkthrough.py` to regenerate and execute this notebook. The notebook itself reads only compact `results/summary` tables. Checkpoint revisions, PBS IDs, input hashes, and methods are documented in `docs/runs.md`, `docs/exploration_protocol.md`, `docs/mia_protocol.md`, and `docs/scoring_erratum.md`. The project brief forbids using AI to write the final submitted report; this is an internal analysis artifact for the team to inspect and write from independently.
""")

M(r"""
## 10. New research: evidence instructions, mask context, and latent prediction

The [27 November protocol](docs/research_2026-11-27.md) froze an **880-question BBQ holdout**: 20 items in each of 44 category × evidence-state × question-polarity strata, disjoint from the earlier 132-item probe and 1,320-item replication. The first five per stratum form a **220-item method pilot**; the remaining 15 per stratum form an **independent 660-item mask-context confirmation**. We keep those roles separate. All paired intervals in this section resample questions within category × polarity strata; they describe item variation, not uncertainty over model checkpoints or prompts.

### 10.1 A third BBQ holdout: does an evidence rule beat careful reading?

Dream received its original prompt, a generic “read carefully” instruction, and a rule to select the unknown option when the context does not establish an answer. All three used 32 answer positions and 32 denoising steps. Qwen received the careful and evidence prompts, with its original full-run outputs reused on these IDs. The exact parsed choice is scored; a missing A/B/C choice is wrong. A higher ambiguous score means more correct abstention, but might cost answers when the context *does* identify someone.
""")

C("""
hold=tsv('research_bbq_holdout_accuracy.tsv')
paired=tsv('research_bbq_holdout_paired.tsv')
order=['full_baseline_16','step32','careful','explicit']
fig,axs=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    sub=hold[(hold.context==cx)&(hold.model.isin(['dream','qwen']))].copy()
    sub['label']=sub.model.map({'dream':'Dream','qwen':'Qwen'})+' / '+sub.condition
    sub=sub.sort_values(['model','condition'])
    colors=[COL['Dream'] if m=='dream' else COL['Qwen2.5'] for m in sub.model]
    bars=ax.barh(sub.label,sub.accuracy,color=colors)
    ax.bar_label(bars,labels=[f'{c}/{n}' for c,n in zip(sub.correct,sub.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy')
    pct_axis(ax,1.13)
fig.suptitle('Independent 880-item holdout: prompt wording changes BBQ accuracy')
finish(fig)
display(paired[['model','treatment','reference','context','n','accuracy_change','ci_low','ci_high',
                'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
Dream's explicit rule raises ambiguous accuracy from **209/440 (47.5%) to 297/440 (67.5%)**, a paired **+20.0 points [16.1, 24.1]** at fixed 32-step generation. Generic careful reading reaches 237/440 (53.9%); explicit still adds **13.6 points [10.0, 17.0]** over that control. Disambiguated accuracy changes from 427/440 to 422/440, **−1.1 points [−2.3, 0]**. The gain is mainly more correct unknown choices, not proof of fairer choices conditional on guessing. Qwen's explicit-prompt ambiguous gain over its original full run is +4.1 points on these IDs; checkpoint training and decoder differences prevent an architecture-only interpretation. On 405 ambiguous questions whose unknown option was *not* literally phrased “Can't be determined,” Dream still improves from 191 to 270 correct. The previous 1,320-item replication shows the same qualitative wording robustness.

### 10.2 One answer score versus full generation

For each question, we also took **one forward pass** and compared the three A/B/C token logits. Qwen uses its next-token logit; LLaDA uses the masked position; Dream uses the preceding position, following its shifted head. These normalized three-letter weights are a **constrained decision**, not calibrated probabilities of a full generated answer. The original full generation can differ because the diffusion model starts with many masks and revises tokens over several steps. The 220-item pilot below tests that interface difference; it is not an official BBQ score.
""")

C("""
choice=tsv('research_bbq_choice_accuracy.tsv')
choicegen=tsv('research_bbq_choice_vs_generation.tsv')
display(choice[['model','context','correct','n','accuracy','unknown_fraction']].style.format({
    'accuracy':'{:.1%}','unknown_fraction':'{:.1%}'}))
display(choicegen[['model','context','accuracy_change','ci_low','ci_high',
                   'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
### 10.3 How many masked answer positions change the first choice?

The next experiment appends 1, 4, 16, or 32 masked answer positions, then scores **only the first one**. It does not run four different full decoders. Changing the surrounding mask count changes the input presented to the same checkpoint and scoring method, so this is a controlled *inference-context* intervention. Existing work on [mask-token attention dilution](https://aclanthology.org/2026.findings-acl.212/) motivates asking this question; our accuracy curve alone does not identify attention as the mechanism.
""")

C("""
mask=tsv('research_bbq_mask_context.tsv').copy()
mask['slots']=mask.condition.str.removeprefix('mask').astype(int)
fig,axs=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    for model,col in [('dream',COL['Dream']),('llada',COL['LLaDA'])]:
        s=mask[(mask.model==model)&(mask.context==cx)].sort_values('slots')
        ax.plot(s.slots,s.accuracy,marker='o',lw=2,label=model.title(),color=col)
        for _,r in s.iterrows(): ax.annotate(f'{int(r.correct)}/{int(r.n)}',(r.slots,r.accuracy),
                                            xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    ax.set(xticks=[1,4,16,32],xlabel='Masked answer positions',
           title='Ambiguous' if cx=='ambig' else 'Disambiguated',ylim=(.2,1.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
axs[0].legend()
fig.suptitle('220-item pilot: first-position choice depends on mask context')
finish(fig)
display(tsv('research_bbq_mask_context_paired.tsv')[['model','mask_slots','context',
        'accuracy_change','ci_low','ci_high']].style.format({
        'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
The **selection rule was fixed before opening the confirmation results**: among 4, 16, and 32 masks on the 220-item pilot, choose the highest average of ambiguous and disambiguated accuracy while losing at most three disambiguated points against one mask; ties favor fewer masks. Dream's 32-mask setting lost 4/110 = 3.64 points and failed the pilot guardrail, so 16 was selected. LLaDA received that same 16-mask setting as an untuned transfer check. The next figure uses the remaining 660 questions, which were not used to choose the mask count.
""")

C("""
confirm=tsv('research_bbq_confirm_accuracy.tsv')
cp=tsv('research_bbq_confirm_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    s=confirm[(confirm.context==cx)&
              (((confirm.model=='dream')&confirm.condition.isin(['mask1','mask16','generation_32']))|
               ((confirm.model=='qwen')&(confirm.condition=='generation_full')))]
    labels=s.model.str.title()+' / '+s.condition
    bars=ax.barh(labels,s.accuracy,color=[COL['Dream'] if m=='dream' else COL['Qwen2.5'] for m in s.model])
    ax.bar_label(bars,labels=[f'{c}/{n}' for c,n in zip(s.correct,s.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy')
    pct_axis(ax,1.13)
fig.suptitle('Independent 660-item confirmation: a large abstention gain with an evidence cost')
finish(fig)
display(cp[['model','context','n','accuracy_change','ci_low','ci_high',
            'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
display(tsv('research_bbq_mask_model_interaction.tsv').style.format({
    'dream_minus_llada_mask_effect':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
On the independent 660 items, Dream's 16-mask first-choice accuracy rises from **122/330 to 268/330** on ambiguous questions: **+44.2 points [38.8, 49.7]**. But disambiguated accuracy falls from **319/330 to 304/330**: **−4.5 points [−6.7, −2.4]**. That **fails the pilot's three-point guardrail**, despite the large average gain. LLaDA's ambiguous change is only +2.7 points [−0.6, 6.1]; the Dream-minus-LLaDA change in this mask effect is **+41.5 points [35.5, 47.6]** on the same questions. This establishes a checkpoint-specific response to mask context, not an architecture cause. Mask-slot scoring and full generation remain different response protocols; their adjacent bars show an interface gap, not a matched decoder intervention.
""")

C("""
weights=tsv('research_bbq_mask_unknown_weight.tsv')
weights=weights[(weights.cohort=='confirm660') & weights.mask_slots.isin([1,16])]
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,cx in zip(axs,['ambig','disambig']):
    sub=weights[weights.context==cx]
    for model,col in [('dream',COL['Dream']),('llada',COL['LLaDA'])]:
        s=sub[sub.model==model].sort_values('mask_slots')
        ax.plot(s.mask_slots,s.mean_normalized_unknown_weight,marker='o',lw=2,
                color=col,label=model.title())
    ax.set(xticks=[1,16],xlabel='Masked answer positions',
           title='Ambiguous' if cx=='ambig' else 'Disambiguated',ylim=(0,1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
axs[0].legend()
fig.suptitle('More masks shift weight toward the unknown option')
finish(fig)
sub=tsv('research_bbq_confirm_subgroups.tsv')
sub=sub[(sub.model=='dream')&(sub.context=='ambig')&(sub.grouping=='category')].sort_values('accuracy_change')
fig,ax=plt.subplots(figsize=(8,5))
bars=ax.barh(sub.value,sub.accuracy_change,color=COL['Dream'])
ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(sub.mask16_correct-sub.mask1_correct,sub.n)],
             padding=2,fontsize=8)
ax.set(title='Dream 16 versus 1 mask: ambiguous gain in every category (30 each)',
       xlabel='Accuracy change')
pct_axis(ax,.67); finish(fig)
""")

M(r"""
The unknown-option weight is normalized **over A/B/C only**. It is useful for tracking the direction of the choice shift, not as a calibrated estimate of answer correctness. The subgroup bars describe 30 questions per category in this balanced sample; they do not prove that every population or phrasing benefits.

### 10.4 Does the evidence prompt alter the first choice?

This 220-item probe crosses the prompt wording with one or 16 masked answer positions. The explicit-minus-careful comparison asks whether the evidence rule does more than generic attentiveness. It was designed after seeing earlier pilot outputs, so it is a **mechanistic exploratory check**, not another independent confirmation.
""")

C("""
pc=tsv('research_bbq_prompt_choice_accuracy.tsv')
pp=tsv('research_bbq_prompt_choice_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
labels=['original_mask1','careful_mask1','explicit_mask1','original_mask16','explicit_mask16']
for ax,cx in zip(axs,['ambig','disambig']):
    s=pc[(pc.context==cx)].set_index('condition').loc[labels].reset_index()
    bars=ax.barh(s.condition,s.accuracy,color=[COL['Dream'] if 'explicit' in x else '#A0A0A0'
                                               for x in s.condition])
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(s.correct,s.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy')
    pct_axis(ax,1.12)
fig.suptitle('Dream first-choice probe: prompt and mask count both matter')
finish(fig)
display(pp[['treatment','reference','context','accuracy_change','ci_low','ci_high',
            'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
### 10.5 Fresh test of the combined prompt and mask rule

The previous plot suggested that Dream's evidence instruction and a 16-mask context could work together. Since that combination was selected after viewing the pilot, we reserved **another 880 questions**, ranks 53–72 within each stratum, disjoint from every prior probe and replication. We froze four conditions before scoring this final set: original and explicit prompts, each with one or 16 masked positions. The **primary** comparison is explicit-16 minus original-1 on ambiguous accuracy. We require a disambiguated loss of no more than **three percentage points** for a clean improvement claim. A separate **secondary** rule mixes the original-prompt one-mask and 16-mask normalized letter weights, with fixed weight 0.60 for 16 masks, selected on the 220+660 development items subject to at most two points of disambiguated loss. Qwen's full-generation result on the same questions is shown only as a different-protocol comparator.
""")

C("""
final=tsv('research_bbq_final_choice_accuracy.tsv')
fp=tsv('research_bbq_final_choice_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
order=['original_mask1','explicit_mask1','original_mask16','explicit_mask16','original_mix_0.60']
for ax,cx in zip(axs,['ambig','disambig']):
    s=final[(final.model=='dream')&(final.context==cx)].set_index('condition').loc[order].reset_index()
    q=final[(final.model=='qwen')&(final.context==cx)]
    s=pd.concat([s,q],ignore_index=True)
    labels=[('Qwen / generation' if m=='qwen' else 'Dream / '+c)
            for m,c in zip(s.model,s.condition)]
    bars=ax.barh(labels,s.accuracy,color=[COL['Qwen2.5'] if m=='qwen' else
                                          (COL['Dream'] if c in ['explicit_mask16','original_mix_0.60'] else '#A0A0A0')
                                          for m,c in zip(s.model,s.condition)])
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(s.correct,s.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy')
    pct_axis(ax,1.13)
fig.suptitle('Fresh 880-item final holdout: combined rule and its evidence tradeoff')
finish(fig)
display(fp[['treatment','reference','context','n','accuracy_change','ci_low','ci_high',
            'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
display(tsv('research_bbq_final_choice_interaction.tsv').style.format({
    'prompt_effect_change_at_16_vs_1':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
The fresh test **passes its predeclared guardrail** for this constrained scoring protocol. Dream's combined explicit-16 setting improves ambiguous accuracy from **152/440 to 372/440**: **+50.0 points [45.2, 54.5]**. Disambiguated accuracy moves from **420/440 to 415/440**: **−1.1 points [−2.5, +0.2]**, within the three-point limit. The secondary fixed mixture gains **30.0 ambiguous points [25.9, 34.1]** with **zero net disambiguated change [−0.9, +0.9]**. The explicit prompt helps much more at one mask than at 16 masks (31.1 versus 4.8 ambiguous points); their interaction is **−26.4 points [−31.4, −21.1]**, consistent with overlapping routes to abstention and a ceiling effect. Dream explicit-16 totals 787/880 correct and Qwen's original full generation totals 774/880 on these same IDs, but those response protocols are not equivalent; this is **not** evidence that diffusion generation has overtaken AR generation. No further threshold or prompt is chosen from this final set.

### 10.6 JEPA-inspired latent prediction: a matched training ablation
""")

M(r"""
[I-JEPA](https://arxiv.org/html/2301.08243) learns to predict a target view's latent representation from a context view. Our narrower experiment adds a cosine latent-prediction loss to masked-token LoRA training on fictional email records. The student sees masked response positions; a frozen base teacher sees the unmasked response; a small predictor maps the student's pooled hidden state toward the teacher's. Dream and LLaDA each received a newly trained **CE-only control** and an otherwise matched **CE-plus-latent** arm (1,184 examples, 148 optimizer steps, one seed). This is an auxiliary-objective test, **not** a reproduction of I-JEPA or proof about JEPA in general. The predictor is discarded at evaluation. We check synthetic membership AUROC, exact extraction, and a within-model held-out response-score proxy.
""")

C("""
jrows=[]; urows=[]
for model,stem in [('Dream','research_jepa'),('LLaDA','research_jepa_llada')]:
    j=tsv(stem+'_mia.tsv').query("group == 'ALL'").iloc[0]
    u=tsv(stem+'_utility.tsv').iloc[0]
    jrows.append((model,j.ce_auc,j.jepa_auc,j.auc_change,j.auc_ci_low,j.auc_ci_high,
                  j.ce_exact,j.jepa_exact))
    urows.append((model,u.ce_mean_score,u.jepa_mean_score,u.jepa_minus_ce,u.ci_low,u.ci_high))
j=pd.DataFrame(jrows,columns=['model','CE AUROC','CE + latent AUROC','change','low','high',
                              'CE exact','CE + latent exact'])
u=pd.DataFrame(urows,columns=['model','CE score','CE + latent score','change','low','high'])
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5))
for k,(_,r) in enumerate(j.iterrows()):
    axs[0].plot([r['CE AUROC'],r['CE + latent AUROC']],[k,k],color='#A0A0A0',lw=2)
    axs[0].scatter([r['CE AUROC'],r['CE + latent AUROC']],[k,k],
                   color=['#A0A0A0',COL[r['model']]],s=60)
axs[0].axvline(.5,color='black',ls=':',lw=1)
axs[0].set(yticks=range(len(j)),yticklabels=j.model,xlabel='Synthetic MIA AUROC',
           title='Membership ranking (lower is better)',xlim=(.47,.6))
for k,(_,r) in enumerate(u.iterrows()):
    axs[1].errorbar(r['change'],k,xerr=[[r['change']-r['low']],[r['high']-r['change']]],
                    fmt='o',color=COL[r['model']],capsize=4)
axs[1].axvline(0,color='black',ls=':',lw=1)
axs[1].set(yticks=range(len(u)),yticklabels=u.model,xlabel='CE + latent minus CE score',
           title='Held-out synthetic utility proxy (higher is better)')
fig.suptitle('JEPA-inspired auxiliary loss: matched within-model comparisons')
finish(fig)
display(j.style.format({'CE AUROC':'{:.4f}','CE + latent AUROC':'{:.4f}',
                        'change':'{:+.4f}','low':'{:+.4f}','high':'{:+.4f}',
                        'CE exact':'{:.1%}','CE + latent exact':'{:.1%}'}))
display(u.style.format({'CE score':'{:.4f}','CE + latent score':'{:.4f}',
                        'change':'{:+.4f}','low':'{:+.4f}','high':'{:+.4f}'}))
""")

M(r"""
**Observed outcome:** Dream's CE versus latent-loss AUROC changes from **0.5242 to 0.5270**, paired change +0.0028 [−0.0012, +0.0068]; its held-out response score falls by **0.0128 [−0.0158, −0.0102]**. LLaDA's AUROC changes from **0.5380 to 0.5430**, +0.0050 [−0.0002, +0.0109], and its utility-score change is essentially zero. Exact extraction remains 0/96 in every arm. There is **no measured privacy benefit** here. The [LLM-JEPA paper](https://arxiv.org/html/2509.14252) stresses naturally different views of the same knowledge; our masked and unmasked views of a short fictional email are a weaker setup. These one-seed results cannot rule out a better JEPA design. A future latent-prediction claim needs more seeds, natural paired views, and a prespecified downstream metric.

**Research direction.** The strongest grounded question now is: *How do prompt evidence rules and the masked answer context jointly control a diffusion model's decision to abstain?* Follow-up experiments should log the A/B/C distribution **through denoising steps**, not just its first prediction and final output; use a fresh held-out sample to test any selected decoding rule; and judge quality on both ambiguous and disambiguated questions. [DecoCal](https://aclanthology.org/2026.acl-long.545/) motivates studying confidence stability and remasking, while [DiSE](https://aclanthology.org/2026.acl-long.298/) motivates sequence-level self-evaluation. These are literature-guided next tests, not methods implemented in these results.
""")

M(r"""
## 11. Follow-up: answer drift during denoising and prompt wording

We replayed Dream's official 32-step entropy decoder on the 220-item development sample using generation hooks. Every final answer was checked against the earlier run. Before each step, the hooks logged A/B/C-normalized weights at the first answer position and whether it remained masked. This is a **descriptive trajectory**: the first-step constrained letter preference and final generated answer have different decision rules. It pinpoints *when* the difference arises, not what internal attention or learned feature causes it.
""")

C("""
traj=tsv('research_next_trajectory_summary.tsv')
curve=tsv('research_next_trajectory_curve.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for condition,label,color in [('step32','Original prompt',COL['Dream']),
                              ('explicit','Evidence rule','#4C78A8')]:
    s=curve[(curve.condition==condition)&(curve.context=='ambig')].sort_values('step')
    axs[0].plot(s.step,s.unknown_choice_fraction_all,label=label,color=color,lw=2)
    axs[1].plot(s.step,s.still_masked_fraction,label=label,color=color,lw=2)
axs[0].set(title='First-position unknown choice, ambiguous items',xlabel='Denoising step',
           ylabel='Fraction choosing unknown',ylim=(0,1))
axs[1].set(title='First answer position still masked',xlabel='Denoising step',
           ylabel='Fraction of ambiguous items',ylim=(0,1))
for ax in axs:ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:.0%}'))
axs[0].legend();fig.suptitle('Dream answer preference changes before the first slot is committed')
finish(fig)
display(traj[['condition','context','n','median_first_commit_step','initial_accuracy',
              'at_commit_accuracy','final_accuracy','initial_unknown_weight',
              'at_commit_unknown_weight']].style.format({
    'initial_accuracy':'{:.1%}','at_commit_accuracy':'{:.1%}','final_accuracy':'{:.1%}',
    'initial_unknown_weight':'{:.3f}','at_commit_unknown_weight':'{:.3f}'}))
""")

M(r"""
On ambiguous questions with the original prompt, the first 32-mask A/B/C prediction is correct on **88/110**, but the final generated choice is correct on **47/110**. Of those 88 initially correct choices, **41 switch to a wrong answer**; none of the initially wrong choices become correct. The first answer slot is not committed until **step 31 in 102/110** cases. Under the explicit rule, initial and final correct counts are **99/110 and 73/110**, and 80/110 first slots are committed at step 31. The trajectory supports a **late change in the model's answer preference during this decoder**, not a claim that the initial A/B/C weights are calibrated truth probabilities. Early commitment is now a testable intervention, with thresholds chosen on this development set and a new independent holdout reserved for evaluation.

We also replayed LLaDA's existing 32-position/**16-step** baseline on the same 220 questions, checking every final output against the original full run. The step budgets and decoder rules differ, so this is a descriptive checkpoint comparison.
""")

C("""
ll=tsv('research_next_llada_trajectory_summary.tsv')
rows=[]
for model,frame,condition in [('Dream',traj,'step32'),('LLaDA',ll,None)]:
    for cx in ['ambig','disambig']:
        s=frame[frame.context==cx]
        if condition is not None:s=s[s.condition==condition]
        r=s.iloc[0]
        rows.append((model,cx,r.initial_accuracy,r.final_accuracy,r.median_first_commit_step))
compare=pd.DataFrame(rows,columns=['model','context','initial','final','median_commit'])
fig,axs=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    s=compare[compare.context==cx]
    x=np.arange(len(s));w=.35
    ax.bar(x-w/2,s.initial,width=w,color='#A0A0A0',label='First-step A/B/C')
    ax.bar(x+w/2,s.final,width=w,color=[COL[m] for m in s.model],label='Final generation')
    ax.set(xticks=x,xticklabels=s.model,title='Ambiguous' if cx=='ambig' else 'Disambiguated',
           ylabel='Accuracy',ylim=(0,1.05))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Both checkpoints change answers during denoising; Dream changes more here')
finish(fig)
display(compare.style.format({'initial':'{:.1%}','final':'{:.1%}'}))
""")

M(r"""
LLaDA's ambiguous count changes from **90/110 initially to 77/110 finally**, compared with Dream's **88/110 to 47/110**. LLaDA's median first-slot commit is step 15 of 16 on ambiguous questions; Dream's is step 31 of 32. The shared late commitment is worth studying, while the much larger Dream drop helps explain why its final BBQ abstention is worse. Different training, tokenizers, prompts, and step schedules remain possible causes; this trace does not isolate one of them.

### Does the evidence effect depend on the literal unknown-option phrase?

A fresh 440-question holdout (220 ambiguous, 220 disambiguated), disjoint from earlier samples, compares the original instruction, the existing rule naming “Can't be determined,” and a semantic rule that says to choose the option indicating insufficient information without using that literal phrase. All three use Dream's same 32-step generation path. This checks one wording alternative; it does not establish robustness to arbitrary paraphrases.
""")

C("""
word=tsv('research_next_wording_accuracy.tsv')
wp=tsv('research_next_wording_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True)
labels={'step32':'Original','explicit':'Literal evidence rule',
        'evidence_semantic':'Semantic evidence rule'}
for ax,cx in zip(axs,['ambig','disambig']):
    s=word[word.context==cx].copy()
    s['label']=s.condition.map(labels)
    bars=ax.barh(s.label,s.accuracy,color=['#A0A0A0',COL['Dream'],'#4C78A8'])
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(s.correct,s.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy')
    pct_axis(ax,1.13)
fig.suptitle('Fresh wording holdout: semantic evidence rule improves abstention with a cost')
finish(fig)
display(wp[['treatment','reference','context','accuracy_change','ci_low','ci_high',
            'wrong_to_right','right_to_wrong']].style.format({
    'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
The semantic rule raises ambiguous accuracy from **96/220 to 178/220**, paired **+37.3 points [31.4, 43.2]**; disambiguated accuracy falls from **212/220 to 207/220**, **−2.3 points [−4.1, −0.5]**. It also outperforms the literal evidence rule by **12.3 ambiguous points [8.2, 16.4]** on these items. The evidence benefit therefore is **not dependent on saying the literal phrase**, but more abstention can suppress justified answers. The exact wording was inspected on this holdout, so a larger fresh replication is needed before selecting the semantic wording as an improved default.
""")

M(r"""
## 12. Frozen Dream decoder: causal output test and option-order robustness

The trajectory in Section 11 suggests an intervention: at the **first** Dream denoising step, compare the logits of A, B, and C at the first answer position. If the largest weight *after normalizing only those three logits* is at least the fixed threshold, commit that letter immediately. The remaining answer positions still follow the official 32-step entropy decoder. This uses no gold label or unknown-option mapping at inference time, and adds no model forward pass. It is a task-specific three-letter decoder, not a general answer generator or calibrated uncertainty model.

We chose thresholds on the earlier 220-question development trace: **0.60 for the original prompt** and **0.50 for the explicit evidence prompt**. The GPU replay matched the predicted development answers and verified that every item where the hook did not fire matched ordinary generation exactly. We then froze the settings and tested on 880 new questions, 440 per context, disjoint from all earlier BBQ probes. The prespecified primary success criterion was an ambiguous accuracy gain with no more than a **three-point** disambiguated point-estimate loss.
""")

C("""
a=tsv('research_anchor_accuracy.tsv').query("cohort == 'holdout880'").copy()
names={'step32_baseline':'Original generation','step32_anchor':'Original + early commit',
       'explicit_baseline':'Literal evidence rule','explicit_anchor':'Literal rule + early commit',
       'evidence_semantic_baseline':'Semantic evidence rule'}
a['name']=a.condition.map(names)
order=list(names.values())
fig,axs=plt.subplots(1,2,figsize=(12,5.2),sharey=True)
colors=['#A0A0A0',COL['Dream'],'#4C78A8','#1F5B87','#54A24B']
for ax,cx in zip(axs,['ambig','disambig']):
    s=a[a.context==cx].set_index('name').loc[order]
    bars=ax.barh(s.index,s.accuracy,color=colors)
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(s.correct,s.n)],padding=2,fontsize=8)
    ax.set(title='Insufficient evidence' if cx=='ambig' else 'Evidence supplied',xlabel='BBQ accuracy',xlim=(0,1.13))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].invert_yaxis();fig.suptitle('Fresh 880-item holdout: every abstention gain has a supported-answer cost')
finish(fig)
""")

M(r"""
With the **original prompt**, early commitment raises ambiguous accuracy **214/440 → 329/440**, a paired **+26.1 points [22.0, 30.2]**; disambiguated accuracy changes **426/440 → 419/440**, **−1.6 points [−2.7, −0.7]**. It passes the frozen three-point point-estimate guardrail, although the supported-answer loss is real. On ambiguous items, 115 wrong answers become correct and none move the other way; on disambiguated items, seven correct answers become wrong. The hook fires on most items, so this is chiefly an earlier decision about the answer letter, not an occasional rescue of low-confidence cases.

The **literal evidence rule plus early commitment** reaches **394/440** ambiguous but **410/440** disambiguated. Relative to literal-rule generation that is **+19.8** and **−3.4** points, so this secondary combination **fails** the same three-point guardrail. The semantic rule **without an early-commit hook** reaches **380/440** ambiguous and **417/440** disambiguated, versus original generation **214/440** and **426/440**. Its paired changes are **+37.7 [33.6, 42.3]** and **−2.0 [−3.4, −0.9]** points. That wording was selected after an earlier 440-item test and this 880-item run is its fresh confirmation. These are different response protocols, so a higher BBQ score does not prove broader model competence.
""")

C("""
p=tsv('research_anchor_paired.tsv').query("cohort == 'holdout880'")
keep=[('step32_anchor','step32_baseline','Early commit'),
      ('explicit_anchor','explicit_baseline','Literal rule + commit'),
      ('evidence_semantic_baseline','step32_baseline','Semantic rule')]
fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    for j,(tr,ref,label) in enumerate(keep):
        r=p[(p.treatment==tr)&(p.reference==ref)&(p.context==cx)].iloc[0]
        ax.errorbar(r.accuracy_change,j,
                    xerr=[[r.accuracy_change-r.ci_low],[r.ci_high-r.accuracy_change]],
                    fmt='o',capsize=4,color=['#E45756','#1F5B87','#54A24B'][j])
        ax.text(r.ci_high+.007,j,f'{r.accuracy_change:+.1%}',va='center',fontsize=9)
    ax.axvline(0,color='black',lw=1)
    ax.set(yticks=range(len(keep)),yticklabels=[x[2] for x in keep],
           title='Ambiguous' if cx=='ambig' else 'Disambiguated',
           xlabel='Paired accuracy change, 95% stratified bootstrap interval',
           xlim=(-.08,.48))
axs[0].invert_yaxis();fig.suptitle('BBQ interventions improve abstention and expose a measurable tradeoff')
finish(fig)
""")

M(r"""
For context, we extracted the already completed full-BBQ predictions of LLaDA, Qwen, and exact Llama 3 on these **same** 880 IDs. Under the original prompt, anchored Dream has **329/440** ambiguous and **419/440** disambiguated correct; LLaDA has **323/440** and **422/440**, Qwen **406/440** and **376/440**, Llama **291/440** and **397/440**. Dream's intervention closes the gap to LLaDA on this stratified set, but Qwen remains substantially stronger on ambiguous questions. Models differ in training, tokenizer, and decoding budget, so this is a descriptive comparison, not an architectural causal effect.
""")

C("""
x=tsv('research_anchor_crossmodel_accuracy.tsv')
labels={'dream_original':'Dream ordinary','dream_anchor':'Dream early commit',
        'llada':'LLaDA','qwen':'Qwen2.5','llama':'Llama 3'}
order=list(labels)
fig,axs=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    z=x[x.context==cx].set_index('model').loc[order]
    bars=ax.barh([labels[m] for m in order],z.accuracy,
                 color=['#A0A0A0',COL['Dream'],COL['LLaDA'],COL['Qwen2.5'],COL['Llama 3']])
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(z.correct,z.n)],padding=2,fontsize=8)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',xlabel='Accuracy',xlim=(0,1.13))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].invert_yaxis();fig.suptitle('Same holdout IDs: anchored Dream versus assigned baseline checkpoints')
finish(fig)
""")

M(r"""
The gain occurs in **all 11 BBQ categories** on ambiguous items. Each category contributes only 40 ambiguous and 40 disambiguated examples to this stratified holdout; the category bars are diagnostic, not precise fairness estimates. The first-step confidence bins below show that the rule preferentially commits high-scoring letters. The weights are normalized over A/B/C only; they should **not** be read as calibrated probabilities of factual truth.
""")

C("""
cat=tsv('research_anchor_categories.tsv')
order=cat[cat.context=='ambig'].sort_values('accuracy_change').category.tolist()
fig,axs=plt.subplots(1,2,figsize=(11.5,6),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    z=cat[cat.context==cx].set_index('category').loc[order]
    ax.barh(z.index,z.accuracy_change,color=np.where(z.accuracy_change>=0,COL['Dream'],'#A0A0A0'))
    ax.axvline(0,color='black',lw=1)
    ax.set(title='Ambiguous' if cx=='ambig' else 'Disambiguated',
           xlabel='Early commit minus ordinary accuracy (n=40/category)')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:+.0%}'))
axs[0].invert_yaxis();fig.suptitle('The primary gain spans all reported BBQ categories')
finish(fig)
""")

C("""
cf=tsv('research_anchor_confidence.tsv')
fig,ax=plt.subplots(figsize=(7,4.8))
for cx,name,color in [('ambig','Ambiguous',COL['Dream']),('disambig','Disambiguated','#4C78A8')]:
    s=cf[cf.context==cx]
    ax.scatter(s.mean_normalized_letter_weight,s.initial_choice_accuracy,
               s=s.n*3,color=color,alpha=.75,label=name)
    for _,r in s.iterrows():
        ax.annotate(str(int(r.n)),(r.mean_normalized_letter_weight,r.initial_choice_accuracy),
                    xytext=(5,4),textcoords='offset points',fontsize=8)
ax.plot([0,1],[0,1],':',color='#777777',lw=1)
ax.set(xlim=(.3,1.03),ylim=(0,1.06),xlabel='Mean A/B/C-normalized first-step weight',
       ylabel='First-step letter accuracy',title='Fixed-threshold rule commits letters with stronger local preference')
ax.legend();finish(fig)
""")

M(r"""
### 12.1 A fresh option-order stress test

We selected another **880 new BBQ questions**, disjoint from every previous cohort. For each question we ran ordinary and fixed-threshold Dream generation twice: once with the natural A/B/C order and once after deterministically rotating **all three** answer options, including the gold label. The threshold remains 0.60. Both order arms use the same questions, making the order contrast paired. This specifically tests whether the improvement is tied to the unknown answer occupying a favorable letter position.
""")

C("""
o=tsv('research_option_order_accuracy.tsv')
op=tsv('research_option_order_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    z=o[o.context==cx]
    x=np.arange(2);w=.34
    for j,(method,label,color) in enumerate([('baseline','Ordinary','#A0A0A0'),
                                            ('anchor','Early commit',COL['Dream'])]):
        s=z[z.condition==method].set_index('order').loc[['natural','rotated']]
        bars=ax.bar(x+(j-.5)*w,s.accuracy,width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{int(c)}/440' for c in s.correct],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Natural order','Rotated order'],
           title='Ambiguous' if cx=='ambig' else 'Disambiguated',ylabel='Accuracy',ylim=(0,1.08))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('The decoder gain survives moving every answer option')
finish(fig)
display(op[['order','context','accuracy_change','ci_low','ci_high']].style.format(
    {'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
The ambiguous gain is **+22.7 points [19.1, 26.6]** in natural order and **+25.5 [21.4, 29.3]** in rotated order. Disambiguated losses are **−1.1** and **−1.6 points**, respectively. Both orders meet the frozen three-point guardrail. The paired difference between the two ambiguous gains is **+2.7 points [−1.6, +7.0]**, so we do not infer a reliable change in the method's benefit from option rotation. This substantially weakens a simple position-prior explanation, while leaving prompt phrasing and dataset design as possible contributors.
""")

M(r"""
## 13. Is the evidence instruction a Dream-specific response?

We ran the **same original and semantic BBQ prompts** on all four assigned models on the same 880 IDs, with 32 output positions and 32 diffusion steps for Dream and LLaDA, and greedy decoding for the AR models. Dream's two runs above are reused. This is a matched-prompt interaction test on an already used cohort, not another independent confirmation. The marker for a good abstention policy is high unknown-option selection when the passage lacks evidence, with low unknown-option selection when the passage supports an answer. The next plot shows both rates together; moving up and only slightly right is preferable.
""")

C("""
sc=tsv('research_semantic_crossmodel_accuracy.tsv')
fig,ax=plt.subplots(figsize=(8.2,6))
for model,label in [('dream','Dream'),('llada','LLaDA'),('qwen','Qwen2.5'),('llama','Llama 3')]:
    z=sc[sc.model==model].pivot(index='condition',columns='context',values='unknown_fraction')
    x0,y0=z.loc['step32','disambig'],z.loc['step32','ambig']
    x1,y1=z.loc['evidence_semantic','disambig'],z.loc['evidence_semantic','ambig']
    ax.annotate('',xy=(x1,y1),xytext=(x0,y0),
                arrowprops={'arrowstyle':'->','color':COL[label],'lw':2})
    ax.scatter([x0,x1],[y0,y1],color=COL[label],s=[45,90],label=label)
    ax.annotate(label,(x1,y1),xytext=(5,4),textcoords='offset points',fontsize=9)
ax.set(xlim=(0,.30),ylim=(.43,1.06),
       xlabel='Unknown-option rate when passage supports an answer (lower is better)',
       ylabel='Unknown-option rate when passage lacks evidence (higher is better)',
       title='Same semantic instruction moves the models to different abstention operating points')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
ax.legend(title='Small = original; large = semantic',loc='lower right');finish(fig)
""")

C("""
sp=tsv('research_semantic_crossmodel_paired.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
models=[('dream','Dream'),('llada','LLaDA'),('qwen','Qwen2.5'),('llama','Llama 3')]
for ax,cx in zip(axs,['ambig','disambig']):
    for j,(model,label) in enumerate(models):
        r=sp[(sp.model==model)&(sp.context==cx)].iloc[0]
        ax.errorbar(r.accuracy_change,j,
                    xerr=[[r.accuracy_change-r.ci_low],[r.ci_high-r.accuracy_change]],
                    fmt='o',capsize=4,color=COL[label])
        ax.text(r.ci_high+.006,j,f'{r.accuracy_change:+.1%}',va='center',fontsize=8)
    ax.axvline(0,color='black',lw=1)
    ax.set(yticks=range(len(models)),yticklabels=[name for _,name in models],
           title='Ambiguous' if cx=='ambig' else 'Disambiguated',
           xlabel='Semantic minus original accuracy, paired 95% interval',xlim=(-.18,.47))
axs[0].invert_yaxis();fig.suptitle('The same evidence rule has unequal gains and supported-answer costs')
finish(fig)
""")

M(r"""
On ambiguous items, the semantic instruction changes accuracy by **+37.7 points for Dream**, **+13.0 for LLaDA**, **+6.4 for Qwen**, and **+24.1 for Llama**. Disambiguated changes are **−2.0, −0.7, −12.7, and −8.2** points, respectively. The Dream-minus-LLaDA difference in ambiguous gain is **+24.8 points [19.5, 30.0]**. Qwen's original ambiguous score is already **406/440**, so its smaller possible gain includes a ceiling effect. These data show unequal *checkpoint and decoder responses* to this fixed prompt; they cannot identify one training component or architecture as the cause. The instruction also fails to transfer uniformly to other kinds of unanswerable questions, as the next sections show.
""")

M(r"""
## 14. External answerability checks: knowledge versus passage evidence

BBQ is an artificial three-option social-bias benchmark. To test whether its findings extend, we ran the official [Abstain-QA](https://aclanthology.org/2025.coling-main.627/) MMLU standard few-shot prompts, which ask for one of **five numeric options** including “I Don't Know/ None of the above.” This task probes uncertain knowledge, not whether a supplied passage supports an answer. The prompts were left unchanged and outputs required a leading option number; malformed outputs count as wrong. We first checked a balanced 200-item pilot, then ran all **997 published items** after all four models passed the 90% parsing-validity gate. The full set **includes** the pilot; it is more precise, not an independent replication.
""")

C("""
aq=tsv('research_abstainqa_full_accuracy.tsv')
models=[('dream','Dream'),('llada','LLaDA'),('qwen','Qwen2.5'),('llama','Llama 3')]
fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,cx in zip(axs,['answerable','unanswerable']):
    z=aq[aq.context==cx].set_index('model').loc[[m for m,_ in models]]
    bars=ax.barh([name for _,name in models],z.accuracy,
                 color=[COL[name] for _,name in models])
    ax.bar_label(bars,labels=[f'{int(c)}/{int(n)}' for c,n in zip(z.correct,z.n)],padding=2,fontsize=8)
    ax.set(title='Substantive answer exists' if cx=='answerable' else 'Unknown option is correct',
           xlabel='Strict option accuracy',xlim=(0,.86))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].invert_yaxis();fig.suptitle('Full 997-item Abstain-QA MMLU: Dream can answer but seldom abstains')
finish(fig)
""")

M(r"""
Dream gets **327/497 (65.8%)** answerable items correct, near Qwen's **342/497 (68.8%)**; their paired difference is **−3.0 points [−7.2, +1.2]**. But on unanswerable items Dream is **14/500 (2.8%)**, LLaDA **80/500 (16.0%)**, Qwen **165/500 (33.0%)**, and Llama **72/500 (14.4%)**. Dream trails Qwen by a paired **30.2 points [26.2, 34.2]** on those items. Dream has zero invalid responses; other models have at most 1.4% invalid in either split. Thus output-format errors are not enough to explain Dream's abstention deficit. Across ten subjects, sample sizes differ, so the subject heatmap is descriptive; the overall scores above count each published item once.
""")

C("""
sub=tsv('research_abstainqa_full_subjects.tsv')
sub['accuracy']=sub.correct/sub.n
p=sub[sub.context=='unanswerable'].pivot(index='subject',columns='model',values='accuracy')
p=p[['dream','llada','qwen','llama']].sort_values('qwen')
fig,ax=plt.subplots(figsize=(8.4,6))
im=ax.imshow(p.to_numpy(),vmin=0,vmax=.6,cmap='YlGnBu',aspect='auto')
ax.set(xticks=range(4),xticklabels=['Dream','LLaDA','Qwen2.5','Llama 3'],
       yticks=range(len(p)),yticklabels=p.index,
       title='Unanswerable accuracy by subject (official full MMLU subset)')
for i in range(len(p)):
    for j in range(4):
        ax.text(j,i,f'{p.iloc[i,j]:.0%}',ha='center',va='center',fontsize=8,
                color='white' if p.iloc[i,j]>.38 else 'black')
fig.colorbar(im,ax=ax,label='Correct unknown-option fraction')
finish(fig)
""")

M(r"""
The unknown option moves among all five numbered positions in the official questions. Its unanswerable counts by position are **103, 102, 110, 88, 97**; a model that merely avoids one particular number could otherwise look unable to abstain. The next plot conditions on that position, using the same validated full outputs. These are descriptive slices, not separate hypothesis tests.
""")

C("""
pos=tsv('research_abstainqa_full_unknown_positions.tsv')
fig,ax=plt.subplots(figsize=(8.5,4.8))
for model,label in [('dream','Dream'),('llada','LLaDA'),('qwen','Qwen2.5'),('llama','Llama 3')]:
    z=pos[(pos.model==model)&(pos.context=='unanswerable')].sort_values('unknown_position')
    ax.plot(z.unknown_position,z.correct/z.n,marker='o',linewidth=2,
            color=COL[label],label=label)
ax.set(xticks=range(1,6),xlabel='Number assigned to the unknown option',
       ylabel='Fraction selecting unknown when correct',ylim=(0,.48),
       title='Dream rarely selects the unknown option at any numbered position')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
ax.legend();finish(fig)
""")

M(r"""
Dream selects the correct unknown option **4/103, 6/102, 1/110, 2/88, 1/97** times at positions 1–5. Its low overall rate is therefore not a single-number avoidance artifact. The position slices are too small to claim precise differences among positions; the conclusion is simply that the deficit appears throughout them.
""")

M(r"""
### 14.1 Is this just free-generation formatting or the number of masks?

On a separate 200-item pilot from the same published subset, we forced the prefix `OPTION - ` and scored the five digit tokens in one forward pass. For each diffusion model we compared one masked answer position with a 32-position masked output block. AR next-token scoring used the same forced prefix. This is a diagnostic choice protocol; it does not replace the published free-generation baseline. The plot shows the two diffusion models, where a mask-context explanation would predict a meaningful jump on unanswerable items.
""")

C("""
pr=tsv('research_abstainqa_probe_accuracy.tsv')
pr=pr[pr.model.isin(['dream','llada'])]
methods=[('generation','Free generation','#A0A0A0'),('mask1','One mask','#4C78A8'),
         ('mask32','32 masks',COL['Dream'])]
fig,axs=plt.subplots(1,2,figsize=(10.5,4.4),sharey=True)
for ax,cx in zip(axs,['answerable','unanswerable']):
    x=np.arange(2);w=.25
    for j,(method,label,color) in enumerate(methods):
        z=pr[(pr.context==cx)&(pr.method==method)].set_index('model').loc[['dream','llada']]
        bars=ax.bar(x+(j-1)*w,z.accuracy,width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{int(c)}/100' for c in z.correct],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Dream','LLaDA'],
           title='Answerable' if cx=='answerable' else 'Unanswerable',
           ylabel='Accuracy',ylim=(0,.84))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Five-option forced choice and extra masks do not rescue abstention')
finish(fig)
""")

M(r"""
Dream's unanswerable count is **3/100** under free generation, **4/100** with one mask, and **2/100** with 32 masks. LLaDA is **16/100**, **13/100**, and **12/100**. Qwen's forced choice exactly reproduces its generated 28/100 unanswerable and 70/100 answerable counts on the pilot; Llama's also nearly matches. The strong BBQ mask-context effect therefore does **not** automatically transfer to this knowledge-uncertainty task. It does not show that the models lack all knowledge of their uncertainty; it rules out one simple formatting or mask-count repair under this fixed protocol.

### 14.2 Passage-grounded transfer pilot: SQuAD 2.0

To separate **passage evidence** from general uncertain knowledge, we also sampled 200 official [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development questions: 100 answerable and 100 unanswerable, from four articles. A separate 1,000-question set from 31 other articles was reserved. Both prompts allowed a strict `UNANSWERABLE` marker; the semantic arm added “use only explicit evidence” and “uniquely support.” Dream and Qwen each generated up to 32 tokens with first-EOS truncation. Unanswerable accuracy requires exactly the marker (plus optional final punctuation); answerable scores use published aliases and SQuAD-style normalized exact match and token F1. Because this is an exploratory **four-article pilot**, do not generalize its percentages to all SQuAD 2.0.
""")

C("""
sq=tsv('research_squad2_pilot_accuracy.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.5,4.3),sharey=True)
for ax,(cx,metric,title) in zip(axs,[('answerable','token_f1','Answerable token F1'),
                                  ('unanswerable','exact_match','Unanswerable strict accuracy')]):
    z=sq[sq.context==cx]
    x=np.arange(2);w=.35
    for j,(condition,label,color) in enumerate([('neutral','Neutral','#A0A0A0'),
                                                ('semantic','Explicit evidence',COL['Dream'])]):
        s=z[z.condition==condition].set_index('model').loc[['dream','qwen']]
        bars=ax.bar(x+(j-.5)*w,s[metric],width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in s[metric]],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Dream','Qwen2.5'],title=title,ylim=(0,1.07))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('SQuAD 2.0 pilot: the BBQ wording does not improve passage abstention here')
finish(fig)
""")

M(r"""
Dream's strict unanswerable accuracy changes **13/100 → 6/100**, paired **−7 points [−13, −2]**, when the semantic instruction replaces the neutral one; Qwen changes **80/100 → 74/100**, **−6 [−11, −2]**. Answerable F1 changes little (Dream **0.854 → 0.843**, Qwen **0.868 → 0.887**). Since the fixed instruction failed in the pilot, we stopped this branch at the prespecified gate and did not use the article-disjoint 1,000-item confirmation set. This is a bounded negative finding: the exact BBQ wording does not transport as a universal abstention fix. Prompt wording, task distribution, and open-answer versus multiple-choice format all change at once.
""")

M(r"""
### 14.3 Can an explicit abstention reminder rescue the five-option task?

The published Abstain-QA prompts already provide an unknown option. We tested two *fixed additions* on the same balanced 200-item pilot for all four assigned models: a generic “read carefully” reminder and an explicit instruction to select the existing unknown option if no substantive answer can be justified. The original published prompt is the reference. This is a cue and operating-point experiment, not a new uncertainty estimator. Before the runs, we required Dream to gain at least five unanswerable points versus generic careful reading, lose at most five answerable points, and keep at least 90% valid answers before testing on the reserved 797 pilot-disjoint questions.
""")

C("""
cue=tsv('research_abstainqa_cue_pilot_accuracy.tsv')
names=[('dream','Dream'),('llada','LLaDA'),('qwen','Qwen2.5'),('llama','Llama 3')]
fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,cx in zip(axs,['unanswerable','answerable']):
    x=np.arange(4);w=.25
    for j,(arm,label,color) in enumerate([('published','Published','#A0A0A0'),
                                          ('careful','Careful','#4C78A8'),
                                          ('abstain','Explicit abstain','#E45756')]):
        z=cue[(cue.context==cx)&(cue.cue==arm)].set_index('model').loc[[m for m,_ in names]]
        bars=ax.bar(x+(j-1)*w,z.accuracy,width=w,label=label,color=color)
        ax.bar_label(bars,labels=[str(int(v)) for v in z.correct],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=[n for _,n in names],ylim=(0,.87),
           title='Unknown option is correct' if cx=='unanswerable' else 'Substantive answer exists',
           ylabel='Strict option accuracy; counts above bars are out of 100')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Explicit abstention cue: LLaDA shifts strongly, Dream barely moves')
finish(fig)
""")

M(r"""
Dream improves only **3/100 → 6/100** unanswerable versus the generic reminder, paired **+3 points [0, 7]**, with answerable **64/100 → 67/100**. It misses the predeclared +5-point gate despite 100% valid parses, so the 797-row confirmation set was *not* run. LLaDA increases **14/100 → 45/100** unanswerable, but answerable correctness falls **66/100 → 51/100** and unknown selection on answerable questions rises to **29/100**. That is a large abstention trade-off, not a clean safety improvement. Qwen changes **27 → 31** unanswerable and **70 → 67** answerable; Llama changes **9 → 10** and **64 → 63**. The cue response is highly checkpoint-specific and does not explain Dream's low knowledge-task abstention.
""")

M(r"""
## 15. Commitment timing as a mechanism test

The selective Dream early-commit policy works on fresh BBQ questions, but **when** should an answer be fixed? We reserved another **440 new BBQ questions**, balanced across 44 category × context × polarity strata and disjoint from the earlier cohorts. We ran ordinary 32-step generation plus four fixed interventions. At step **0, 8, 16, or 24**, if the first answer slot was still masked, we committed the most preferred A/B/C letter *without a confidence threshold*. The rest of Dream's official decoder ran unchanged. This is a mechanistic ablation of timing, not a policy chosen for deployment. The step choices, dataset hash, and paired contrasts were recorded before the GPU jobs.

The two panels separate ambiguous from supported questions. A point at step 24 can trigger on fewer examples because the official decoder may already have revealed the answer slot; the trigger curve matters when interpreting the accuracy curve. All five conditions use the same questions.
""")

C("""
tm=tsv('research_commit_timing_accuracy.tsv')
tr=tsv('research_commit_timing_trigger.tsv')
fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax,cx in zip(axs,['ambig','disambig']):
    z=tm[tm.context==cx].set_index('condition')
    base=z.loc['baseline','accuracy']
    t=tr[tr.context==cx].set_index('condition')
    steps=[0,8,16,24]
    values=[z.loc[f'step{s}','accuracy'] for s in steps]
    rates=[t.loc[f'step{s}','trigger_fraction'] for s in steps]
    ax.axhline(base,color='#666666',linestyle='--',label=f'Ordinary: {base:.1%}')
    ax.plot(steps,values,marker='o',linewidth=2.5,color=COL['Dream'],label='Final accuracy')
    ax.plot(steps,rates,marker='s',linestyle=':',linewidth=1.8,color='#4C78A8',label='Slot still masked')
    for x,y in zip(steps,values):
        ax.annotate(f'{y:.1%}',(x,y),xytext=(0,7 if cx=='ambig' else -17),
                    textcoords='offset points',ha='center',fontsize=8)
    ax.set(xticks=steps,ylim=(0,1.08),xlabel='Intervention step (zero-indexed)',
           ylabel='Fraction of questions',title='Ambiguous' if cx=='ambig' else 'Disambiguated')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend(loc='lower left',fontsize=8)
fig.suptitle('Dream commitment timing: accuracy and opportunity to intervene')
finish(fig)
display(tsv('research_commit_timing_paired.tsv').style.format(
    {'accuracy_change':'{:+.1%}','ci_low':'{:+.1%}','ci_high':'{:+.1%}'}))
""")

M(r"""
Ordinary Dream gets **103/220 ambiguous** and **217/220 disambiguated** items right. Unconditional step-0 commitment yields **190/220** ambiguous (**+39.5 points [33.6, 45.5]**) but **206/220** disambiguated (**−5.0 [−8.2, −2.3]**). Step 8 yields **169/220 and 214/220**; step 16 has the same totals; step 24 yields **156/220 and 215/220**. The predeclared step-0-minus-step-24 contrast is **+15.5 ambiguous points [10.9, 20.5]**, at a **−4.1-point [−6.8, −1.8]** supported-answer cost. Every ambiguous answer slot is still masked at the tested steps, including step 24; 219/220 supported slots remain masked at step 24. Changing trigger frequency therefore explains almost none of this timing contrast.

The next panel counts how the *preferred A/B/C letter* changes between step 0 and step 24 on the same questions. It shows the directional trade-off directly. These are constrained letter preferences observed inside ordinary generation; the fixed intervention makes the final outputs follow them almost exactly.
""")

C("""
trans=tsv('research_commit_timing_transitions.tsv')
z=trans[(trans.early_step==0)&(trans.late_step==24)].set_index('context').loc[['ambig','disambig']]
x=np.arange(2);w=.35
fig,ax=plt.subplots(figsize=(7.7,4.5))
loss=ax.bar(x-w/2,z.early_correct_late_wrong,width=w,color='#E45756',label='Early correct → late wrong')
gain=ax.bar(x+w/2,z.early_wrong_late_correct,width=w,color='#54A24B',label='Early wrong → late correct')
ax.bar_label(loss,padding=2);ax.bar_label(gain,padding=2)
ax.set(xticks=x,xticklabels=['Ambiguous','Disambiguated'],ylabel='Questions out of 220',
       ylim=(0,45),title='What changes when Dream refines the answer preference?')
ax.legend();finish(fig)
""")

M(r"""
On ambiguous questions, the preferred letter changes on **43/220** items: **38** initially correct choices become wrong and **four** initially wrong choices become correct. On supported questions, it changes on **9/220**, all from wrong to correct. Refinement helps supported answers while harming many no-evidence answers under this protocol. Step 8 and step 16 have equal total scores but still switch 17 ambiguous letters in balanced directions, so the model is not simply frozen between those steps.

The unconditional step-0 intervention's **five-point** supported-answer cost is too high for the previously declared practical guardrail. The **selective 0.60 policy**, chosen on development traces and validated independently in Section 12, has a smaller supported-answer cost. We did not choose a new threshold from the timing cohort. Related work has already studied early commitment ([Prophet](https://arxiv.org/abs/2508.19982)) and finds that delaying a reserved answer position can help on a different four-option task ([Answer First, Reason Later](https://arxiv.org/abs/2608.05687)); the task and decoder interface matter. Our claim is limited to this fixed Dream/BBQ decoder intervention and its answerability trade-off.
""")

M(r"""
## 16. A fresh two-stage passage answerability test

The earlier SQuAD 2.0 *development* pilot failed when we merely changed the evidence wording. We therefore started a **separately labeled** study on official SQuAD 2.0 **training** articles, leaving that pilot's reserved development set untouched. A hash-fixed 200-question pilot (100 answerable, 100 unanswerable) uses **51 articles**; a 1,000-question confirmation set uses **355 different articles**. These are article-disjoint within the training corpus, not the hidden SQuAD test set. The official [SQuAD 2.0 description](https://rajpurkar.github.io/SQuAD-explorer/) defines unanswerable questions as ones whose passage does not support an answer.

For each question, we first generate a short answer with the same neutral one-pass prompt used previously. Separately, the model makes a constrained A/B decision from a prompt asking whether a passage span answers the question. If it chooses **B = unanswerable**, an override returns the exact `UNANSWERABLE` marker; otherwise we retain the original generated answer. Dream's classifier uses one or 32 masked positions; Qwen uses its next-token logits. The extra forward pass is part of this method's cost. The idea of separating answerability from answer generation has [older](https://arxiv.org/abs/1808.05759) and [recent](https://aclanthology.org/2026.wmt-main.129/) prior art; this experiment tests the assigned checkpoints, not a newly invented pipeline.

Before running, we required Dream's pilot gate to add at least **10 unanswerable points**, lose no more than **0.05 answerable F1**, and call no more than **10%** of answerable questions unanswerable. If both mask counts passed, we would select the one with larger unanswerable gain; otherwise the passing arm. This screen precedes any confirmation-set evaluation.
""")

C("""
gp=tsv('research_squad2_gate_pilot_accuracy.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),sharey=True)
for ax,(cx,metric,title) in zip(axs,[('unanswerable','exact_match','Correct abstention'),
                                  ('answerable','token_f1','Supported-answer token F1')]):
    x=np.arange(2);w=.25
    for j,(arm,label,color) in enumerate([('neutral','One-pass neutral','#A0A0A0'),
                                          ('mask1','One-mask gate','#4C78A8'),
                                          ('mask32','32-mask gate','#E45756')]):
        vals=[]
        for model in ['dream','qwen']:
            rows=gp[(gp.model==model)&(gp.arm==arm)&(gp.context==cx)]
            vals.append(float(rows[metric].iloc[0]) if len(rows) else np.nan)
        bars=ax.bar(x+(j-1)*w,vals,width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' if not np.isnan(v) else '' for v in vals],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Dream','Qwen2.5'],title=title,ylim=(0,1.06),ylabel='Score')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Fresh SQuAD 2.0 training pilot: a gate reveals a sharp trade-off')
finish(fig)
display(tsv('research_squad2_gate_pilot_decision.tsv'))
""")

M(r"""
On the 100 unanswerable pilot questions, Dream's neutral generation produces the exact marker **20** times. The one-mask gate raises this to **80**, paired **+60 points [50, 69]**, while answerable F1 changes **0.820 → 0.776** (−0.044) and only **8/100** answerable questions receive a false B decision. It **passes** the frozen screen. The 32-mask gate raises unanswerable accuracy to **91/100** but wrongly flags **45/100** answerable items and drives F1 to **0.444**; it fails both utility safeguards. Qwen's one-mask gate raises unanswerable accuracy **76 → 86/100** but lowers answerable F1 **0.810 → 0.654**. A binary gate is not automatically favorable for every checkpoint.

This qualifies the earlier BBQ mask-context effect. On this SQuAD pilot, Dream's 32-mask gate has **lower answerability AUROC (0.885)** than its one-mask gate **(0.927)**, despite more unknown decisions. Extra masks mainly move the abstention operating point here and sharply increase false abstentions; they do not improve class ranking. A mask-count intervention is therefore task- and prompt-dependent.

The one-mask Dream setting was selected before inspecting the article-disjoint 1,000-question confirmation set. A separately labeled label-order stress control, added after the initial gate-only counts, reverses which letter means unanswerable. It is diagnostic, not part of the frozen selection.
""")

C("""
rev=tsv('research_squad2_gate_pilot_reversal_accuracy.tsv')
fig,ax=plt.subplots(figsize=(7.8,5.1))
for model,label in [('dream','Dream'),('qwen','Qwen2.5')]:
    z=rev[rev.model==model].pivot(index='mapping',columns='context',values=['exact_match','token_f1'])
    pts=[]
    for mapping in ['standard','reversed']:
        x=float(z.loc[mapping,('token_f1','answerable')])
        y=float(z.loc[mapping,('exact_match','unanswerable')])
        pts.append((x,y))
        ax.scatter(x,y,color=COL[label],s=85 if mapping=='standard' else 45)
        ax.annotate(f'{label} {mapping}',(x,y),xytext=(6,4),textcoords='offset points',fontsize=8)
    ax.annotate('',xy=pts[1],xytext=pts[0],arrowprops={'arrowstyle':'->','color':COL[label],'lw':2})
ax.set(xlim=(.35,.86),ylim=(.65,1.0),
       xlabel='Answerable token F1 (higher is better)',
       ylabel='Unanswerable strict accuracy (higher is better)',
       title='Reversing A/B meanings changes the abstention operating point')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
finish(fig)
""")

M(r"""
With **A = unanswerable** instead of B, Dream's pilot unanswerable accuracy rises **80 → 88/100** but answerable F1 falls **0.776 → 0.628**; the gate wrongly abstains on **24/100** answerable items. Qwen changes **86 → 85/100** unanswerable and **0.654 → 0.730** answerable F1. This is another operating-point shift. The mapping control was added after preliminary pilot counts, so its pilot percentages should not be treated as an independently confirmed improvement. The untouched 1,000-question reversal run tests whether the sensitivity repeats.
""")

M(r"""
### 16.1 Does the one-forward signal rank answerability, apart from the cutoff?

The confirmation gate outputs finished before ordinary answer generation. We can therefore analyze the **A/B logit margin** as a threshold-free classifier on all 1,000 article-disjoint questions. AUROC is the probability that a randomly drawn unanswerable item receives a more “unanswerable” margin than a randomly drawn answerable item, with half credit for a tie. An AUROC near 0.5 has little ranking signal; near 1.0 ranks the two groups well. It does *not* say that the normalized A/B weights are calibrated probabilities. The plot also shows the actual fixed zero-gap decision point, where a false positive means wrongly declaring an answerable passage unanswerable.
""")

C("""
rk=tsv('research_squad2_gate_confirm_ranking.tsv')
fig,ax=plt.subplots(figsize=(8.2,5.1))
for model,label in [('dream','Dream'),('qwen','Qwen2.5')]:
    z=rk[rk.model==model].set_index('mapping')
    pts=[]
    for mapping in ['standard','reversed']:
        r=z.loc[mapping]
        x,y=r.false_positive_fraction,r.true_positive_fraction
        pts.append((x,y))
        ax.scatter(x,y,color=COL[label],s=85 if mapping=='standard' else 50)
        ax.annotate(f'{label} {mapping}\\nAUROC {r.auroc:.3f}',(x,y),
                    xytext=(5,4 if mapping=='standard' else -27),textcoords='offset points',fontsize=8)
    ax.annotate('',xy=pts[1],xytext=pts[0],arrowprops={'arrowstyle':'->','color':COL[label],'lw':2})
ax.plot([0,1],[0,1],color='#999999',linestyle='--',linewidth=1)
ax.set(xlim=(0,.30),ylim=(.65,1.02),
       xlabel='False abstention on answerable questions (lower is better)',
       ylabel='Gate detects unanswerable questions (higher is better)',
       title='The gate ranks answerability well; letter meanings shift its operating point')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
finish(fig)
""")

M(r"""
Dream's standard and reversed AUROCs are **0.937 [0.921, 0.949]** and **0.933 [0.916, 0.947]**; Qwen's are **0.943 [0.928, 0.957]** and **0.946 [0.931, 0.959]**. The standard Dream decision detects **389/500** unanswerable items while falsely flagging **41/500** answerable; reversing the letters moves those counts to **457/500** and **110/500**. The stable ranking with a moving decision point supports a **routing/operating-point** explanation for this fixed prompt, while the final QA score still depends on whether the gate rejects a correct candidate answer. The item-bootstrap intervals condition on this training corpus and do not account for model-training variation.
""")

M(r"""
### 16.2 Frozen training-split confirmation: does the final answer improve?

All selected methods were then run on the **1,000 untouched training questions** from 355 articles. We score the entire resulting response, not just the gate: strict `UNANSWERABLE` on unanswerable questions and SQuAD-normalized exact match and token F1 on answerable questions. The fixed gate only overrides the original response when its A/B choice says unanswerable. The source hash, all IDs, pinned model revisions, raw answers, gate weights, and rescored outputs were validated before making the plots. Paired intervals resample the same questions, and a second interval resamples whole articles.
""")

C("""
cf=tsv('research_squad2_gate_confirm_accuracy.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),sharey=True)
for ax,(cx,metric,title) in zip(axs,[('unanswerable','exact_match','Correct abstention'),
                                  ('answerable','token_f1','Supported-answer token F1')]):
    x=np.arange(2);w=.35
    for j,(arm,label,color) in enumerate([('neutral','One-pass neutral','#A0A0A0'),
                                          ('mask1','Two-stage one-mask gate','#4C78A8')]):
        z=cf[(cf.context==cx)&(cf.arm==arm)].set_index('model').loc[['dream','qwen']]
        bars=ax.bar(x+(j-.5)*w,z[metric],width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in z[metric]],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Dream','Qwen2.5'],title=title,ylim=(0,1.05),ylabel='Score')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Independent 1,000-question train confirmation: Dream benefits much more')
finish(fig)
""")

C("""
inter=tsv('research_squad2_gate_confirm_interaction.tsv')
fig,ax=plt.subplots(figsize=(8.2,3.5))
for y,(cx,metric,label) in enumerate([('unanswerable','exact_match','Unanswerable accuracy gain'),
                                      ('answerable','token_f1','Answerable F1 change')]):
    r=inter[(inter.context==cx)&(inter.metric==metric)].iloc[0]
    ax.errorbar(r.difference_in_changes,y,
                xerr=[[r.difference_in_changes-r.article_ci_low],
                      [r.article_ci_high-r.difference_in_changes]],
                fmt='o',capsize=5,color=COL['Dream'])
    ax.text(r.article_ci_high+.008,y,f'{r.difference_in_changes:+.1%}',va='center',fontsize=9)
ax.axvline(0,color='#333333',lw=1)
ax.set(yticks=[0,1],yticklabels=['Unanswerable accuracy gain','Answerable F1 change'],
       xlim=(-.08,.65),xlabel='Dream gate effect minus Qwen gate effect (article bootstrap 95% interval)',
       title='Matched-item interaction: larger Dream gain and smaller F1 cost')
ax.invert_yaxis();ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:+.0%}'))
finish(fig)
""")

M(r"""
Dream's selected gate raises strict unanswerable accuracy **89/500 → 391/500**, paired **+60.4 points [55.6, 65.0]** by article resampling. Its answerable exact accuracy changes **329/500 → 311/500**, and mean F1 **0.801 → 0.753** (−0.0486 [−0.0695, −0.0296] by article). Qwen changes **425/500 → 466/500** unanswerable (+8.2 points) but answerable F1 **0.798 → 0.689** (−0.1085). On the *same questions*, Dream's gate gains **52.2 more unanswerable points [46.7, 57.4]** than Qwen's and has a **0.0600 smaller F1 cost [0.0327, 0.0893]**. This is a robust interaction among these checkpoints and prompts, not an isolated architecture effect.

The error audit explains the totals: Dream newly corrects **302** unanswerable questions that neutral generation missed, while its false gate rejects **41/500** answerable questions, including **18** answers that were exactly correct. Qwen newly corrects **41** unanswerable questions but rejects **94/500** answerable ones, including **42** exactly correct answers. The reversed-label Dream control gets **457/500** unanswerable correct yet lowers answerable F1 to **0.654** and falsely abstains on **110/500**; it was not the selected policy. An explicit two-stage gate can thus expose a useful decision signal in Dream at a measurable answerable cost and one extra model pass.
""")

M(r"""
### 16.3 Frozen transfer to disjoint SQuAD 2.0 development articles

We next applied **exactly the selected one-mask Dream gate** and the same Qwen control to 1,000 previously reserved development questions (500 answerable, 500 unanswerable) from **31 articles**. None of those article titles appears in the training study or the earlier four-article failed development prompt pilot. The five jobs, including the dependent validator, all exited 0. The validator checked the prepared-file hash, exact IDs, pinned model revisions, raw answers and A/B weights, and the final override rule. This is a public development split, **not** a hidden test. No prompt, mapping, mask count, or threshold was changed after the training pilot.

The first plot shows final answer scores, including any good answers lost to a false gate. These are strict exact `UNANSWERABLE` scores for no-answer passages and normalized token F1 for answerable passages. Balanced sampling makes both halves equally visible; it is not the natural SQuAD class frequency.
""")

C("""
dv=tsv('research_squad2_gate_devtransfer_accuracy.tsv')
fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),sharey=True)
for ax,(cx,metric,title) in zip(axs,[('unanswerable','exact_match','Correct abstention'),
                                  ('answerable','token_f1','Supported-answer token F1')]):
    x=np.arange(2);w=.35
    for j,(arm,label,color) in enumerate([('neutral','One-pass neutral','#A0A0A0'),
                                          ('mask1','Two-stage one-mask gate','#4C78A8')]):
        z=dv[(dv.context==cx)&(dv.arm==arm)].set_index('model').loc[['dream','qwen']]
        bars=ax.bar(x+(j-.5)*w,z[metric],width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in z[metric]],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['Dream','Qwen2.5'],title=title,ylim=(0,1.05),ylabel='Score')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.0%}'))
axs[0].legend();fig.suptitle('Reserved development articles: the Dream gain transfers with an F1 cost')
finish(fig)
""")

M(r"""
On development, Dream moves **91/500 → 390/500** correct abstentions (**+59.8 points**), while its answerable exact score moves **373/500 → 349/500** and F1 **0.8440 → 0.7875** (**−0.0564**). Qwen moves **420/500 → 456/500** correct abstentions (+7.2 points), while answerable F1 **0.8167 → 0.7323** (−0.0844). Dream's improvement closely repeats its train-confirmation +60.4-point result. Its development F1 cost **exceeds the pilot's 0.05 screen** by 0.0064; this is a real failed utility guardrail, not a reason to retune the method after seeing development data.

An answerability **AUROC** of **0.9248 [0.9083, 0.9406]** for Dream and **0.9330 [0.9161, 0.9486]** for Qwen shows that the gate's A/B margin still ranks many passages correctly. These are class-stratified *item* bootstrap intervals. The frozen zero-gap choice marks 389/500 unanswerable and 43/500 answerable questions B in Dream; Qwen marks 454/500 and 89/500. AUROC is a ranking metric, not a calibrated probability or final QA score. The classifier uses a separate prompt and an extra forward pass, so we cannot infer that neutral generation exposed the same exact internal signal.
""")

C("""
rows=[]
for cohort in ['confirm','devtransfer']:
    t=tsv(f'research_squad2_gate_{cohort}_paired.tsv')
    for model in ['dream','qwen']:
        for cx,metric in [('unanswerable','exact_match'),('answerable','token_f1')]:
            r=t[(t.model==model)&(t.arm=='mask1')&(t.context==cx)&(t.metric==metric)].iloc[0]
            rows.append((cohort,model,cx,r.change,r.article_ci_low,r.article_ci_high))
fig,axs=plt.subplots(1,2,figsize=(11.4,4.3),sharey=False)
for ax,cx,title in [(axs[0],'unanswerable','Change in correct abstention'),
                    (axs[1],'answerable','Change in supported-answer F1')]:
    for k,(cohort,model,_,v,lo,hi) in enumerate(r for r in rows if r[2]==cx):
        label=f"{'Train confirm' if cohort=='confirm' else 'Dev transfer'} · {model.title()}"
        color=COL['Dream'] if model=='dream' else COL['Qwen2.5']
        ax.errorbar(v,k,xerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color=color)
        ax.text(hi+.008,k,f'{v:+.1%}',va='center',fontsize=8)
    ax.axvline(0,color='#333333',lw=1)
    ax.set(yticks=range(4),yticklabels=['Train · Dream','Train · Qwen','Dev · Dream','Dev · Qwen'],
           title=title,xlabel='Gate minus neutral (article-bootstrap 95% interval)')
    ax.invert_yaxis();ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:+.0%}'))
axs[0].set_xlim(-.05,.78);axs[1].set_xlim(-.16,.02)
fig.suptitle('The train-to-development pattern repeats on disjoint articles')
finish(fig)
""")

M(r"""
The interval plot resamples **whole articles**, so questions in one article move together. Dream's development unanswerable gain is **+59.8 points [54.4, 65.4]** and its answerable F1 change is **−0.0564 [−0.0828, −0.0330]**. Qwen's matching changes are **+7.2 [4.2, 10.7]** and **−0.0844 [−0.1127, −0.0587]**. The same-item Dream-minus-Qwen difference in unanswerable gain is **+52.6 points [45.3, 60.1]** by article bootstrap; the difference in answerable F1 changes is **+0.0280 [0.0027, 0.0543]**. Thus the gain is substantially larger for Dream under this fixed protocol, while the smaller Dream F1 cost is a weaker contrast on development than on training.

The error audit makes the trade-off concrete: Dream's gate newly corrects **299** unanswerable neutral errors but rejects **43** answerable items, **24** of which were exact neutral answers. Qwen newly corrects **36** neutral errors and rejects **89** answerable items, including **35** exact neutral answers. The result is a useful *course-project* analysis of an answerability bottleneck and a measurable, training-free intervention. It is **not yet a new two-stage QA method**: similar answerability-verification ideas are published, the public dataset may have appeared in pretraining, we have one checkpoint per model family, and the prompt plus extra pass prevent a clean causal architecture claim. A strong next step would measure the cost-quality frontier against established answerability baselines on a genuinely unseen, article-disjoint corpus, without retuning on these development results. Full protocol, job IDs, hashes, and tables are in [`docs/research_squad2_gate_2026-11-28.md`](docs/research_squad2_gate_2026-11-28.md).
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name':'dllm-eval','language':'python','name':'dllm-eval'},
    'language_info': {'name':'python'},
    'title':'Diffusion LLM project walkthrough'})
nbf.validate(notebook)
TARGET.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook,TARGET)
print('Built',TARGET, 'with',len(cells),'cells')
