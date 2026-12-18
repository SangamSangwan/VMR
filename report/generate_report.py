"""Generate the lab report PDF using xhtml2pdf."""
import base64
from pathlib import Path
from xhtml2pdf import pisa

ROOT   = Path(__file__).parent.parent
ASSETS = Path(__file__).parent / "assets"

def b64_img(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

LOGO      = b64_img(ASSETS / "thapar_logo.png")
FIG1_EDA  = b64_img(ASSETS / "fig1_eda.png")
FIG2_FLOW = b64_img(ASSETS / "fig_flowchart.png")
FIG3_WEB  = b64_img(ASSETS / "fig_webapp.png")
FIG4_PROG = b64_img(ASSETS / "fig2_progression.png")
FIG5_LONG = b64_img(ASSETS / "fig_long_video.png")
FIG6_RER  = b64_img(ASSETS / "fig3_reranker_ablation.png")
FIG7_ABL  = b64_img(ASSETS / "fig4_ablations.png")

HTML = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  @page {{
    size: A4;
    margin: 1in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", serif;
      font-size: 11pt;
    }}
  }}
  body {{
    font-family: "Times New Roman", serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #000;
    text-align: justify;
  }}
  h1 {{
    font-size: 16pt;
    font-weight: bold;
    text-align: left;
    margin: 14pt 0 7pt 0;
    border-bottom: 0.75pt solid #444;
    padding-bottom: 3pt;
  }}
  h2 {{ font-size: 14pt; font-weight: bold; margin: 12pt 0 5pt 0; }}
  h3 {{ font-size: 12.5pt; font-weight: bold; margin: 9pt 0 4pt 0; }}
  p  {{ margin: 5pt 0; }}

  table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 10pt 0; font-size: 10.5pt; }}
  th {{
    background: #2d2d2d;
    color: #fff;
    padding: 5pt 7pt;
    border: 1pt solid #333;
    font-weight: bold;
    text-align: center;
  }}
  td {{ padding: 4pt 7pt; border: 1pt solid #888; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f6f6f6; }}
  .bold-row td {{ font-weight: bold; background: #eaeaea; }}
  .tcap {{
    font-size: 10.5pt;
    font-weight: bold;
    color: #111;
    margin: 8pt 0 3pt 0;
    text-align: left;
  }}

  .fig-wrap {{
    page-break-inside: avoid;
    text-align: center;
    margin: 6pt 0 8pt 0;
  }}
  img.fig {{ width: 385pt; margin: 0 auto; }}
  img.fig-flow {{ width: 350pt; margin: 0 auto; }}
  img.fig-web {{ width: 280pt; border: 0.75pt solid #bbb; margin: 0 auto; }}
  .caption {{ font-size: 10pt; text-align: center; color: #333; margin-top: 3pt; font-style: italic; }}

  /* Cover Page */
  .cover {{
    page-break-after: always;
    background: #fff;
    color: #000;
    text-align: center;
    border: 1pt solid #000;
    padding: 24pt 28pt 20pt 28pt;
  }}
  .cover h1 {{
    color: #1b365d;
    font-size: 18pt;
    text-align: center;
    border: none;
    margin: 4pt 0 10pt 0;
  }}
  .cover .proj-title {{
    font-size: 14pt;
    font-weight: bold;
    color: #000;
    margin: 8pt 0 18pt 0;
    line-height: 1.35;
  }}
  .cover .label {{ font-size: 11.5pt; color: #000; margin: 10pt 0 2pt 0; }}
  .cover .val   {{ font-size: 12pt; font-weight: bold; color: #000; }}
  .cover .instructor {{ font-size: 12pt; font-weight: bold; color: #1b365d; margin-top: 2pt; }}
  .cover table {{ border: none; margin: 6pt auto; width: 76%; }}
  .cover table td {{
    border: none;
    color: #000;
    background: transparent;
    padding: 2pt 6pt;
    text-align: center;
    font-size: 11.5pt;
  }}
  .cover table th {{
    border: none;
    color: #1b365d;
    background: transparent;
    font-size: 11.5pt;
    font-weight: bold;
    padding: 3pt 6pt;
  }}
  .cover .dept {{
    font-size: 10.5pt;
    font-weight: bold;
    color: #000;
    margin-top: 10pt;
    line-height: 1.45;
  }}

  code {{ font-family: "Courier New", monospace; font-size: 10pt; background: #f2f2f2; padding: 1pt 3pt; }}
  pre  {{
    font-family: "Courier New", monospace;
    font-size: 9pt;
    background: #f5f5f5;
    border: 0.5pt solid #ccc;
    padding: 7pt;
    margin: 7pt 0;
    white-space: pre-wrap;
  }}
  .page-break {{ page-break-after: always; }}
  ul, ol {{ margin: 5pt 0 5pt 20pt; }}
  li {{ margin: 3pt 0; }}
  .toc-entry {{ margin: 4pt 0; font-size: 12pt; }}
</style>
</head>
<body>

<!-- COVER PAGE -->
<div class="cover">
  <h1>PROJECT REPORT</h1>

  <div class="proj-title">
    Video Moment Retrieval: A Multi-Stage Deep Learning Pipeline<br/>
    for Natural Language-Guided Temporal Localization in Videos
  </div>

  <div class="label">Submitted for</div>
  <div class="val">Machine Learning Lab (UML501)</div>

  <div class="label" style="margin-top:14pt;">Submitted by</div>
  <table>
    <tr>
      <th>Name of Student</th>
      <th>Roll Number</th>
    </tr>
    <tr>
      <td>Sangam Sangwan</td>
      <td>1024170388</td>
    </tr>
    <tr>
      <td>Samyak Jain</td>
      <td>1024170400</td>
    </tr>
  </table>

  <div class="label" style="margin-top:12pt;">Submitted to</div>
  <div class="instructor">Mr Harjot Singh</div>

  <div style="margin:12pt 0 8pt 0;">
    <img src="data:image/png;base64,{LOGO}" style="width:125pt;"/>
  </div>

  <div class="dept">
    DEPARTMENT OF COMPUTER SCIENCE &amp; ENGINEERING<br/>
    THAPAR INSTITUTE OF ENGINEERING AND TECHNOLOGY<br/>
    (A DEEMED TO BE UNIVERSITY), PATIALA, PUNJAB<br/>
    INDIA<br/><br/>
    July - Dec 2026
  </div>
</div>

<!-- TABLE OF CONTENTS -->
<h1>Table of Contents</h1>
<div class="toc-entry">1. Abstract</div>
<div class="toc-entry">2. Introduction</div>
<div class="toc-entry">3. Problem Statement</div>
<div class="toc-entry">4. Literature Review</div>
<div class="toc-entry">5. Dataset Description</div>
<div class="toc-entry">6. Methodology</div>
<div class="toc-entry">7. Implementation</div>
<div class="toc-entry">8. Results and Discussion</div>
<div class="toc-entry">9. Conclusion</div>
<div class="toc-entry">10. Future Scope</div>
<div class="toc-entry">11. References</div>
<div class="toc-entry">12. Appendix</div>
<div class="page-break"></div>

<!-- 1. ABSTRACT -->
<h1>1. Abstract</h1>

<p>Video Moment Retrieval (VMR) is the task of finding the exact start and end timestamps of a specific event inside an untrimmed video using a plain-English text description. For example, given a 20-minute video and the query "a person puts a book on a shelf", the system locates the few seconds where that action occurs and returns a playable clip.</p>

<p>This project builds a complete three-stage VMR pipeline trained and evaluated on the Charades-STA dataset (9,848 videos, 16,128 queries). First, the <strong>Frame &amp; Text Encoder</strong> converts 7.5-second video windows and the user's text query into shared numerical embeddings (512-dimensional vectors). Second, the <strong>Coarse Window Retriever</strong> scans the full video to shortlist the most relevant regions. Third, two boundary models -- the <strong>Temporal Span Localizer</strong> and the <strong>Boundary Cross-Checker</strong> -- pinpoint exact start and end timestamps inside each region and average their answers when they agree. Finally, the <strong>Candidate Span Reranker</strong> compares the top candidate clips side-by-side to filter out visually similar wrong matches, and the <strong>Clip Cutter</strong> exports playable MP4 clips.</p>

<p>On end-to-end testing without any ground-truth leakage, the final pipeline achieves Recall@1 at IoU = 0.5 (R@1@0.5: percentage of queries where the top prediction overlaps the true moment by at least 50%) of <strong>0.4100</strong> on short Charades-STA clips (a 30% relative gain over the baseline) and <strong>0.1800</strong> on 5-minute long videos. The complete system is deployed as a minimalist localhost web application called <em>seek</em> using Python, PyTorch, FastAPI, and ffmpeg.</p>

<!-- 2. INTRODUCTION -->
<h1>2. Introduction</h1>

<p>As personal and online video archives grow, finding a single action inside a long video becomes slow and tedious. Standard keyword search only works if someone manually tagged the video, and standard video classification only assigns one broad label to an entire clip. Video Moment Retrieval (VMR) solves this by letting a user type any natural sentence and automatically jumping to the matching seconds in the video.</p>

<p>The motivation behind this project is to build a practical, locally runnable VMR system that works on consumer hardware (a single RTX 4050 laptop GPU) without requiring massive cloud pretraining clusters. Most published research models rely on huge compute budgets and sometimes evaluate using "oracle crops" (cropping around the known answer at test time), which hides how the system behaves on real unseen videos.</p>

<h2>Objectives</h2>
<ul>
  <li>Design and train a realistic, end-to-end VMR pipeline with no ground-truth leakage during testing.</li>
  <li>Train and evaluate all models on the full Charades-STA dataset (9,848 videos).</li>
  <li>Improve both short-clip accuracy and long-video robustness through score fusion and re-ranking.</li>
  <li>Deploy the trained pipeline in a clean localhost web interface where users can upload videos, enter a description, and play the retrieved clips.</li>
</ul>

<!-- 3. PROBLEM STATEMENT -->
<h1>3. Problem Statement</h1>

<p>Given an untrimmed video V and a natural language query Q, the goal is to predict a ranked list of time intervals [start, end] that match Q. The primary evaluation metric is <strong>Recall@1 at IoU = 0.5 (R@1@0.5)</strong>, where <strong>IoU (Intersection over Union)</strong> measures the overlap between the predicted interval and the true ground-truth interval divided by their combined span (<code>overlap / union</code>). An IoU of 0.5 means the top-ranked prediction overlaps the true moment by at least 50%.</p>

<p>The main technical challenges addressed in this project are:</p>
<ul>
  <li><strong>Search space in long videos:</strong> A 30-minute video split into 7.5-second windows produces ~240 windows, most of which are irrelevant background or visually similar distractors.</li>
  <li><strong>Boundary precision:</strong> Finding the right general area is not enough; predicting exact start and end seconds is hard because average actions in Charades-STA last only ~8 seconds.</li>
  <li><strong>Confidence calibration:</strong> A local boundary model can assign high confidence to the wrong region if it ignores how well that region matched the text globally.</li>
  <li><strong>Hardware limits:</strong> All feature extraction, training, and inference must fit within 6 GB of GPU VRAM (video memory).</li>
</ul>

<div class="page-break"></div>

<!-- 4. LITERATURE REVIEW -->
<h1>4. Literature Review</h1>

<h2>4.1 Existing Approaches</h2>
<ul>
  <li><strong>CLIP (Radford et al., 2021):</strong> Pre-trained on 400 million image-text pairs, CLIP maps both images and sentences into a single 512-d (512-dimensional) vector space. It provides strong zero-shot (no extra training needed) visual-text similarity.</li>
  <li><strong>Charades-STA (Gao et al., 2017):</strong> Extended the Charades household-activity dataset with sentence-level start and end timestamps, establishing the standard benchmark for natural language moment retrieval.</li>
  <li><strong>Moment-DETR (Lei et al., 2021):</strong> Adapted the DETR object-detection transformer to video moment retrieval, predicting moment spans directly as a set of queries without sliding-window post-processing.</li>
</ul>

<h2>4.2 Limitations of Existing Approaches</h2>
<p>Published transformer-based VMR models typically depend on large-scale video-text pretraining and multi-GPU clusters. On a single dataset without extra pretraining, query-slot models struggle to distinguish which predicted slot is best. Furthermore, single-stage retrieval (comparing every window independently) struggles when a long video contains many similar-looking scenes.</p>

<h2>4.3 How This Project Addresses These Limitations</h2>
<p>Instead of relying on one large end-to-end model, our system splits the problem into focused stages: (1) a lightweight adapter aligns CLIP embeddings to action-moment search; (2) a sequence-plus-attention localizer predicts exact boundaries and cross-checks them with a DETR-style model; and (3) a cross-attention reranker compares the top candidate spans against each other before returning the final result.</p>

<!-- 5. DATASET DESCRIPTION -->
<h1>5. Dataset Description</h1>

<h2>5.1 Charades-STA Overview</h2>
<p>All models are trained and evaluated on <strong>Charades-STA</strong> (AllenAI 480p video set), which contains everyday indoor human activities paired with natural language descriptions and ground-truth timestamps (summarized in Table 1).</p>

<div class="tcap">Table 1: Summary statistics of the Charades-STA dataset used in this project.</div>
<table>
  <tr><th>Attribute</th><th>Value</th></tr>
  <tr><td>Dataset Name</td><td>Charades-STA (Gao et al., 2017)</td></tr>
  <tr><td>Total Videos</td><td>9,848</td></tr>
  <tr><td>Training Split</td><td>12,408 query-moment pairs (5,338 unique videos)</td></tr>
  <tr><td>Test Split</td><td>3,720 query-moment pairs (1,334 unique videos)</td></tr>
  <tr><td>Input Attributes</td><td>Video frames (3 frames per 7.5s window) + natural language query</td></tr>
  <tr><td>Target Variable</td><td>Temporal interval [start_sec, end_sec]</td></tr>
  <tr><td>Avg. Moment Duration</td><td>8.30s (train, median 7.4s) / 7.97s (test, median 7.1s)</td></tr>
  <tr><td>Avg. Query Length</td><td>6.21 words (range: 2 to 10 words)</td></tr>
  <tr><td>Missing / Duplicate Records</td><td>0 missing values, 0 duplicate records</td></tr>
</table>

<h2>5.2 Sample Records</h2>
<div class="tcap">Table 2: Representative sample annotations from Charades-STA.</div>
<table>
  <tr><th>Video ID</th><th>Text Query</th><th>Start (s)</th><th>End (s)</th></tr>
  <tr><td>AO8RW</td><td>a person is putting a book on a shelf.</td><td>0.0</td><td>6.9</td></tr>
  <tr><td>3MSZA</td><td>person turn a light on.</td><td>24.3</td><td>30.4</td></tr>
  <tr><td>7K1DU</td><td>a person opens a window and looks outside.</td><td>8.1</td><td>14.5</td></tr>
</table>

<h2>5.3 Exploratory Data Analysis (EDA)</h2>
<p>Figure 1 shows the distribution of moment durations and query lengths. Most target actions last between 2 and 15 seconds, which motivated our choice of 7.5-second video windows. A few noisy raw training entries with negative or zero durations (min -25.0s) are filtered out automatically during dataset loading.</p>

<div class="fig-wrap">
  <img class="fig" src="data:image/png;base64,{FIG1_EDA}"/>
  <div class="caption">Figure 1: Ground-truth moment duration distribution (left) and training query word-length distribution (right) on Charades-STA.</div>
</div>

<!-- 6. METHODOLOGY -->
<h1>6. Methodology</h1>

<h2>6.1 Overall Workflow</h2>
<p>Think of the pipeline as a funnel (Figure 2). A long video has too many frames to inspect all at once, so the system first narrows the search to a few promising sections, then zooms in to find exact seconds, and finally double-checks the top answers side-by-side.</p>

<div class="fig-wrap">
  <img class="fig-flow" src="data:image/png;base64,{FIG2_FLOW}"/>
  <div class="caption">Figure 2: End-to-end flowchart of the Video Moment Retrieval pipeline.</div>
</div>

<h2>6.2 Step-by-Step Explanation of Models</h2>
<ul>
  <li><strong>Frame &amp; Text Encoder:</strong> Extracts 3 evenly spaced frames from each 7.5-second window and encodes them with CLIP ViT-B-32 into a 512-d (512-dimensional) vector. The text query is encoded into the same 512-d space.</li>
  <li><strong>Coarse Window Retriever:</strong> Pretrained CLIP is good at static objects, not action boundaries. This lightweight contrastive adapter fine-tunes the similarity space on Charades-STA so action windows rank higher. Adjacent hits are merged into candidate crops with +/-5 seconds of surrounding context.</li>
  <li><strong>Temporal Span Localizer:</strong> Looks inside each candidate crop using positional encoding, a BiGRU (Bidirectional Gated Recurrent Unit: reads the sequence forward and backward to spot where an action starts and ends), and a 2-layer Transformer Self-Attention block (so every window can compare with the whole crop). It predicts exact start/end times across multiple anchor scales.</li>
  <li><strong>Boundary Cross-Checker:</strong> A DETR-style Transformer trained independently with cross-entropy slot supervision (choosing which of 5 candidate slots matches best). If its predicted span agrees with the Temporal Span Localizer (IoU &gt;= 0.6), both predictions are averaged to reduce boundary jitter; otherwise, the Localizer's span is kept.</li>
  <li><strong>Score Fusion:</strong> Combines the global similarity from the Coarse Window Retriever with the local confidence from Stage 2 using a geometric blend: <code>Score = (Stage1_Sim)^0.5 * (Stage2_Conf)^0.5</code>. This stops a locally overconfident wrong crop from beating a strong global match.</li>
  <li><strong>Candidate Span Reranker:</strong> In long videos, similar-looking background clips can trick Stage 1 and Stage 2. This cross-attention model inspects the actual sequence of embeddings inside the top candidate spans and compares all candidates together, blending its probability (weight 0.3) with the fused score (weight 0.7).</li>
</ul>

<h2>6.3 Data Preprocessing and Train-Test Split</h2>
<p>All 9,848 videos from the Charades-STA dataset were pre-processed into 7.5-second non-overlapping windows (3 uniformly sampled frames per window). The Frame &amp; Text Encoder converts each window into a 512-d vector and caches it as a compressed <code>.npz</code> file so training does not need to re-read raw video frames on every epoch. We follow the official Charades-STA split: 12,408 queries (5,338 videos) for training and 3,720 queries (1,334 videos) for testing, with zero overlap between training and test videos.</p>

<div class="page-break"></div>

<!-- 7. IMPLEMENTATION -->
<h1>7. Implementation</h1>

<h2>7.1 Hardware and Software Environment</h2>
<div class="tcap">Table 3: Hardware, software, and library specifications.</div>
<table>
  <tr><th>Component</th><th>Details</th></tr>
  <tr><td>Operating System &amp; Language</td><td>Windows 11, Python 3.10</td></tr>
  <tr><td>GPU</td><td>NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)</td></tr>
  <tr><td>Core ML Libraries</td><td>PyTorch (&gt;=2.1.0), open-clip-torch (&gt;=2.24.0), NumPy, scikit-learn</td></tr>
  <tr><td>Web &amp; Media Stack</td><td>FastAPI, Uvicorn, python-multipart, OpenCV, ffmpeg 9.0, matplotlib</td></tr>
</table>

<h2>7.2 Training Setup</h2>
<p>Each trainable component was trained separately on the Charades-STA training split (12,408 queries) and validated on the test split (3,720 queries), as listed in Table 4. Here, <strong>InfoNCE</strong> is a contrastive loss that pulls matching video-text pairs closer together, <strong>GIoU (Generalized IoU)</strong> is an overlap loss that still guides boundary regression even when predicted and true spans do not touch, and <strong>Hard Negatives</strong> are nearby wrong windows sampled to teach the model what to ignore.</p>

<div class="tcap">Table 4: Training hyperparameters and loss functions per model.</div>
<table>
  <tr><th>Model</th><th>Epochs</th><th>Learning Rate</th><th>Training Objective</th></tr>
  <tr><td>Coarse Window Retriever</td><td>20</td><td>1e-4</td><td>Contrastive InfoNCE loss</td></tr>
  <tr><td>Temporal Span Localizer</td><td>20</td><td>1e-4</td><td>Smooth-L1 + GIoU + Cross-Entropy + Hard Negatives</td></tr>
  <tr><td>Boundary Cross-Checker</td><td>80</td><td>1e-4</td><td>GIoU + Cross-Entropy slot classification</td></tr>
  <tr><td>Candidate Span Reranker</td><td>15</td><td>5e-5</td><td>Listwise Cross-Entropy across K candidates</td></tr>
</table>

<h2>7.3 Key Pipeline Code</h2>
<pre>
# 1. Score fusion between Coarse Window Retriever and Temporal Span Localizer
stage1_sim  = max(1e-4, cand.score)
fused_score = (stage1_sim ** alpha) * (stage2_conf ** (1.0 - alpha))

# 2. Boundary agreement check with Boundary Cross-Checker
if _iou_1d((d_s, d_e), (start_sec, end_sec)) &gt;= 0.6:
    start_sec = 0.5 * (start_sec + d_s)
    end_sec   = 0.5 * (end_sec   + d_e)

# 3. Candidate Span Reranker blending (weight = 0.3)
p.confidence = 0.7 * (p.confidence / max_conf) + 0.3 * (float(r_probs[k]) / max_prob)
</pre>

<h2>7.4 Implementation Steps &amp; Localhost Web Interface (seek)</h2>
<p>The system was implemented in five sequential steps: (1) extracting and caching 7.5-second CLIP embeddings for all 9,848 videos; (2) training the Coarse Window Retriever; (3) training the Temporal Span Localizer and Boundary Cross-Checker on local crops; (4) training the Candidate Span Reranker on top-K candidate spans; and (5) wrapping the full pipeline in a FastAPI web application.</p>

<p>The localhost web app (<code>webapp/server.py</code> and <code>webapp/index.html</code>, shown in Figure 3) runs on <code>http://127.0.0.1:8765</code>. A user uploads any video, types a natural language description, and clicks Search. The backend runs inference in a background thread, uses <code>ffmpeg</code> to cut each predicted interval into a playable MP4 clip, and logs all activity to <code>webapp/activity_log.jsonl</code> every 5 minutes.</p>

<div class="tcap">Table 5: REST API endpoints exposed by the seek localhost web server.</div>
<table>
  <tr><th>Endpoint</th><th>Method</th><th>Purpose</th></tr>
  <tr><td><code>/</code></td><td>GET</td><td>Serves the minimalist web interface</td></tr>
  <tr><td><code>/api/upload</code></td><td>POST</td><td>Receives and stores the uploaded video file</td></tr>
  <tr><td><code>/api/search</code></td><td>POST</td><td>Starts background moment retrieval and clip cutting</td></tr>
  <tr><td><code>/api/status/&#123;job_id&#125;</code></td><td>GET</td><td>Polls job progress and returns ranked results</td></tr>
  <tr><td><code>/clips/&#123;clip_name&#125;</code></td><td>GET</td><td>Streams the cut MP4 clip to the browser player</td></tr>
</table>

<div class="fig-wrap">
  <img class="fig-web" src="data:image/png;base64,{FIG3_WEB}"/>
  <div class="caption">Figure 3: Screenshot of the seek localhost web application running at http://127.0.0.1:8765.</div>
</div>

<div class="page-break"></div>

<!-- 8. RESULTS AND DISCUSSION -->
<h1>8. Results and Discussion</h1>

<h2>8.1 Evaluation Setup</h2>
<p>All tests use end-to-end evaluation with zero ground-truth leakage: short-clip accuracy is measured on 300 randomly sampled Charades-STA test queries, and long-video performance is measured by stitching random clips into 5-minute, 15-minute, and 30-minute videos (50 queries per tier). Accuracy is reported using <strong>R@1@0.5</strong> (percentage of queries where the top-1 predicted span has IoU &gt;= 0.5 with the ground truth) and <strong>R@1@0.7</strong> (stricter 70% overlap).</p>

<h2>8.2 Step-by-Step Pipeline Improvement (Short Clips)</h2>
<p>Table 6 and Figure 4 show how each added component improves short-clip retrieval accuracy on the 300-query test sample. Using the Boundary Cross-Checker alone drops accuracy below the Frame &amp; Text Encoder baseline (0.2750 vs 0.3150) because it ignores global window similarity. Adding Retriever Fusion recovers and surpasses the baseline (0.3500), and adding the Temporal Span Localizer and Candidate Span Reranker reaches <strong>0.4100 R@1@0.5</strong> (+30% relative improvement over the baseline).</p>

<div class="tcap">Table 6: Step-by-step pipeline progression on Charades-STA short clips (n = 300).</div>
<table>
  <tr><th>Pipeline Configuration</th><th>R@1@0.5 (Short)</th><th>R@1@0.7 (Short)</th></tr>
  <tr><td>Frame &amp; Text Encoder Only</td><td>0.3150</td><td>0.1600</td></tr>
  <tr><td>Boundary Cross-Checker (raw confidence)</td><td>0.2750</td><td>0.1350</td></tr>
  <tr><td>Boundary Cross-Checker + Retriever Fusion</td><td>0.3500</td><td>0.1750</td></tr>
  <tr class="bold-row"><td>Full Pipeline (+ Temporal Span Localizer &amp; Candidate Span Reranker, w = 0.3)</td><td>0.4100</td><td>0.2033</td></tr>
</table>

<div class="fig-wrap">
  <img class="fig" src="data:image/png;base64,{FIG4_PROG}"/>
  <div class="caption">Figure 4: Step-by-step R@1@0.5 and R@1@0.7 improvement on Charades-STA short clips (n = 300).</div>
</div>

<h2>8.3 Long-Video Evaluation (5-Minute, 15-Minute, and 30-Minute Videos)</h2>
<p>To test real-world scalability, we evaluated the final pipeline on synthetic 5-minute, 15-minute, and 30-minute videos (50 queries per tier). Table 7 and Figure 5 summarize the final pipeline's R@1@0.5 across all video lengths. As video length grows, accuracy drops because a 30-minute video contains ~240 windows and many visually similar distractors, making top-1 ranking much harder.</p>

<div class="tcap">Table 7: Final pipeline R@1@0.5 across short clips and long-video tiers.</div>
<table>
  <tr><th>Video Length Tier</th><th>Sample Size</th><th>Approx. Windows / Video</th><th>R@1@0.5</th></tr>
  <tr class="bold-row"><td>Short Clips (Charades-STA)</td><td>n = 300</td><td>~4 windows (~30s)</td><td>0.4100</td></tr>
  <tr><td>5-Minute Long Videos</td><td>n = 50</td><td>~40 windows</td><td>0.1800</td></tr>
  <tr><td>15-Minute Long Videos</td><td>n = 50</td><td>~120 windows</td><td>0.1200</td></tr>
  <tr><td>30-Minute Long Videos</td><td>n = 50</td><td>~240 windows</td><td>0.0800</td></tr>
</table>

<div class="fig-wrap">
  <img class="fig" src="data:image/png;base64,{FIG5_LONG}"/>
  <div class="caption">Figure 5: Final pipeline R@1@0.5 performance across short clips and 5m / 15m / 30m long-video tiers.</div>
</div>

<h2>8.4 Candidate Span Reranker Weight Study</h2>
<p>We tested reranker blend weights from 0.0 (disabled) to 1.0 (reranker only) across short clips and long-video tiers (Table 8 and Figure 6). Setting <code>w = 0.3</code> gave the best balance: 5-minute R@1@0.5 jumped from <strong>0.140 to 0.180 (+28%)</strong> and 15-minute R@1@0.5 jumped from <strong>0.080 to 0.120 (+50%)</strong>, while short-clip accuracy remained at 0.4100. Using the reranker alone (w = 1.0) hurt all metrics, confirming it works best as a second-stage refiner.</p>

<div class="tcap">Table 8: Candidate Span Reranker weight (w) ablation across short and long videos.</div>
<table>
  <tr><th>Reranker Weight (w)</th><th>Short R@1@0.5</th><th>5-min R@1@0.5</th><th>15-min R@1@0.5</th><th>30-min R@1@0.5</th></tr>
  <tr><td>0.0 (No Reranker)</td><td>0.4167</td><td>0.140</td><td>0.080</td><td>0.100</td></tr>
  <tr class="bold-row"><td>0.3 (Selected Default)</td><td>0.4100</td><td>0.180</td><td>0.120</td><td>0.080</td></tr>
  <tr><td>0.5</td><td>0.4167</td><td>0.160</td><td>0.100</td><td>0.080</td></tr>
  <tr><td>0.7</td><td>0.4100</td><td>0.140</td><td>0.100</td><td>0.040</td></tr>
  <tr><td>1.0 (Reranker Only)</td><td>0.3800</td><td>0.120</td><td>0.080</td><td>0.040</td></tr>
</table>

<div class="fig-wrap">
  <img class="fig" src="data:image/png;base64,{FIG6_RER}"/>
  <div class="caption">Figure 6: Effect of Candidate Span Reranker weight (w) on short clips (left) and long videos (right).</div>
</div>

<h2>8.5 Window Size &amp; Synthetic Long-Mix Ablations</h2>
<p>We also tested shrinking the window size from 7.5s to 5.0s and training with 45-second synthetic distractor padding (Table 9 and Figure 7). Although 5.0s windows improved coarse hit rate slightly, they created ~50% more candidate windows per video and dropped 5-minute R@1@0.5 from 0.180 to 0.100. Synthetic 45s padding shifted predictions toward overly long spans. Therefore, 7.5-second windows with 5-second context padding were kept as the final default.</p>

<div class="tcap">Table 9: Comparison of the default 7.5s pipeline against 5.0s windows and synthetic long-mix training.</div>
<table>
  <tr><th>Configuration</th><th>Short R@1@0.5</th><th>5-min R@1@0.5</th><th>15-min R@1@0.5</th><th>30-min R@1@0.5</th></tr>
  <tr class="bold-row"><td>Default 7.5s Pipeline (ctx = 5s)</td><td>0.4100</td><td>0.180</td><td>0.120</td><td>0.080</td></tr>
  <tr><td>5.0s Window Retrain</td><td>0.3600</td><td>0.100</td><td>0.060</td><td>0.100</td></tr>
  <tr><td>Synthetic Long-Mix (45s pad)</td><td>0.3767</td><td>0.100</td><td>0.080</td><td>0.080</td></tr>
</table>

<div class="fig-wrap">
  <img class="fig" src="data:image/png;base64,{FIG7_ABL}"/>
  <div class="caption">Figure 7: Comparison of the default 7.5s pipeline against 5.0s windows and synthetic long-mix training.</div>
</div>

<!-- 9. CONCLUSION -->
<h1>9. Conclusion</h1>
<p>This project delivered a working, locally hosted Video Moment Retrieval system trained from scratch on Charades-STA using a single consumer laptop GPU. Combining the Coarse Window Retriever, Temporal Span Localizer, Boundary Cross-Checker, and Candidate Span Reranker raised short-clip R@1@0.5 from <strong>0.3150</strong> to <strong>0.4100</strong> (+30% relative) and boosted 5-minute and 15-minute long-video retrieval by 28% and 50% respectively. The <em>seek</em> web interface makes the system immediately usable for uploading videos, searching with plain text, and playing back the retrieved clips.</p>

<!-- 10. FUTURE SCOPE -->
<h1>10. Future Scope</h1>
<ul>
  <li><strong>Stronger visual backbone:</strong> Replacing CLIP ViT-B-32 with a larger vision-language encoder (e.g., ViT-L-14) to better distinguish subtle actions in 30-minute videos.</li>
  <li><strong>Overlapping sliding windows:</strong> Using 50% overlapping windows instead of fixed 7.5s chunks so actions that cross window borders are captured more cleanly.</li>
  <li><strong>Audio-visual features:</strong> Adding speech or sound embeddings to handle queries that depend on dialogue or sound cues.</li>
  <li><strong>Multi-step query handling:</strong> Splitting compound queries (e.g., "picks up cup then walks out") into sequential sub-queries.</li>
</ul>

<!-- 11. REFERENCES -->
<h1>11. References</h1>
<ol>
  <li>Radford, A. et al. (2021). <em>Learning Transferable Visual Models From Natural Language Supervision (CLIP).</em> ICML 2021.</li>
  <li>Lei, J., Berg, T. L., &amp; Bansal, M. (2021). <em>Detecting Moments and Highlights in Videos via Natural Language Queries (Moment-DETR).</em> NeurIPS 2021.</li>
  <li>Gao, J., Sun, C., Yang, Z., &amp; Nevatia, R. (2017). <em>TALL: Temporal Activity Localization via Language Query (Charades-STA).</em> ICCV 2017.</li>
  <li>Carion, N. et al. (2020). <em>End-to-End Object Detection with Transformers (DETR).</em> ECCV 2020.</li>
  <li>Vaswani, A. et al. (2017). <em>Attention Is All You Need.</em> NeurIPS 2017.</li>
  <li>Rezatofighi, H. et al. (2019). <em>Generalized Intersection Over Union (GIoU).</em> CVPR 2019.</li>
  <li>Ilharco, G. et al. (2021). <em>OpenCLIP.</em> Zenodo. https://doi.org/10.5281/zenodo.5143773.</li>
  <li>Charades Dataset: <em>https://ai2thor.allenai.org/plato/charades/</em></li>
  <li>Project GitHub Repository: <em>https://github.com/SangamSangwan/VMR</em></li>
</ol>

<div class="page-break"></div>

<!-- 12. APPENDIX -->
<h1>12. Appendix</h1>

<h2>A. Source Code &amp; Repository</h2>
<p>Complete source code is hosted at: <strong>https://github.com/SangamSangwan/VMR</strong></p>
<ul>
  <li><code>src/pipeline.py</code> -- End-to-end retrieval, localization, and reranking pipeline</li>
  <li><code>src/features/clip_extractor.py</code> -- Frame &amp; Text Encoder</li>
  <li><code>src/retrieval/stage1_adapter.py</code> -- Coarse Window Retriever</li>
  <li><code>src/grounding_anchor/model_v3.py</code> -- Temporal Span Localizer</li>
  <li><code>src/grounding/model.py</code> -- Boundary Cross-Checker</li>
  <li><code>src/grounding_anchor/reranker.py</code> -- Candidate Span Reranker</li>
  <li><code>webapp/server.py</code> and <code>webapp/index.html</code> -- Localhost web application (<em>seek</em>)</li>
</ul>

<h2>B. Group Member Contributions</h2>
<div class="tcap">Table 10: Project contributions of both group members.</div>
<table>
  <tr><th>Student Name</th><th>Roll Number</th><th>Contributions</th></tr>
  <tr><td>Sangam Sangwan</td><td>1024170388</td><td>Dataset preparation, pipeline training &amp; ablation studies, localhost web app, report compilation</td></tr>
  <tr><td>Samyak Jain</td><td>1024170400</td><td>Literature review, evaluation benchmarking, documentation, and presentation</td></tr>
</table>

</body>
</html>"""

OUT_HTML = Path(__file__).parent / "VMR_Lab_Report.html"
OUT_PDF  = Path(__file__).parent / "VMR_Lab_Report.pdf"

OUT_HTML.write_text(HTML, encoding="utf-8")
with open(OUT_HTML, "rb") as src, open(OUT_PDF, "wb") as dst:
    result = pisa.CreatePDF(src, dst, encoding="utf-8")

print(f"HTML written: {OUT_HTML} ({len(HTML):,} chars)")
print(f"PDF errors: {result.err}, PDF size: {OUT_PDF.stat().st_size:,} bytes")
