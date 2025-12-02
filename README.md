## Kerala Ayurveda – RAG & Agentic Workflow Design

This document answers the assignment prompts (Parts A & B) and includes a short reflection.  
Assumption: the “Ayurveda content pack” (internal articles/notes/FAQs + product/treatment CSV) is **not** actually present in this repo, so all retrieval behavior and answers are reasoned/hypothetical but designed as if we had that corpus locally.

---

## Part A – Small RAG Design

### High-level RAG approach (concrete, not generic)

- **Document ingestion & normalization**

  - Parse all content into a unified schema: `{ doc_id, doc_type: "article" | "faq" | "product" | "treatment", title, sections: [{ section_id, heading, text }] }`.
  - From the CSV, create one document per product/treatment and normalize fields like `indications`, `contraindications`, `ingredients`, `dosage`, `usage_notes`.

- **Chunking strategy**

  - **Articles / long notes**
    - Chunk by **semantic sections** first (headings, subheadings, FAQ questions).
    - Within each section, use **sliding-window text chunks** of ~**400–600 tokens** with **~80–100 token overlap** to preserve context across boundaries.
  - **FAQs**
    - Treat **each Q&A pair as a single chunk** (even if short) to keep question–answer semantics intact.
    - Optionally add a second “extended context” chunk combining a FAQ plus its surrounding 1–2 related Q&As when they are in the same topic block.
  - **Products/Treatments (from CSV)**
    - For each row, create **field-aware mini-chunks**:
      - `"[ProductName] – indications: …"`, `"[ProductName] – contraindications: …"`, `"[ProductName] – dosage: …"`, etc.
    - Keep these small (100–250 tokens); each field-oriented chunk gets its own `section_id` so we can cite at field-level.

- **Metadata for every chunk**

  - Attach metadata: `{ doc_id, section_id, doc_type, title, tags: ["product", "dosha", ...], product_name?, treatment_name? }`.
  - Also store a short **section summary** (1–2 sentences) to help with hybrid retrieval and re-ranking.

- **Retrieval method**

  - Start with **hybrid retrieval (BM25 + dense embeddings)**:
    - **BM25** (or similar lexical) for precise matches on product/treatment names, Sanskrit terms, and clinical language.
    - **Embeddings** (e.g., `text-embedding-3-large` or equivalent) for semantic similarity, especially for paraphrases and conceptual questions (e.g., “oily skin” vs “Kapha/Pitta dominance”).
  - Combine via:
    - Retrieve top **40** candidates with BM25 and top **40** with embeddings, then **re-rank** with a small cross-encoder or LLM-based relevance scorer to select a final set.

- **Number of chunks to retrieve and pass to LLM**

  - Initial retrieval: ~**80** raw hits (40 BM25 + 40 embeddings).
  - Final context for LLM: **8–12 best chunks**, capped at ~2,000–3,000 tokens total.
  - Group by `doc_id` and **limit per-document** (e.g., max 3 chunks/doc) to avoid a single long note crowding out others.

- **Prompt construction for the LLM**

  - System message:
    - “You are an internal Kerala Ayurveda assistant. **Use only the provided context**. If the answer is not clearly supported by the context, say you don’t know and suggest asking an Ayurvedic doctor. Avoid adding new medical claims.”
  - Context block:
    - Include retrieved chunks as:
      - `【c1】 <chunk text> (doc: <title>, section: <heading/field>)`
      - `【c2】 …`
  - User message:
    - The original query, plus an explicit reminder: “Cite sources using the citation ids like 【c1】, 【c2】.”

- **Citation handling**

  - During generation, the LLM includes inline markers (e.g., “【c3】”) next to specific claims.
  - After generation, map `cX → { doc_id, section_id }` from the retrieval metadata.
  - Return both:
    - **Inline citations** in the answer text.
    - A **structured citation list**: `[ { doc_id, section_id, snippet? } ]`.

- **Safety and grounding**
  - Add a lightweight **post-check**:
    - If the answer contains strong medical recommendations (e.g., “must”, “always”, dosage) **without** any citations, either:
      - Ask the model to regenerate with stricter grounding, or
      - Attach a warning: “This information is not clearly supported by the internal corpus; please consult a qualified practitioner.”

---

### Function design – pseudo-code

Below is Python-style pseudo-code for:

```ts
answer_user_query(query: string) -> {
    answer: string,
    citations: [ { doc_id: string, section_id: string } ]
}
```

```python
from typing import List, Dict, Any

class Retriever:
    def retrieve(self, query: str, k_bm25: int = 40, k_embed: int = 40) -> List[Dict[str, Any]]:
        """
        Returns a list of candidate chunks:
        [
          {
            "chunk_id": "c1",
            "doc_id": "article_001",
            "section_id": "s3",
            "doc_title": "Triphala: Overview",
            "text": "...",
            "score": 0.87
          },
          ...
        ]
        """
        ...

def rerank(query: str, candidates: List[Dict[str, Any]], k_final: int = 12) -> List[Dict[str, Any]]:
    """
    Use a cross-encoder or LLM scoring to select the best k_final chunks.
    """
    ...

def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """
    Build a numbered context block that the LLM can cite with 【c1】, 【c2】, ...
    """
    lines = []
    for idx, ch in enumerate(chunks, start=1):
        cid = f"c{idx}"
        ch["citation_id"] = cid  # mutate to keep mapping
        header = f"【{cid}】 (doc: {ch['doc_title']}, section: {ch['section_id']})"
        lines.append(header + "\n" + ch["text"])
    return "\n\n".join(lines)

def build_prompt(query: str, context_block: str) -> List[Dict[str, str]]:
    system_msg = {
        "role": "system",
        "content": (
            "You are an internal assistant for Kerala Ayurveda.\n"
            "You MUST answer only based on the context provided.\n"
            "If the answer is not clearly supported, say you are not sure and suggest consulting an Ayurvedic doctor.\n"
            "Cite specific sources using the citation ids like 【c1】, 【c2】 whenever you make a factual claim."
        ),
    }
    user_msg = {
        "role": "user",
        "content": (
            f"User question: {query}\n\n"
            "Context:\n"
            f"{context_block}\n\n"
            "Answer the question in clear, patient-friendly language. "
            "Use inline citations like 【c1】 next to sentences that come from the context."
        ),
    }
    return [system_msg, user_msg]

def call_llm(messages: List[Dict[str, str]]) -> str:
    # Placeholder for actual LLM call
    ...

def extract_citations_from_answer(answer: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Parse patterns like '【c3】' from the answer, map them back to doc_id/section_id.
    """
    import re

    id_to_doc = {ch["citation_id"]: ch for ch in chunks if "citation_id" in ch}
    found_ids = set(re.findall(r"【(c\d+)】", answer))

    citations = []
    for cid in found_ids:
        ch = id_to_doc.get(cid)
        if not ch:
            continue
        citations.append(
            {
                "doc_id": ch["doc_id"],
                "section_id": ch["section_id"],
            }
        )
    return citations

def answer_user_query(query: str) -> Dict[str, Any]:
    retriever = Retriever()

    # 1) Retrieve candidates
    candidates = retriever.retrieve(query, k_bm25=40, k_embed=40)

    # 2) Rerank and select final context
    top_chunks = rerank(query, candidates, k_final=12)

    # 3) Build context and prompt
    context_block = build_context_block(top_chunks)
    messages = build_prompt(query, context_block)

    # 4) Call LLM
    raw_answer = call_llm(messages)

    # 5) Extract citations
    citations = extract_citations_from_answer(raw_answer, top_chunks)

    # 6) Optional: if no citations but answer is long / highly medical, either regenerate or flag
    if not citations:
        # In a real system, we might call the LLM again with a stronger instruction,
        # or tag this answer as "low-grounding" for human review.
        ...

    return {
        "answer": raw_answer,
        "citations": citations,
    }
```

---

### 2–3 example queries (hypothetical reasoning)

Because the actual content pack is not present, the specific documents/sections below are illustrative, named as they _would_ be in a realistic Kerala Ayurveda internal corpus.

#### Example 1 – Product benefits

- **User question**

  - “What are the key benefits of `Triphala Plus`?”

- **Expected retrieved documents/sections**

  - `doc_id="product_triphala_plus"` – product sheet from CSV:
    - `section_id="indications"` – “Supports digestion, gentle daily detox, bowel regularity…”
    - `section_id="benefits_summary"` – short marketing-oriented benefits.
  - `doc_id="article_digestive_health_triphala"` – internal article:
    - `section_id="triphala_benefits"` – discussion of traditional uses and mechanisms.
  - `doc_id="faq_triphala_usage"` – FAQ:
    - `section_id="q1"` – “What is Triphala used for?”

- **Sample answer (hypothetical)**

  - “Triphala Plus is primarily used to support healthy digestion and regular bowel movements.【c1】 It provides a gentle daily detoxification effect, helping to clear the digestive tract without causing dependence or harsh purgation.【c1】【c2】 Traditionally, Triphala is also used to balance all three doshas, with a particular focus on supporting Agni (digestive fire) and maintaining healthy elimination.【c2】【c3】 In daily use, it is often recommended for people who experience sluggish digestion, mild constipation, or a feeling of heaviness after meals, when appropriate for their constitution and under practitioner guidance.【c1】”

- **Potential failure mode**
  - The model might **over-generalize** and add benefits not present in the corpus (e.g., “improves vision” or “prevents cancer”) based on general web knowledge, which we **do not** want here.
  - Guardrail: the system message plus a post-check that flags any **strong disease-claim language** not explicitly supported by cited chunks.

#### Example 2 – Contraindications/precautions for a treatment

- **User question**

  - “Are there any contraindications or precautions for `Abhyanga` (full-body oil massage)?”

- **Expected retrieved documents/sections**

  - `doc_id="treatment_abhyanga"` – treatment protocol:
    - `section_id="contraindications"` – e.g., fever, acute infections, certain skin conditions, immediately after heavy meals, etc.
    - `section_id="precautions"` – e.g., light pressure in elderly, avoid very hot oil in Pitta-dominant conditions, etc.
  - `doc_id="faq_treatments"`:
    - `section_id="q_abhyanga_safe_for_pregnancy"` – pregnancy-related notes, or statement that a doctor should be consulted.
  - `doc_id="article_oil_therapies"`:
    - `section_id="abhyanga_risks"` – more discursive discussion.

- **Sample answer (hypothetical)**

  - “Abhyanga is generally a nourishing and calming therapy, but there are specific situations where it should be avoided or modified.【c1】 It is usually **not recommended** during acute fever, active infections, severe congestion, or immediately after heavy meals.【c1】 People with certain skin conditions, very high Pitta (heat, inflammation), or who are extremely weak or exhausted may require modified techniques or may be advised to postpone Abhyanga.【c1】【c3】 In pregnancy, postpartum, or in serious medical conditions, Abhyanga should only be done under the direct guidance of an Ayurvedic doctor or qualified physician.【c2】”

- **Potential failure mode**
  - If the corpus has **partial or inconsistent data** about pregnancy or chronic conditions, the model might:
    - Either **overstate safety** (“safe in all trimesters”) or **overstate risk** without backing.
  - Guardrail: enforce a pattern where, if the corpus is unclear, the answer must explicitly say:
    - “The internal material doesn’t provide clear guidance on X; please consult an Ayurvedic doctor.”

#### Example 3 – Multi-step lifestyle guidance

- **User question**

  - “What daily routine do you recommend for someone with predominantly Pitta dosha in a hot climate?”

- **Expected retrieved documents/sections**

  - `doc_id="article_daily_routine_dinacharya"`:
    - `section_id="pitta_routine"` – guidance on waking time, cooling practices, preferred foods.
  - `doc_id="article_pitta_management"`:
    - `section_id="lifestyle"` – rest, cooling activities, avoiding overwork, etc.
  - `doc_id="faq_dosha_questions"`:
    - `section_id="q_pitta_summer_tips"` – short tips.

- **Sample answer (hypothetical)**

  - “For a predominantly Pitta constitution in a hot climate, the focus is on maintaining coolness, moderation, and regularity.【c1】【c2】 Waking early, but not excessively before sunrise, followed by gentle practices like cooling pranayama and a lukewarm or cool shower can help settle Pitta.【c1】 During the day, emphasize light, cooling foods (such as sweet, bitter, and astringent tastes) and avoid excessive spicy, sour, or very salty items, especially at midday when heat is highest.【c1】【c2】 Plan regular breaks to avoid working in direct sun or under high stress for long periods, and choose calming activities like evening walks in cooler air.【c2】【c3】”

- **Potential failure mode**
  - This type of question encourages **creative expansion**: the model might add very specific, prescriptive routines (e.g., exact timings or recipes) that are _not_ in the corpus.
  - Guardrail: during evaluation or post-processing, **penalize or flag** answers that include:
    - Novel recipes, dosages, or very specific schedules **without multiple corroborating citations**.

---

## Part B – Agentic Workflow & Evaluation

We now design a small, agentic workflow that:

1. Takes a brief.
2. Generates an Ayurveda article.
3. Fact-checks it via RAG on the same corpus.
4. Runs a style/tone pass.
5. Produces a draft for human editors with citations and flags.

### 1) Agent / Step Graph (3–5 steps)

#### Step 1 – Brief Parser & Outline Agent

- **Role**

  - Normalize a free-text brief into a structured outline and constraints (target audience, length, focus on products/treatments, etc.).

- **Input → Output schema**

  - **Input JSON**
    ```json
    {
      "brief_text": "Write an article for wellness blog readers about the benefits and precautions of Abhyanga for working professionals.",
      "constraints": {
        "target_audience": "urban working professionals",
        "approx_length_words": 1200
      }
    }
    ```
  - **Output JSON**
    ```json
    {
      "parsed_brief": {
        "topic": "Abhyanga",
        "angle": "benefits and precautions for working professionals",
        "target_audience": "urban working professionals",
        "length_words": 1200
      },
      "outline": [
        { "id": "sec1", "title": "What is Abhyanga?" },
        { "id": "sec2", "title": "Key benefits for working professionals" },
        { "id": "sec3", "title": "Precautions and when to avoid Abhyanga" },
        {
          "id": "sec4",
          "title": "How to integrate Abhyanga into a busy schedule"
        }
      ]
    }
    ```

- **Likely failure mode**

  - The agent might misinterpret the brief (e.g., make it about general massage, or emphasize weight loss if not specified).

- **Guardrail / check**
  - Ensure the outline **echoes key phrases** from the brief (topic, audience, angle).
  - Simple rule-based validator: if the output’s `topic` is not lexically/semantically close to the brief’s keywords, flag for manual review.

#### Step 2 – Corpus-Guided Writer Agent (Draft Generator)

- **Role**

  - For each outline section, call the RAG system (from Part A) to gather context and draft the section text, **embedding citations**.

- **Input → Output schema**

  - **Input JSON**
    ```json
    {
      "parsed_brief": { "...": "..." },
      "outline": [{ "id": "sec1", "title": "What is Abhyanga?" }, "..."],
      "rag_config": {
        "max_chunks": 12
      }
    }
    ```
  - **Output JSON**
    ```json
    {
      "draft_sections": [
        {
          "id": "sec1",
          "title": "What is Abhyanga?",
          "body": "Abhyanga is a traditional Ayurvedic oil massage ...【c1】【c2】",
          "citations": [
            { "doc_id": "treatment_abhyanga", "section_id": "overview" },
            { "doc_id": "article_oil_therapies", "section_id": "abhyanga_intro" }
          ]
        },
        {
          "id": "sec2",
          "title": "Key benefits for working professionals",
          "body": "...",
          "citations": [ ... ]
        }
      ]
    }
    ```

- **Likely failure mode**

  - The agent may **hallucinate** novel benefits or safety claims not present in the retrieved context.

- **Guardrail / check**
  - Use a **secondary grounding check**:
    - For each sentence, ask an LLM: “Is this sentence fully supported by at least one cited chunk?” with the actual chunk text.
    - If any “no”/“unsure” appears, either:
      - Mark that sentence as “needs review,” or
      - Ask the writer agent to **regenerate that sentence only** with stricter instructions.

#### Step 3 – Fact-Checker Agent (RAG Verification Pass)

- **Role**

  - Re-read the entire draft and verify that each **claim with citations** is grounded, and that **uncited strong claims** are flagged.

- **Input → Output schema**

  - **Input JSON**
    ```json
    {
      "draft_sections": [ { "id": "sec1", "body": "...【c1】...", "citations": [ ... ] } ],
      "rag_config": { "max_chunks": 15 }
    }
    ```
  - **Output JSON**
    ```json
    {
      "fact_check_report": {
        "issues": [
          {
            "section_id": "sec2",
            "sentence": "Abhyanga can cure chronic migraine in all cases.",
            "issue_type": "unsupported_claim",
            "severity": "high",
            "notes": "No such statement found in internal corpus.",
            "suggested_fix": "Soften language and add 'may support' or remove claim."
          }
        ],
        "overall_status": "needs_revision" // or "pass"
      },
      "revised_draft_sections": [
        // Optionally, the fact-checker can propose a corrected version
      ]
    }
    ```

- **Likely failure mode**

  - The fact-checker may be **too lenient** (passing borderline claims) or too strict (rejecting acceptable generalizations).

- **Guardrail / check**
  - Start conservatively:
    - Any **disease-claim** (“treats”, “cures”, etc.) must have **2+ distinct citations** from clinical-style documents (`doc_type="treatment" | "article"`), or it’s flagged.
  - Have a simple ruleset on **trigger phrases** and tie that to stricter thresholds.

#### Step 4 – Tone & Style Editor Agent

- **Role**

  - Rewrite the fact-checked draft to align with Kerala Ayurveda’s brand voice, **without changing the factual content** or removing citations.

- **Input → Output schema**

  - **Input JSON**
    ```json
    {
      "draft_sections": [{ "id": "sec1", "body": "..." }],
      "style_guide": {
        "tone": "calm, trustworthy, compassionate",
        "reading_level": "upper high-school",
        "avoid": ["jargon without explanation", "overly salesy language"]
      }
    }
    ```
  - **Output JSON**
    ```json
    {
      "styled_draft_sections": [
        {
          "id": "sec1",
          "body": "Rewritten but fact-preserving version with citations intact.【c1】"
        }
      ],
      "style_notes": [
        {
          "section_id": "sec1",
          "note": "Simplified explanation of doshas for non-expert readers."
        }
      ]
    }
    ```

- **Likely failure mode**

  - The editor might accidentally **drop or move citations** so they no longer clearly correspond to the claims.

- **Guardrail / check**
  - Use a post-processing script:
    - Compare pre-edit vs post-edit `【cX】` markers.
    - If some are lost or moved to irrelevant sentences, either:
      - Re-run a constrained style edit instructing the model explicitly: “You may rephrase only inside sentences; keep the positions of all citation markers unchanged.”

#### Step 5 – Final Assembler & Exporter

- **Role**

  - Combine sections into a single article, attach global citation list, and export as Markdown/PDF for human editors.

- **Input → Output schema**

  - **Input JSON**
    ```json
    {
      "styled_draft_sections": [
        { "id": "sec1", "title": "...", "body": "..." },
        "..."
      ],
      "all_citations": [
        { "doc_id": "treatment_abhyanga", "section_id": "overview" },
        { "doc_id": "article_oil_therapies", "section_id": "abhyanga_intro" }
      ]
    }
    ```
  - **Output JSON**
    ```json
    {
      "article_markdown": "# Abhyanga for Working Professionals\n\n...",
      "citations": [
        {
          "doc_id": "treatment_abhyanga",
          "section_id": "overview",
          "human_label": "Abhyanga Treatment Protocol – Overview"
        }
      ]
    }
    ```

- **Likely failure mode**

  - Duplicate sections, inconsistent numbering, or missing global citations.

- **Guardrail / check**
  - Add a structural validator:
    - Ensure section order matches the outline.
    - Ensure every citation marker `【cX】` has a corresponding entry in the citation list.

---

### Minimal evaluation loop

- **Tiny golden set**

  - Create a **small curated set** of:
    - 10–15 user Q&A pairs (for the RAG-only system).
    - 5–8 briefs → expected article summaries (for the agentic workflow).
  - For each:
    - Store the **question/brief**, the **expected key points** (not necessarily full text), and a short description of what **“good”** looks like (e.g., “mentions at least 3 corpus-backed benefits of Abhyanga and clearly states contraindications with citations”).

- **What to score**

  - **Grounding / citation correctness**
    - Does each factual claim with a citation actually appear in the cited context? (manual or assisted LLM grading).
  - **Coverage of key points**
    - Are the core indications, contraindications, and usage notes present?
  - **Structure**
    - For articles: does the draft follow the outline? Are sections coherent and logically ordered?
  - **Tone & brand fit**
    - Does it feel trustworthy, non-alarmist, and non-salesy?

- **Metrics to track over time**
  - **Hallucination rate**:
    - % of evaluated answers/drafts with at least one unsupported medical claim.
  - **Citation quality**:
    - % of citations judged “correct and specific”.
  - **Coverage score**:
    - Average fraction of golden-set key points successfully mentioned.
  - **Editor acceptance rate**:
    - % of drafts that human editors accept with “no major changes”.
  - **Turnaround time / cost**:
    - Latency and cost per generated draft, to keep things practical for the Growth & Product team.

---

### Prioritisation for the first 2 weeks

- **What I would definitely ship (MVP)**

  - **Week 1**
    - A working **RAG-based internal Q&A tool**:
      - Ingest the Ayurveda content pack.
      - Implement the hybrid retriever, chunking, and the `answer_user_query` function.
      - Simple web UI: question box, answer panel, and **clickable citations** (doc name + section).
    - A **basic evaluation script**:
      - 10–15 golden questions with expected aspects, simple scoring for grounding and coverage.
  - **Week 2**
    - A **simple 3-step agentic article workflow**:
      - (1) Brief → Outline.
      - (2) Outline → Draft with RAG and citations.
      - (3) Fact-check pass with flags (even if basic).
    - A minimal, editor-facing **“Article Preview” UI**:
      - Show article, inlined citations, and a sidebar with “Fact-check issues”.
    - Basic metrics logging:
      - Store requests, retrieval sets, and editor feedback tags (“major changes needed” / “minor edits” / “good as-is”).

- **What I would explicitly postpone (and why)**
  - **Full multi-agent orchestration framework** (e.g., complex dynamic routing, tool-using agents):
    - Overkill for first 2 weeks; focus on a small, predictable pipeline.
  - **Advanced automatic style adaptation per channel** (e.g., separate tones for email, blog, in-app copy):
    - Start with one “brand voice”; expand once the core grounding is solid.
  - **Heavy-weight automatic claim extraction & formal medical-legal review**:
    - For an internal Growth/Product tool, we can start with LLM-based soft checks + human editor review.
  - **Large-scale offline evaluation harness with hundreds of test cases**:
    - Start with a tiny golden set and manual review before investing in scale.

---

## Step 2 – Short Reflection

- **Time spent**

  - Approximately **1.5–2 hours** end-to-end (reading the prompt, designing the RAG approach, the agentic workflow, and writing this README with code-style details).

- **Most interesting / unclear aspects**

  - **Interesting**:
    - Designing guardrails to keep Ayurveda content **strictly grounded** in a limited internal corpus while still being helpful to non-expert users.
    - Thinking about **field-level chunking** for product/treatment sheets to make contraindication queries more robust.
  - **Unclear / assumptions made**:
    - Exact **structure and size** of the Ayurveda content pack, especially whether treatment protocols are detailed or mostly marketing summaries.
    - How strict Kerala Ayurveda’s internal **medical-legal constraints** are on claims in Growth/Product content (I assumed we should be conservative and always recommend consultation for serious conditions).

- **AI tools used and how**
  - This README and the designs were produced using an AI coding/assistant tool (this system) as an **interactive drafting and structuring aid**.
  - The tool helped:
    - Structure the RAG design and pseudo-code.
    - Organize the agentic workflow into clear steps with schemas and failure modes.
    - Rephrase explanations concisely while keeping technical detail.

---

If you’d like, I can next:

- Add a small **Python skeleton** in this repo (`rag_demo/`) that implements the `answer_user_query` interface and a mock retriever, or
- Sketch a minimal **FastAPI or Streamlit** app to expose the Q&A tool and article generator to internal users.
