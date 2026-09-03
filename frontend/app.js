/**
 * MatchForge Frontend Application Logic
 * Integrates with FastAPI /match, /health, and /api/config endpoints.
 */

document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const jdTextInput = document.getElementById("jdTextInput");
  const jdCharCount = document.getElementById("jdCharCount");
  const jdFileInput = document.getElementById("jdFileInput");
  const jdChosenFileName = document.getElementById("jdChosenFileName");
  const jdDropzone = document.getElementById("jdDropzone");

  const resumesFileInput = document.getElementById("resumesFileInput");
  const resumesDropzone = document.getElementById("resumesDropzone");
  const selectedFilesList = document.getElementById("selectedFilesList");

  const runMatchBtn = document.getElementById("runMatchBtn");
  const loadSampleBtn = document.getElementById("loadSampleBtn");
  const systemStatusText = document.getElementById("systemStatusText");

  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const resultsContainer = document.getElementById("resultsContainer");
  const resultsStats = document.getElementById("resultsStats");
  const statEvaluated = document.getElementById("statEvaluated");
  const statPassed = document.getElementById("statPassed");

  // State
  let uploadedResumes = [];
  let chosenJdFile = null;

  // Sample JD text for quick testing
  const SAMPLE_JD = `Job Title: Senior NLP / Machine Learning Engineer
Company: AI Innovations Corp
Location: Remote

About the Role:
We are looking for an experienced NLP / Machine Learning Engineer to build state-of-the-art information extraction and semantic retrieval systems.

Required Qualifications:
- 4+ years of professional experience in Python and deep learning frameworks (PyTorch or TensorFlow).
- Strong background in Natural Language Processing (NLP), transformer architectures (BERT, RoBERTa, GPT), and sentence embeddings.
- Hands-on experience building and deploying RESTful ML APIs with FastAPI or Flask.
- Experience with Docker, CI/CD pipelines, and cloud environments (AWS, GCP, or Azure).
- Bachelor's or Master's degree in Computer Science, Data Science, Computational Linguistics, or related discipline.

Preferred Qualifications:
- Experience with vector databases (Pinecone, Qdrant, Milvus, or FAISS).
- Familiarity with cross-encoders and LLM fine-tuning techniques (LoRA, QLoRA).
- Contributions to open-source ML libraries or publications in NLP conferences.`;

  // 1. Health check on load
  async function checkApiHealth() {
    try {
      const res = await fetch("/health");
      if (res.ok) {
        const data = await res.json();
        systemStatusText.textContent = `API Ready (v${data.version})`;
      } else {
        systemStatusText.textContent = "API Degraded";
      }
    } catch (err) {
      systemStatusText.textContent = "Backend Offline";
      console.warn("Health check error:", err);
    }
  }
  checkApiHealth();

  // 2. Character counter for JD Textarea
  jdTextInput.addEventListener("input", () => {
    jdCharCount.textContent = `${jdTextInput.value.length} characters`;
  });

  // 3. Load Sample JD Button
  loadSampleBtn.addEventListener("click", () => {
    jdTextInput.value = SAMPLE_JD;
    jdCharCount.textContent = `${jdTextInput.value.length} characters`;
  });

  // 4. JD File Selection
  jdFileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      chosenJdFile = e.target.files[0];
      jdChosenFileName.textContent = `Loaded: ${chosenJdFile.name} (${(chosenJdFile.size / 1024).toFixed(1)} KB)`;
    }
  });

  // 5. Resume Batch Selection
  resumesFileInput.addEventListener("change", (e) => {
    addResumes(Array.from(e.target.files));
  });

  // Drag & drop handlers for resumes
  ["dragenter", "dragover"].forEach((eventName) => {
    resumesDropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      resumesDropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    resumesDropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      resumesDropzone.classList.remove("dragover");
    });
  });

  resumesDropzone.addEventListener("drop", (e) => {
    const files = Array.from(e.dataTransfer.files);
    addResumes(files);
  });

  function addResumes(files) {
    for (const file of files) {
      // Prevent duplicates by filename
      if (!uploadedResumes.some((r) => r.name === file.name)) {
        uploadedResumes.push(file);
      }
    }
    renderSelectedFiles();
  }

  function renderSelectedFiles() {
    selectedFilesList.innerHTML = "";
    uploadedResumes.forEach((file, index) => {
      const tag = document.createElement("div");
      tag.className = "file-tag";
      tag.innerHTML = `
        <span>${file.name} <small style="color: var(--text-muted)">(${(file.size / 1024).toFixed(1)} KB)</small></span>
        <span class="file-tag-remove" data-index="${index}">&times;</span>
      `;
      selectedFilesList.appendChild(tag);
    });

    // Add remove listeners
    document.querySelectorAll(".file-tag-remove").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const idx = parseInt(e.target.getAttribute("data-index"), 10);
        uploadedResumes.splice(idx, 1);
        renderSelectedFiles();
      });
    });
  }

  // 6. Submit Matching Request
  runMatchBtn.addEventListener("click", async () => {
    const jdText = jdTextInput.value.trim();

    if (!jdText && !chosenJdFile) {
      alert("Please enter Job Description text or upload a JD file.");
      return;
    }

    if (uploadedResumes.length === 0) {
      alert("Please select at least one resume file to screen.");
      return;
    }

    // UI state: loading
    emptyState.style.display = "none";
    resultsContainer.style.display = "none";
    resultsStats.style.display = "none";
    loadingState.style.display = "flex";
    runMatchBtn.disabled = true;

    try {
      const formData = new FormData();
      if (jdText) {
        formData.append("jd_text", jdText);
      }
      if (chosenJdFile) {
        formData.append("jd_file", chosenJdFile);
      }

      uploadedResumes.forEach((file) => {
        formData.append("resumes", file);
      });

      const response = await fetch("/match", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || "Failed to process match screening.");
      }

      const matchData = await response.json();
      renderResults(matchData);
    } catch (err) {
      console.error(err);
      alert(`Error during screening: ${err.message}`);
      emptyState.style.display = "flex";
    } finally {
      loadingState.style.display = "none";
      runMatchBtn.disabled = false;
    }
  });

  // 7. Render Screening Results & Accordions
  function renderResults(data) {
    resultsContainer.innerHTML = "";
    resultsStats.style.display = "flex";
    statEvaluated.textContent = `${data.total_candidates_evaluated} Evaluated`;
    statPassed.textContent = `${data.candidates_passed_hard_constraints} Passed Constraints`;

    if (!data.results || data.results.length === 0) {
      emptyState.style.display = "flex";
      return;
    }

    resultsContainer.style.display = "flex";

    data.results.forEach((cand, idx) => {
      const card = document.createElement("div");
      card.className = `candidate-card ${cand.passed_hard_constraints ? "passed" : "failed"}`;
      
      const compScorePct = (cand.composite_score * 100).toFixed(1);
      const semScorePct = (cand.sub_scores.semantic_similarity_score * 100).toFixed(0);
      const skillScorePct = (cand.sub_scores.skills_match_score * 100).toFixed(0);
      const expScorePct = (cand.sub_scores.experience_match_score * 100).toFixed(0);
      const eduScorePct = (cand.sub_scores.education_match_score * 100).toFixed(0);

      // Card Header
      card.innerHTML = `
        <div class="card-summary">
          <div class="card-left">
            <div class="rank-badge ${cand.rank === 1 ? "top-1" : ""}">${cand.rank}</div>
            <div class="candidate-meta">
              <h4>${cand.filename || cand.candidate_id}</h4>
              <span>${cand.passed_hard_constraints ? '<strong style="color: var(--color-success)">✓ Passed Hard Constraints</strong>' : '<strong style="color: var(--color-danger)">✗ Failed Hard Constraints</strong>'}</span>
            </div>
          </div>
          <div class="card-right">
            <div class="score-display">
              <div class="score-value">${compScorePct}%</div>
              <div class="score-label">Match Score</div>
            </div>
            <div class="expand-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="6 9 12 15 18 9"></polyline>
              </svg>
            </div>
          </div>
        </div>

        <div class="card-details">
          <!-- Sub-score Gauges -->
          <div class="details-grid">
            <div class="subscore-box">
              <div class="subscore-title">Semantic Similarity</div>
              <div class="subscore-val">${semScorePct}%</div>
              <div class="progress-bar-bg"><div class="progress-bar-fill" style="width: ${semScorePct}%;"></div></div>
            </div>
            <div class="subscore-box">
              <div class="subscore-title">Skills Overlap</div>
              <div class="subscore-val">${skillScorePct}%</div>
              <div class="progress-bar-bg"><div class="progress-bar-fill" style="width: ${skillScorePct}%; background: var(--color-info);"></div></div>
            </div>
            <div class="subscore-box">
              <div class="subscore-title">Experience Fit</div>
              <div class="subscore-val">${expScorePct}%</div>
              <div class="progress-bar-bg"><div class="progress-bar-fill" style="width: ${expScorePct}%; background: var(--color-success);"></div></div>
            </div>
            <div class="subscore-box">
              <div class="subscore-title">Education Match</div>
              <div class="subscore-val">${eduScorePct}%</div>
              <div class="progress-bar-bg"><div class="progress-bar-fill" style="width: ${eduScorePct}%; background: #a855f7;"></div></div>
            </div>
          </div>

          <!-- Explanation Summary -->
          ${cand.explanation_summary ? `
            <div class="explanation-banner">
              <strong>Evaluation Summary:</strong> ${cand.explanation_summary}
            </div>
          ` : ""}

          <!-- Extracted & Matched Skills Pills -->
          <div class="skills-pill-group">
            <div class="section-subheading">Matched Skills</div>
            <div class="pills-wrap">
              ${(cand.matched_skills && cand.matched_skills.length > 0)
                ? cand.matched_skills.map((s) => `<span class="skill-pill matched">${s}</span>`).join("")
                : '<span style="font-size:0.75rem; color:var(--text-muted)">None matched yet</span>'}
            </div>
          </div>

          ${(cand.missing_skills && cand.missing_skills.length > 0) ? `
            <div class="skills-pill-group">
              <div class="section-subheading">Missing JD Skills</div>
              <div class="pills-wrap">
                ${cand.missing_skills.map((s) => `<span class="skill-pill missing">${s}</span>`).join("")}
              </div>
            </div>
          ` : ""}

          <!-- Detailed Requirements Alignment Table -->
          <div class="section-subheading" style="margin-top: 16px;">Per-Requirement Breakdown</div>
          <table class="req-table">
            <thead>
              <tr>
                <th style="width: 50%;">JD Requirement</th>
                <th style="width: 15%;">Status</th>
                <th style="width: 15%;">Similarity</th>
                <th style="width: 20%;">Best Match Evidence</th>
              </tr>
            </thead>
            <tbody>
              ${renderRequirementRows(cand)}
            </tbody>
          </table>
        </div>
      `;

      // Accordion Toggle
      const summaryHeader = card.querySelector(".card-summary");
      summaryHeader.addEventListener("click", () => {
        card.classList.toggle("expanded");
      });

      // Expand the first (top-ranked) candidate by default
      if (idx === 0) {
        card.classList.add("expanded");
      }

      resultsContainer.appendChild(card);
    });
  }

  function renderRequirementRows(candidate) {
    const allReqs = [...(candidate.matched_requirements || []), ...(candidate.missing_requirements || [])];
    if (allReqs.length === 0) {
      return '<tr><td colspan="4" style="color: var(--text-muted); text-align: center; padding: 12px;">Requirements alignment stub active. Implement Stage 4 pooling to see chunk matches.</td></tr>';
    }

    return allReqs
      .map(
        (r) => `
      <tr>
        <td>
          <div class="req-text">${r.requirement_text}</div>
          <span style="font-size: 0.7rem; color: ${r.is_required ? "var(--color-warning)" : "var(--color-info)"}">
            ${r.is_required ? "[Must-Have]" : "[Nice-to-Have]"}
          </span>
        </td>
        <td>
          <span class="req-status-tag ${r.matched ? "matched" : "missing"}">
            ${r.matched ? "✓ Matched" : "✗ Gap"}
          </span>
        </td>
        <td style="font-family: var(--font-mono);">${(r.similarity_score * 100).toFixed(1)}%</td>
        <td>
          <div class="req-evidence">${r.best_matching_chunk ? `"${r.best_matching_chunk}"` : "No supporting evidence chunk"}</div>
        </td>
      </tr>
    `
      )
      .join("");
  }
});
