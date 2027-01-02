/* SpendWise backend API client. Surfaces clear, actionable errors for R-27. */

async function requestJson(url, options = {}) {
  let res;
  try {
    res = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
  } catch {
    throw new Error(
      "Could not reach the SpendWise API server. Check that FastAPI is running on port 8000 and retry."
    );
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const detail = data?.detail || `Server returned HTTP ${res.status}.`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

export const api = {
  health: () => requestJson("/api/health"),
  llmStatus: () => requestJson("/api/llm-status"),
  modelsSummary: () => requestJson("/api/models/summary"),
  samplePool: (preset = "standard") =>
    requestJson(`/api/sample-pool?price_preset=${encodeURIComponent(preset)}`),
  goalPlan: (payload) =>
    requestJson("/api/goal-plan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  creatorsDirectory: () => requestJson("/api/creators/directory"),
  trends: (category) =>
    requestJson(`/api/trends?category=${encodeURIComponent(category || "skincare sunscreen")}`),
};
