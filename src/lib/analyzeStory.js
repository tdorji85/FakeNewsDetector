// Sends the story to the TF-IDF + Logistic Regression model served by ml/api.py.
export async function analyzeStory(story) {
  let response;
  try {
    response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: story }),
    });
  } catch {
    throw new Error("Could not reach the model server. Start it with: python ml/api.py");
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || "Could not reach the model server. Start it with: python ml/api.py");
  }

  return {
    ...data,
    // The model's labels are "fake" / "news"; the site shows "news" as "Truth".
    label: data.label === "fake" ? "Fake" : "Truth",
  };
}
