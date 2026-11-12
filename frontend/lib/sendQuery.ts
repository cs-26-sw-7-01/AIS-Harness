export async function sendQuery(prompt: string) {
  console.info("[query] sent", { prompt });

  const response = await fetch("http://localhost:8080/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });

  if (!response.ok) {
    const errorBody = await response.text();
    console.error("[query] backend request failed", {
      prompt,
      status: response.status,
      statusText: response.statusText,
      body: errorBody,
    });
    throw new Error(`HTTP error! status: ${response.status} ${errorBody}`);
  }
  const result = await response.json();
  console.info("[query]", {
    requestId: result.request_id,
    prompt,
    answer: result.answer,
    resultRows: Array.isArray(result.vessels) ? result.vessels.length : undefined,
  });
  return result;
}