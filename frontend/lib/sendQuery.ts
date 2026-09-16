const fallbackResponse = {
  vessels: [
    {
      MMSI: "219000123",
      Latitude: 56.99,
      Longitude: 10.2,
      Name: "Ship A540",
      SOG: 8.4,
      COG: 124.6,
      Cargo: "bananas",
    },
    {
      MMSI: "219000456",
      Latitude: 56.98,
    Longitude: 10.3,
      Name: "Ship B540",
      SOG: 7.2,
      COG: 180.0,
      Cargo: "oranges",
    },
  ],
};

export async function sendQuery(prompt: string) {
  try {
    const response = await fetch("http://localhost:8080/replace", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt }),
    });

    if (!response.ok) return fallbackResponse;
    return response.json();
  } catch {
    return fallbackResponse;
  }
}