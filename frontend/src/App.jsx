import React, { useState } from "react";

export default function App() {
  const [pdf, setPdf] = useState(null);
  const [jsonFile, setJsonFile] = useState(null);
  const [comparison, setComparison] = useState("0");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);

  const handleRun = async () => {
    if (!pdf || !jsonFile) {
      alert("Please select both a PDF and a JSON file.");
      return;
    }

    setRunning(true);
    setResult(null);
    const form = new FormData();
    form.append("pdf", pdf);
    form.append("questions_json", jsonFile);
    form.append("comparison", comparison);

    try {
      const res = await fetch("http://localhost:8000/run", {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setResult({ error: String(e) });
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="min-h-screen p-6 flex flex-col gap-6 bg-gray-50">
      <h1 className="text-3xl font-bold text-center text-blue-700">
        🧠 RAG Runner
      </h1>

      <div className="grid gap-4 max-w-xl mx-auto">
        <label className="grid gap-2">
          <span className="font-medium">Source PDF</span>
          <input
            type="file"
            accept="application/pdf"
            onChange={(e) => setPdf(e.target.files?.[0] || null)}
          />
        </label>

        <label className="grid gap-2">
          <span className="font-medium">Questions JSON</span>
          <input
            type="file"
            accept="application/json"
            onChange={(e) => setJsonFile(e.target.files?.[0] || null)}
          />
        </label>

        <label className="grid gap-2">
          <span className="font-medium">Comparison Mode (COMPARISON env)</span>
          <select
            value={comparison}
            onChange={(e) => setComparison(e.target.value)}
          >
            <option value="0">0 — Batch run from JSON (default)</option>
            <option value="1">1 — Prompt for single question</option>
          </select>
        </label>

        <button
          onClick={handleRun}
          disabled={running}
          className="px-4 py-2 bg-blue-600 text-white rounded-lg shadow hover:bg-blue-700 disabled:opacity-50"
        >
          {running ? "Running..." : "Run"}
        </button>
      </div>

      {result && (
        <div className="grid gap-4 max-w-5xl mx-auto mt-6">
          {result.error && (
            <div className="p-3 rounded border border-red-400 bg-red-50">
              <strong>Error:</strong> {result.error}
            </div>
          )}

          {/* generate_vectors.py output */}
          {result.generate_vectors && (
            <div className="p-3 rounded border bg-white shadow">
              <h2 className="font-semibold text-lg text-blue-800">
                generate_vectors.py Output
              </h2>
              <p>Exit Code: {result.generate_vectors.returncode}</p>
              <details open>
                <summary className="cursor-pointer text-gray-700">
                  View Output
                </summary>
                <pre className="whitespace-pre-wrap text-sm bg-gray-100 p-2 rounded">
                  {result.generate_vectors.stdout || "No stdout"}
                </pre>
                <pre className="whitespace-pre-wrap text-sm bg-gray-100 p-2 rounded text-red-600">
                  {result.generate_vectors.stderr || ""}
                </pre>
              </details>
            </div>
          )}

          {/* chat_2.py output */}
          {result.chat_2 && (
            <div className="p-3 rounded border bg-white shadow">
              <h2 className="font-semibold text-lg text-green-800">
                chat_2.py Output
              </h2>
              <p>Exit Code: {result.chat_2.returncode}</p>
              <div
                className="whitespace-pre-wrap text-sm bg-black text-green-300 p-3 rounded h-[400px] overflow-y-auto font-mono"
                style={{ whiteSpace: "pre-wrap" }}
              >
                {result.chat_2.stdout || "No output."}
              </div>
              {result.chat_2.stderr && (
                <details>
                  <summary className="text-red-600 cursor-pointer">
                    View stderr
                  </summary>
                  <pre className="whitespace-pre-wrap text-sm text-red-600 bg-gray-100 p-2 rounded">
                    {result.chat_2.stderr}
                  </pre>
                </details>
              )}
            </div>
          )}

          <div className="flex gap-4 justify-center">
            <a
              href="http://localhost:8000/logs/chunking"
              target="_blank"
              rel="noreferrer"
              className="underline text-blue-600"
            >
              Download _chunking.log
            </a>
            <a
              href="http://localhost:8000/logs/chat"
              target="_blank"
              rel="noreferrer"
              className="underline text-green-600"
            >
              Download _chat_2.log
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
