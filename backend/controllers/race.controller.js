const { spawn } = require("child_process");
const path = require("path");
const fs = require("fs");
const RaceHistory = require("../models/RaceHistory");

const PYTHON_SCRIPT = path.resolve(__dirname, "../../ml-engine/engine.py");
const PYTHON_BIN = process.env.PYTHON_PATH || "python3";

/**
 * POST /api/race/run
 * Runs the ML engine, streaming stderr (logs) via SSE-style chunked response.
 * Final JSON result arrives on stdout.
 */
const runRace = async (req, res) => {
  const uploadedFile = req.file;
  if (!uploadedFile) return res.status(400).json({ error: "No CSV file uploaded." });

  const { targetColumn, datasetName } = req.body;
  if (!targetColumn) {
    fs.unlinkSync(uploadedFile.path);
    return res.status(400).json({ error: "targetColumn is required." });
  }

  const csvPath = uploadedFile.path;
  const resolvedName = datasetName || uploadedFile.originalname;

  // Stream chunked JSON — each line is either a log or the final result
  res.setHeader("Content-Type", "application/x-ndjson");
  res.setHeader("Transfer-Encoding", "chunked");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("X-Accel-Buffering", "no");

  let stdoutData = "";
  const python = spawn(PYTHON_BIN, [PYTHON_SCRIPT, csvPath, targetColumn]);

  python.stdout.on("data", (chunk) => {
    stdoutData += chunk.toString();
  });

  python.stderr.on("data", (chunk) => {
    const lines = chunk.toString().split("\n").filter(Boolean);
    lines.forEach((line) => {
      if (line.startsWith("[LOG]")) {
        const msg = line.replace("[LOG] ", "").trim();
        res.write(JSON.stringify({ type: "log", message: msg }) + "\n");
      }
    });
  });

  python.on("close", async (code) => {
    try { fs.unlinkSync(csvPath); } catch (_) {}

    if (code !== 0 || !stdoutData.trim()) {
      res.write(JSON.stringify({ type: "error", error: "ML engine failed." }) + "\n");
      res.end();
      return;
    }

    let mlResult;
    try {
      mlResult = JSON.parse(stdoutData.trim());
    } catch (_) {
      res.write(JSON.stringify({ type: "error", error: "Failed to parse ML engine output." }) + "\n");
      res.end();
      return;
    }

    if (!mlResult.success) {
      res.write(JSON.stringify({ type: "error", error: mlResult.error || "ML engine error." }) + "\n");
      res.end();
      return;
    }

    // Persist to MongoDB
    try {
      const record = await RaceHistory.create({
        datasetName: resolvedName,
        rowCount: mlResult.rowCount,
        columnCount: mlResult.columnCount,
        featureCount: mlResult.featureCount,
        taskType: mlResult.taskType,
        targetColumn,
        metric: mlResult.metric,
        winner: mlResult.winner,
        missingValuesFilled: mlResult.missingValuesFilled,
        models: mlResult.models.map((m) => ({
          name: m.name,
          score: m.score,
          executionTime: m.executionTime,
          rank: m.rank,
        })),
      });
      mlResult.recordId = record._id;
    } catch (dbErr) {
      mlResult.dbError = "Failed to save to leaderboard.";
    }

    res.write(JSON.stringify({ type: "result", data: mlResult }) + "\n");
    res.end();
  });

  python.on("error", (err) => {
    try { fs.unlinkSync(csvPath); } catch (_) {}
    res.write(JSON.stringify({ type: "error", error: `Failed to spawn Python: ${err.message}` }) + "\n");
    res.end();
  });
};

/**
 * GET /api/race/leaderboard
 */
const getLeaderboard = async (req, res) => {
  try {
    const records = await RaceHistory.find()
      .sort({ createdAt: -1 })
      .limit(20)
      .select("datasetName taskType winner metric rowCount createdAt models");
    res.json(records);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
};

module.exports = { runRace, getLeaderboard };
