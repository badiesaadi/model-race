const { spawn } = require("child_process");
const path = require("path");
const fs = require("fs");
const RaceHistory = require("../models/RaceHistory");

const PYTHON_SCRIPT = path.resolve(__dirname, "../../ml-engine/auto_train.py");
const PYTHON_BIN = process.env.PYTHON_PATH || "python3";

/**
 * POST /api/race/run
 * Multer provides req.file (the uploaded CSV) and req.body.targetColumn
 */
const runRace = async (req, res) => {
  const uploadedFile = req.file;

  if (!uploadedFile) {
    return res.status(400).json({ error: "No CSV file uploaded." });
  }

  const { targetColumn, datasetName } = req.body;

  if (!targetColumn) {
    fs.unlinkSync(uploadedFile.path);
    return res.status(400).json({ error: "targetColumn is required." });
  }

  const csvPath = uploadedFile.path;
  const resolvedName = datasetName || uploadedFile.originalname;

  let stdoutData = "";
  let stderrData = "";

  const python = spawn(PYTHON_BIN, [PYTHON_SCRIPT, csvPath, targetColumn]);

  python.stdout.on("data", (chunk) => {
    stdoutData += chunk.toString();
  });

  python.stderr.on("data", (chunk) => {
    stderrData += chunk.toString();
  });

  python.on("close", async (code) => {
    // Clean up temp file
    try { fs.unlinkSync(csvPath); } catch (_) {}

    if (code !== 0 || !stdoutData.trim()) {
      console.error("Python stderr:", stderrData);
      return res.status(500).json({
        error: "ML engine failed.",
        details: stderrData || "No output from Python process.",
      });
    }

    let mlResult;
    try {
      mlResult = JSON.parse(stdoutData.trim());
    } catch (parseErr) {
      return res.status(500).json({
        error: "Failed to parse ML engine output.",
        raw: stdoutData,
      });
    }

    if (!mlResult.success) {
      return res.status(422).json({
        error: mlResult.error || "ML engine returned an error.",
        trace: mlResult.trace,
      });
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

      return res.json({ ...mlResult, recordId: record._id });
    } catch (dbErr) {
      console.error("MongoDB save error:", dbErr.message);
      // Still return results even if DB save fails
      return res.json({ ...mlResult, dbError: "Failed to save to leaderboard." });
    }
  });

  python.on("error", (err) => {
    try { fs.unlinkSync(csvPath); } catch (_) {}
    return res.status(500).json({
      error: `Failed to spawn Python: ${err.message}. Is python3 installed?`,
    });
  });
};

/**
 * GET /api/race/leaderboard
 * Returns the 20 most recent race records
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
