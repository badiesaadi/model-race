const mongoose = require("mongoose");

const ModelResultSchema = new mongoose.Schema({
  name: { type: String, required: true },
  score: { type: Number, required: true },
  executionTime: { type: Number, required: true }, // milliseconds
  rank: { type: Number, required: true },
});

const RaceHistorySchema = new mongoose.Schema(
  {
    datasetName: { type: String, required: true },
    rowCount: { type: Number, required: true },
    columnCount: { type: Number, required: true },
    taskType: { type: String, enum: ["Classification", "Regression"], required: true },
    targetColumn: { type: String, required: true },
    metric: { type: String, required: true }, // "Accuracy" or "R² Score"
    winner: { type: String, required: true },
    models: [ModelResultSchema],
    featureCount: { type: Number },
    missingValuesFilled: { type: Number, default: 0 },
  },
  { timestamps: true }
);

module.exports = mongoose.model("RaceHistory", RaceHistorySchema);
