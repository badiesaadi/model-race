import { useState, useCallback, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import toast, { Toaster } from "react-hot-toast";
import MetricsPanel from "./MetricsPanel";
import CodeBlueprint from "./CodeBlueprint";
import SystemLogs from "./SystemLogs";
import DataHealthReport from "./DataHealthReport";
import LabManual from "./LabManual";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000/api";

const MODEL_COLORS = {
  "Logistic Regression": { track: "#00e5ff", glow: "#00e5ff44", emoji: "🔵" },
  "Random Forest":       { track: "#00ff9d", glow: "#00ff9d44", emoji: "🌲" },
  SVC:                   { track: "#ff6b35", glow: "#ff6b3544", emoji: "🔴" },
  "Linear Regression":   { track: "#a78bfa", glow: "#a78bfa44", emoji: "🟣" },
  SVR:                   { track: "#ffd60a", glow: "#ffd60a44", emoji: "🟡" },
  MLP:                   { track: "#ff69b4", glow: "#ff69b444", emoji: "🤖" },
};
const getColor = (n) => MODEL_COLORS[n] || { track: "#888", glow: "#88844", emoji: "⚪" };
const medal = (r) => ["🥇","🥈","🥉"][r-1] || `#${r}`;

// ─── 5 Panes ──────────────────────────────────────────────────────────────────
const PANES = [
  { key: "race",    icon: "🏎️",  label: "Race"      },
  { key: "metrics", icon: "📊",  label: "Analytics" },
  { key: "lab",     icon: "🔬",  label: "Lab Manual"},
  { key: "code",    icon: "🧬",  label: "Blueprint" },
  { key: "logs",    icon: "🖥️",  label: "Logs"      },
];

function PaneTab({ pane, active, onClick, badge }) {
  return (
    <button onClick={onClick}
      className={`flex items-center gap-1.5 px-3 py-2 text-xs font-bold rounded-xl transition-all relative
        ${active ? "bg-cyan-400/15 text-cyan-400 border border-cyan-400/30" : "text-white/40 hover:text-white/70 border border-transparent"}`}>
      <span>{pane.icon}</span>
      <span className="hidden sm:inline">{pane.label}</span>
      {badge > 0 && (
        <span className="absolute -top-1 -right-1 w-4 h-4 bg-cyan-400 text-black text-[9px] font-black rounded-full flex items-center justify-center">
          {badge}
        </span>
      )}
    </button>
  );
}

// ─── Column type pills ────────────────────────────────────────────────────────
function ColumnTypePills({ columnTypes, imbalanceStrategy }) {
  const pills = [
    { label:`${columnTypes?.numeric?.length||0} Numeric`,      color:"text-cyan-400   border-cyan-400/25   bg-cyan-400/8" },
    { label:`${columnTypes?.lowCardinality?.length||0} Cat`,   color:"text-purple-400 border-purple-400/25 bg-purple-400/8" },
    { label:`${columnTypes?.text?.length||0} Text`,            color:"text-orange-400 border-orange-400/25 bg-orange-400/8" },
    { label:`${columnTypes?.datetime?.length||0} DateTime`,    color:"text-blue-400   border-blue-400/25   bg-blue-400/8" },
  ].filter(p => !p.label.startsWith("0"));
  if (imbalanceStrategy && imbalanceStrategy !== "none") {
    pills.push({ label:`⚖️ ${imbalanceStrategy.split(" ")[0]}`, color:"text-amber-400 border-amber-400/25 bg-amber-400/8" });
  }
  return (
    <div className="flex flex-wrap gap-1.5">
      {pills.map(p => (
        <span key={p.label} className={`text-[10px] px-2.5 py-1 rounded-full border font-semibold ${p.color}`}>{p.label}</span>
      ))}
    </div>
  );
}

// ─── Drop zone ────────────────────────────────────────────────────────────────
function DropZone({ onFile, dark }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef();
  return (
    <motion.div initial={{ opacity:0,y:20 }} animate={{ opacity:1,y:0 }}
      className={`border-2 border-dashed rounded-2xl p-14 text-center cursor-pointer transition-all
        ${dragging ? "border-cyan-400 bg-cyan-400/10" : "border-white/15 hover:border-cyan-400/50 hover:bg-white/5"}`}
      onDragOver={e=>{e.preventDefault();setDragging(true);}}
      onDragLeave={()=>setDragging(false)}
      onDrop={e=>{e.preventDefault();setDragging(false);const f=e.dataTransfer.files[0];if(f)onFile(f);else toast.error("Drop a CSV file");}}
      onClick={()=>inputRef.current.click()}>
      <input ref={inputRef} type="file" accept=".csv,.json" className="hidden"
        onChange={e=>{if(e.target.files[0])onFile(e.target.files[0]);}} />
      <div className="text-6xl mb-4 select-none">🗂️</div>
      <p className="text-lg font-bold text-white/80">Drop any CSV or JSON dataset</p>
      <p className="text-sm text-white/35 mt-2">Numerics · Categoricals · Text · Datetimes — all handled automatically</p>
      <div className="flex justify-center gap-3 mt-5 flex-wrap">
        {["📊 Auto-scaling","🔡 Smart encoding","📅 Datetime parsing","🔤 TF-IDF text","⚖️ Imbalance fix","🤖 MLP boss","🔬 Data audit","🏷️ Justifications"].map(f=>(
          <span key={f} className="text-xs px-2.5 py-1 rounded-full bg-white/5 border border-white/10 text-white/40">{f}</span>
        ))}
      </div>
    </motion.div>
  );
}

// ─── Race track ────────────────────────────────────────────────────────────────
function RaceTrack({ models, isDone }) {
  const maxScore = Math.max(...models.map(m=>Math.abs(m.score||0)), 0.001);
  return (
    <div className="space-y-4 my-6">
      {models.map((m, idx) => {
        const pct = isDone ? Math.max(6,(Math.abs(m.score)/maxScore)*88)+6 : 6;
        const color = getColor(m.name);
        const isMLP = m.name === "MLP";
        return (
          <div key={m.name} className="flex items-center gap-4">
            <div className="w-40 text-right shrink-0">
              <p className="text-xs font-bold tracking-wider uppercase text-white/60 truncate">{m.name}</p>
              {isMLP && <p className="text-[10px] text-pink-400 font-bold">👾 BOSS</p>}
            </div>
            <div className="flex-1 relative h-11 rounded-full overflow-hidden bg-white/[0.04] border border-white/[0.06]">
              <div className="absolute inset-0 flex">{[...Array(24)].map((_,i)=><div key={i} className="flex-1 border-r border-white/[0.04]"/>)}</div>
              <motion.div className="absolute top-0 left-0 h-full rounded-full"
                style={{ background:`linear-gradient(90deg,transparent,${color.track}22,${color.track})`, boxShadow:isDone?`0 0 24px ${color.glow}`:undefined }}
                initial={{ width:"0%" }} animate={{ width:`${pct}%` }}
                transition={isDone?{duration:1.6,ease:[0.16,1,0.3,1],delay:idx*0.12}:{duration:2.5,ease:"easeInOut",delay:idx*0.25}} />
              <motion.div className="absolute top-1/2 -translate-y-1/2 text-lg select-none"
                initial={{ left:"0%" }} animate={{ left:`calc(${pct}% - 22px)` }}
                transition={isDone?{duration:1.6,ease:[0.16,1,0.3,1],delay:idx*0.12}:{duration:2.5,ease:"easeInOut",delay:idx*0.25}}>
                {color.emoji}
              </motion.div>
            </div>
            <div className="w-32 shrink-0">
              {isDone && (
                <motion.div initial={{opacity:0}} animate={{opacity:1}} transition={{delay:0.6+idx*0.12}}>
                  <p className="text-sm font-black font-mono" style={{color:color.track}}>{medal(m.rank)} {(m.score*100).toFixed(2)}%</p>
                  <p className="text-[10px] text-white/30 font-mono">{m.executionTime}ms</p>
                </motion.div>
              )}
            </div>
          </div>
        );
      })}
      <div className="flex items-center gap-4">
        <div className="w-40"/>
        <div className="flex-1 flex justify-end pr-[6%]">
          <div className="h-14 w-px border-l-2 border-dashed border-white/30 relative">
            <span className="absolute -top-6 -left-6 text-xs text-white/30 whitespace-nowrap">🏁 FINISH</span>
          </div>
        </div>
        <div className="w-32"/>
      </div>
    </div>
  );
}

// ─── Winner card ──────────────────────────────────────────────────────────────
function WinnerCard({ result }) {
  const w = result.models[0];
  const c = getColor(w.name);
  const m = w.metrics || {};
  const isClass = result.taskType === "Classification";
  const rec = result.aiRecommendation;
  return (
    <motion.div initial={{opacity:0,scale:0.85}} animate={{opacity:1,scale:1}} transition={{type:"spring",stiffness:220,damping:20}}
      className="rounded-2xl p-5 border text-center"
      style={{borderColor:c.track, background:`radial-gradient(ellipse at center,${c.glow} 0%,transparent 65%)`}}>
      <div className="text-5xl mb-2">{w.name==="MLP"?"🤖":"🏆"}</div>
      <p className="text-xs uppercase tracking-widest text-white/40 mb-1">{result.taskType} Champion</p>
      <h3 className="text-2xl font-black" style={{color:c.track}}>{w.name}</h3>
      {isClass
        ? <p className="text-sm text-white/50 mt-1">Acc <b className="text-white">{((m.accuracy||w.score)*100).toFixed(2)}%</b> · F1 <b className="text-white">{((m.f1||0)*100).toFixed(2)}%</b> · {w.executionTime}ms</p>
        : <p className="text-sm text-white/50 mt-1">R² <b className="text-white">{(m.r2||w.score).toFixed(4)}</b> · MAE <b className="text-white">{(m.mae||0).toFixed(4)}</b> · {w.executionTime}ms</p>
      }
      {rec && (
        <p className="text-xs text-cyan-400/70 mt-3 max-w-md mx-auto leading-relaxed">
          🤖 {rec.headline}
        </p>
      )}
    </motion.div>
  );
}

// ─── Leaderboard ──────────────────────────────────────────────────────────────
function Leaderboard({ records }) {
  if (!records?.length) return null;
  return (
    <div className="mt-8">
      <p className="text-xs uppercase tracking-widest text-white/30 mb-3">📋 Historical Leaderboard</p>
      <div className="rounded-2xl border border-white/10 overflow-hidden">
        <table className="w-full text-xs">
          <thead className="bg-white/5">
            <tr>{["Dataset","Task","Winner","Score","Rows","Date"].map(h=>(
              <th key={h} className="px-3 py-2.5 text-left text-white/40 font-semibold whitespace-nowrap">{h}</th>
            ))}</tr>
          </thead>
          <tbody>
            {records.map((r,i)=>{
              const top = r.models?.sort((a,b)=>b.score-a.score)[0];
              const c = getColor(top?.name||"");
              return (
                <tr key={r._id} className={`border-t border-white/5 ${i%2?"bg-white/[0.015]":""}`}>
                  <td className="px-3 py-2 text-white/60 truncate max-w-[120px]">{r.datasetName}</td>
                  <td className="px-3 py-2"><span className={`px-1.5 py-0.5 rounded-full text-[10px] font-bold ${r.taskType==="Classification"?"bg-cyan-400/15 text-cyan-400":"bg-purple-400/15 text-purple-400"}`}>{r.taskType}</span></td>
                  <td className="px-3 py-2 font-bold" style={{color:c.track}}>{r.winner}</td>
                  <td className="px-3 py-2 font-mono text-white/50">{top?`${(top.score*100).toFixed(1)}%`:"—"}</td>
                  <td className="px-3 py-2 text-white/35">{r.rowCount?.toLocaleString()}</td>
                  <td className="px-3 py-2 text-white/25">{new Date(r.createdAt).toLocaleDateString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ─── PDF export helper ────────────────────────────────────────────────────────
async function exportPDF(result) {
  try {
    const jsPDFModule = await import("jspdf");
    const { jsPDF } = jsPDFModule;
    const doc = new jsPDF();
    doc.setFontSize(20);
    doc.text("Model Race — Race Report", 14, 22);
    doc.setFontSize(11);
    doc.text(`Dataset: ${result.datasetName || "Unknown"}`, 14, 34);
    doc.text(`Task: ${result.taskType}  |  Winner: ${result.winner}  |  Metric: ${result.metric}`, 14, 42);
    doc.text(`Rows: ${result.rowCount}  |  Features: ${result.featureCount}`, 14, 50);
    if (result.aiRecommendation) {
      doc.setFontSize(12); doc.text("AI Recommendation", 14, 62);
      doc.setFontSize(10);
      const lines = doc.splitTextToSize(result.aiRecommendation.headline, 180);
      doc.text(lines, 14, 70);
    }
    doc.save(`model-race-report-${Date.now()}.pdf`);
    toast.success("📄 PDF exported!");
  } catch(e) { toast.error("PDF export failed: " + e.message); }
}

function downloadCSV(result) {
  if (!result.preprocessedCsvB64) { toast.error("No preprocessed data"); return; }
  try {
    const bytes = atob(result.preprocessedCsvB64);
    const blob = new Blob([bytes], { type:"text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "preprocessed_data.csv"; a.click();
    URL.revokeObjectURL(url);
    toast.success("📥 CSV downloaded!");
  } catch(e) { toast.error("Download failed"); }
}

// ─── Main ─────────────────────────────────────────────────────────────────────
export default function AutoRaceDashboard() {
  const [dark, setDark] = useState(true);
  const [file, setFile] = useState(null);
  const [columns, setColumns] = useState([]);
  const [targetCol, setTargetCol] = useState("");
  const [status, setStatus] = useState("idle");
  const [raceResult, setRaceResult] = useState(null);
  const [healthAudit, setHealthAudit] = useState(null);
  const [leaderboard, setLeaderboard] = useState([]);
  const [error, setError] = useState("");
  const [isDone, setIsDone] = useState(false);
  const [logs, setLogs] = useState([]);
  const [activePane, setActivePane] = useState("race");
  const isRacing = status === "racing";

  const handleFile = useCallback((f) => {
    setFile(f); setStatus("parsing"); setRaceResult(null); setHealthAudit(null);
    setError(""); setIsDone(false); setLogs([]);
    const reader = new FileReader();
    reader.onload = (e) => {
      const firstLine = e.target.result.split("\n")[0];
      const cols = firstLine.split(",").map(c=>c.trim().replace(/^"|"$/g,"")).filter(Boolean);
      setColumns(cols); setTargetCol(cols[cols.length-1]||""); setStatus("ready");
      toast.success(`📄 ${f.name} — ${cols.length} columns detected`);
    };
    reader.readAsText(f.slice(0,8192));
  }, []);

  const fetchLeaderboard = useCallback(async () => {
    try {
      const r = await fetch(`${API_BASE}/race/leaderboard`);
      const d = await r.json();
      setLeaderboard(Array.isArray(d)?d:[]);
    } catch(_) {}
  }, []);

  const startRace = useCallback(async () => {
    if (!file||!targetCol) return;
    setStatus("racing"); setIsDone(false); setError(""); setLogs([]);
    setActivePane("logs");
    const form = new FormData();
    form.append("dataset", file);
    form.append("targetColumn", targetCol);
    form.append("datasetName", file.name);
    try {
      const res = await fetch(`${API_BASE}/race/run`, { method:"POST", body:form });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream:true });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          if (!line.trim()) continue;
          try {
            const obj = JSON.parse(line);
            if (obj.type === "log") {
              setLogs(prev => [...prev, { message: obj.message }]);
            } else if (obj.type === "result") {
              const data = obj.data;
              setRaceResult(data);
              if (data.healthAudit) setHealthAudit(data.healthAudit);
              setStatus("done");
              setIsDone(true);
              setActivePane("race");
              toast.success(`🏆 ${data.winner} wins! ${(data.models[0].score*100).toFixed(1)}% ${data.metric}`);
              fetchLeaderboard();
            } else if (obj.type === "error") {
              throw new Error(obj.error);
            }
          } catch(parseErr) { /* non-JSON line */ }
        }
      }
    } catch(err) {
      setError(err.message); setStatus("error");
      toast.error(err.message);
    }
  }, [file, targetCol, fetchLeaderboard]);

  const reset = () => {
    setFile(null); setColumns([]); setTargetCol(""); setStatus("idle");
    setRaceResult(null); setHealthAudit(null); setError(""); setIsDone(false);
    setLogs([]); setActivePane("race");
  };

  const bg = dark ? "bg-[#060a12]" : "bg-[#f2f4f8]";

  return (
    <div className={`min-h-screen ${bg} overflow-x-hidden`} style={{ fontFamily:"'Syne',sans-serif" }}>
      <Toaster position="top-right" toastOptions={{
        style:{background:dark?"#0d1420":"#fff",color:dark?"#fff":"#000",border:"1px solid rgba(0,229,255,0.25)",fontSize:"13px"},
        duration:3500
      }} />

      {/* Dark toggle */}
      <button onClick={()=>setDark(!dark)}
        className="fixed top-4 right-4 z-50 px-3 py-2 rounded-xl border border-white/20 bg-white/5 text-xs font-bold text-white/60 hover:text-white transition-colors">
        {dark?"☀️":"🌙"}
      </button>

      {/* BG grid */}
      <div className="fixed inset-0 pointer-events-none"
        style={{ backgroundImage:`linear-gradient(rgba(0,229,255,0.04) 1px,transparent 1px),linear-gradient(90deg,rgba(0,229,255,0.04) 1px,transparent 1px)`,
          backgroundSize:"64px 64px", opacity:dark?1:0.3 }} />
      <div className="fixed top-0 left-1/2 -translate-x-1/2 w-[900px] h-[350px] rounded-full bg-cyan-500/8 blur-[140px] pointer-events-none" />

      <div className="relative max-w-5xl mx-auto px-5 py-14">

        {/* Header */}
        <motion.div initial={{opacity:0,y:-24}} animate={{opacity:1,y:0}} className="text-center mb-12">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full border border-cyan-400/25 bg-cyan-400/5 text-xs text-cyan-400 tracking-widest uppercase mb-5">
            🏎️ Universal Auto-ML Arena v4 · Masterclass
          </div>
          <h1 className={`text-5xl md:text-7xl font-black tracking-tight leading-none ${dark?"text-white":"text-gray-900"}`}
            style={{background:"linear-gradient(135deg,currentColor 40%,#00e5ff 100%)",WebkitBackgroundClip:"text",WebkitTextFillColor:"transparent"}}>
            Model Race
          </h1>
          <p className={`mt-3 text-base max-w-xl mx-auto ${dark?"text-white/40":"text-gray-500"}`}>
            Upload any dataset. Every run includes a Pre-Race Data Audit, Algorithm Justifications, Plain-English Interpretations, and an AI Production Recommendation.
          </p>
        </motion.div>

        <AnimatePresence mode="wait">

          {/* IDLE */}
          {status === "idle" && (
            <motion.div key="idle" exit={{opacity:0,y:-12}}>
              <DropZone onFile={handleFile} dark={dark} />
            </motion.div>
          )}

          {/* READY / RACING */}
          {(status === "ready" || status === "racing" || status === "parsing") && (
            <motion.div key="configure" initial={{opacity:0,y:12}} animate={{opacity:1,y:0}} exit={{opacity:0}} className="space-y-5">
              <div className={`flex items-center gap-3 rounded-xl px-4 py-3 border ${dark?"bg-white/5 border-white/10":"bg-white border-gray-200"}`}>
                <span className="text-2xl">📄</span>
                <div className="flex-1 min-w-0">
                  <p className={`text-sm font-semibold truncate ${dark?"text-white":"text-gray-800"}`}>{file?.name}</p>
                  <p className={`text-xs ${dark?"text-white/40":"text-gray-400"}`}>{columns.length} columns detected</p>
                </div>
                <button onClick={reset} className="text-xs text-white/30 hover:text-white/70 px-2 py-1 rounded hover:bg-white/5 transition-colors">✕</button>
              </div>

              <div>
                <label className={`block text-xs uppercase tracking-widest mb-2 ${dark?"text-white/40":"text-gray-500"}`}>Target Variable</label>
                <select value={targetCol} onChange={e=>setTargetCol(e.target.value)} disabled={isRacing}
                  className={`w-full rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-1 focus:ring-cyan-400/30 disabled:opacity-50
                    ${dark?"bg-white/5 border border-white/10 text-white":"bg-white border border-gray-200 text-gray-800"}`}>
                  {columns.map(c=><option key={c} value={c} style={{background:dark?"#060a12":"#fff"}}>{c}</option>)}
                </select>
                <p className={`text-xs mt-1.5 ${dark?"text-white/25":"text-gray-400"}`}>Auto-detection: Classification if categorical/low-unique integers, otherwise Regression</p>
              </div>

              {!isRacing && (
                <motion.button whileHover={{scale:1.02}} whileTap={{scale:0.97}} onClick={startRace}
                  className="w-full py-4 rounded-xl font-black text-base tracking-widest uppercase text-black"
                  style={{background:"linear-gradient(135deg,#00e5ff,#0068f0)",boxShadow:"0 0 40px rgba(0,229,255,0.25)"}}>
                  🚦 Start the Race
                </motion.button>
              )}

              {isRacing && (
                <div className="space-y-3">
                  <div className={`rounded-xl border p-4 ${dark?"bg-white/[0.03] border-white/10":"bg-white border-gray-200"}`}>
                    <div className="flex items-center gap-3 mb-3">
                      <motion.div animate={{rotate:360}} transition={{repeat:Infinity,duration:1,ease:"linear"}} className="text-xl">⚙️</motion.div>
                      <p className={`text-sm font-semibold ${dark?"text-white/80":"text-gray-700"}`}>Running Data Audit & Training Models…</p>
                    </div>
                    <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                      <motion.div className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-blue-500"
                        animate={{width:["10%","90%","10%"]}} transition={{duration:3,repeat:Infinity,ease:"easeInOut"}} />
                    </div>
                  </div>
                  <SystemLogs logs={logs} isRunning={true} />
                </div>
              )}
            </motion.div>
          )}

          {/* RESULTS */}
          {raceResult && status === "done" && (
            <motion.div key="results" initial={{opacity:0}} animate={{opacity:1}} className="space-y-5">

              {/* Stats pills */}
              <div className="flex flex-wrap gap-2">
                {[
                  ["Task", raceResult.taskType],
                  ["Rows", raceResult.rowCount?.toLocaleString()],
                  ["Features", raceResult.featureCount],
                  ["Missing→Fixed", raceResult.missingValuesFilled],
                  ...(healthAudit ? [["Health", `${healthAudit.healthScore}/100 ${healthAudit.grade}`]] : []),
                ].map(([l,v]) => (
                  <span key={l} className={`text-xs px-3 py-1 rounded-full border ${dark?"bg-white/5 border-white/10 text-white/55":"bg-white border-gray-200 text-gray-600"}`}>
                    <span className="opacity-50">{l}: </span><b>{v}</b>
                  </span>
                ))}
              </div>

              <ColumnTypePills columnTypes={raceResult.columnTypes} imbalanceStrategy={raceResult.imbalanceStrategy} />

              {/* Pre-Race Health Report */}
              {healthAudit && <DataHealthReport audit={healthAudit} dark={dark} />}

              {/* Pane navigation */}
              <div className={`flex gap-1 p-1.5 rounded-2xl border ${dark?"bg-white/[0.03] border-white/10":"bg-white border-gray-200"}`}>
                {PANES.map(p => (
                  <PaneTab key={p.key} pane={p} active={activePane===p.key}
                    onClick={()=>setActivePane(p.key)}
                    badge={p.key==="logs"?logs.length:0} />
                ))}
              </div>

              {/* Pane content */}
              <AnimatePresence mode="wait">

                {activePane === "race" && (
                  <motion.div key="pane-race" initial={{opacity:0,x:12}} animate={{opacity:1,x:0}} exit={{opacity:0,x:-12}} className="space-y-4">
                    <RaceTrack models={raceResult.models} isDone={isDone} />
                    <WinnerCard result={raceResult} />
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      {raceResult.models.map((m,i) => {
                        const c = getColor(m.name);
                        return (
                          <motion.div key={m.name} initial={{opacity:0,y:16}} animate={{opacity:1,y:0}} transition={{delay:0.5+i*0.1}}
                            className={`rounded-xl p-3 border ${dark?"bg-white/[0.03]":"bg-white"}`} style={{borderColor:`${c.track}30`}}>
                            <div className="flex justify-between items-start mb-2">
                              <span className="text-base">{c.emoji}</span>
                              <span className={`text-[10px] font-mono ${dark?"text-white/30":"text-gray-400"}`}>{m.executionTime}ms</span>
                            </div>
                            <p className="text-xs font-bold truncate" style={{color:c.track}}>{m.name}</p>
                            <p className={`text-lg font-black font-mono mt-1 ${dark?"text-white":"text-gray-800"}`}>
                              {(m.score*100).toFixed(1)}<span className="text-xs font-normal opacity-50">%</span>
                            </p>
                          </motion.div>
                        );
                      })}
                    </div>
                    <div className="flex gap-3">
                      <button onClick={()=>exportPDF(raceResult)} className="flex-1 py-2.5 rounded-xl text-xs font-bold uppercase tracking-widest border border-cyan-400/25 text-cyan-400 hover:bg-cyan-400/10 transition-all">📄 Export PDF</button>
                      <button onClick={()=>downloadCSV(raceResult)} className="flex-1 py-2.5 rounded-xl text-xs font-bold uppercase tracking-widest border border-green-400/25 text-green-400 hover:bg-green-400/10 transition-all">📥 Download Clean CSV</button>
                    </div>
                    <button onClick={reset}
                      className={`w-full py-3 rounded-xl border text-xs font-bold uppercase tracking-widest transition-all ${dark?"border-white/10 text-white/40 hover:text-white hover:border-white/30":"border-gray-200 text-gray-500 hover:border-gray-400"}`}>
                      ↺ New Race
                    </button>
                  </motion.div>
                )}

                {activePane === "metrics" && (
                  <motion.div key="pane-metrics" initial={{opacity:0,x:12}} animate={{opacity:1,x:0}} exit={{opacity:0,x:-12}}>
                    <MetricsPanel result={raceResult} />
                  </motion.div>
                )}

                {activePane === "lab" && (
                  <motion.div key="pane-lab" initial={{opacity:0,x:12}} animate={{opacity:1,x:0}} exit={{opacity:0,x:-12}}>
                    <LabManual result={raceResult} dark={dark} />
                  </motion.div>
                )}

                {activePane === "code" && (
                  <motion.div key="pane-code" initial={{opacity:0,x:12}} animate={{opacity:1,x:0}} exit={{opacity:0,x:-12}}>
                    <p className={`text-sm mb-3 ${dark?"text-white/60":"text-gray-600"}`}>
                      The exact Python pipeline that produced the winning model — copy, modify, and run.
                    </p>
                    <CodeBlueprint code={raceResult.codeBlueprint} dark={dark} />
                  </motion.div>
                )}

                {activePane === "logs" && (
                  <motion.div key="pane-logs" initial={{opacity:0,x:12}} animate={{opacity:1,x:0}} exit={{opacity:0,x:-12}}>
                    <SystemLogs logs={logs} isRunning={isRacing} />
                  </motion.div>
                )}

              </AnimatePresence>

              <Leaderboard records={leaderboard} />
            </motion.div>
          )}

          {/* ERROR */}
          {status === "error" && (
            <motion.div key="error" initial={{opacity:0}} animate={{opacity:1}}
              className="rounded-2xl p-8 border border-red-500/25 bg-red-500/5 text-center">
              <div className="text-5xl mb-3">💥</div>
              <p className="text-red-400 font-semibold">{error}</p>
              <button onClick={reset} className="mt-5 text-xs text-white/35 hover:text-white transition-colors">Try again →</button>
            </motion.div>
          )}

        </AnimatePresence>
      </div>
    </div>
  );
}
