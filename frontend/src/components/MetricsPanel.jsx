import { motion } from "framer-motion";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  ScatterChart, Scatter, CartesianGrid, Legend, Cell,
  LineChart, Line, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";

const MODEL_COLORS = {
  "Logistic Regression": "#00e5ff",
  "Random Forest":       "#00ff9d",
  SVC:                   "#ff6b35",
  "Linear Regression":   "#a78bfa",
  SVR:                   "#ffd60a",
  MLP:                   "#ff69b4",
};
const getColor = (name) => MODEL_COLORS[name] || "#888";

function SectionTitle({ children }) {
  return <p className="text-xs text-white/40 uppercase tracking-widest mb-3">{children}</p>;
}

function MetricBadge({ label, value, color = "cyan" }) {
  const colors = {
    cyan: "bg-cyan-400/10 text-cyan-400 border-cyan-400/30",
    green: "bg-green-400/10 text-green-400 border-green-400/30",
    amber: "bg-amber-400/10 text-amber-400 border-amber-400/30",
    rose: "bg-rose-400/10 text-rose-400 border-rose-400/30",
    purple: "bg-purple-400/10 text-purple-400 border-purple-400/30",
  };
  return (
    <div className={`rounded-xl border px-4 py-3 text-center ${colors[color] || colors.cyan}`}>
      <p className="text-xl font-black font-mono">{value}</p>
      <p className="text-xs mt-1 opacity-70">{label}</p>
    </div>
  );
}

// Full metrics for winner
function WinnerMetrics({ result }) {
  const winner = result.models[0];
  const m = winner.metrics || {};
  const isClass = result.taskType === "Classification";
  return (
    <div className="space-y-4">
      <SectionTitle>🏆 Winner Metrics — {winner.name}</SectionTitle>
      {isClass ? (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <MetricBadge label="Accuracy"  value={`${((m.accuracy||0)*100).toFixed(1)}%`}  color="cyan" />
          <MetricBadge label="Precision" value={`${((m.precision||0)*100).toFixed(1)}%`} color="green" />
          <MetricBadge label="Recall"    value={`${((m.recall||0)*100).toFixed(1)}%`}    color="amber" />
          <MetricBadge label="F1-Score"  value={`${((m.f1||0)*100).toFixed(1)}%`}        color="purple" />
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <MetricBadge label="R²"   value={(m.r2||0).toFixed(4)}           color="cyan" />
          <MetricBadge label="MAE"  value={(m.mae||0).toFixed(4)}          color="green" />
          <MetricBadge label="MSE"  value={(m.mse||0).toFixed(6)}          color="amber" />
          <MetricBadge label="RMSE" value={(m.rmse||0).toFixed(4)}         color="rose" />
        </div>
      )}
      {m.roc_auc && (
        <div className="mt-2 inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-pink-400/10 border border-pink-400/30 text-pink-400 text-xs font-bold">
          ROC-AUC: {(m.roc_auc*100).toFixed(2)}%
        </div>
      )}
    </div>
  );
}

// Bar chart: all models compared
function ModelCompare({ models, metric }) {
  const data = models.map(m => ({
    name: m.name.replace(" Regression","").replace(" Forest","RF"),
    score: parseFloat((m.score*100).toFixed(2)),
  }));
  return (
    <div>
      <SectionTitle>📊 {metric} Comparison</SectionTitle>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top:5,right:10,left:-15,bottom:5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="name" tick={{ fill:"#ffffff60", fontSize:10 }} />
          <YAxis tick={{ fill:"#ffffff60", fontSize:10 }} domain={[0,100]} unit="%" />
          <Tooltip contentStyle={{ background:"#0d1420", border:"1px solid rgba(255,255,255,0.1)", borderRadius:8 }} formatter={v=>[`${v}%`, metric]} />
          <Bar dataKey="score" radius={[4,4,0,0]}>
            {data.map((e,i)=><Cell key={i} fill={getColor(models[i]?.name||"")} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ROC Curve
function ROCCurve({ rocCurve }) {
  if (!rocCurve) return null;
  const data = rocCurve.fpr.map((x, i) => ({ fpr: x, tpr: rocCurve.tpr[i] }));
  return (
    <div>
      <SectionTitle>📈 ROC Curve (Winner)</SectionTitle>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={data} margin={{ top:5,right:10,left:-15,bottom:5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="fpr" tick={{ fill:"#ffffff60", fontSize:10 }} label={{ value:"FPR", position:"insideBottomRight", fill:"#ffffff40", fontSize:10 }} />
          <YAxis tick={{ fill:"#ffffff60", fontSize:10 }} label={{ value:"TPR", angle:-90, position:"insideLeft", fill:"#ffffff40", fontSize:10 }} />
          <Tooltip contentStyle={{ background:"#0d1420", border:"1px solid rgba(255,255,255,0.1)", borderRadius:8 }} formatter={v=>[v.toFixed(3)]} />
          <Line type="monotone" dataKey="tpr" stroke="#00e5ff" dot={false} strokeWidth={2} />
          {/* diagonal reference */}
          <Line type="monotone" data={[{fpr:0,tpr:0},{fpr:1,tpr:1}]} dataKey="tpr" stroke="#ffffff20" dot={false} strokeDasharray="4 4" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// Time vs score scatter
function TimeScatter({ models, metric }) {
  return (
    <div>
      <SectionTitle>⚡ Speed vs {metric}</SectionTitle>
      <ResponsiveContainer width="100%" height={200}>
        <ScatterChart margin={{ top:5,right:10,left:-15,bottom:5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="x" name="Time(ms)" tick={{ fill:"#ffffff60", fontSize:10 }} />
          <YAxis dataKey="y" name={metric} tick={{ fill:"#ffffff60", fontSize:10 }} unit="%" />
          <Tooltip contentStyle={{ background:"#0d1420", border:"1px solid rgba(255,255,255,0.1)", borderRadius:8 }}
            formatter={(v,n)=>n==="y"?[`${v}%`,metric]:[`${v}ms`,"Time"]} />
          {models.map(m=>(
            <Scatter key={m.name} name={m.name} data={[{ x:m.executionTime, y:parseFloat((m.score*100).toFixed(2)) }]} fill={getColor(m.name)} />
          ))}
          <Legend formatter={v=><span style={{ color:"#ffffff80", fontSize:10 }}>{v}</span>} payload={models.map(m=>({ value:m.name, color:getColor(m.name), type:"circle" }))} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

// Confusion matrix
function ConfusionMatrix({ data }) {
  if (!data?.matrix) return null;
  const { matrix, labels } = data;
  const maxVal = Math.max(...matrix.flat(), 1);
  return (
    <div>
      <SectionTitle>🧮 Confusion Matrix (Winner)</SectionTitle>
      <div className="overflow-auto">
        <table className="text-xs mx-auto border-collapse">
          <thead>
            <tr>
              <th className="px-2 py-1 text-white/30 font-normal">Actual↓ / Pred→</th>
              {labels.map((l,i)=><th key={i} className="px-3 py-1 text-white/50 font-mono">{l.length>8?l.slice(0,8)+"…":l}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row,i)=>(
              <tr key={i}>
                <td className="px-2 py-1 text-white/50 font-mono text-right pr-3">{labels[i]?.length>8?labels[i].slice(0,8)+"…":labels[i]}</td>
                {row.map((val,j)=>{
                  const intensity = val/maxVal;
                  const isCorrect = i===j;
                  const bg = isCorrect ? `rgba(0,229,255,${0.1+intensity*0.75})` : `rgba(255,80,50,${intensity*0.65})`;
                  return <td key={j} className="px-3 py-2 text-center font-mono font-bold rounded-sm" style={{ background:bg, color:intensity>0.25?"#fff":"#ffffff60" }}>{val}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-center text-xs text-white/20 mt-2">🔵 Correct &nbsp; 🔴 Incorrect</p>
      </div>
    </div>
  );
}

// Feature importance bar
function FeatureImportance({ features }) {
  if (!features?.length) return null;
  const max = Math.max(...features.map(f=>f.importance), 0.0001);
  return (
    <div>
      <SectionTitle>🔍 Top Feature Importances</SectionTitle>
      <div className="space-y-2">
        {features.map((f,i)=>(
          <div key={i} className="flex items-center gap-3">
            <span className="text-xs text-white/60 font-mono w-36 truncate">{f.feature}</span>
            <div className="flex-1 bg-white/5 rounded-full h-2 overflow-hidden">
              <motion.div
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-blue-500"
                initial={{ width:0 }} animate={{ width:`${(f.importance/max)*100}%` }} transition={{ delay:i*0.1 }}
              />
            </div>
            <span className="text-xs font-mono text-white/40 w-16 text-right">{f.importance.toFixed(4)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// EDA section
function EDASection({ eda }) {
  if (!eda) return null;
  const { missingValues, numericStats, topCorrelations, dtypeSummary } = eda;
  return (
    <div className="space-y-6">
      <SectionTitle>📋 Data Profile</SectionTitle>
      <div className="grid grid-cols-3 gap-3">
        {[["Total Cols", dtypeSummary?.total],["Numeric", dtypeSummary?.numeric],["Categorical", dtypeSummary?.categorical]].map(([l,v])=>(
          <div key={l} className="bg-white/5 rounded-xl p-3 text-center border border-white/10">
            <p className="text-2xl font-black">{v}</p><p className="text-xs text-white/40 mt-1">{l}</p>
          </div>
        ))}
      </div>
      {missingValues?.length>0 && (
        <div>
          <p className="text-xs text-white/30 mb-2">Missing Values</p>
          {missingValues.slice(0,6).map(m=>(
            <div key={m.column} className="flex items-center gap-3 mb-1">
              <span className="text-xs font-mono text-white/60 w-32 truncate">{m.column}</span>
              <div className="flex-1 bg-white/5 rounded-full h-1.5">
                <div className="h-full rounded-full bg-amber-400/70" style={{ width:`${Math.min(m.pct,100)}%` }} />
              </div>
              <span className="text-xs text-amber-400 font-mono w-12 text-right">{m.pct}%</span>
            </div>
          ))}
        </div>
      )}
      {topCorrelations?.length>0 && (
        <div>
          <p className="text-xs text-white/30 mb-2">Top Correlations with Target</p>
          {topCorrelations.slice(0,5).map(c=>(
            <div key={c.feature} className="flex items-center gap-3 mb-1">
              <span className="text-xs font-mono text-white/60 w-32 truncate">{c.feature}</span>
              <div className="flex-1 bg-white/5 rounded-full h-1.5">
                <div className={`h-full rounded-full ${c.correlation>=0?"bg-cyan-400/70":"bg-rose-400/70"}`} style={{ width:`${Math.abs(c.correlation)*100}%` }} />
              </div>
              <span className={`text-xs font-mono w-14 text-right ${c.correlation>=0?"text-cyan-400":"text-rose-400"}`}>{c.correlation>0?"+":""}{c.correlation}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function MetricsPanel({ result }) {
  const winner = result.models[0];
  const isClass = result.taskType === "Classification";
  return (
    <div className="space-y-8">
      <WinnerMetrics result={result} />
      <ModelCompare models={result.models} metric={result.metric} />
      {isClass && winner.rocCurve && <ROCCurve rocCurve={winner.rocCurve} />}
      <TimeScatter models={result.models} metric={result.metric} />
      {isClass && <ConfusionMatrix data={winner.confusionMatrix} />}
      <FeatureImportance features={result.featureImportances} />
      <EDASection eda={result.eda} />
    </div>
  );
}
