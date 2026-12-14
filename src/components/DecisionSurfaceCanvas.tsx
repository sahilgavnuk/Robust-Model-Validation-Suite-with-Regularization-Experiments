import React, { useEffect, useRef, useState } from 'react';
import {
  DecisionGrid,
  ExperimentResult,
  ModelVariantId,
  PreparedDataset,
  ProcessedSplit,
} from '../ml/types';

type SplitOverlay = 'test' | 'val' | 'train' | 'all';

interface SingleCanvasProps {
  title: string;
  subtitle: string;
  accentColor: string;
  grid: DecisionGrid | null;
  dataset: PreparedDataset;
  overlay: SplitOverlay;
}

function interpolateProb(grid: DecisionGrid, nx: number, ny: number): number {
  const res = grid.resolution;
  const fx = Math.max(0, Math.min(res - 1.001, nx * (res - 1)));
  const fy = Math.max(0, Math.min(res - 1.001, ny * (res - 1)));
  const c0 = Math.floor(fx);
  const r0 = Math.floor(fy);
  const c1 = Math.min(res - 1, c0 + 1);
  const r1 = Math.min(res - 1, r0 + 1);
  const tx = fx - c0;
  const ty = fy - r0;

  const v00 = grid.values[r0 * res + c0];
  const v10 = grid.values[r0 * res + c1];
  const v01 = grid.values[r1 * res + c0];
  const v11 = grid.values[r1 * res + c1];

  const top = v00 * (1 - tx) + v10 * tx;
  const bot = v01 * (1 - tx) + v11 * tx;
  return top * (1 - ty) + bot * ty;
}

const SingleSurfaceCanvas: React.FC<SingleCanvasProps> = ({
  title,
  subtitle,
  accentColor,
  grid,
  dataset,
  overlay,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [probe, setProbe] = useState<{ x: number; y: number; p: number } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = 320;
    const h = 260;
    canvas.width = w;
    canvas.height = h;

    const imgData = ctx.createImageData(w, h);
    const data = imgData.data;

    for (let py = 0; py < h; py++) {
      const ny = py / (h - 1);
      for (let px = 0; px < w; px++) {
        const nx = px / (w - 1);
        const p = interpolateProb(grid, nx, ny);
        const idx = (py * w + px) * 4;

        // Diverging scientific color ramp:
        // p = 0 -> soft slate-blue (#DBEAFE), p = 0.5 -> crisp white (#F8FAFC), p = 1 -> soft amber (#FEF3C7)
        let r: number;
        let g: number;
        let b: number;

        if (Math.abs(p - 0.5) < 0.018) {
          // Crisp decision boundary line P = 0.50
          r = 30;
          g = 41;
          b = 59;
        } else if (p < 0.5) {
          const t = p / 0.5; // 0 -> 1
          r = Math.round(191 + (248 - 191) * t);
          g = Math.round(219 + (250 - 219) * t);
          b = Math.round(254 + (252 - 254) * t);
        } else {
          const t = (p - 0.5) / 0.5; // 0 -> 1
          r = Math.round(248 + (253 - 248) * t);
          g = Math.round(250 + (224 - 250) * t);
          b = Math.round(252 + (175 - 252) * t);
        }

        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }

    ctx.putImageData(imgData, 0, 0);

    // Draw subtle coordinate gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gx = (w / 4) * i;
      const gy = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    const drawSplitPoints = (split: ProcessedSplit, alpha: number, radius: number) => {
      const xSpan = grid.xMax - grid.xMin || 1;
      const ySpan = grid.yMax - grid.yMin || 1;

      for (let i = 0; i < split.X.length; i++) {
        const xVal = split.X[i][0];
        const yVal = split.X[i][1];
        const label = split.y[i];

        const cx = ((xVal - grid.xMin) / xSpan) * w;
        const cy = ((grid.yMax - yVal) / ySpan) * h;

        ctx.save();
        ctx.globalAlpha = alpha;
        if (label === 0) {
          // Class 0: Cobalt Circle
          ctx.fillStyle = '#1D4ED8';
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.arc(cx, cy, radius, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else {
          // Class 1: Amber Diamond (shape-coded for accessibility)
          ctx.fillStyle = '#D97706';
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(cx, cy - radius * 1.15);
          ctx.lineTo(cx + radius * 1.15, cy);
          ctx.lineTo(cx, cy + radius * 1.15);
          ctx.lineTo(cx - radius * 1.15, cy);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }
    };

    if (overlay === 'all') {
      drawSplitPoints(dataset.train, 0.38, 2.8);
      drawSplitPoints(dataset.val, 0.72, 3.3);
      drawSplitPoints(dataset.test, 0.96, 3.9);
    } else if (overlay === 'train') {
      drawSplitPoints(dataset.train, 0.9, 3.3);
    } else if (overlay === 'val') {
      drawSplitPoints(dataset.val, 0.95, 3.8);
    } else {
      drawSplitPoints(dataset.test, 0.98, 4.0);
    }
  }, [grid, dataset, overlay]);

  const handleMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!grid) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    const x = grid.xMin + nx * (grid.xMax - grid.xMin);
    const y = grid.yMax - ny * (grid.yMax - grid.yMin);
    const p = interpolateProb(grid, nx, ny);
    setProbe({ x, y, p });
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="w-2.5 h-2.5 rounded-xs shrink-0"
            style={{ backgroundColor: accentColor }}
            aria-hidden="true"
          />
          <h3 className="text-xs font-semibold text-slate-900 truncate">{title}</h3>
        </div>
        <span className="text-[11px] font-mono tabular-nums text-slate-500 shrink-0">
          {subtitle}
        </span>
      </div>

      <div className="relative border border-slate-200 rounded overflow-hidden bg-slate-100">
        <canvas
          ref={canvasRef}
          onMouseMove={handleMove}
          onMouseLeave={() => setProbe(null)}
          className="w-full h-auto block cursor-crosshair"
        />
        <div className="px-2.5 py-1 bg-white border-t border-slate-200 flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-600">
          {probe ? (
            <>
              <span>
                x₁={probe.x.toFixed(2)}, x₂={probe.y.toFixed(2)}
              </span>
              <span className="font-semibold text-slate-900">
                P(y=1) = {(probe.p * 100).toFixed(1)}%
              </span>
            </>
          ) : (
            <>
              <span>● Class 0 · ◆ Class 1</span>
              <span>Contour: P = 0.50</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

interface DecisionSurfaceCanvasProps {
  results: ExperimentResult[];
  dataset: PreparedDataset;
  selectedModelId: ModelVariantId;
  onSelectModel: (id: ModelVariantId) => void;
}

export const DecisionSurfaceCanvas: React.FC<DecisionSurfaceCanvasProps> = ({
  results,
  dataset,
  selectedModelId,
  onSelectModel,
}) => {
  const [overlay, setOverlay] = useState<SplitOverlay>('test');

  const completed = results.filter((r) => r.status === 'completed' && r.decisionGrid);
  const baseline = completed.find((r) => r.config.id === 'baseline') ?? completed[0];
  const selected =
    completed.find((r) => r.config.id === selectedModelId) ??
    completed.find((r) => r.config.id !== 'baseline') ??
    baseline;

  const regularizedOptions = completed.filter((r) => r.config.id !== 'baseline');

  return (
    <section
      id="decision-surface"
      className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Decision Boundary &amp; Weight Regularity Inspection
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Side-by-side probability contours on (x₁, x₂) comparing unregularized memorization vs. regularized smoothing.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                { id: 'test', label: 'Test Points' },
                { id: 'val', label: 'Val Points' },
                { id: 'train', label: 'Train Points' },
                { id: 'all', label: 'All Splits' },
              ] as { id: SplitOverlay; label: string }[]
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setOverlay(opt.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  overlay === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Model Selector Tabs for Right Panel */}
      {regularizedOptions.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-slate-500">Compare Baseline against:</span>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
            {regularizedOptions.map((r) => (
              <button
                key={r.config.id}
                type="button"
                onClick={() => onSelectModel(r.config.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  selected?.config.id === r.config.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {r.config.shortLabel}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Side-by-Side Decision Surfaces */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {baseline && (
          <SingleSurfaceCanvas
            title={baseline.config.name}
            subtitle={
              baseline.finalTestEval
                ? `Test Acc ${(baseline.finalTestEval.accuracy * 100).toFixed(1)}% · Loss ${baseline.finalTestEval.loss.toFixed(3)}`
                : ''
            }
            accentColor={baseline.config.color}
            grid={baseline.decisionGrid}
            dataset={dataset}
            overlay={overlay}
          />
        )}
        {selected && selected.config.id !== baseline?.config.id && (
          <SingleSurfaceCanvas
            title={selected.config.name}
            subtitle={
              selected.finalTestEval
                ? `Test Acc ${(selected.finalTestEval.accuracy * 100).toFixed(1)}% · Loss ${selected.finalTestEval.loss.toFixed(3)}`
                : ''
            }
            accentColor={selected.config.color}
            grid={selected.decisionGrid}
            dataset={dataset}
            overlay={overlay}
          />
        )}
      </div>

      {/* Weight Magnitude Distribution Comparison */}
      {baseline && selected && (
        <div className="pt-4 border-t border-slate-100">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900 uppercase tracking-wider">
                Parameter Weight Magnitude Histogram
              </h3>
              <p className="text-xs text-slate-500">
                Inspecting how L2 weight decay / early stopping compresses large weights toward zero.
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs font-mono tabular-nums text-slate-600">
              <span>
                {baseline.config.shortLabel} ||W||₂: <strong className="text-slate-900">{baseline.finalWeightL2Norm.toFixed(2)}</strong>
              </span>
              {selected.config.id !== baseline.config.id && (
                <span>
                  {selected.config.shortLabel} ||W||₂: <strong className="text-slate-900">{selected.finalWeightL2Norm.toFixed(2)}</strong>
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-8 gap-2 items-end h-28 pt-2">
            {baseline.weightHistogram.map((bin, idx) => {
              const selBin = selected.weightHistogram[idx];
              const maxCount = Math.max(
                1,
                ...baseline.weightHistogram.map((b) => b.count),
                ...selected.weightHistogram.map((b) => b.count)
              );
              const basePct = (bin.count / maxCount) * 100;
              const selPct = selBin ? (selBin.count / maxCount) * 100 : 0;

              return (
                <div key={bin.binLabel} className="flex flex-col items-center h-full justify-end gap-1">
                  <div className="w-full flex items-end justify-center gap-1 h-20">
                    <div
                      className="w-2.5 rounded-t-xs transition-all duration-200"
                      style={{
                        height: `${Math.max(2, basePct)}%`,
                        backgroundColor: baseline.config.color,
                        opacity: 0.55,
                      }}
                      title={`${baseline.config.shortLabel} [${bin.binLabel}]: ${bin.count} weights`}
                    />
                    {selected.config.id !== baseline.config.id && (
                      <div
                        className="w-2.5 rounded-t-xs transition-all duration-200"
                        style={{
                          height: `${Math.max(2, selPct)}%`,
                          backgroundColor: selected.config.color,
                        }}
                        title={`${selected.config.shortLabel} [${bin.binLabel}]: ${selBin?.count ?? 0} weights`}
                      />
                    )}
                  </div>
                  <span className="text-[10px] font-mono tabular-nums text-slate-500 whitespace-nowrap">
                    {bin.binLabel}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
};
