import React, { useMemo, useState } from 'react';
import { ExperimentResult, ModelVariantId } from '../ml/types';

type ChartMetricView = 'loss' | 'accuracy' | 'gap' | 'weight_norm';

interface LearningCurvesChartProps {
  results: ExperimentResult[];
}

export const LearningCurvesChart: React.FC<LearningCurvesChartProps> = ({ results }) => {
  const [metricView, setMetricView] = useState<ChartMetricView>('loss');
  const [showTrainOverlay, setShowTrainOverlay] = useState(true);
  const [hiddenModels, setHiddenModels] = useState<Record<string, boolean>>({});
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);

  const visibleResults = useMemo(
    () => results.filter((r) => r.history.length > 0 && !hiddenModels[r.config.id]),
    [results, hiddenModels]
  );

  const maxEpochs = useMemo(() => {
    let m = 20;
    for (const r of results) {
      if (r.history.length > m) m = r.history.length;
    }
    return m;
  }, [results]);

  const yDomain = useMemo(() => {
    if (metricView === 'accuracy') return { min: 0.4, max: 1.02 };
    let min = Infinity;
    let max = -Infinity;
    for (const r of visibleResults) {
      for (const pt of r.history) {
        if (metricView === 'loss') {
          min = Math.min(min, pt.trainLoss, pt.valLoss);
          max = Math.max(max, pt.trainLoss, pt.valLoss);
        } else if (metricView === 'gap') {
          min = Math.min(min, pt.generalizationGap);
          max = Math.max(max, pt.generalizationGap);
        } else {
          min = Math.min(min, pt.weightL2Norm);
          max = Math.max(max, pt.weightL2Norm);
        }
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      return { min: 0, max: 1 };
    }
    if (metricView === 'loss') {
      return { min: 0, max: Math.min(2.2, Math.max(0.45, max * 1.08)) };
    }
    const pad = (max - min) * 0.12 || 0.1;
    return { min: Math.min(0, min - pad * 0.4), max: max + pad };
  }, [visibleResults, metricView]);

  const width = 820;
  const height = 360;
  const pad = { top: 20, right: 24, bottom: 38, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xScale = (epoch: number) =>
    pad.left + ((epoch - 1) / Math.max(1, maxEpochs - 1)) * plotW;

  const yScale = (val: number) => {
    const clamped = Math.max(yDomain.min, Math.min(yDomain.max, val));
    const t = (clamped - yDomain.min) / Math.max(1e-6, yDomain.max - yDomain.min);
    return pad.top + plotH * (1 - t);
  };

  const yTicks = useMemo(() => {
    const count = 5;
    const arr: number[] = [];
    for (let i = 0; i <= count; i++) {
      arr.push(yDomain.min + (i / count) * (yDomain.max - yDomain.min));
    }
    return arr;
  }, [yDomain]);

  const xTicks = useMemo(() => {
    const step = maxEpochs <= 60 ? 10 : maxEpochs <= 140 ? 20 : 40;
    const arr: number[] = [1];
    for (let e = step; e <= maxEpochs; e += step) {
      arr.push(e);
    }
    if (arr[arr.length - 1] !== maxEpochs) arr.push(maxEpochs);
    return arr;
  }, [maxEpochs]);

  const baseline = visibleResults.find((r) => r.config.id === 'baseline');
  const overfitStartEpoch = useMemo(() => {
    if (!baseline || baseline.diagnosis !== 'overfitting') return null;
    for (const pt of baseline.history) {
      if (pt.epoch > baseline.bestEpoch && pt.valLoss > baseline.bestValLoss + 0.03) {
        return pt.epoch;
      }
    }
    return null;
  }, [baseline]);

  const toggleModel = (id: ModelVariantId) => {
    setHiddenModels((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const t = (relX - pad.left) / plotW;
    if (t < 0 || t > 1) {
      setHoverEpoch(null);
      return;
    }
    const ep = Math.round(1 + t * (maxEpochs - 1));
    setHoverEpoch(Math.max(1, Math.min(maxEpochs, ep)));
  };

  const buildPath = (pts: { epoch: number; value: number }[]) => {
    if (pts.length === 0) return '';
    return pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xScale(p.epoch).toFixed(1)} ${yScale(p.value).toFixed(1)}`)
      .join(' ');
  };

  return (
    <section
      id="learning-curves"
      className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Learning Curves &amp; Regularization Dynamics
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Solid curves track validation generalization; dashed curves track training fit.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {(metricView === 'loss' || metricView === 'accuracy') && (
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={showTrainOverlay}
                onChange={(e) => setShowTrainOverlay(e.target.checked)}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
              />
              <span>Show Train Curves (Dashed)</span>
            </label>
          )}

          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                { id: 'loss', label: 'Loss' },
                { id: 'accuracy', label: 'Accuracy' },
                { id: 'gap', label: 'Gen. Gap' },
                { id: 'weight_norm', label: 'Weight ||W||₂' },
              ] as { id: ChartMetricView; label: string }[]
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setMetricView(tab.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  metricView === tab.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Interactive Model Legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pb-1 border-b border-slate-100">
        {results
          .filter((r) => r.history.length > 0)
          .map((r) => {
            const isHidden = Boolean(hiddenModels[r.config.id]);
            return (
              <button
                key={r.config.id}
                type="button"
                onClick={() => toggleModel(r.config.id)}
                className={`inline-flex items-center gap-2 text-xs transition-opacity cursor-pointer whitespace-nowrap ${
                  isHidden ? 'opacity-40' : 'opacity-100'
                }`}
              >
                <span
                  className="w-3 h-0.5 inline-block rounded-full"
                  style={{ backgroundColor: r.config.color }}
                  aria-hidden="true"
                />
                <span className="font-medium text-slate-800">{r.config.shortLabel}</span>
                {r.stoppedEarlyAt && (
                  <span className="font-mono text-[11px] text-emerald-700">
                    @ep{r.bestEpoch}
                  </span>
                )}
              </button>
            );
          })}
      </div>

      {/* SVG Plot Area */}
      <div className="relative">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto select-none cursor-crosshair overflow-visible"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverEpoch(null)}
          role="img"
          aria-label="Training and validation learning curves comparison"
        >
          {/* Overfitting Divergence Shading */}
          {metricView === 'loss' && overfitStartEpoch && baseline && (
            <g>
              <rect
                x={xScale(overfitStartEpoch)}
                y={pad.top}
                width={Math.max(0, xScale(baseline.epochsTrained) - xScale(overfitStartEpoch))}
                height={plotH}
                fill="#FEF2F2"
                opacity={0.75}
              />
              <text
                x={Math.min(width - pad.right - 6, xScale(overfitStartEpoch) + 8)}
                y={pad.top + 14}
                fontSize={10}
                fill="#DC2626"
                fontFamily="var(--font-mono)"
              >
                Baseline Overfitting Zone (ep {overfitStartEpoch}+)
              </text>
            </g>
          )}

          {/* Zero reference line for Generalization Gap */}
          {metricView === 'gap' && (
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={yScale(0)}
              y2={yScale(0)}
              stroke="#94A3B8"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
          )}

          {/* Horizontal Gridlines & Y Ticks */}
          {yTicks.map((val, idx) => {
            const y = yScale(val);
            return (
              <g key={idx}>
                <line
                  x1={pad.left}
                  x2={width - pad.right}
                  y1={y}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth={1}
                />
                <text
                  x={pad.left - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize={10.5}
                  fill="#64748B"
                  fontFamily="var(--font-mono)"
                >
                  {metricView === 'accuracy'
                    ? `${Math.round(val * 100)}%`
                    : val.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* X Axis Ticks */}
          {xTicks.map((ep) => {
            const x = xScale(ep);
            return (
              <g key={ep}>
                <line
                  x1={x}
                  x2={x}
                  y1={pad.top + plotH}
                  y2={pad.top + plotH + 4}
                  stroke="#94A3B8"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={pad.top + plotH + 17}
                  textAnchor="middle"
                  fontSize={10.5}
                  fill="#64748B"
                  fontFamily="var(--font-mono)"
                >
                  {ep}
                </text>
              </g>
            );
          })}

          {/* Axis Labels */}
          <text
            x={pad.left + plotW / 2}
            y={height - 4}
            textAnchor="middle"
            fontSize={11}
            fill="#475569"
            fontFamily="var(--font-sans)"
          >
            Training Epoch
          </text>

          {/* Plot Border Frame */}
          <rect
            x={pad.left}
            y={pad.top}
            width={plotW}
            height={plotH}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth={1}
          />

          {/* Curves */}
          {visibleResults.map((r) => {
            const valPoints = r.history.map((pt) => ({
              epoch: pt.epoch,
              value:
                metricView === 'loss'
                  ? pt.valLoss
                  : metricView === 'accuracy'
                  ? pt.valAcc
                  : metricView === 'gap'
                  ? pt.generalizationGap
                  : pt.weightL2Norm,
            }));

            const trainPoints =
              showTrainOverlay && (metricView === 'loss' || metricView === 'accuracy')
                ? r.history.map((pt) => ({
                    epoch: pt.epoch,
                    value: metricView === 'loss' ? pt.trainLoss : pt.trainAcc,
                  }))
                : [];

            const bestPt = r.history.find((pt) => pt.epoch === r.bestEpoch);

            return (
              <g key={r.config.id}>
                {trainPoints.length > 0 && (
                  <path
                    d={buildPath(trainPoints)}
                    fill="none"
                    stroke={r.config.color}
                    strokeWidth={1.4}
                    strokeDasharray="4 3"
                    opacity={0.55}
                  />
                )}
                <path
                  d={buildPath(valPoints)}
                  fill="none"
                  stroke={r.config.color}
                  strokeWidth={2.2}
                  strokeLinejoin="round"
                />

                {/* Early Stopping Best Checkpoint Marker */}
                {metricView === 'loss' && r.config.earlyStopping && bestPt && (
                  <g>
                    <line
                      x1={xScale(bestPt.epoch)}
                      x2={xScale(bestPt.epoch)}
                      y1={pad.top}
                      y2={pad.top + plotH}
                      stroke={r.config.color}
                      strokeWidth={1}
                      strokeDasharray="2 3"
                      opacity={0.65}
                    />
                    <circle
                      cx={xScale(bestPt.epoch)}
                      cy={yScale(bestPt.valLoss)}
                      r={4.5}
                      fill="#FFFFFF"
                      stroke={r.config.color}
                      strokeWidth={2}
                    />
                  </g>
                )}
              </g>
            );
          })}

          {/* Interactive Crosshair */}
          {hoverEpoch !== null && (
            <line
              x1={xScale(hoverEpoch)}
              x2={xScale(hoverEpoch)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#0F172A"
              strokeWidth={1}
              strokeDasharray="3 2"
              opacity={0.45}
            />
          )}
        </svg>

        {/* Precision Monospace Hover Readout Strip */}
        <div className="mt-2 min-h-[34px] px-3 py-1.5 bg-slate-50 border border-slate-200 rounded flex flex-wrap items-center gap-x-5 gap-y-1 text-xs font-mono tabular-nums">
          <span className="font-semibold text-slate-700">
            {hoverEpoch !== null ? `Epoch ${hoverEpoch}` : 'Final Epoch'}
          </span>
          {visibleResults.map((r) => {
            const targetEpoch = hoverEpoch ?? r.epochsTrained;
            const rec =
              r.history.find((h) => h.epoch === targetEpoch) ??
              r.history[r.history.length - 1];
            if (!rec) return null;

            return (
              <div key={r.config.id} className="inline-flex items-center gap-1.5 text-slate-700">
                <span
                  className="w-2 h-2 rounded-xs"
                  style={{ backgroundColor: r.config.color }}
                  aria-hidden="true"
                />
                <span className="font-medium text-slate-900">{r.config.shortLabel}:</span>
                {metricView === 'loss' && (
                  <span>
                    tr {rec.trainLoss.toFixed(3)} / val {rec.valLoss.toFixed(3)}
                  </span>
                )}
                {metricView === 'accuracy' && (
                  <span>
                    tr {(rec.trainAcc * 100).toFixed(1)}% / val {(rec.valAcc * 100).toFixed(1)}%
                  </span>
                )}
                {metricView === 'gap' && (
                  <span>
                    {rec.generalizationGap >= 0 ? '+' : ''}
                    {rec.generalizationGap.toFixed(3)}
                  </span>
                )}
                {metricView === 'weight_norm' && <span>||W||₂ {rec.weightL2Norm.toFixed(2)}</span>}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
};
