import React, { useState } from 'react';
import { Download, Copy, Check } from 'lucide-react';
import { exportMetricsCsv, generateFindingsReport } from '../ml/reportGenerator';
import {
  DiagnosisStatus,
  ExperimentResult,
  ModelVariantId,
  PreparedDataset,
} from '../ml/types';

interface EvaluationAndReportProps {
  dataset: PreparedDataset;
  results: ExperimentResult[];
  selectedModelId: ModelVariantId;
  onSelectModel: (id: ModelVariantId) => void;
}

function renderDiagnosis(status: DiagnosisStatus): { label: string; className: string } {
  switch (status) {
    case 'well_generalized':
      return { label: '● Generalized', className: 'text-emerald-700 font-medium' };
    case 'stopped_early':
      return { label: '◆ Early Stopped', className: 'text-emerald-700 font-medium' };
    case 'overfitting':
      return { label: '▲ Overfitting', className: 'text-rose-700 font-medium' };
    case 'underfitting':
      return { label: '■ Underfitting', className: 'text-amber-700 font-medium' };
  }
}

export const EvaluationAndReport: React.FC<EvaluationAndReportProps> = ({
  dataset,
  results,
  selectedModelId,
  onSelectModel,
}) => {
  const [copied, setCopied] = useState(false);

  const completed = results.filter(
    (r) => r.status === 'completed' && r.finalTestEval && r.finalValEval && r.finalTrainEval
  );

  const report = generateFindingsReport(dataset, results);
  const inspected =
    completed.find((r) => r.config.id === selectedModelId) ??
    report.winner ??
    completed[0] ??
    null;

  const triggerDownload = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleCopyMarkdown = async () => {
    try {
      await navigator.clipboard.writeText(report.markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored if blocked by permissions
    }
  };

  return (
    <div className="space-y-6">
      {/* Held-Out Test Set Evaluation Table & Confusion Matrix */}
      <section
        id="test-evaluation"
        className="bg-white border border-slate-200 rounded-lg p-5 space-y-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Held-Out Test Set Evaluation
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Evaluated once on {dataset.test.X.length} unseen test samples. Click any model row to inspect its confusion matrix.
            </p>
          </div>

          <button
            type="button"
            onClick={() =>
              triggerDownload(
                exportMetricsCsv(results),
                'validation_suite_metrics.csv',
                'text/csv;charset=utf-8;'
              )
            }
            disabled={completed.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Export CSV</span>
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Model Variant</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Epochs (Best)</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Train Loss</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Val Loss</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Test Loss</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Test Acc</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Test F1</th>
                <th className="py-2.5 px-2.5 font-medium text-right">Gen. Gap</th>
                <th className="py-2.5 px-2.5 font-medium text-right">||W||₂</th>
                <th className="py-2.5 pl-3 font-medium">Diagnosis</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {completed.map((r) => {
                const isWinner = report.winner?.config.id === r.config.id;
                const isSelected = inspected?.config.id === r.config.id;
                const diag = renderDiagnosis(r.diagnosis);
                const gap = r.finalValEval!.loss - r.finalTrainEval!.loss;

                return (
                  <tr
                    key={r.config.id}
                    onClick={() => onSelectModel(r.config.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 pr-4">
                      <div className="flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-xs shrink-0"
                          style={{ backgroundColor: r.config.color }}
                          aria-hidden="true"
                        />
                        <span className="font-medium text-slate-900 whitespace-nowrap">
                          {r.config.name}
                        </span>
                        {isWinner && (
                          <span className="text-[11px] font-mono text-blue-700 whitespace-nowrap">
                            · Best Test Loss
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {r.epochsTrained} ({r.bestEpoch})
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {r.finalTrainEval!.loss.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {r.finalValEval!.loss.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {r.finalTestEval!.loss.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {(r.finalTestEval!.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {(r.finalTestEval!.f1 * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-2.5 text-right font-mono tabular-nums ${
                        gap > 0.12 ? 'text-rose-700 font-medium' : 'text-slate-700'
                      }`}
                    >
                      {gap >= 0 ? '+' : ''}
                      {gap.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-700">
                      {r.finalWeightL2Norm.toFixed(2)}
                    </td>
                    <td className={`py-2.5 pl-3 whitespace-nowrap ${diag.className}`}>
                      {diag.label}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Selected Model Test Confusion Matrix & Precision/Recall */}
        {inspected && inspected.finalTestEval && (
          <div className="pt-4 border-t border-slate-100 grid grid-cols-1 md:grid-cols-12 gap-5 items-center">
            <div className="md:col-span-5 space-y-1.5">
              <div className="text-xs font-semibold text-slate-900">
                Test Confusion Matrix · {inspected.config.shortLabel}
              </div>
              <p className="text-xs text-slate-500">
                Precision {(inspected.finalTestEval.precision * 100).toFixed(1)}% · Recall{' '}
                {(inspected.finalTestEval.recall * 100).toFixed(1)}% · F1{' '}
                {(inspected.finalTestEval.f1 * 100).toFixed(1)}%
              </p>
            </div>

            <div className="md:col-span-7 grid grid-cols-2 gap-2.5 max-w-md font-mono tabular-nums text-xs">
              <div className="p-2.5 bg-emerald-50/70 border border-emerald-200 rounded">
                <div className="text-[11px] font-sans text-emerald-800">True Negative (y=0)</div>
                <div className="text-lg font-semibold text-slate-900">
                  {inspected.finalTestEval.confusion.tn}
                </div>
              </div>
              <div className="p-2.5 bg-rose-50/60 border border-rose-200 rounded">
                <div className="text-[11px] font-sans text-rose-800">False Positive</div>
                <div className="text-lg font-semibold text-slate-900">
                  {inspected.finalTestEval.confusion.fp}
                </div>
              </div>
              <div className="p-2.5 bg-rose-50/60 border border-rose-200 rounded">
                <div className="text-[11px] font-sans text-rose-800">False Negative</div>
                <div className="text-lg font-semibold text-slate-900">
                  {inspected.finalTestEval.confusion.fn}
                </div>
              </div>
              <div className="p-2.5 bg-emerald-50/70 border border-emerald-200 rounded">
                <div className="text-[11px] font-sans text-emerald-800">True Positive (y=1)</div>
                <div className="text-lg font-semibold text-slate-900">
                  {inspected.finalTestEval.confusion.tp}
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Empirical Summary & Findings Report */}
      <section
        id="findings-report"
        className="bg-white border border-slate-200 rounded-lg p-5 space-y-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Validation Suite Findings Report
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Synthesized directly from recorded learning trajectories and held-out test evaluations.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopyMarkdown}
              disabled={completed.length === 0}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Report</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() =>
                triggerDownload(
                  report.markdown,
                  'model_validation_report.md',
                  'text/markdown;charset=utf-8;'
                )
              }
              disabled={completed.length === 0}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-blue-600 disabled:bg-slate-400 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download Report (.md)</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-sm leading-relaxed text-slate-700">
          <div className="space-y-4">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                01. Executive Summary
              </h3>
              <p className="text-[13.5px] text-slate-800">{report.executiveSummary}</p>
            </div>

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                02. Overfitting Diagnosis (Baseline)
              </h3>
              <p className="text-[13.5px] text-slate-700">{report.overfittingAnalysis}</p>
            </div>

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                04. Production Recommendation
              </h3>
              <p className="text-[13.5px] text-slate-800">{report.productionRecommendation}</p>
            </div>
          </div>

          <div className="space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              03. Regularization Technique Impact
            </h3>
            <div className="divide-y divide-slate-100 border border-slate-200 rounded-md bg-slate-50/50">
              {report.regularizationComparison.map((item) => (
                <div key={item.shortLabel} className="p-3 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900">
                      {item.modelName}
                    </span>
                    <div className="flex items-center gap-3 text-[11px] font-mono tabular-nums">
                      {item.testLossDeltaPct !== null && (
                        <span
                          className={
                            item.testLossDeltaPct >= 0 ? 'text-emerald-700' : 'text-rose-700'
                          }
                        >
                          Loss {item.testLossDeltaPct >= 0 ? '-' : '+'}
                          {Math.abs(item.testLossDeltaPct).toFixed(1)}%
                        </span>
                      )}
                      {item.testAccDeltaPts !== null && (
                        <span
                          className={
                            item.testAccDeltaPts >= 0 ? 'text-emerald-700' : 'text-rose-700'
                          }
                        >
                          Acc {item.testAccDeltaPts >= 0 ? '+' : ''}
                          {item.testAccDeltaPts.toFixed(1)}pp
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed">{item.takeaway}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
