import React, { useState } from 'react';
import { PreparedDataset } from '../ml/types';

interface DatasetSplitInspectorProps {
  dataset: PreparedDataset;
}

export const DatasetSplitInspector: React.FC<DatasetSplitInspectorProps> = ({ dataset }) => {
  const [viewMode, setViewMode] = useState<'splits' | 'features' | 'samples'>('splits');

  const trainCount = dataset.train.X.length;
  const valCount = dataset.val.X.length;
  const testCount = dataset.test.X.length;
  const total = Math.max(1, dataset.totalSamples);

  const trainPct = ((trainCount / total) * 100).toFixed(1);
  const valPct = ((valCount / total) * 100).toFixed(1);
  const testPct = ((testCount / total) * 100).toFixed(1);

  return (
    <section
      id="dataset-splits"
      className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Dataset Preprocessing &amp; Stratified Splits
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {dataset.name} · {dataset.totalSamples} samples · {dataset.numFeatures} features ·{' '}
            {dataset.scaling === 'zscore'
              ? 'Z-score standardized on Train split only'
              : dataset.scaling === 'minmax'
              ? 'Min-Max scaled [0, 1] on Train split only'
              : 'Raw unscaled features'}
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
          {(
            [
              { id: 'splits', label: 'Split Summary' },
              { id: 'features', label: 'Feature Stats' },
              { id: 'samples', label: 'Sample Rows' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setViewMode(tab.id)}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                viewMode === tab.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {viewMode === 'splits' && (
        <div className="space-y-4">
          {/* Proportional Split Bar */}
          <div className="h-3 w-full rounded overflow-hidden flex bg-slate-100">
            <div
              className="bg-blue-600 h-full"
              style={{ width: `${trainPct}%` }}
              title={`Train: ${trainCount} samples (${trainPct}%)`}
            />
            <div
              className="bg-emerald-600 h-full"
              style={{ width: `${valPct}%` }}
              title={`Validation: ${valCount} samples (${valPct}%)`}
            />
            <div
              className="bg-amber-600 h-full"
              style={{ width: `${testPct}%` }}
              title={`Test: ${testCount} samples (${testPct}%)`}
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>Training Split</span>
                <span className="font-mono tabular-nums">{trainPct}%</span>
              </div>
              <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                {trainCount} <span className="text-xs font-normal text-slate-500">samples</span>
              </div>
              <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
                Class 0: {dataset.train.class0Count} · Class 1: {dataset.train.class1Count}
              </div>
            </div>

            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>Validation Split</span>
                <span className="font-mono tabular-nums">{valPct}%</span>
              </div>
              <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                {valCount} <span className="text-xs font-normal text-slate-500">samples</span>
              </div>
              <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
                Class 0: {dataset.val.class0Count} · Class 1: {dataset.val.class1Count}
              </div>
            </div>

            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>Held-Out Test Split</span>
                <span className="font-mono tabular-nums">{testPct}%</span>
              </div>
              <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                {testCount} <span className="text-xs font-normal text-slate-500">samples</span>
              </div>
              <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
                Class 0: {dataset.test.class0Count} · Class 1: {dataset.test.class1Count}
              </div>
            </div>
          </div>
        </div>
      )}

      {viewMode === 'features' && (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Feature</th>
                <th className="py-2 px-3 font-medium">Role</th>
                <th className="py-2 px-3 font-medium text-right">Raw Mean</th>
                <th className="py-2 px-3 font-medium text-right">Raw Std</th>
                <th className="py-2 px-3 font-medium text-right">Train μ (Fit)</th>
                <th className="py-2 pl-3 font-medium text-right">Train σ (Fit)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {dataset.featureStats.map((fs) => (
                <tr key={fs.name} className="hover:bg-slate-50">
                  <td className="py-2 pr-4 font-sans font-medium text-slate-900">{fs.name}</td>
                  <td className="py-2 px-3 font-sans">
                    {fs.isSignal ? (
                      <span className="text-emerald-700">● Signal</span>
                    ) : (
                      <span className="text-amber-700">▲ Distractor Noise</span>
                    )}
                  </td>
                  <td className="py-2 px-3 text-right text-slate-700">{fs.rawMean.toFixed(3)}</td>
                  <td className="py-2 px-3 text-right text-slate-700">{fs.rawStd.toFixed(3)}</td>
                  <td className="py-2 px-3 text-right text-slate-900">{fs.trainMean.toFixed(3)}</td>
                  <td className="py-2 pl-3 text-right text-slate-900">{fs.trainStd.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {viewMode === 'samples' && (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Sample ID</th>
                <th className="py-2 px-3 font-medium">Split</th>
                <th className="py-2 px-3 font-medium text-right">Raw x₁</th>
                <th className="py-2 px-3 font-medium text-right">Raw x₂</th>
                <th className="py-2 px-3 font-medium text-right">Scaled x₁</th>
                <th className="py-2 px-3 font-medium text-right">Scaled x₂</th>
                <th className="py-2 pl-3 font-medium text-right">Target y</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {dataset.samplePreview.map((row) => (
                <tr key={`${row.split}-${row.id}`} className="hover:bg-slate-50">
                  <td className="py-2 pr-3 text-slate-500">#{row.id}</td>
                  <td className="py-2 px-3 font-sans capitalize text-slate-800">{row.split}</td>
                  <td className="py-2 px-3 text-right text-slate-600">{row.rawX0.toFixed(3)}</td>
                  <td className="py-2 px-3 text-right text-slate-600">{row.rawX1.toFixed(3)}</td>
                  <td className="py-2 px-3 text-right text-slate-900">{row.scaledX0.toFixed(3)}</td>
                  <td className="py-2 px-3 text-right text-slate-900">{row.scaledX1.toFixed(3)}</td>
                  <td className="py-2 pl-3 text-right font-semibold text-slate-900">{row.label}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
