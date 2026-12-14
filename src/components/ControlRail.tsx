import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Upload, RotateCcw, Play } from 'lucide-react';
import { DATASET_META } from '../ml/datasets';
import {
  ActivationType,
  DatasetConfig,
  DatasetPresetId,
  ModelConfig,
  ModelVariantId,
  ScalingMethod,
} from '../ml/types';

interface ControlRailProps {
  datasetConfig: DatasetConfig;
  onDatasetConfigChange: (next: DatasetConfig) => void;
  onUploadCsv: (csvText: string, fileName: string) => string | null;
  customCsvName: string | null;
  modelConfigs: ModelConfig[];
  onModelConfigChange: (id: ModelVariantId, patch: Partial<ModelConfig>) => void;
  onGlobalArchChange: (patch: {
    hiddenLayers?: number[];
    activation?: ActivationType;
    learningRate?: number;
    maxEpochs?: number;
  }) => void;
  onRunSingle: (id: ModelVariantId) => void;
  onRunAll: () => void;
  onResetDefaults: () => void;
  isRunning: boolean;
}

const ARCH_PRESETS: { label: string; layers: number[] }[] = [
  { label: '[32, 24] Balanced Capacity', layers: [32, 24] },
  { label: '[36, 36, 18] High Capacity', layers: [36, 36, 18] },
  { label: '[48, 48, 24] Very High Cap', layers: [48, 48, 24] },
  { label: '[64, 64, 32] Over-Param', layers: [64, 64, 32] },
  { label: '[16, 8] Compact', layers: [16, 8] },
];

export const ControlRail: React.FC<ControlRailProps> = ({
  datasetConfig,
  onDatasetConfigChange,
  onUploadCsv,
  customCsvName,
  modelConfigs,
  onModelConfigChange,
  onGlobalArchChange,
  onRunSingle,
  onRunAll,
  onResetDefaults,
  isRunning,
}) => {
  const [openSection, setOpenSection] = useState<'data' | 'arch' | 'reg'>('reg');
  const [csvError, setCsvError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const refModel = modelConfigs[0];
  const currentArchKey = JSON.stringify(refModel.hiddenLayers);

  const handlePresetSelect = (preset: DatasetPresetId) => {
    if (preset === 'custom_csv') {
      fileInputRef.current?.click();
      return;
    }
    const meta = DATASET_META[preset];
    onDatasetConfigChange({
      ...datasetConfig,
      preset,
      featureNoise: meta.defaultNoise,
      distractorDims: meta.defaultDistractors,
    });
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const err = onUploadCsv(text, file.name);
      setCsvError(err);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleTrainRatioChange = (newTrain: number) => {
    const remaining = 100 - newTrain;
    const valRatio = Math.max(10, Math.round(remaining / 2));
    const testRatio = Math.max(10, remaining - valRatio);
    onDatasetConfigChange({
      ...datasetConfig,
      trainRatio: newTrain,
      valRatio,
      testRatio,
    });
  };

  const handleValRatioChange = (newVal: number) => {
    const maxVal = 100 - datasetConfig.trainRatio - 10;
    const clampedVal = Math.min(maxVal, Math.max(10, newVal));
    const testRatio = 100 - datasetConfig.trainRatio - clampedVal;
    onDatasetConfigChange({
      ...datasetConfig,
      valRatio: clampedVal,
      testRatio,
    });
  };

  return (
    <aside className="w-full lg:w-[348px] shrink-0 bg-white border border-slate-200 rounded-lg divide-y divide-slate-200 self-start">
      <div className="px-4 py-3 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Experiment Parameters</h2>
          <p className="text-xs text-slate-500">Dataset splits, capacity &amp; regularizers</p>
        </div>
        <button
          type="button"
          onClick={onResetDefaults}
          disabled={isRunning}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
          title="Reset all parameters to defaults"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Reset</span>
        </button>
      </div>

      {/* Accordion 1: Dataset & Preprocessing */}
      <div>
        <button
          type="button"
          onClick={() => setOpenSection(openSection === 'data' ? 'reg' : 'data')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold text-slate-800 uppercase tracking-wider">
            01. Dataset &amp; Preprocessing
          </span>
          {openSection === 'data' ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSection === 'data' && (
          <div className="px-4 pb-4 space-y-4">
            <div>
              <label htmlFor="dataset-preset" className="block text-xs font-medium text-slate-700 mb-1.5">
                Benchmark Dataset
              </label>
              <select
                id="dataset-preset"
                value={datasetConfig.preset}
                onChange={(e) => handlePresetSelect(e.target.value as DatasetPresetId)}
                className="w-full px-2.5 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-blue-600"
              >
                <option value="moons">Two Moons (Interleaving)</option>
                <option value="circles">Concentric Rings</option>
                <option value="spirals">Dual Archimedean Spirals</option>
                <option value="tabular_sensors">Sensor Fault Diagnostics (10-ch)</option>
                {customCsvName && (
                  <option value="custom_csv">Custom: {customCsvName}</option>
                )}
              </select>
              <div className="mt-2 flex items-center justify-between gap-2">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Upload CSV Dataset</span>
                </button>
                <span className="text-[11px] text-slate-400 font-mono">last col = 0/1</span>
              </div>
              {csvError && (
                <p className="mt-1.5 text-xs text-rose-600 font-medium">{csvError}</p>
              )}
            </div>

            {datasetConfig.preset !== 'custom_csv' && (
              <>
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Total Samples</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {datasetConfig.sampleCount}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={120}
                    max={480}
                    step={20}
                    value={datasetConfig.sampleCount}
                    onChange={(e) =>
                      onDatasetConfigChange({ ...datasetConfig, sampleCount: Number(e.target.value) })
                    }
                    className="w-full lab-slider"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Feature Noise (σ)</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {datasetConfig.featureNoise.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.45}
                    step={0.01}
                    value={datasetConfig.featureNoise}
                    onChange={(e) =>
                      onDatasetConfigChange({ ...datasetConfig, featureNoise: Number(e.target.value) })
                    }
                    className="w-full lab-slider"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Distractor Noise Dims</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      +{datasetConfig.distractorDims} cols
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={12}
                    step={1}
                    value={datasetConfig.distractorDims}
                    onChange={(e) =>
                      onDatasetConfigChange({
                        ...datasetConfig,
                        distractorDims: Number(e.target.value),
                      })
                    }
                    className="w-full lab-slider"
                  />
                </div>
              </>
            )}

            <div className="pt-2 border-t border-slate-100 space-y-2.5">
              <div className="flex justify-between text-xs">
                <span className="text-slate-600">Split Ratio (Train / Val / Test)</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {datasetConfig.trainRatio}/{datasetConfig.valRatio}/{datasetConfig.testRatio}%
                </span>
              </div>
              <div>
                <div className="flex justify-between text-[11px] text-slate-500 mb-0.5">
                  <span>Train Share</span>
                  <span className="font-mono tabular-nums">{datasetConfig.trainRatio}%</span>
                </div>
                <input
                  type="range"
                  min={40}
                  max={75}
                  step={5}
                  value={datasetConfig.trainRatio}
                  onChange={(e) => handleTrainRatioChange(Number(e.target.value))}
                  className="w-full lab-slider"
                />
              </div>
              <div>
                <div className="flex justify-between text-[11px] text-slate-500 mb-0.5">
                  <span>Validation Share</span>
                  <span className="font-mono tabular-nums">{datasetConfig.valRatio}%</span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={100 - datasetConfig.trainRatio - 10}
                  step={5}
                  value={datasetConfig.valRatio}
                  onChange={(e) => handleValRatioChange(Number(e.target.value))}
                  className="w-full lab-slider"
                />
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100">
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                Feature Scaling (Fit on Train Only)
              </span>
              <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                {(
                  [
                    { id: 'zscore', label: 'Z-Score' },
                    { id: 'minmax', label: 'Min-Max' },
                    { id: 'none', label: 'Raw' },
                  ] as { id: ScalingMethod; label: string }[]
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onDatasetConfigChange({ ...datasetConfig, scaling: item.id })}
                    className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      datasetConfig.scaling === item.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Accordion 2: Architecture & Optimizer */}
      <div>
        <button
          type="button"
          onClick={() => setOpenSection(openSection === 'arch' ? 'reg' : 'arch')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold text-slate-800 uppercase tracking-wider">
            02. Network &amp; Optimizer
          </span>
          {openSection === 'arch' ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSection === 'arch' && (
          <div className="px-4 pb-4 space-y-4">
            <div>
              <label htmlFor="arch-preset" className="block text-xs font-medium text-slate-700 mb-1.5">
                Hidden Layer Capacity
              </label>
              <select
                id="arch-preset"
                value={currentArchKey}
                onChange={(e) => onGlobalArchChange({ hiddenLayers: JSON.parse(e.target.value) })}
                className="w-full px-2.5 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-blue-600"
              >
                {ARCH_PRESETS.map((p) => (
                  <option key={p.label} value={JSON.stringify(p.layers)}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                Hidden Activation
              </span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
                {(['relu', 'tanh'] as ActivationType[]).map((act) => (
                  <button
                    key={act}
                    type="button"
                    onClick={() => onGlobalArchChange({ activation: act })}
                    className={`py-1.5 text-xs font-medium rounded uppercase transition-colors cursor-pointer ${
                      refModel.activation === act
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {act}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-600">Learning Rate (Adam α)</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {refModel.learningRate.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                min={0.002}
                max={0.04}
                step={0.001}
                value={refModel.learningRate}
                onChange={(e) => onGlobalArchChange({ learningRate: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-600">Max Epochs Budget</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {refModel.maxEpochs}
                </span>
              </div>
              <input
                type="range"
                min={40}
                max={240}
                step={10}
                value={refModel.maxEpochs}
                onChange={(e) => onGlobalArchChange({ maxEpochs: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>
          </div>
        )}
      </div>

      {/* Accordion 3: Regularization Strategies */}
      <div>
        <button
          type="button"
          onClick={() => setOpenSection(openSection === 'reg' ? 'data' : 'reg')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold text-slate-800 uppercase tracking-wider">
            03. Regularization Variants
          </span>
          {openSection === 'reg' ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSection === 'reg' && (
          <div className="px-4 pb-4 space-y-3">
            {modelConfigs.map((m) => (
              <div
                key={m.id}
                className="p-3 rounded-md border border-slate-200 bg-slate-50/70 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <label className="flex items-center gap-2 cursor-pointer min-w-0">
                    <input
                      type="checkbox"
                      checked={m.enabled}
                      onChange={(e) => onModelConfigChange(m.id, { enabled: e.target.checked })}
                      className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                    />
                    <span
                      className="w-2.5 h-2.5 rounded-xs shrink-0"
                      style={{ backgroundColor: m.color }}
                      aria-hidden="true"
                    />
                    <span className="text-xs font-semibold text-slate-900 truncate">
                      {m.shortLabel}
                    </span>
                  </label>
                  <button
                    type="button"
                    onClick={() => onRunSingle(m.id)}
                    disabled={isRunning || !m.enabled}
                    className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 rounded hover:border-slate-300 hover:text-slate-900 disabled:opacity-40 transition-colors cursor-pointer shrink-0"
                  >
                    <Play className="w-2.5 h-2.5" aria-hidden="true" />
                    <span>Train</span>
                  </button>
                </div>

                <p className="text-[11px] text-slate-500 leading-relaxed">{m.description}</p>

                {m.id === 'baseline' && (
                  <div className="text-[11px] font-mono text-slate-500 tabular-nums">
                    Dropout: 0.00 · L2 λ: 0.000 · Early Stop: Off
                  </div>
                )}

                {(m.id === 'dropout' || m.id === 'combined') && (
                  <div>
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-slate-600">Dropout Rate (p)</span>
                      <span className="font-mono tabular-nums font-medium text-slate-900">
                        {m.dropoutRate.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.05}
                      max={0.65}
                      step={0.05}
                      value={m.dropoutRate}
                      onChange={(e) =>
                        onModelConfigChange(m.id, { dropoutRate: Number(e.target.value) })
                      }
                      className="w-full lab-slider"
                    />
                  </div>
                )}

                {(m.id === 'l2' || m.id === 'combined') && (
                  <div>
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-slate-600">L2 Weight Decay (λ)</span>
                      <span className="font-mono tabular-nums font-medium text-slate-900">
                        {m.l2Lambda.toFixed(3)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.001}
                      max={0.08}
                      step={0.002}
                      value={m.l2Lambda}
                      onChange={(e) =>
                        onModelConfigChange(m.id, { l2Lambda: Number(e.target.value) })
                      }
                      className="w-full lab-slider"
                    />
                  </div>
                )}

                {(m.id === 'early_stopping' || m.id === 'combined') && (
                  <div>
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-slate-600">Patience (epochs)</span>
                      <span className="font-mono tabular-nums font-medium text-slate-900">
                        {m.patience}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={35}
                      step={1}
                      value={m.patience}
                      onChange={(e) =>
                        onModelConfigChange(m.id, { patience: Number(e.target.value) })
                      }
                      className="w-full lab-slider"
                    />
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Bottom Execution Bar */}
      <div className="p-4 bg-slate-50/80">
        <button
          type="button"
          onClick={onRunAll}
          disabled={isRunning || modelConfigs.every((m) => !m.enabled)}
          className="w-full py-2.5 px-4 text-xs font-semibold text-white bg-slate-900 hover:bg-blue-600 disabled:bg-slate-400 rounded-md transition-colors flex items-center justify-center gap-2 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{isRunning ? 'Training Models...' : 'Run Selected Experiments'}</span>
        </button>
      </div>
    </aside>
  );
};
