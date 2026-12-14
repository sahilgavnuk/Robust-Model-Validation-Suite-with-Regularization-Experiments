import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ControlRail } from './components/ControlRail';
import { DatasetSplitInspector } from './components/DatasetSplitInspector';
import { DecisionSurfaceCanvas } from './components/DecisionSurfaceCanvas';
import { EvaluationAndReport } from './components/EvaluationAndReport';
import { Header } from './components/Header';
import { LearningCurvesChart } from './components/LearningCurvesChart';
import {
  generateRawSamples,
  parseCustomCsv,
  prepareDataset,
} from './ml/datasets';
import { createDefaultModelConfigs, runExperimentSync } from './ml/neuralNet';
import {
  ActivationType,
  DatasetConfig,
  ExperimentResult,
  ModelConfig,
  ModelVariantId,
  PreparedDataset,
  RawSample,
} from './ml/types';

const INITIAL_DATASET_CONFIG: DatasetConfig = {
  preset: 'moons',
  sampleCount: 300,
  featureNoise: 0.22,
  distractorDims: 5,
  labelFlipRate: 0.02,
  trainRatio: 60,
  valRatio: 20,
  testRatio: 20,
  scaling: 'zscore',
  seed: 2026,
};

export default function App() {
  const [datasetConfig, setDatasetConfig] = useState<DatasetConfig>(INITIAL_DATASET_CONFIG);
  const [customCsv, setCustomCsv] = useState<{
    name: string;
    samples: RawSample[];
    featureNames: string[];
  } | null>(null);

  const [modelConfigs, setModelConfigs] = useState<ModelConfig[]>(() =>
    createDefaultModelConfigs()
  );

  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [selectedModelId, setSelectedModelId] = useState<ModelVariantId>('combined');
  const runTokenRef = useRef(0);

  const preparedDataset: PreparedDataset = useMemo(() => {
    if (datasetConfig.preset === 'custom_csv' && customCsv) {
      return prepareDataset(
        customCsv.samples,
        customCsv.featureNames,
        Math.min(2, customCsv.featureNames.length),
        `Custom CSV (${customCsv.name})`,
        'User-uploaded dataset preprocessed with train-only scaling',
        datasetConfig
      );
    }
    const raw = generateRawSamples(datasetConfig);
    return prepareDataset(
      raw.samples,
      raw.featureNames,
      raw.signalCount,
      raw.name,
      raw.description,
      datasetConfig
    );
  }, [datasetConfig, customCsv]);

  const executeModels = useCallback(
    (configsToRun: ModelConfig[], dataset: PreparedDataset, replaceAll: boolean) => {
      const token = ++runTokenRef.current;
      setIsRunning(true);

      const enabled = configsToRun.filter((c) => c.enabled);
      if (enabled.length === 0) {
        setIsRunning(false);
        return;
      }

      const accumResults: ExperimentResult[] = replaceAll ? [] : [...results];

      let idx = 0;
      const step = () => {
        if (runTokenRef.current !== token) return;
        if (idx >= enabled.length) {
          setIsRunning(false);
          return;
        }

        const cfg = enabled[idx];
        const res = runExperimentSync(cfg, dataset, datasetConfig.seed);
        if (replaceAll) {
          accumResults.push(res);
          setResults([...accumResults]);
        } else {
          const existingIdx = accumResults.findIndex((r) => r.config.id === cfg.id);
          if (existingIdx >= 0) accumResults[existingIdx] = res;
          else accumResults.push(res);
          setResults([...accumResults]);
        }

        idx++;
        setTimeout(step, 16);
      };

      setTimeout(step, 0);
    },
    [datasetConfig.seed, results]
  );

  // Run initial baseline & regularization suite automatically on first mount and when dataset changes
  useEffect(() => {
    const token = ++runTokenRef.current;
    setIsRunning(true);
    const enabled = modelConfigs.filter((c) => c.enabled);
    const nextResults: ExperimentResult[] = [];
    let idx = 0;

    const timer = setTimeout(() => {
      const step = () => {
        if (runTokenRef.current !== token) return;
        if (idx >= enabled.length) {
          setIsRunning(false);
          return;
        }
        nextResults.push(runExperimentSync(enabled[idx], preparedDataset, datasetConfig.seed));
        setResults([...nextResults]);
        idx++;
        setTimeout(step, 12);
      };
      step();
    }, 60);

    return () => {
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preparedDataset]);

  const handleRunAll = () => {
    executeModels(modelConfigs, preparedDataset, true);
  };

  const handleRunSingle = (id: ModelVariantId) => {
    const target = modelConfigs.find((m) => m.id === id);
    if (!target) return;
    executeModels([target], preparedDataset, false);
  };

  const handleUploadCsv = (csvText: string, fileName: string): string | null => {
    const parsed = parseCustomCsv(csvText);
    if (parsed.error) return parsed.error;
    setCustomCsv({
      name: fileName,
      samples: parsed.samples,
      featureNames: parsed.featureNames,
    });
    setDatasetConfig((prev) => ({
      ...prev,
      preset: 'custom_csv',
      sampleCount: parsed.samples.length,
    }));
    return null;
  };

  const handleModelConfigChange = (id: ModelVariantId, patch: Partial<ModelConfig>) => {
    setModelConfigs((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  };

  const handleGlobalArchChange = (patch: {
    hiddenLayers?: number[];
    activation?: ActivationType;
    learningRate?: number;
    maxEpochs?: number;
  }) => {
    setModelConfigs((prev) => prev.map((m) => ({ ...m, ...patch })));
  };

  const handleResetDefaults = () => {
    setDatasetConfig({ ...INITIAL_DATASET_CONFIG });
    setModelConfigs(createDefaultModelConfigs());
  };

  // Summary metrics for the top workspace KPI strip
  const baseline = results.find((r) => r.config.id === 'baseline');
  const completed = results.filter((r) => r.status === 'completed' && r.finalTestEval);
  const bestTestModel = useMemo(() => {
    if (completed.length === 0) return null;
    return [...completed].sort(
      (a, b) => (a.finalTestEval?.loss ?? Infinity) - (b.finalTestEval?.loss ?? Infinity)
    )[0];
  }, [completed]);

  const baselineGap =
    baseline?.finalValEval && baseline?.finalTrainEval
      ? baseline.finalValEval.loss - baseline.finalTrainEval.loss
      : null;

  const weightReductionPct =
    baseline && bestTestModel && baseline.finalWeightL2Norm > 0
      ? ((baseline.finalWeightL2Norm - bestTestModel.finalWeightL2Norm) /
          baseline.finalWeightL2Norm) *
        100
      : null;

  return (
    <div id="top" className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <Header isRunning={isRunning} onRunAll={handleRunAll} />

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6 space-y-6">
        {/* Experiment Workspace Intro & Quantitative Overview Strip */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="max-w-2xl">
              <h1
                className="text-2xl sm:text-[28px] font-bold tracking-tight text-slate-900 leading-tight"
                style={{ textWrap: 'balance' }}
              >
                Model Validation Suite &amp; Regularization Lab
              </h1>
              <p className="mt-1 text-sm text-slate-600">
                Diagnose overfitting on train/validation splits and benchmark Dropout, L2 Weight Decay, and Early Stopping on unseen test data.
              </p>
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-500">
              {preparedDataset.name} · {preparedDataset.totalSamples} samples ·{' '}
              {preparedDataset.numFeatures} dims · MLP [{modelConfigs[0].hiddenLayers.join(', ')}]
            </div>
          </div>

          {/* 4-Column Precision KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">
                Lowest Test Loss
              </div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {bestTestModel?.finalTestEval
                  ? bestTestModel.finalTestEval.loss.toFixed(4)
                  : '—'}
              </div>
              <div className="mt-0.5 text-xs text-slate-600 truncate">
                {bestTestModel ? bestTestModel.config.shortLabel : 'Awaiting run'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">
                Best Test Accuracy
              </div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {bestTestModel?.finalTestEval
                  ? `${(bestTestModel.finalTestEval.accuracy * 100).toFixed(1)}%`
                  : '—'}
              </div>
              <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
                {preparedDataset.test.X.length} held-out samples
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">
                Baseline Gen. Gap
              </div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {baselineGap !== null
                  ? `${baselineGap >= 0 ? '+' : ''}${baselineGap.toFixed(3)}`
                  : '—'}
              </div>
              <div className="mt-0.5 text-xs text-slate-600">
                {baseline?.diagnosis === 'overfitting'
                  ? '▲ Overfitting detected'
                  : baseline
                  ? '● Within generalization bound'
                  : 'Val − Train loss'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">
                Weight Norm Shift
              </div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {weightReductionPct !== null
                  ? `${weightReductionPct >= 0 ? '-' : '+'}${Math.abs(weightReductionPct).toFixed(1)}%`
                  : '—'}
              </div>
              <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
                {bestTestModel
                  ? `||W||₂ = ${bestTestModel.finalWeightL2Norm.toFixed(2)}`
                  : 'vs. unregularized baseline'}
              </div>
            </div>
          </div>
        </section>

        {/* Asymmetric Split Lab Console: Left Control Rail + Main Visualization Stage */}
        <div className="flex flex-col lg:flex-row gap-6 items-start">
          <ControlRail
            datasetConfig={datasetConfig}
            onDatasetConfigChange={setDatasetConfig}
            onUploadCsv={handleUploadCsv}
            customCsvName={customCsv?.name ?? null}
            modelConfigs={modelConfigs}
            onModelConfigChange={handleModelConfigChange}
            onGlobalArchChange={handleGlobalArchChange}
            onRunSingle={handleRunSingle}
            onRunAll={handleRunAll}
            onResetDefaults={handleResetDefaults}
            isRunning={isRunning}
          />

          <div className="flex-1 min-w-0 w-full space-y-6">
            <LearningCurvesChart results={results} />

            <DecisionSurfaceCanvas
              results={results}
              dataset={preparedDataset}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
            />

            <DatasetSplitInspector dataset={preparedDataset} />

            <EvaluationAndReport
              dataset={preparedDataset}
              results={results}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
