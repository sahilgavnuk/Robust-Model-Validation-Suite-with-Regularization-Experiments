export type DatasetPresetId = 'moons' | 'circles' | 'spirals' | 'tabular_sensors' | 'custom_csv';

export type ScalingMethod = 'zscore' | 'minmax' | 'none';

export type ActivationType = 'relu' | 'tanh';

export interface DatasetConfig {
  preset: DatasetPresetId;
  sampleCount: number;
  featureNoise: number;
  distractorDims: number;
  labelFlipRate: number;
  trainRatio: number;
  valRatio: number;
  testRatio: number;
  scaling: ScalingMethod;
  seed: number;
}

export interface RawSample {
  id: number;
  features: number[];
  label: 0 | 1;
}

export interface FeatureStat {
  name: string;
  isSignal: boolean;
  rawMean: number;
  rawStd: number;
  rawMin: number;
  rawMax: number;
  trainMean: number;
  trainStd: number;
}

export interface ProcessedSplit {
  X: Float64Array[];
  y: Uint8Array;
  rawIds: number[];
  class0Count: number;
  class1Count: number;
}

export interface PreparedDataset {
  name: string;
  description: string;
  featureNames: string[];
  numFeatures: number;
  totalSamples: number;
  scaling: ScalingMethod;
  featureStats: FeatureStat[];
  train: ProcessedSplit;
  val: ProcessedSplit;
  test: ProcessedSplit;
  /** Bounds in standardized feature space for primary 2D axes (x0, x1) */
  plotBounds: {
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
  };
  samplePreview: {
    id: number;
    split: 'train' | 'val' | 'test';
    rawX0: number;
    rawX1: number;
    scaledX0: number;
    scaledX1: number;
    label: 0 | 1;
  }[];
}

export type ModelVariantId = 'baseline' | 'dropout' | 'l2' | 'early_stopping' | 'combined';

export interface ModelConfig {
  id: ModelVariantId;
  name: string;
  shortLabel: string;
  color: string;
  description: string;
  enabled: boolean;
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
  batchSize: number;
  maxEpochs: number;
  dropoutRate: number; // 0 to 0.7
  l2Lambda: number; // 0 to 0.2
  earlyStopping: boolean;
  patience: number;
  minDelta: number;
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
  weightL2Norm: number;
  regPenalty: number;
  generalizationGap: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface SplitEvaluation {
  loss: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion: ConfusionMatrix;
  probabilities: number[];
}

export type DiagnosisStatus = 'well_generalized' | 'overfitting' | 'underfitting' | 'stopped_early';

export interface DecisionGrid {
  resolution: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  /** Row-major probabilities [row * resolution + col] */
  values: Float32Array;
}

export interface ExperimentResult {
  config: ModelConfig;
  status: 'idle' | 'running' | 'completed';
  history: EpochRecord[];
  epochsTrained: number;
  bestEpoch: number;
  bestValLoss: number;
  stoppedEarlyAt: number | null;
  finalTrainEval: SplitEvaluation | null;
  finalValEval: SplitEvaluation | null;
  finalTestEval: SplitEvaluation | null;
  weightHistogram: { binLabel: string; count: number; min: number; max: number }[];
  totalParams: number;
  finalWeightL2Norm: number;
  diagnosis: DiagnosisStatus;
  decisionGrid: DecisionGrid | null;
  durationMs: number;
}
