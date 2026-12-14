import { createRng, sampleNormal } from './datasets';
import {
  ActivationType,
  ConfusionMatrix,
  DecisionGrid,
  DiagnosisStatus,
  EpochRecord,
  ExperimentResult,
  ModelConfig,
  PreparedDataset,
  ProcessedSplit,
  SplitEvaluation,
} from './types';

interface LayerState {
  inDim: number;
  outDim: number;
  W: Float64Array; // [outDim * inDim]
  b: Float64Array; // [outDim]
  mW: Float64Array;
  vW: Float64Array;
  mb: Float64Array;
  vb: Float64Array;
}

interface SnapshotLayer {
  W: Float64Array;
  b: Float64Array;
}

export class MLPNetwork {
  private layers: LayerState[];
  private activation: ActivationType;
  private adamStep = 0;

  constructor(inputDim: number, hiddenLayers: number[], activation: ActivationType, seed: number) {
    this.activation = activation;
    const rng = createRng(seed);
    const dims = [inputDim, ...hiddenLayers, 1];
    this.layers = [];

    for (let l = 0; l < dims.length - 1; l++) {
      const inDim = dims[l];
      const outDim = dims[l + 1];
      const isOutput = l === dims.length - 2;
      const scale =
        !isOutput && activation === 'relu'
          ? Math.sqrt(2 / inDim)
          : Math.sqrt(1 / inDim);

      const W = new Float64Array(outDim * inDim);
      for (let i = 0; i < W.length; i++) {
        W[i] = sampleNormal(rng) * scale;
      }
      const b = new Float64Array(outDim);

      this.layers.push({
        inDim,
        outDim,
        W,
        b,
        mW: new Float64Array(W.length),
        vW: new Float64Array(W.length),
        mb: new Float64Array(outDim),
        vb: new Float64Array(outDim),
      });
    }
  }

  public getTotalParams(): number {
    let total = 0;
    for (const l of this.layers) {
      total += l.W.length + l.b.length;
    }
    return total;
  }

  public getWeightL2Norm(): number {
    let sq = 0;
    for (const l of this.layers) {
      for (let i = 0; i < l.W.length; i++) {
        sq += l.W[i] * l.W[i];
      }
    }
    return Math.sqrt(sq);
  }

  public getAllWeights(): number[] {
    const out: number[] = [];
    for (const l of this.layers) {
      for (let i = 0; i < l.W.length; i++) {
        out.push(l.W[i]);
      }
    }
    return out;
  }

  public snapshot(): SnapshotLayer[] {
    return this.layers.map((l) => ({
      W: new Float64Array(l.W),
      b: new Float64Array(l.b),
    }));
  }

  public restore(snap: SnapshotLayer[]): void {
    for (let i = 0; i < this.layers.length; i++) {
      this.layers[i].W.set(snap[i].W);
      this.layers[i].b.set(snap[i].b);
    }
  }

  private activate(z: number): number {
    if (this.activation === 'relu') {
      return z > 0 ? z : 0;
    }
    return Math.tanh(z);
  }

  private activateDeriv(z: number, a: number): number {
    if (this.activation === 'relu') {
      return z > 0 ? 1 : 0;
    }
    return 1 - a * a;
  }

  private sigmoid(z: number): number {
    if (z >= 0) {
      const e = Math.exp(-z);
      return 1 / (1 + e);
    }
    const e = Math.exp(z);
    return e / (1 + e);
  }

  public predictSingle(x: Float64Array): number {
    let curr = x;
    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      const isOutput = l === this.layers.length - 1;
      const next = new Float64Array(layer.outDim);
      for (let o = 0; o < layer.outDim; o++) {
        let sum = layer.b[o];
        const rowOffset = o * layer.inDim;
        for (let k = 0; k < layer.inDim; k++) {
          sum += layer.W[rowOffset + k] * curr[k];
        }
        next[o] = isOutput ? this.sigmoid(sum) : this.activate(sum);
      }
      curr = next;
    }
    return curr[0];
  }

  public trainBatch(
    X: Float64Array[],
    y: Uint8Array,
    indices: number[],
    learningRate: number,
    dropoutRate: number,
    l2Lambda: number,
    dropoutRng: () => number
  ): void {
    const batchLen = indices.length;
    if (batchLen === 0) return;

    const L = this.layers.length;
    const keepProb = 1 - dropoutRate;
    const invKeep = keepProb > 0 ? 1 / keepProb : 1;

    // Accumulate gradients
    const dWAcc = this.layers.map((l) => new Float64Array(l.W.length));
    const dbAcc = this.layers.map((l) => new Float64Array(l.b.length));

    for (let bi = 0; bi < batchLen; bi++) {
      const idx = indices[bi];
      const x0 = X[idx];
      const target = y[idx];

      const zs: Float64Array[] = new Array(L);
      const acts: Float64Array[] = new Array(L + 1);
      const masks: (Float64Array | null)[] = new Array(L);
      acts[0] = x0;

      // Forward pass
      for (let l = 0; l < L; l++) {
        const layer = this.layers[l];
        const isOutput = l === L - 1;
        const z = new Float64Array(layer.outDim);
        const a = new Float64Array(layer.outDim);
        const prev = acts[l];

        let mask: Float64Array | null = null;
        if (!isOutput && dropoutRate > 0) {
          mask = new Float64Array(layer.outDim);
        }

        for (let o = 0; o < layer.outDim; o++) {
          let sum = layer.b[o];
          const rowOffset = o * layer.inDim;
          for (let k = 0; k < layer.inDim; k++) {
            sum += layer.W[rowOffset + k] * prev[k];
          }
          z[o] = sum;
          if (isOutput) {
            a[o] = this.sigmoid(sum);
          } else {
            const actVal = this.activate(sum);
            if (mask) {
              const m = dropoutRng() < keepProb ? invKeep : 0;
              mask[o] = m;
              a[o] = actVal * m;
            } else {
              a[o] = actVal;
            }
          }
        }
        zs[l] = z;
        acts[l + 1] = a;
        masks[l] = mask;
      }

      // Backward pass
      let delta: Float64Array = new Float64Array(1);
      delta[0] = acts[L][0] - target; // dL/dz_out for sigmoid + BCE

      for (let l = L - 1; l >= 0; l--) {
        const layer = this.layers[l];
        const prevAct = acts[l];
        const dW = dWAcc[l];
        const db = dbAcc[l];

        let nextDelta: Float64Array | null = null;
        if (l > 0) {
          nextDelta = new Float64Array(layer.inDim);
        }

        for (let o = 0; o < layer.outDim; o++) {
          const d = delta[o];
          db[o] += d;
          const rowOffset = o * layer.inDim;
          for (let k = 0; k < layer.inDim; k++) {
            dW[rowOffset + k] += d * prevAct[k];
            if (nextDelta) {
              nextDelta[k] += d * layer.W[rowOffset + k];
            }
          }
        }

        if (nextDelta && l > 0) {
          const prevZ = zs[l - 1];
          const prevA = acts[l];
          const prevMask = masks[l - 1];
          for (let k = 0; k < layer.inDim; k++) {
            const m = prevMask ? prevMask[k] : 1;
            const rawAct = m !== 0 ? prevA[k] / m : 0;
            nextDelta[k] *= this.activateDeriv(prevZ[k], rawAct) * m;
          }
          delta = nextDelta;
        }
      }
    }

    // Adam update with decoupled/standard L2 weight decay on weights only
    this.adamStep++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.adamStep);
    const bc2 = 1 - Math.pow(beta2, this.adamStep);
    const invBatch = 1 / batchLen;

    for (let l = 0; l < L; l++) {
      const layer = this.layers[l];
      const dW = dWAcc[l];
      const db = dbAcc[l];

      for (let i = 0; i < layer.W.length; i++) {
        const grad = dW[i] * invBatch + l2Lambda * layer.W[i];
        layer.mW[i] = beta1 * layer.mW[i] + (1 - beta1) * grad;
        layer.vW[i] = beta2 * layer.vW[i] + (1 - beta2) * grad * grad;
        const mHat = layer.mW[i] / bc1;
        const vHat = layer.vW[i] / bc2;
        layer.W[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }

      for (let o = 0; o < layer.b.length; o++) {
        const grad = db[o] * invBatch;
        layer.mb[o] = beta1 * layer.mb[o] + (1 - beta1) * grad;
        layer.vb[o] = beta2 * layer.vb[o] + (1 - beta2) * grad * grad;
        const mHat = layer.mb[o] / bc1;
        const vHat = layer.vb[o] / bc2;
        layer.b[o] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }

  public evaluateSplit(split: ProcessedSplit): SplitEvaluation {
    const n = split.X.length;
    let totalLoss = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    let tp = 0;
    const probabilities: number[] = new Array(n);

    for (let i = 0; i < n; i++) {
      const rawP = this.predictSingle(split.X[i]);
      const p = Math.min(1 - 1e-7, Math.max(1e-7, rawP));
      probabilities[i] = rawP;
      const target = split.y[i];
      totalLoss += -(target * Math.log(p) + (1 - target) * Math.log(1 - p));

      const pred = rawP >= 0.5 ? 1 : 0;
      if (target === 1 && pred === 1) tp++;
      else if (target === 0 && pred === 0) tn++;
      else if (target === 0 && pred === 1) fp++;
      else fn++;
    }

    const accuracy = (tp + tn) / Math.max(1, n);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    const confusion: ConfusionMatrix = { tn, fp, fn, tp };

    return {
      loss: totalLoss / Math.max(1, n),
      accuracy,
      precision,
      recall,
      f1,
      confusion,
      probabilities,
    };
  }

  public computeDecisionGrid(
    numFeatures: number,
    bounds: PreparedDataset['plotBounds'],
    resolution = 52
  ): DecisionGrid {
    const values = new Float32Array(resolution * resolution);
    const vec = new Float64Array(numFeatures); // extra noise dims remain 0 (train mean)

    const xSpan = bounds.xMax - bounds.xMin;
    const ySpan = bounds.yMax - bounds.yMin;

    for (let row = 0; row < resolution; row++) {
      // row 0 = top (yMax) down to yMin
      const yVal = bounds.yMax - (row / (resolution - 1)) * ySpan;
      vec[1] = yVal;
      for (let col = 0; col < resolution; col++) {
        const xVal = bounds.xMin + (col / (resolution - 1)) * xSpan;
        vec[0] = xVal;
        values[row * resolution + col] = this.predictSingle(vec);
      }
    }

    return {
      resolution,
      xMin: bounds.xMin,
      xMax: bounds.xMax,
      yMin: bounds.yMin,
      yMax: bounds.yMax,
      values,
    };
  }
}

export function buildWeightHistogram(
  weights: number[]
): { binLabel: string; count: number; min: number; max: number }[] {
  const bins = [
    { label: '<-1.0', min: -Infinity, max: -1.0 },
    { label: '-1.0..-0.5', min: -1.0, max: -0.5 },
    { label: '-0.5..-0.2', min: -0.5, max: -0.2 },
    { label: '-0.2..0.0', min: -0.2, max: 0.0 },
    { label: '0.0..0.2', min: 0.0, max: 0.2 },
    { label: '0.2..0.5', min: 0.2, max: 0.5 },
    { label: '0.5..1.0', min: 0.5, max: 1.0 },
    { label: '>1.0', min: 1.0, max: Infinity },
  ];

  const counts = new Array(bins.length).fill(0);
  for (const w of weights) {
    for (let i = 0; i < bins.length; i++) {
      if (w >= bins[i].min && w < bins[i].max) {
        counts[i]++;
        break;
      }
    }
  }

  return bins.map((b, i) => ({
    binLabel: b.label,
    count: counts[i],
    min: b.min,
    max: b.max,
  }));
}

export function classifyDiagnosis(
  config: ModelConfig,
  history: EpochRecord[],
  bestEpoch: number,
  bestValLoss: number,
  stoppedEarlyAt: number | null
): DiagnosisStatus {
  if (history.length === 0) return 'well_generalized';
  const last = history[history.length - 1];

  if (config.earlyStopping && stoppedEarlyAt !== null) {
    return 'stopped_early';
  }
  if (last.trainLoss > 0.48 && last.valLoss > 0.48) {
    return 'underfitting';
  }
  const gap = last.valLoss - last.trainLoss;
  const valRebound = last.valLoss - bestValLoss;
  if (gap > 0.12 || (valRebound > 0.07 && last.epoch - bestEpoch > 10)) {
    return 'overfitting';
  }
  return 'well_generalized';
}

/**
 * Synchronous complete experiment runner (used for fast initial benchmark or single-shot runs).
 */
export function runExperimentSync(
  config: ModelConfig,
  dataset: PreparedDataset,
  baseSeed: number
): ExperimentResult {
  const t0 = performance.now();
  const net = new MLPNetwork(
    dataset.numFeatures,
    config.hiddenLayers,
    config.activation,
    baseSeed + 101
  );
  const shuffleRng = createRng(baseSeed + 202);
  const dropoutRng = createRng(baseSeed + 303);

  const nTrain = dataset.train.X.length;
  const indices = Array.from({ length: nTrain }, (_, i) => i);

  const history: EpochRecord[] = [];
  let bestValLoss = Infinity;
  let bestEpoch = 0;
  let wait = 0;
  let stoppedEarlyAt: number | null = null;
  let bestSnapshot = net.snapshot();

  for (let epoch = 1; epoch <= config.maxEpochs; epoch++) {
    // Shuffle training indices
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(shuffleRng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    for (let start = 0; start < nTrain; start += config.batchSize) {
      const batch = indices.slice(start, Math.min(nTrain, start + config.batchSize));
      net.trainBatch(
        dataset.train.X,
        dataset.train.y,
        batch,
        config.learningRate,
        config.dropoutRate,
        config.l2Lambda,
        dropoutRng
      );
    }

    const trEval = net.evaluateSplit(dataset.train);
    const vaEval = net.evaluateSplit(dataset.val);
    const weightNorm = net.getWeightL2Norm();
    const regPenalty = 0.5 * config.l2Lambda * weightNorm * weightNorm;

    history.push({
      epoch,
      trainLoss: trEval.loss,
      valLoss: vaEval.loss,
      trainAcc: trEval.accuracy,
      valAcc: vaEval.accuracy,
      weightL2Norm: weightNorm,
      regPenalty,
      generalizationGap: vaEval.loss - trEval.loss,
    });

    if (vaEval.loss < bestValLoss - config.minDelta) {
      bestValLoss = vaEval.loss;
      bestEpoch = epoch;
      bestSnapshot = net.snapshot();
      wait = 0;
    } else {
      wait++;
      if (config.earlyStopping && wait >= config.patience) {
        stoppedEarlyAt = epoch;
        net.restore(bestSnapshot);
        break;
      }
    }
  }

  // If early stopping enabled and ran to maxEpochs without triggering patience, still restore best checkpoint
  if (config.earlyStopping && stoppedEarlyAt === null) {
    net.restore(bestSnapshot);
  }

  const finalTrainEval = net.evaluateSplit(dataset.train);
  const finalValEval = net.evaluateSplit(dataset.val);
  const finalTestEval = net.evaluateSplit(dataset.test);
  const finalWeightL2Norm = net.getWeightL2Norm();
  const weightHistogram = buildWeightHistogram(net.getAllWeights());
  const decisionGrid = net.computeDecisionGrid(dataset.numFeatures, dataset.plotBounds, 52);
  const diagnosis = classifyDiagnosis(
    config,
    history,
    bestEpoch,
    bestValLoss,
    stoppedEarlyAt
  );

  return {
    config,
    status: 'completed',
    history,
    epochsTrained: history.length,
    bestEpoch,
    bestValLoss,
    stoppedEarlyAt,
    finalTrainEval,
    finalValEval,
    finalTestEval,
    weightHistogram,
    totalParams: net.getTotalParams(),
    finalWeightL2Norm,
    diagnosis,
    decisionGrid,
    durationMs: Math.round(performance.now() - t0),
  };
}

/** Default 5-model validation suite covering Baseline + 3 Regularizers + Combined */
export function createDefaultModelConfigs(): ModelConfig[] {
  return [
    {
      id: 'baseline',
      name: 'Baseline MLP (Unregularized)',
      shortLabel: 'Baseline',
      color: '#2563EB', // Cobalt
      description: 'No dropout, zero weight decay, trains full epoch budget.',
      enabled: true,
      hiddenLayers: [32, 24],
      activation: 'relu',
      learningRate: 0.003,
      batchSize: 32,
      maxEpochs: 100,
      dropoutRate: 0,
      l2Lambda: 0,
      earlyStopping: false,
      patience: 14,
      minDelta: 0.002,
    },
    {
      id: 'dropout',
      name: 'Dropout Regularization',
      shortLabel: 'Dropout',
      color: '#0891B2', // Cyan
      description: 'Inverted dropout randomly zeroes hidden activations during training.',
      enabled: true,
      hiddenLayers: [32, 24],
      activation: 'relu',
      learningRate: 0.003,
      batchSize: 32,
      maxEpochs: 100,
      dropoutRate: 0.4,
      l2Lambda: 0,
      earlyStopping: false,
      patience: 14,
      minDelta: 0.002,
    },
    {
      id: 'l2',
      name: 'L2 Weight Decay (Ridge)',
      shortLabel: 'L2 Decay',
      color: '#D97706', // Amber
      description: 'Penalizes squared weight magnitudes to suppress noise feature memorization.',
      enabled: true,
      hiddenLayers: [32, 24],
      activation: 'relu',
      learningRate: 0.003,
      batchSize: 32,
      maxEpochs: 100,
      dropoutRate: 0,
      l2Lambda: 0.025,
      earlyStopping: false,
      patience: 14,
      minDelta: 0.002,
    },
    {
      id: 'early_stopping',
      name: 'Early Stopping + Best Checkpoint',
      shortLabel: 'Early Stop',
      color: '#059669', // Emerald
      description: 'Monitors validation loss and restores peak generalization checkpoint.',
      enabled: true,
      hiddenLayers: [32, 24],
      activation: 'relu',
      learningRate: 0.003,
      batchSize: 32,
      maxEpochs: 100,
      dropoutRate: 0,
      l2Lambda: 0,
      earlyStopping: true,
      patience: 14,
      minDelta: 0.002,
    },
    {
      id: 'combined',
      name: 'Combined Suite (Dropout + L2 + Early Stop)',
      shortLabel: 'Combined',
      color: '#7C3AED', // Indigo-Violet
      description: 'Layered regularization pairing capacity constraints with checkpointing.',
      enabled: true,
      hiddenLayers: [32, 24],
      activation: 'relu',
      learningRate: 0.003,
      batchSize: 32,
      maxEpochs: 100,
      dropoutRate: 0.3,
      l2Lambda: 0.02,
      earlyStopping: true,
      patience: 14,
      minDelta: 0.002,
    },
  ];
}
