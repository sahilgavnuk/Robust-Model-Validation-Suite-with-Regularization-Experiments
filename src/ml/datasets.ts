import {
  DatasetConfig,
  DatasetPresetId,
  FeatureStat,
  PreparedDataset,
  ProcessedSplit,
  RawSample,
} from './types';

/** Deterministic Mulberry32 PRNG for reproducible experiments */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller transform for standard normal N(0, 1) */
export function sampleNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export const DATASET_META: Record<
  DatasetPresetId,
  { label: string; subtitle: string; defaultNoise: number; defaultDistractors: number }
> = {
  moons: {
    label: 'Two Moons (Interleaving)',
    subtitle: 'Non-linear crescent boundary + distractor noise features',
    defaultNoise: 0.25,
    defaultDistractors: 6,
  },
  circles: {
    label: 'Concentric Rings',
    subtitle: 'Radial inner/outer classification with correlated noise',
    defaultNoise: 0.19,
    defaultDistractors: 6,
  },
  spirals: {
    label: 'Dual Archimedean Spirals',
    subtitle: 'High-curvature non-linear manifolds prone to memorization',
    defaultNoise: 0.16,
    defaultDistractors: 4,
  },
  tabular_sensors: {
    label: 'Sensor Fault Diagnostics',
    subtitle: '10-channel telemetry classification with redundant signals',
    defaultNoise: 0.28,
    defaultDistractors: 6,
  },
  custom_csv: {
    label: 'Custom CSV Upload',
    subtitle: 'User-uploaded numeric CSV (last column = binary label 0/1)',
    defaultNoise: 0,
    defaultDistractors: 0,
  },
};

export function generateRawSamples(config: DatasetConfig): {
  samples: RawSample[];
  featureNames: string[];
  signalCount: number;
  name: string;
  description: string;
} {
  const rng = createRng(config.seed);
  const n = config.sampleCount;
  const half = Math.floor(n / 2);
  const samples: RawSample[] = [];
  const distractors = config.distractorDims;

  const maybeFlip = (label: 0 | 1): 0 | 1 => {
    if (config.labelFlipRate > 0 && rng() < config.labelFlipRate) {
      return label === 0 ? 1 : 0;
    }
    return label;
  };

  if (config.preset === 'moons') {
    for (let i = 0; i < n; i++) {
      const isClass1 = i >= half;
      const t = rng() * Math.PI;
      let x0 = isClass1 ? 1 - Math.cos(t) : Math.cos(t);
      let x1 = isClass1 ? 1 - Math.sin(t) - 0.5 : Math.sin(t);

      x0 += sampleNormal(rng) * config.featureNoise;
      x1 += sampleNormal(rng) * config.featureNoise;

      const feats = [x0, x1];
      for (let d = 0; d < distractors; d++) {
        // Slight spurious correlation on half the noise dims to tempt overfitting
        const spurious = d % 2 === 0 ? (isClass1 ? 0.12 : -0.12) : 0;
        feats.push(sampleNormal(rng) * 1.15 + spurious);
      }
      samples.push({ id: i + 1, features: feats, label: maybeFlip(isClass1 ? 1 : 0) });
    }
  } else if (config.preset === 'circles') {
    for (let i = 0; i < n; i++) {
      const isClass1 = i >= half;
      const radius = isClass1 ? 0.42 : 1.05;
      const angle = rng() * Math.PI * 2;
      const x0 = radius * Math.cos(angle) + sampleNormal(rng) * config.featureNoise;
      const x1 = radius * Math.sin(angle) + sampleNormal(rng) * config.featureNoise;

      const feats = [x0, x1];
      for (let d = 0; d < distractors; d++) {
        const spurious = d === 0 ? (isClass1 ? 0.15 : -0.15) : 0;
        feats.push(sampleNormal(rng) * 1.1 + spurious);
      }
      samples.push({ id: i + 1, features: feats, label: maybeFlip(isClass1 ? 1 : 0) });
    }
  } else if (config.preset === 'spirals') {
    for (let i = 0; i < n; i++) {
      const isClass1 = i >= half;
      const idx = isClass1 ? i - half : i;
      const frac = idx / Math.max(1, half);
      const r = 0.25 + 1.15 * frac;
      const theta = 2.65 * Math.PI * frac + (isClass1 ? Math.PI : 0);
      const x0 = r * Math.cos(theta) + sampleNormal(rng) * config.featureNoise * 0.7;
      const x1 = r * Math.sin(theta) + sampleNormal(rng) * config.featureNoise * 0.7;

      const feats = [x0, x1];
      for (let d = 0; d < distractors; d++) {
        feats.push(sampleNormal(rng) * 1.1);
      }
      samples.push({ id: i + 1, features: feats, label: maybeFlip(isClass1 ? 1 : 0) });
    }
  } else {
    // tabular_sensors: 4 signal features (first 2 primary, 2 nonlinear combinations) + distractors
    for (let i = 0; i < n; i++) {
      const isClass1 = i >= half;
      const z0 = sampleNormal(rng);
      const z1 = sampleNormal(rng);
      const baseAngle = rng() * Math.PI * 2;
      const r = isClass1 ? 1.15 : 0.45;
      const x0 = r * Math.cos(baseAngle) + sampleNormal(rng) * config.featureNoise;
      const x1 = r * Math.sin(baseAngle) + sampleNormal(rng) * config.featureNoise;
      const x2 = 0.7 * x0 - 0.5 * x1 + sampleNormal(rng) * 0.35;
      const x3 = x0 * x0 + x1 * x1 + sampleNormal(rng) * 0.25;

      const feats = [x0, x1, x2, x3];
      const extraNoise = Math.max(2, distractors);
      for (let d = 0; d < extraNoise; d++) {
        feats.push(0.35 * (d % 2 === 0 ? z0 : z1) + sampleNormal(rng) * 1.1);
      }
      samples.push({ id: i + 1, features: feats, label: maybeFlip(isClass1 ? 1 : 0) });
    }
  }

  const totalDims = samples[0]?.features.length ?? 2;
  const signalCount = config.preset === 'tabular_sensors' ? 4 : 2;
  const featureNames: string[] = [];
  for (let f = 0; f < totalDims; f++) {
    if (f === 0) featureNames.push('x₁ (Signal)');
    else if (f === 1) featureNames.push('x₂ (Signal)');
    else if (f < signalCount) featureNames.push(`x${f + 1} (Signal)`);
    else featureNames.push(`n${f - signalCount + 1} (Noise)`);
  }

  return {
    samples,
    featureNames,
    signalCount,
    name: DATASET_META[config.preset].label,
    description: DATASET_META[config.preset].subtitle,
  };
}

/** Parse a user-uploaded CSV string into RawSample[] */
export function parseCustomCsv(csvText: string): {
  samples: RawSample[];
  featureNames: string[];
  error?: string;
} {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 25) {
    return {
      samples: [],
      featureNames: [],
      error: 'CSV must contain at least 25 numeric rows for reliable train/val/test splitting.',
    };
  }

  const firstCells = lines[0].split(',').map((c) => c.trim());
  if (firstCells.length < 3) {
    return {
      samples: [],
      featureNames: [],
      error: 'CSV requires at least 2 feature columns plus 1 target label column.',
    };
  }

  const hasHeader = firstCells.some((c) => Number.isNaN(Number(c)));
  const dataLines = hasHeader ? lines.slice(1) : lines;
  const numCols = firstCells.length;
  const featureCount = numCols - 1;

  const featureNames = hasHeader
    ? firstCells.slice(0, featureCount)
    : Array.from({ length: featureCount }, (_, i) => `f_${i + 1}`);

  const parsed: RawSample[] = [];
  const rawLabels: string[] = [];

  for (let i = 0; i < dataLines.length; i++) {
    const cells = dataLines[i].split(',').map((c) => c.trim());
    if (cells.length !== numCols) continue;
    const nums = cells.slice(0, featureCount).map(Number);
    if (nums.some((v) => !Number.isFinite(v))) continue;
    rawLabels.push(cells[featureCount]);
    parsed.push({ id: parsed.length + 1, features: nums, label: 0 });
  }

  if (parsed.length < 24) {
    return {
      samples: [],
      featureNames: [],
      error: 'Could not parse at least 24 valid numeric rows from the CSV.',
    };
  }

  const uniqueLabels = Array.from(new Set(rawLabels));
  if (uniqueLabels.length !== 2) {
    return {
      samples: [],
      featureNames: [],
      error: `Expected binary classification target (2 distinct classes), found ${uniqueLabels.length}.`,
    };
  }

  const positiveLabel = uniqueLabels.includes('1') ? '1' : uniqueLabels[1];
  for (let i = 0; i < parsed.length; i++) {
    parsed[i].label = rawLabels[i] === positiveLabel ? 1 : 0;
  }

  return { samples: parsed, featureNames };
}

/**
 * Stratified shuffle + split into Train / Val / Test, followed by
 * leak-free preprocessing (statistics fitted ONLY on Train split).
 */
export function prepareDataset(
  rawSamples: RawSample[],
  featureNames: string[],
  signalCount: number,
  name: string,
  description: string,
  config: DatasetConfig
): PreparedDataset {
  const rng = createRng(config.seed + 991);
  const numFeatures = featureNames.length;

  // Stratify by class
  const class0 = rawSamples.filter((s) => s.label === 0);
  const class1 = rawSamples.filter((s) => s.label === 1);

  const shuffle = <T,>(arr: T[]): T[] => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
    }
    return copy;
  };

  const c0 = shuffle(class0);
  const c1 = shuffle(class1);

  const totalRatio = config.trainRatio + config.valRatio + config.testRatio;
  const trFrac = config.trainRatio / totalRatio;
  const vaFrac = config.valRatio / totalRatio;

  const splitClass = (items: RawSample[]) => {
    const nTr = Math.max(4, Math.round(items.length * trFrac));
    const nVa = Math.max(2, Math.round(items.length * vaFrac));
    const tr = items.slice(0, nTr);
    const va = items.slice(nTr, Math.min(items.length - 2, nTr + nVa));
    const te = items.slice(tr.length + va.length);
    return { tr, va, te };
  };

  const s0 = splitClass(c0);
  const s1 = splitClass(c1);

  const trainRaw = shuffle([...s0.tr, ...s1.tr]);
  const valRaw = shuffle([...s0.va, ...s1.va]);
  const testRaw = shuffle([...s0.te, ...s1.te]);

  // Compute raw statistics across all samples & train-only scaling parameters
  const featureStats: FeatureStat[] = [];
  const scales: { shift: number; div: number }[] = [];

  for (let f = 0; f < numFeatures; f++) {
    let rawSum = 0;
    let rawMin = Infinity;
    let rawMax = -Infinity;
    for (const s of rawSamples) {
      const v = s.features[f];
      rawSum += v;
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }
    const rawMean = rawSum / rawSamples.length;
    let rawSq = 0;
    for (const s of rawSamples) {
      const d = s.features[f] - rawMean;
      rawSq += d * d;
    }
    const rawStd = Math.sqrt(rawSq / rawSamples.length) || 1;

    // Strictly fit scaling parameters on TRAIN split only (prevents data leakage)
    let trSum = 0;
    let trMin = Infinity;
    let trMax = -Infinity;
    for (const s of trainRaw) {
      const v = s.features[f];
      trSum += v;
      if (v < trMin) trMin = v;
      if (v > trMax) trMax = v;
    }
    const trainMean = trSum / trainRaw.length;
    let trSq = 0;
    for (const s of trainRaw) {
      const d = s.features[f] - trainMean;
      trSq += d * d;
    }
    const trainStd = Math.sqrt(trSq / trainRaw.length) || 1;

    if (config.scaling === 'zscore') {
      scales.push({ shift: trainMean, div: trainStd });
    } else if (config.scaling === 'minmax') {
      const range = trMax - trMin || 1;
      scales.push({ shift: trMin, div: range });
    } else {
      scales.push({ shift: 0, div: 1 });
    }

    featureStats.push({
      name: featureNames[f],
      isSignal: f < signalCount,
      rawMean,
      rawStd,
      rawMin,
      rawMax,
      trainMean,
      trainStd,
    });
  }

  const transformSplit = (items: RawSample[]): ProcessedSplit => {
    const X: Float64Array[] = new Array(items.length);
    const y = new Uint8Array(items.length);
    const rawIds: number[] = new Array(items.length);
    let class0Count = 0;
    let class1Count = 0;

    for (let i = 0; i < items.length; i++) {
      const row = new Float64Array(numFeatures);
      for (let f = 0; f < numFeatures; f++) {
        row[f] = (items[i].features[f] - scales[f].shift) / scales[f].div;
      }
      X[i] = row;
      y[i] = items[i].label;
      rawIds[i] = items[i].id;
      if (items[i].label === 0) class0Count++;
      else class1Count++;
    }

    return { X, y, rawIds, class0Count, class1Count };
  };

  const train = transformSplit(trainRaw);
  const val = transformSplit(valRaw);
  const test = transformSplit(testRaw);

  // Compute plot bounds on primary 2 features (x0, x1) in transformed space
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const split of [train, val, test]) {
    for (const row of split.X) {
      if (row[0] < xMin) xMin = row[0];
      if (row[0] > xMax) xMax = row[0];
      if (row[1] < yMin) yMin = row[1];
      if (row[1] > yMax) yMax = row[1];
    }
  }
  const xPad = (xMax - xMin) * 0.14 || 0.5;
  const yPad = (yMax - yMin) * 0.14 || 0.5;

  const samplePreview: PreparedDataset['samplePreview'] = [];
  const pushPreview = (raw: RawSample[], proc: ProcessedSplit, splitName: 'train' | 'val' | 'test', limit: number) => {
    for (let i = 0; i < Math.min(limit, raw.length); i++) {
      samplePreview.push({
        id: raw[i].id,
        split: splitName,
        rawX0: raw[i].features[0],
        rawX1: raw[i].features[1],
        scaledX0: proc.X[i][0],
        scaledX1: proc.X[i][1],
        label: raw[i].label,
      });
    }
  };
  pushPreview(trainRaw, train, 'train', 4);
  pushPreview(valRaw, val, 'val', 3);
  pushPreview(testRaw, test, 'test', 3);

  return {
    name,
    description,
    featureNames,
    numFeatures,
    totalSamples: rawSamples.length,
    scaling: config.scaling,
    featureStats,
    train,
    val,
    test,
    plotBounds: {
      xMin: xMin - xPad,
      xMax: xMax + xPad,
      yMin: yMin - yPad,
      yMax: yMax + yPad,
    },
    samplePreview,
  };
}
