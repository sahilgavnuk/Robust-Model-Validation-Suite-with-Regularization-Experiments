import { ExperimentResult, PreparedDataset } from './types';

export interface GeneratedReport {
  winner: ExperimentResult | null;
  baseline: ExperimentResult | null;
  executiveSummary: string;
  overfittingAnalysis: string;
  regularizationComparison: {
    modelName: string;
    shortLabel: string;
    testLossDeltaPct: number | null;
    testAccDeltaPts: number | null;
    gapReductionPct: number | null;
    weightShrinkagePct: number | null;
    takeaway: string;
  }[];
  productionRecommendation: string;
  markdown: string;
}

export function generateFindingsReport(
  dataset: PreparedDataset,
  results: ExperimentResult[]
): GeneratedReport {
  const completed = results.filter(
    (r) => r.status === 'completed' && r.finalTestEval && r.finalValEval && r.finalTrainEval
  );

  if (completed.length === 0) {
    return {
      winner: null,
      baseline: null,
      executiveSummary: 'Run the validation suite to generate empirical findings.',
      overfittingAnalysis: 'No completed training curves available yet.',
      regularizationComparison: [],
      productionRecommendation: 'Execute at least two model variants to compare generalization.',
      markdown: '# Model Validation Report\n\nNo completed experiments.',
    };
  }

  const baseline = completed.find((r) => r.config.id === 'baseline') ?? completed[0];
  const sortedByTestLoss = [...completed].sort(
    (a, b) => (a.finalTestEval?.loss ?? Infinity) - (b.finalTestEval?.loss ?? Infinity)
  );
  const winner = sortedByTestLoss[0];

  const baseTestLoss = baseline.finalTestEval!.loss;
  const baseTestAcc = baseline.finalTestEval!.accuracy * 100;
  const baseTrainLoss = baseline.finalTrainEval!.loss;
  const baseValLoss = baseline.finalValEval!.loss;
  const baseGap = baseValLoss - baseTrainLoss;
  const baseWeightNorm = baseline.finalWeightL2Norm;

  const winTestLoss = winner.finalTestEval!.loss;
  const winTestAcc = winner.finalTestEval!.accuracy * 100;
  const lossImprovementPct =
    baseTestLoss > 0 ? ((baseTestLoss - winTestLoss) / baseTestLoss) * 100 : 0;
  const accGainPts = winTestAcc - baseTestAcc;

  const executiveSummary =
    winner.config.id === baseline.config.id
      ? `Across ${dataset.totalSamples} samples (${dataset.train.X.length} train / ${dataset.val.X.length} val / ${dataset.test.X.length} test) on ${dataset.name}, the unregularized baseline achieved the lowest held-out test loss (${winTestLoss.toFixed(4)}, ${(winTestAcc).toFixed(1)}% accuracy), indicating minimal overfitting under the current noise and capacity budget.`
      : `Across ${dataset.totalSamples} samples (${dataset.train.X.length} train / ${dataset.val.X.length} val / ${dataset.test.X.length} test) on ${dataset.name}, ${winner.config.name} achieved the strongest held-out generalization with a test loss of ${winTestLoss.toFixed(4)} (${winTestAcc.toFixed(1)}% test accuracy) — reducing test loss by ${lossImprovementPct.toFixed(1)}% and shifting test accuracy by ${accGainPts >= 0 ? '+' : ''}${accGainPts.toFixed(1)} percentage points relative to the unregularized baseline.`;

  // Detect overfitting onset epoch in baseline
  let divergenceEpoch: number | null = null;
  for (const pt of baseline.history) {
    if (pt.epoch > baseline.bestEpoch && pt.valLoss > baseline.bestValLoss + 0.04) {
      divergenceEpoch = pt.epoch;
      break;
    }
  }

  const overfittingAnalysis =
    baseline.diagnosis === 'overfitting'
      ? `The Baseline MLP (${baseline.totalParams.toLocaleString()} parameters) reached its minimum validation loss of ${baseline.bestValLoss.toFixed(4)} at epoch ${baseline.bestEpoch}, after which validation loss climbed to ${baseValLoss.toFixed(4)} while training loss collapsed to ${baseTrainLoss.toFixed(4)} (generalization gap: ${baseGap >= 0 ? '+' : ''}${baseGap.toFixed(4)}).${divergenceEpoch ? ` Clear train-validation divergence began around epoch ${divergenceEpoch}, confirming memorization of feature noise and distractor dimensions.` : ''}`
      : `The Baseline MLP finished with a training loss of ${baseTrainLoss.toFixed(4)} and validation loss of ${baseValLoss.toFixed(4)} (gap: ${baseGap >= 0 ? '+' : ''}${baseGap.toFixed(4)}), peaking at epoch ${baseline.bestEpoch} (${baseline.bestValLoss.toFixed(4)}).`;

  const regularizationComparison = completed
    .filter((r) => r.config.id !== baseline.config.id)
    .map((r) => {
      const teLoss = r.finalTestEval!.loss;
      const teAcc = r.finalTestEval!.accuracy * 100;
      const gap = r.finalValEval!.loss - r.finalTrainEval!.loss;
      const testLossDeltaPct =
        baseTestLoss > 0 ? ((baseTestLoss - teLoss) / baseTestLoss) * 100 : null;
      const testAccDeltaPts = teAcc - baseTestAcc;
      const gapReductionPct =
        Math.abs(baseGap) > 1e-4 ? ((baseGap - gap) / Math.abs(baseGap)) * 100 : null;
      const weightShrinkagePct =
        baseWeightNorm > 0 ? ((baseWeightNorm - r.finalWeightL2Norm) / baseWeightNorm) * 100 : null;

      let takeaway = '';
      if (r.config.id === 'dropout') {
        takeaway = `Dropout (p=${r.config.dropoutRate.toFixed(2)}) prevented hidden-unit co-adaptation, achieving ${teLoss.toFixed(4)} test loss (${teAcc.toFixed(1)}% acc) with a generalization gap of ${gap.toFixed(4)}.`;
      } else if (r.config.id === 'l2') {
        takeaway = `L2 decay (λ=${r.config.l2Lambda.toFixed(3)}) compressed weight L2 norm by ${(weightShrinkagePct ?? 0).toFixed(1)}% (||W||₂ = ${r.finalWeightL2Norm.toFixed(2)}), yielding ${teLoss.toFixed(4)} test loss (${teAcc.toFixed(1)}% acc).`;
      } else if (r.config.id === 'early_stopping') {
        takeaway = `Early stopping (patience=${r.config.patience}) halted at epoch ${r.epochsTrained} and restored weights from epoch ${r.bestEpoch}, saving ${baseline.epochsTrained - r.epochsTrained} epochs while holding test loss at ${teLoss.toFixed(4)}.`;
      } else {
        takeaway = `Combining dropout (p=${r.config.dropoutRate.toFixed(2)}), L2 (λ=${r.config.l2Lambda.toFixed(3)}), and early stopping (best epoch ${r.bestEpoch}) produced ${teLoss.toFixed(4)} test loss and ${teAcc.toFixed(1)}% test accuracy.`;
      }

      return {
        modelName: r.config.name,
        shortLabel: r.config.shortLabel,
        testLossDeltaPct,
        testAccDeltaPts,
        gapReductionPct,
        weightShrinkagePct,
        takeaway,
      };
    });

  const productionRecommendation = `Deploy ${winner.config.name} for inference on unseen data (Test F1: ${(winner.finalTestEval!.f1 * 100).toFixed(1)}%, Test Loss: ${winTestLoss.toFixed(4)}). Keep preprocessing parameters (Train-split ${dataset.scaling === 'zscore' ? 'mean & standard deviation' : dataset.scaling === 'minmax' ? 'min & range' : 'identity transform'}) frozen in the serving pipeline to eliminate train-serving skew and validation leakage.`;

  const tableRows = completed
    .map(
      (r) =>
        `| ${r.config.name} | ${r.epochsTrained} (best ${r.bestEpoch}) | ${r.finalTrainEval!.loss.toFixed(4)} | ${r.finalValEval!.loss.toFixed(4)} | ${r.finalTestEval!.loss.toFixed(4)} | ${(r.finalTestEval!.accuracy * 100).toFixed(1)}% | ${r.finalWeightL2Norm.toFixed(2)} |`
    )
    .join('\n');

  const markdown = `# Model Validation & Regularization Report

**Dataset:** ${dataset.name} (${dataset.totalSamples} samples, ${dataset.numFeatures} features, ${dataset.scaling} scaling)  
**Split:** Train ${dataset.train.X.length} · Validation ${dataset.val.X.length} · Test ${dataset.test.X.length}

## Executive Summary
${executiveSummary}

## Overfitting Diagnosis
${overfittingAnalysis}

## Held-Out Test Set Comparison
| Model Variant | Epochs | Train Loss | Val Loss | Test Loss | Test Acc | Weight L2 Norm |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
${tableRows}

## Regularization Analysis
${regularizationComparison.map((c) => `- **${c.modelName}:** ${c.takeaway}`).join('\n')}

## Production Recommendation
${productionRecommendation}
`;

  return {
    winner,
    baseline,
    executiveSummary,
    overfittingAnalysis,
    regularizationComparison,
    productionRecommendation,
    markdown,
  };
}

export function exportMetricsCsv(results: ExperimentResult[]): string {
  const header = [
    'model_id',
    'model_name',
    'dropout_rate',
    'l2_lambda',
    'early_stopping',
    'epochs_trained',
    'best_epoch',
    'train_loss',
    'val_loss',
    'test_loss',
    'train_acc',
    'val_acc',
    'test_acc',
    'test_f1',
    'generalization_gap',
    'weight_l2_norm',
    'diagnosis',
  ].join(',');

  const rows = results
    .filter((r) => r.finalTestEval && r.finalValEval && r.finalTrainEval)
    .map((r) =>
      [
        r.config.id,
        `"${r.config.name}"`,
        r.config.dropoutRate,
        r.config.l2Lambda,
        r.config.earlyStopping,
        r.epochsTrained,
        r.bestEpoch,
        r.finalTrainEval!.loss.toFixed(6),
        r.finalValEval!.loss.toFixed(6),
        r.finalTestEval!.loss.toFixed(6),
        r.finalTrainEval!.accuracy.toFixed(4),
        r.finalValEval!.accuracy.toFixed(4),
        r.finalTestEval!.accuracy.toFixed(4),
        r.finalTestEval!.f1.toFixed(4),
        (r.finalValEval!.loss - r.finalTrainEval!.loss).toFixed(6),
        r.finalWeightL2Norm.toFixed(4),
        r.diagnosis,
      ].join(',')
    );

  return [header, ...rows].join('\n');
}
