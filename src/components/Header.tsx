import React from 'react';
import { Play, Loader2 } from 'lucide-react';

interface HeaderProps {
  isRunning: boolean;
  onRunAll: () => void;
}

export const Header: React.FC<HeaderProps> = ({ isRunning, onRunAll }) => {
  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200">
      <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
        {/* Zone 1: Single-element Brand Wordmark */}
        <a
          href="#top"
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          Valence ML
        </a>

        {/* Zone 2: Concise single-line navigation links */}
        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
          <a
            href="#dataset-splits"
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
          >
            Dataset
          </a>
          <a
            href="#learning-curves"
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
          >
            Learning Curves
          </a>
          <a
            href="#decision-surface"
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
          >
            Decision Surface
          </a>
          <a
            href="#test-evaluation"
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
          >
            Test Evaluation
          </a>
          <a
            href="#findings-report"
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
          >
            Report
          </a>
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onRunAll}
            disabled={isRunning}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-blue-600 disabled:bg-slate-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
          >
            {isRunning ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                <span>Training Suite...</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Run Full Suite</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
};
