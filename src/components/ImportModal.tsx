import { useEffect, useRef, useState } from 'react';
import { Upload, X, AlertCircle, CheckCircle2 } from 'lucide-react';
import {
  formatAccountLabel,
  getAccountKey,
  normalizePortfolioState,
  type PortfolioState,
} from '../types/portfolio';

interface ImportModalProps {
  isOpen: boolean;
  onClose: () => void;
  onImportStates: (states: PortfolioState[]) => void;
  onResetSamples: () => void;
}

function validatePortfolioJson(raw: unknown): PortfolioState {
  return normalizePortfolioState(raw);
}

export function ImportModal({
  isOpen,
  onClose,
  onImportStates,
  onResetSamples,
}: ImportModalProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen) {
      setError(null);
      setStatusMessage(null);
      setDragging(false);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setError(null);
    setStatusMessage(null);
    const parsedStates: PortfolioState[] = [];
    const loadedNames: string[] = [];

    try {
      for (const file of Array.from(files)) {
        const text = await file.text();
        const parsed = validatePortfolioJson(JSON.parse(text));
        parsedStates.push(parsed);
        const key = getAccountKey(parsed);
        loadedNames.push(`${formatAccountLabel(parsed)} [${key}] (${file.name})`);
      }
      onImportStates(parsedStates);
      setStatusMessage(`Imported ${loadedNames.join(', ')} successfully.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to parse JSON file.');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-[1px] flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="import-modal-title"
    >
      <div className="bg-white border border-slate-200 rounded-xl w-full max-w-lg p-6">
        <div className="flex items-start justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <h2 id="import-modal-title" className="font-display text-base font-semibold text-slate-900">
              Import Bot Output JSON
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Load one or more <code className="font-mono text-slate-700">data/accounts/&lt;strategy&gt;/portfolio_state.json</code> or{' '}
              <code className="font-mono text-slate-700">test_*.json</code> files exported by the bot.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close import modal"
            className="p-1.5 text-slate-400 hover:text-slate-700 rounded-md cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFiles(e.dataTransfer.files);
          }}
          className={`mt-5 border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
            dragging ? 'border-slate-900 bg-slate-50' : 'border-slate-200 bg-slate-50/50'
          }`}
        >
          <Upload className="w-6 h-6 text-slate-400 mx-auto" />
          <p className="mt-3 text-sm font-medium text-slate-900">
            Drop one or multiple strategy account JSON files here
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Each strategy account is tracked separately using its strategy ID and fixed timeframe (1D / 1W).
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            multiple
            className="hidden"
            onChange={(e) => {
              void handleFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="mt-4 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Select JSON Files
          </button>
        </div>

        {error && (
          <div className="mt-4 p-3 rounded-lg border border-red-200 bg-red-50 flex items-start gap-2.5 text-xs text-red-700">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {statusMessage && (
          <div className="mt-4 p-3 rounded-lg border border-emerald-200 bg-emerald-50 flex items-start gap-2.5 text-xs text-emerald-700">
            <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{statusMessage}</span>
          </div>
        )}

        <div className="mt-6 pt-4 border-t border-slate-100 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => {
              onResetSamples();
              setError(null);
              setStatusMessage('Restored built-in sample simulation.');
            }}
            className="text-xs font-medium text-slate-600 hover:text-slate-900 underline underline-offset-2 cursor-pointer"
          >
            Load Sample Simulation
          </button>
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 text-xs font-medium text-slate-700 border border-slate-200 rounded-lg hover:bg-slate-50 cursor-pointer"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
